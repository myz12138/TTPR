import torch
import torch.optim as optim
from torch.distributions import Categorical, Bernoulli
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import copy
criterion = nn.BCEWithLogitsLoss(reduction="none")


# 保留原始的PPO代理，用于第一阶段
class PPOGraphAgent:
    def __init__(self, actor, critic, task_layer, env, device, graph_state,
                 agent_a_lr, agent_v_lr, task_lr, agent_p_lr,beta,gamma, sparse_lambda, clip_param, coeff_ent_node, coeff_ent_edge,
                 ppo_epoch, minibatch_size):
        self.actor = actor
        self.critic = critic
        self.task_layer = task_layer
        
        self.env = env
        self.device = device
        self.graph_state=graph_state
        self.beta=beta
        self.gamma = gamma
        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.sparse_lambda = sparse_lambda
        
        self.coeff_ent_node = coeff_ent_node
        self.coeff_ent_edge = coeff_ent_edge
        self.minibatch_size = minibatch_size
        param_group = []
        param_group.append({"name": "actor", "params": self.actor.parameters(), "lr": agent_a_lr})
        param_group.append({"name": "critic", "params": self.critic.parameters(), "lr": agent_v_lr})
        
        self.optimizer = optim.Adam(param_group, eps=1e-5)
        self.task_optimizer = optim.Adam(task_layer.parameters(), lr=task_lr)
        
        self.buffer = []
        
    def collect_trajectories(self, num_steps, graph_batch, connection_policy, eval_flag=False):
        num_graphs = graph_batch.num_graphs
        rewards = []
        values = []
        log_probs = []
        entropys = []
        states = []
        actions = []
        dones = []
        
        

        central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
        state, _, _ = self.env.reset(connection_policy, graph_batch)
        # central_node_embs,_=self.env._ori_state(graph_batch)
        # with torch.no_grad():
        #     #logits = self.task_layer(state['graph_embs'])
        #     logits = self.task_layer(central_node_embs)
        #     labels = torch.cat([g.y.to(self.device) for g in graph_batch.to_data_list()])
        #     log_prob_cls = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
        #     reward = -log_prob_cls  # 负对数似然
        # rewards.append(reward)

        
        for step in range(num_steps):
            # 策略网络
            with torch.no_grad():
                node_sample, action_log_prob, node_entropy, prompt_features =self.actor(state['graph_embs']) #self.actor(state['central_node_embs'])#self.actor(state['graph_embs'])
                value =self.critic(state['graph_embs']).squeeze()#self.critic(state['central_node_embs']).squeeze() 

            action = (node_sample, prompt_features)
            
            reward=self.get_reward(state,graph_batch,central_nodes)

            # 存储
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            log_probs.append(action_log_prob)
            entropys.append(node_entropy)
            dones.append(torch.zeros(num_graphs, device=self.device))  # 这里假设没有提前结束

            if step != num_steps :
                state = self.env.step_with_node_policy(connection_policy, action, graph_batch)

        
        # 转为张量
        rewards = torch.stack(rewards, dim=1)
        #rewards=self.reshape_reward(rewards)
        values = torch.stack(values, dim=1)
        log_probs = torch.stack(log_probs, dim=1)
        entropys = torch.stack(entropys, dim=1)
        dones = torch.stack(dones, dim=1)

        if eval_flag:
            return state, [s['prompt_nodes'] for s in states]
        else:
            advantages, returns = self.compute_advantages(rewards, values, dones)
            batch = {
                'states': states,
                'actions': actions,
                'old_log_probs': log_probs.detach(),
                'entropys': entropys,
                'advantages': advantages.detach(),
                'returns': returns.detach()
            }
            self.buffer.append(batch)
        return [s['prompt_nodes'] for s in states],rewards
    
    def compute_advantages(self, rewards, values, dones, gae_lambda=0.95):
        T = rewards.size(1)
        advantages = torch.zeros_like(rewards, device=self.device)
        last_gae = 0
        for t in reversed(range(T)):
            if t == T - 1:
                next_value = torch.zeros_like(values[:, 0])
                next_non_terminal = 1.0 - dones[:, t]
            else:
                next_value = values[:, t + 1]
                next_non_terminal = 1.0 - dones[:, t]

            delta = rewards[:, t] + self.gamma * next_value * next_non_terminal - values[:, t]
            advantages[:, t] = last_gae = delta + self.gamma * gae_lambda * next_non_terminal * last_gae

        returns = advantages + values
        # 标准化优势
        advantages = (advantages - advantages.mean(dim=1,keepdim=True)) / (advantages.std(dim=1,keepdim=True) + 1e-8)
        return advantages, returns

    def get_reward(self,state,graph_batch,central_nodes):
        if self.graph_state:
            with torch.no_grad():
                logits = self.task_layer(state['graph_embs'])
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob_cls = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
                reward = log_prob_cls  
        else:
            central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
            central_node_embs=torch.stack(central_node_embs)
            with torch.no_grad():
                logits = self.task_layer(central_node_embs)
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob_cls = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
                reward = log_prob_cls
        return reward
        
    def reshape_reward(self, rewards, reward_clip=0.1):
        episode_rewards = []
        for i in range(rewards.size(0)):
            valid_rewards = rewards[i]
            decrease = valid_rewards[:-1] - valid_rewards[1:]
            episode_reward = torch.clamp(decrease, min=-reward_clip, max=reward_clip)
            episode_rewards.append(episode_reward)
        episode_rewards = torch.stack(episode_rewards)
        #episode_rewards = (episode_rewards - episode_rewards.mean(dim=1, keepdim=True)) / (episode_rewards.std(dim=1, keepdim=True) + 1e-8)
        return episode_rewards

    def update(self, kl_threshold=0.1):
        if not self.buffer:
            return

        # === 1. 把所有采样数据展开 ===
        all_states, all_actions = [], []
        all_old_log_probs, all_advantages, all_returns, all_entropys = [], [], [], []
       
        for batch in self.buffer:
            all_states.extend(batch['states'])              # list, len = steps
            all_actions.extend(batch['actions'])
            all_old_log_probs.append(batch['old_log_probs'].view(-1))  # (steps,) 而不是 (1, steps)
            all_advantages.append(batch['advantages'])      # (B, steps)
            all_returns.append(batch['returns'])            # (B, steps)
            all_entropys.append(batch['entropys'].view(-1)) # (steps,)

        # 拼接成一维/二维张量
        all_old_log_probs = torch.cat(all_old_log_probs, dim=0)  # (total_steps,)
        all_entropys = torch.cat(all_entropys, dim=0)            # (total_steps,)

        all_advantages = torch.cat(all_advantages, dim=0)        # (B, total_steps)
        all_returns = torch.cat(all_returns, dim=0)              # (B, total_steps)

        # === 2. 计算批量均值 advantage / return （符合全局动作的假设）===
        mean_advantages = all_advantages.mean(dim=0)             # (total_steps,)
        mean_returns = all_returns.mean(dim=0)                   # (total_steps,)

        num_steps = all_old_log_probs.size(0)
        assert num_steps == mean_advantages.size(0), f"Steps mismatch: old_log_prob {num_steps}, adv {mean_advantages.size(0)}"

        # === 3. PPO minibatch 循环 ===
        for epoch in range(self.ppo_epoch):
            perm = torch.randperm(num_steps)
            for start in range(0, num_steps, self.minibatch_size):
                end = start + self.minibatch_size
                mb_idx = perm[start:end]  # 选出这次的 step 索引

                ###########################change
                #step_graph_embs = [all_states[idx]['central_node_embs'] for idx in mb_idx]  # list[(B, D)]
                step_graph_embs = [all_states[idx]['graph_embs'] for idx in mb_idx]  # list[(B, D)]
                ###########################change


                # critic 输出 (B,) → 平均成标量
                new_values = torch.stack([self.critic(g_embs).squeeze().mean() for g_embs in step_graph_embs])  # (mb_size,)
                # 逐 step 调用 actor
                new_log_prob,new_entropy=[],[]
                
                for g_embs in step_graph_embs:
                    # 每个 step 取出 (B, D) 的图向量
                    
                    _, prob, entropy,_=self.actor(g_embs)     # (B, D)
                                     # → (D,) 这里是全局动作假设
                    new_log_prob.append(prob)
                    new_entropy.append(entropy)
                new_log_prob,new_entropy=torch.stack(new_log_prob),torch.stack(new_entropy)
                      # (mb_size,)

                old_log_prob = all_old_log_probs[mb_idx]                     # (mb_size,)
                adv = mean_advantages[mb_idx]                                # (mb_size,)
                returns = mean_returns[mb_idx]

                ratio = torch.exp(new_log_prob - old_log_prob)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv
                policy_loss = -torch.min(surr1, surr2)                       # (mb_size,)
                policy_loss = policy_loss.mean() - self.coeff_ent_node * new_entropy.mean()

                value_loss = F.mse_loss(new_values, returns)

                loss = policy_loss + value_loss
                print(f'policy_loss:{policy_loss},value_loss:{value_loss}')
                # === 4. KL 约束 ===
                approx_kl = (old_log_prob - new_log_prob).mean().item()
                if approx_kl > kl_threshold:
                    print(f"Early stopping at epoch {epoch} due to KL {approx_kl:.4f}")
                    self.buffer = []
                    return

                # === 5. 反向传播 ===
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
                self.optimizer.step()

        self.buffer = []

   

    def get_node_actor_loss(self, old_log_probs, new_log_probs, advantages_batch, all_node_entropys):
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages_batch
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 
                            1.0 + self.clip_param) * advantages_batch
        policy_loss = -torch.min(surr1, surr2) - self.coeff_ent_node * all_node_entropys
        policy_loss = policy_loss.mean()
        approx_kl_n = ((ratio - 1) - (new_log_probs - old_log_probs)).mean()
        return policy_loss, approx_kl_n
    

# 新增: GRPO代理，用于第二阶段
class GRPOAgent:
    def __init__(self, connection_policy, task_layer, env, device,graph_state, config, epsilon=0.2, beta=0.01,update_epoch=1,grpo_batch=4):
        self.connection_policy = connection_policy
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.graph_state=graph_state
        self.config = config
        self.epsilon = epsilon  # PPO/GRPO clip 参数
        self.beta = beta        # 熵奖励系数
        self.update_epoch=update_epoch
        self.grpo_batch=grpo_batch
        self.optimizer = optim.Adam(self.connection_policy.parameters(), lr=config['grpo_lr'])

        # 存储采样数据
        self.connection_samples = []
    def get_reward(self,state,graph_batch):
    
        if self.graph_state:
            with torch.no_grad():
                logits = self.task_layer(state['graph_embs'])
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1))
                performance = log_prob.squeeze(1)  # [batch]
        else:
            central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
            central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
            central_node_embs=torch.stack(central_node_embs)
            # 计算 reward
            with torch.no_grad():
                logits = self.task_layer(central_node_embs)
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1))
                performance = log_prob.squeeze(1)  # [batch]
        return performance
    
    def optimize_connections(self, graph_batch, node_count, prompt_features):
        """
        用 GRPO 优化连接策略
        """
        

        # 固定环境参数
        self.env.current_prompt_nodes = node_count
        self.env.current_prompt_features = prompt_features

        self.connection_samples = []
        rewards=[]
        # 收集多组样本
        for _ in range(self.config['connection_samples']):
            # 用当前策略生成连接（training=True 保留梯度）
            with torch.no_grad():
                state, log_prob_old, entropy_old = self.env.reset_with_connection_policy(
                    self.connection_policy, graph_batch
                )
            

            reward=self.get_reward(state,graph_batch)
            rewards.append(reward)
            # 存储采样数据
            self.connection_samples.append({
                'old_log_prob': log_prob_old,  # 旧策略 log_prob
                'entropy': entropy_old,
                'reward': reward
            })

        # 计算组内优势
        self.compute_group_advantages()

        # 更新连接策略
        self.update_connection_policy(graph_batch)

        return rewards

    def compute_group_advantages(self):
        """
        计算 GRPO 的组内优势
        """
        rewards = torch.stack([sample['reward'] for sample in self.connection_samples])  # [num_samples, batch]
        # 组内均值 baseline
        group_mean,group_std = rewards.mean(dim=0, keepdim=True) ,rewards.std(dim=0,keepdim=True)+1e-8 # [1, batch]
        advantages = (rewards - group_mean)/group_std               # [num_samples, batch]

        # 存回每个样本
        for i, sample in enumerate(self.connection_samples):
            sample['advantage'] = advantages[i].to(self.device)

    def update_connection_policy(self, graph_batch):
        """
        按 GRPO 公式更新策略（支持 mini-batch）
        节点分类任务版本
        """
        # 预先提取每个子图的节点特征（只取 subgraph_idx，对应子图的顶点）
        node_embs = [
            graph_batch[i].x[graph_batch[i].subgraph_idx]
            for i in range(graph_batch.num_graphs)
        ]

        num_samples = len(self.connection_samples)
        batch_size = getattr(self, 'grpo_batch', num_samples)  # 默认全量更新
        indices = torch.randperm(num_samples)  # 打乱 sample 顺序

    
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            batch_idx = indices[start:end]

            total_loss = 0.0

            for idx in batch_idx:
                sample = self.connection_samples[idx]

                # 切断梯度，确保不跨 batch 留下 autograd 链路
                old_log_prob = sample['old_log_prob'].detach()
                advantage = sample['advantage'].detach()

                # prompt_features 切断梯度，避免和上一批共享图
                #prompt_feat = self.env.current_prompt_features.detach()

                # 用当前策略计算新的 log_prob 和 entropy
                _, new_log_prob, entropy = self.connection_policy(
                    torch.stack(node_embs), self.env.current_prompt_features, training=True
                )

                # 概率比值
                ratio = torch.exp(new_log_prob - old_log_prob)

                # PPO/GRPO 裁剪
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage
                policy_loss = -torch.min(surr1, surr2).mean()

                # 熵奖励（鼓励探索）
                entropy_bonus = self.beta * entropy.mean()
         
                total_loss += policy_loss - entropy_bonus
                #print(f'[GRPO] |  loss: {total_loss.item():.6f}, policy_loss:{policy_loss.item():.6f}  | entropy_loss:{entropy_bonus.item():.6f} | L1_loss:{L1_loss.item():.6f}')

            # 归一化 batch 内 loss
            total_loss /= len(batch_idx)

            # 梯度更新
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.connection_policy.parameters(), 0.5)
            self.optimizer.step()

            print(f'[GRPO] | batch:{start//batch_size+1} '
                  f'| loss: {total_loss.item():.6f}')

    # def update_connection_policy(self,graph_batch):
    #     """
    #     按 GRPO 公式更新策略
    #     """
        
    #     node_embs=[graph_batch[i].x[graph_batch[i].subgraph_idx] for i in range(graph_batch.num_graphs)]

    #     for epoch in range(self.update_epoch):
    #         total_loss = 0
    #         for sample in self.connection_samples:
            
    #             old_log_prob = sample['old_log_prob']
    #             advantage = sample['advantage']
                
                
    #             # 用当前策略重新计算 log_prob
    #             _, new_log_prob, entropy = self.connection_policy(
    #                 torch.stack(node_embs), self.env.current_prompt_features, training=True
    #             )

    #             # 概率比值
    #             ratio = torch.exp(new_log_prob - old_log_prob)

    #             # PPO/GRPO 裁剪
    #             surr1 = ratio * advantage
    #             surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage
    #             policy_loss = -torch.min(surr1, surr2).mean()

    #             # 熵奖励（鼓励探索）
    #             entropy_bonus = self.beta * entropy.mean()

    #             total_loss += policy_loss - entropy_bonus

    #         total_loss /= len(self.connection_samples)

    #         # 梯度更新
    #         self.optimizer.zero_grad()
    #         total_loss.backward()
    #         torch.nn.utils.clip_grad_norm_(self.connection_policy.parameters(), 0.5)
    #         self.optimizer.step()

    #         print(f'[GRPO] epoch:{epoch}  | total_loss: {total_loss.item():.6f}')
    
# 新增: 多阶段代理，整合PPO和GRPO
class MultiStageAgent:
    def __init__(self, node_policy, critic, connection_policy, task_layer, env, device, config,graph_state):
        self.node_policy =node_policy
        self.critic = critic
        self.connection_policy = connection_policy
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.config = config
        self.graph_state=graph_state
        # 创建PPO代理（第一阶段）
        self.ppo_agent = PPOGraphAgent(
            actor=node_policy,
            critic=critic,
            task_layer=task_layer,
            env=env,
            device=device,
            graph_state=graph_state,
            agent_a_lr=config['agent_a_lr'],
            agent_v_lr=config['agent_v_lr'],
            task_lr=config['task_lr'],
            agent_p_lr=config['agent_p_lr'],
            beta=config['grpo_kl_beta'],
            gamma=config['gamma'],
            sparse_lambda=config['sparse_lambda'],
            clip_param=config['clip_param'],
            coeff_ent_node=config['coeff_ent_node'],
            coeff_ent_edge=config['coeff_ent_edge'],
            ppo_epoch=config['ppo_epoch'],
            minibatch_size=config['minibatch_size']
        )
        
        # 创建GRPO代理（第二阶段）
        self.grpo_agent = GRPOAgent(
            connection_policy=connection_policy,
            task_layer=task_layer,
            env=env,
            device=device,
            graph_state=graph_state,
            config={
                'grpo_lr': config['grpo_lr'],
                'connection_samples': config['connection_samples'],
                'coeff_ent_edge': config['coeff_ent_edge']
            },
            epsilon=config['clip_param'],
            beta=config['grpo_kl_beta'],
            grpo_batch=config['grpo_batch']
        )
        
        # 任务层优化器
        self.task_optimizer = optim.Adam(task_layer.parameters(), lr=config['task_lr'])
        
        # 最佳节点配置（第一阶段结果）
        self.best_node_count = None
        self.best_prompt_features = None
    
    def collect_stage2_trajectories(self, num_steps, graph_batch):
        """
        第一阶段: 使用PPO收集轨迹，学习节点数量和表征
        """
        nodes,rewards=self.ppo_agent.collect_trajectories(num_steps, graph_batch, self.connection_policy)
        return nodes,rewards
    
    def update_stage2(self):
        """
        第二阶段: 使用PPO更新策略
        """
        self.node_policy.train()
        self.critic.train()
        self.connection_policy.eval()
        self.task_layer.eval()
        return self.ppo_agent.update()
    
    def optimize_stage1_connections(self, graph_batch):
        """
        第一阶段: 使用GRPO优化连接关系
        """
        # 使用当前的节点数量和特征
        self.node_policy.eval()   
        self.critic.eval()
        self.task_layer.eval()
        self.connection_policy.train()
        node_count = self.env.current_prompt_nodes
        prompt_features = self.env.current_prompt_features
        
        # 优化连接
        return self.grpo_agent.optimize_connections(graph_batch, node_count, prompt_features)
    
    def update_task(self, num_steps, graph_batch, train=True):
        """
        更新任务层（两个阶段都可用）

        """
        
        # Update task layer
        self.task_layer.train()
        self.node_policy.eval()   
        self.critic.eval()
        self.connection_policy.eval()
        # Get current policy
        with torch.no_grad():
            state,nodes=self.ppo_agent.collect_trajectories(num_steps,graph_batch, self.connection_policy,eval_flag=True)
       
        if train:
            if self.graph_state:
                graph_embs = state['graph_embs']
                logits= self.task_layer(graph_embs)
            else:
                central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
                central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
                central_node_embs=torch.stack(central_node_embs)
                logits =self.task_layer(central_node_embs)
            
            labels = torch.cat([g.y for g in graph_batch.to_data_list()])
            task_loss = F.cross_entropy(logits, labels)
            print(f'update task found nodes:{nodes} | task_loss:{task_loss}')
            self.task_optimizer.zero_grad()
            task_loss.backward()
            self.task_optimizer.step()
            return nodes
        else:
            print(f'evaluate task found nodes:{nodes}')
            return state['prompt_nodes'],state['prompt_features'],nodes
       
