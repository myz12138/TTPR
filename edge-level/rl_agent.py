import torch
import torch.optim as optim
from torch.distributions import Categorical, Bernoulli
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import copy
criterion = nn.BCEWithLogitsLoss(reduction="none")


class CRPOAgent:
    def __init__(self, connection_policy, task_layer, env, device, crpo_policy_e_lr,crpo_samples_size, clip_param,coeff_ent,crpo_group_size):
        self.connection_policy = connection_policy
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.crpo_samples_size=crpo_samples_size
        self.coeff_ent=coeff_ent      
        self.clip_param=clip_param
        self.crpo_group_size=crpo_group_size
        self.optimizer = optim.Adam(self.connection_policy.parameters(), lr=crpo_policy_e_lr)

        self.connection_samples = []

    def tasknet_loss(self, data, logit, keep_loss_dim=False):
        y = data.y.view(logit.shape).type(data.x.dtype)
        is_valid = y**2 > 0
        if torch.sum(is_valid) == 0:
            return None
        task_loss = criterion(logit, (y+1)/2)
        task_loss = torch.where(is_valid, task_loss, torch.zeros(task_loss.shape).to(task_loss.dtype).to(task_loss.device))
        if keep_loss_dim:
            task_loss=torch.sum(task_loss, dim=-1) / torch.sum(is_valid, dim=-1)
            return task_loss
        else:
            task_loss = torch.sum(task_loss) / torch.sum(is_valid)
    
            return task_loss
        
    def optimize_connections(self, graph_batch, node_count, prompt_features):
       
        self.env.current_prompt_nodes = node_count
        self.env.current_prompt_features = prompt_features
        self.connection_samples = []

        for _ in range(self.crpo_samples_size):
    
            with torch.no_grad():
                state, log_prob_old, entropy_old = self.env.reset_with_connection_policy(
                    self.connection_policy, graph_batch
                )
            graph_embs=state['graph_embs']
            with torch.no_grad():
                logits = self.task_layer(graph_embs)
                reward =-self.tasknet_loss(graph_batch, logits,keep_loss_dim=True).squeeze(-1)
            
            self.connection_samples.append({
                'state':state,
                'old_log_prob': log_prob_old.detach(),  
                'entropy': entropy_old.detach(),
                'reward': reward.detach()
            })

        self.compute_group_advantages()
        self.update_connection_policy(graph_batch)

        return reward
    
    
    def compute_group_advantages(self):
        performances = torch.stack([sample['reward'] for sample in self.connection_samples])  
        group_mean,group_std = performances.mean(dim=0, keepdim=True) ,performances.std(dim=0,keepdim=True)+1e-8 
        advantages = (performances - group_mean)/group_std             
        for i, sample in enumerate(self.connection_samples):
            sample['advantage'] = advantages[i].to(self.device)
    
    def update_connection_policy(self, graph_batch):

        num_samples = len(self.connection_samples)
        batch_size = getattr(self, 'crpo_batch', num_samples)  
        indices = torch.randperm(num_samples)  
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            batch_idx = indices[start:end]

            total_loss = 0.0

            for idx in batch_idx:
                sample = self.connection_samples[idx]

                old_log_prob = sample['old_log_prob'].detach()  
                advantage = sample['advantage'].detach()

                new_log_prob_list, entropy_list = [], []
                for i in range(graph_batch.num_graphs):
                    with torch.no_grad():
                        x_emb = self.env.gnn.get_emb(graph_batch[i].x)
                    prompt_feat = self.env.current_prompt_features.detach()

                    out = self.connection_policy(
                        x_emb,
                        prompt_feat,
                        training=True
                    )
                    if isinstance(out, tuple) and len(out) >= 3:
                        _, new_log_prob_i, entropy_i = out[:3]
                    else:
                        raise RuntimeError("connection_policy error")

                    new_log_prob_list.append(new_log_prob_i)
                    entropy_list.append(entropy_i)

                new_log_prob, entropy = torch.stack(new_log_prob_list), torch.stack(entropy_list)

                ratio = torch.exp(new_log_prob - old_log_prob)

                surr1 = ratio * advantage
                surr2 = advantage * torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param)
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_bonus = self.coeff_ent * entropy.mean()

                total_loss += policy_loss - entropy_bonus

            total_loss /= len(batch_idx)

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.connection_policy.parameters(), 0.5)
            self.optimizer.step()

            #print(f"[CRPO] | batch:{start//batch_size+1} | loss:{total_loss.item():.6f}")





class INPPOGraphAgent:
    def __init__(self, actor, critic, task_layer, env, device, 
                  inppo_policy_lr,inppo_value_lr,gamma,clip_param,coeff_ent,inppo_trajectory_length):
        self.actor = actor
        self.critic = critic
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.gamma = gamma
        self.clip_param = clip_param
        self.inppo_trajectory_length = inppo_trajectory_length
        self.coeff_ent = coeff_ent
        param_group = []
        param_group.append({"name": "actor", "params": self.actor.parameters(), "lr": inppo_policy_lr})
        param_group.append({"name": "critic", "params": self.critic.parameters(), "lr": inppo_value_lr})
        self.optimizer = optim.Adam(param_group, eps=1e-5)
        self.buffer = []
        
    def collect_trajectories(self, inppo_incremental_steps, graph_batch, connection_policy, eval_flag=False):
        num_graphs = graph_batch.num_graphs
        rewards = []
        values = []
        log_probs = []
        entropys = []
        states = []
        actions = []
        dones = []
        state, _, _ = self.env.reset(connection_policy, graph_batch)
        for step in range(inppo_incremental_steps):
            with torch.no_grad():
                node_sample, action_log_prob, node_entropy, prompt_features = self.actor(state['graph_embs'])
                value = self.critic(state['graph_embs']).squeeze()

            action = (node_sample, prompt_features)
            with torch.no_grad():
                logits = self.task_layer(state['graph_embs'])
                reward= -self.tasknet_loss(graph_batch, logits,keep_loss_dim=True).squeeze(-1)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            log_probs.append(action_log_prob)
            entropys.append(node_entropy)
            dones.append(torch.zeros(num_graphs, device=self.device)) 

            if step != inppo_incremental_steps - 1:
                state = self.env.step_with_node_policy(connection_policy, action, graph_batch)

        rewards = torch.stack(rewards, dim=1)
        values = torch.stack(values, dim=1)
        log_probs = torch.stack(log_probs)
        entropys = torch.stack(entropys)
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
    
    def tasknet_loss(self, data, logit, keep_loss_dim=False):
        y = data.y.view(logit.shape).type(data.x.dtype)
        is_valid = y**2 > 0
        if torch.sum(is_valid) == 0:
            return None
        task_loss = criterion(logit, (y+1)/2) 
        task_loss = torch.where(is_valid, task_loss, torch.zeros(task_loss.shape).to(task_loss.dtype).to(task_loss.device))
        if keep_loss_dim:
            task_loss=torch.sum(task_loss, dim=-1) / torch.sum(is_valid, dim=-1)
            return task_loss
        else:
            task_loss = torch.sum(task_loss) / torch.sum(is_valid)
    
            return task_loss
        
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
        advantages = (advantages - advantages.mean(dim=1,keepdim=True)) / (advantages.std(dim=1,keepdim=True) + 1e-8)
        return advantages, returns



    def update(self, kl_threshold):
        if not self.buffer:
            return

        all_states, all_actions = [], []
        all_old_log_probs, all_advantages, all_returns, all_entropys = [], [], [], []
       
        for batch in self.buffer:
            all_states.extend(batch['states'])             
            all_actions.extend(batch['actions'])
            all_old_log_probs.append(batch['old_log_probs'].view(-1))  
            all_advantages.append(batch['advantages'])    
            all_returns.append(batch['returns'])         
            all_entropys.append(batch['entropys'].view(-1)) 

        all_old_log_probs = torch.cat(all_old_log_probs, dim=0)  
        all_entropys = torch.cat(all_entropys, dim=0)           

        all_advantages = torch.cat(all_advantages, dim=0)       
        all_returns = torch.cat(all_returns, dim=0)              


        mean_advantages = all_advantages.mean(dim=0)            
        mean_returns = all_returns.mean(dim=0)               

        inppo_incremental_steps = all_old_log_probs.size(0)
        assert inppo_incremental_steps == mean_advantages.size(0), f"Steps mismatch: old_log_prob {inppo_incremental_steps}, adv {mean_advantages.size(0)}"

        perm = torch.randperm(inppo_incremental_steps)
        for start in range(0, inppo_incremental_steps, self.inppo_trajectory_length):
            end = start + self.inppo_trajectory_length
            mb_idx = perm[start:end]  
            step_graph_embs = [all_states[idx]['graph_embs'] for idx in mb_idx]
            new_values = torch.stack([self.critic(g_embs).squeeze().mean() for g_embs in step_graph_embs]) 
            new_log_prob,new_entropy=[],[]
            for g_embs in step_graph_embs:
                _, prob, entropy,_=self.actor(g_embs)             
                new_log_prob.append(prob)
                new_entropy.append(entropy)
            new_log_prob,new_entropy=torch.stack(new_log_prob),torch.stack(new_entropy)
            old_log_prob = all_old_log_probs[mb_idx]                    
            adv = mean_advantages[mb_idx]                                
            returns = mean_returns[mb_idx]

            ratio = torch.exp(new_log_prob - old_log_prob)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv
            policy_loss = -torch.min(surr1, surr2)                      
            policy_loss = policy_loss.mean() - self.coeff_ent * new_entropy.mean()
            value_loss = F.mse_loss(new_values, returns)
            loss = policy_loss + value_loss

            approx_kl = (old_log_prob - new_log_prob).mean().item()
            if approx_kl > kl_threshold:
                self.buffer = []
                return

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
            self.optimizer.step()

        self.buffer = []



class MultiStageAgent:
    def __init__(self, node_policy, critic, connection_policy, task_layer, env, device, config):
        self.node_policy =node_policy
        self.critic = critic
        self.connection_policy = connection_policy
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.config = config
        

        self.inppo_agent = INPPOGraphAgent(
            actor=node_policy,
            critic=critic,
            task_layer=task_layer,
            env=env,
            device=device,
            inppo_policy_lr=config['inppo_policy_lr'],
            inppo_value_lr=config['inppo_value_lr'],
            gamma=config['gamma'],
            clip_param=config['clip_param'],
            coeff_ent=config['coeff_ent'],
            inppo_trajectory_length=config['inppo_trajectory_length']
        )
        
        self.crpo_agent = CRPOAgent(
            connection_policy=connection_policy,
            task_layer=task_layer,
            env=env,
            device=device,
            crpo_policy_e_lr= config['crpo_policy_e_lr'],
            crpo_samples_size= config['crpo_samples_size'],
            clip_param=config['clip_param'],
            coeff_ent=config['coeff_ent'],
            crpo_group_size=config['crpo_group_size']
        )

        self.task_optimizer = optim.Adam(task_layer.parameters(), lr=config['task_lr'])
        self.best_node_count = None
        self.best_prompt_features = None
    
    
    def optimize_stage1_connections(self, graph_batch):
        self.node_policy.eval()   
        self.critic.eval()
        self.task_layer.eval()
        self.connection_policy.train()
        node_count = self.env.current_prompt_nodes
        prompt_features = self.env.current_prompt_features
        return self.crpo_agent.optimize_connections(graph_batch, node_count, prompt_features)
    
    def collect_stage2_trajectories(self, inppo_incremental_steps, graph_batch):
        nodes,rewards=self.inppo_agent.collect_trajectories(inppo_incremental_steps, graph_batch, self.connection_policy)
        return nodes,rewards
    
    def update_stage2(self):
        self.node_policy.train()
        self.critic.train()
        self.connection_policy.eval()
        self.task_layer.eval()
        return self.inppo_agent.update(self.config['connection_threshold'])
    
    def update_task(self, inppo_incremental_steps, graph_batch, train=True):
        self.task_layer.train()
        self.node_policy.eval()   
        self.critic.eval()
        self.connection_policy.eval()

        with torch.no_grad():
            state,nodes=self.inppo_agent.collect_trajectories(inppo_incremental_steps,graph_batch, self.connection_policy,eval_flag=True)
        if train:
            graph_embs = state['graph_embs']
            logits = self.task_layer(graph_embs )
            task_loss =self.inppo_agent.tasknet_loss(graph_batch,logits)
            self.task_optimizer.zero_grad()
            task_loss.backward()
            self.task_optimizer.step()
            return nodes
        else:
            print(f'evaluate task found nodes:{nodes}')
            return state['prompt_nodes'],state['prompt_features'],nodes
  