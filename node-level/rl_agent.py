import torch
import torch.optim as optim
from torch.distributions import Categorical, Bernoulli
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import copy
criterion = nn.BCEWithLogitsLoss(reduction="none")

class INPPOGraphAgent:
    def __init__(self, actor, critic, task_layer, env, device, graph_state,
                 inppo_policy_lr, inppo_value_lr, task_lr,gamma, clip_param, coeff_ent, inppo_trajectory_length, gae_lambda=0.95):
        self.actor = actor
        self.critic = critic
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.graph_state=graph_state
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_param = clip_param
        self.coeff_ent = coeff_ent
        self.inppo_trajectory_length = inppo_trajectory_length
        param_group = []
        param_group.append({"name": "actor", "params": self.actor.policy_parameters(), "lr": inppo_policy_lr})
        param_group.append({"name": "critic", "params": self.critic.parameters(), "lr": inppo_value_lr})
        
        self.optimizer = optim.Adam(param_group, eps=1e-5)
        self.task_optimizer = optim.Adam(task_layer.parameters(), lr=task_lr)
        
        self.buffer = []
        
    def collect_trajectories(self, inppo_incremental_steps, graph_batch, connection_policy, eval_flag=False, initialize=False):
        rewards, values, log_probs, entropys = [], [], [], []
        states, actions, dones = [], [], []
        graph_batch = graph_batch.to(self.device)
        with torch.no_grad():
            state, _, _ = self.env.reset(connection_policy, graph_batch, initialize=initialize)
        if not eval_flag:
            self.old_actor = copy.deepcopy(self.actor)
        for step in range(inppo_incremental_steps):
            with torch.no_grad():
                node_sample, log_prob, entropy, prompt_features = self.actor(state['graph_embs'], state['prompt_nodes'])
                value = self.critic(state['graph_embs']).mean()
                action = (node_sample, prompt_features)
                next_state = self.env.step_with_node_policy(connection_policy, action, graph_batch)
                central_nodes = [graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]
                reward = self.get_reward(next_state, graph_batch, central_nodes)
            states.append(state)
            actions.append(action)
            rewards.append(reward.mean())
            values.append(value)
            log_probs.append(log_prob)
            entropys.append(entropy)
            dones.append(float(step == inppo_incremental_steps - 1))
            state = next_state
        nodes = [s['prompt_nodes'] for s in states] + [state['prompt_nodes']]
        if eval_flag:
            return state, nodes
        rewards, values = torch.stack(rewards), torch.stack(values)
        dones = torch.tensor(dones, device=self.device)
        advantages, returns = self.compute_advantages(rewards, values, dones, gae_lambda=self.gae_lambda)
        self.buffer.append({
            'states': states,
            'actions': actions,
            'old_log_probs': torch.stack(log_probs).detach(),
            'advantages': advantages.detach(),
            'returns': returns.detach(),
            'old_actor': self.old_actor
        })
        return nodes, rewards
    
    def compute_advantages(self, rewards, values, dones, gae_lambda=0.95):
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(rewards.size(0))):
            next_value = values[t + 1] if t + 1 < values.size(0) else 0
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return advantages, returns

    def get_reward(self,state,graph_batch,central_nodes):
        if self.graph_state:
            with torch.no_grad():
                logits = self.task_layer(state['graph_embs'])
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob_cls = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
                reward = log_prob_cls  
        else:
            central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs)]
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
        return episode_rewards

    def update(self, kl_threshold):
        for batch in self.buffer:
            states, actions = batch['states'], batch['actions']
            indices = torch.randperm(len(states))
            for start in range(0, len(states), self.inppo_trajectory_length):
                with torch.no_grad():
                    kl = torch.stack([self.actor.kl_divergence(batch['old_actor'], s['graph_embs'], s['prompt_nodes']) for s in states]).mean()
                if kl.item() > kl_threshold:
                    break
                mb_idx = indices[start:start + self.inppo_trajectory_length]
                log_probs, entropys, values = [], [], []
                for idx in mb_idx:
                    state = states[idx]
                    log_prob, entropy = self.actor.evaluate(state['graph_embs'], state['prompt_nodes'], actions[idx])
                    log_probs.append(log_prob)
                    entropys.append(entropy)
                    values.append(self.critic(state['graph_embs']).mean())
                ratio = torch.exp(torch.stack(log_probs) - batch['old_log_probs'][mb_idx])
                advantages = batch['advantages'][mb_idx]
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantages
                policy_loss = -torch.min(surr1, surr2).mean() - self.coeff_ent * torch.stack(entropys).mean()
                value_loss = F.mse_loss(torch.stack(values), batch['returns'][mb_idx])
                self.optimizer.zero_grad()
                (policy_loss + value_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.actor.policy_parameters() + list(self.critic.parameters()), 0.5)
                self.optimizer.step()
        self.buffer = []



class CRPOAgent:
    def __init__(self, connection_policy, task_layer, env, device,graph_state, crpo_policy_e_lr,crpo_samples_size, clip_param,coeff_ent,crpo_group_size):
        self.connection_policy = connection_policy
        self.task_layer = task_layer
        self.env = env
        self.device = device
        self.graph_state=graph_state
        self.crpo_samples_size=crpo_samples_size
        self.coeff_ent=coeff_ent      
        self.clip_param=clip_param
        self.crpo_group_size=crpo_group_size
        self.optimizer = optim.Adam(self.connection_policy.parameters(), lr=crpo_policy_e_lr)
        self.connection_samples = []

    def get_reward(self,state,graph_batch):
    
        if self.graph_state:
            with torch.no_grad():
                logits = self.task_layer(state['graph_embs'])
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1))
                performance = log_prob.squeeze(1)  
        else:
            central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]
            central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]
            central_node_embs=torch.stack(central_node_embs)
      
            with torch.no_grad():
                logits = self.task_layer(central_node_embs)
                labels = torch.cat([g.y for g in graph_batch.to_data_list()])
                log_prob = F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1))
                performance = log_prob.squeeze(1)  
        return performance
    
    def optimize_connections(self, graph_batch, node_count, prompt_features):
        self.env.current_prompt_nodes = node_count
        self.env.current_prompt_features = prompt_features

        self.connection_samples = []
        rewards=[]

        for _ in range(self.crpo_samples_size):
            with torch.no_grad():
                state, log_prob_old, entropy_old = self.env.reset_with_connection_policy(
                    self.connection_policy, graph_batch
                )

            reward=self.get_reward(state,graph_batch)
            rewards.append(reward)
            self.connection_samples.append({
                'actions': self.env.connection_actions,
                'old_probs': self.env.connection_probs,
                'old_log_prob': log_prob_old.detach(), 
                'entropy': entropy_old,
                'reward': reward
            })

        self.compute_group_advantages()
        self.update_connection_policy(graph_batch)

        return rewards

    def compute_group_advantages(self):
    
        rewards = torch.stack([sample['reward'] for sample in self.connection_samples])  
        group_mean,group_std = rewards.mean(dim=0, keepdim=True),rewards.std(dim=0,keepdim=True,unbiased=False)+1e-8 
        advantages = (rewards - group_mean)/group_std             
        for i, sample in enumerate(self.connection_samples):
            sample['advantage'] = advantages[i].to(self.device)

    def update_connection_policy(self, graph_batch):
        node_embs = torch.stack([graph_batch[i].x[graph_batch[i].subgraph_idx] for i in range(graph_batch.num_graphs)])
        num_samples = len(self.connection_samples)
        indices = torch.randperm(num_samples)
        for start in range(0, num_samples, self.crpo_group_size):
            with torch.no_grad():
                self.connection_policy(node_embs, self.env.current_prompt_features, actions=self.connection_samples[0]['actions'])
                kl = self.connection_policy.kl_divergence(self.connection_samples[0]['old_probs'])
            if kl.mean().item() > self.kl_threshold:
                break
            batch_idx = indices[start:start + self.crpo_group_size]
            total_loss = 0.0
            for idx in batch_idx:
                sample = self.connection_samples[idx]
                _, new_log_prob, entropy = self.connection_policy(node_embs, self.env.current_prompt_features, actions=sample['actions'])
                ratio = torch.exp(new_log_prob - sample['old_log_prob'])
                advantage = sample['advantage']
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantage
                total_loss += -torch.min(surr1, surr2).mean() - self.coeff_ent * entropy.mean()
            total_loss /= len(batch_idx)
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.connection_policy.parameters(), 0.5)
            self.optimizer.step()

            #print(f'[CRPO] | batch:{start//batch_size+1} | loss: {total_loss.item():.6f}')

  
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

        self.inppo_agent = INPPOGraphAgent(
            actor=node_policy,
            critic=critic,
            task_layer=task_layer,
            env=env,
            device=device,
            graph_state=graph_state,
            inppo_policy_lr=config['inppo_policy_lr'],
            inppo_value_lr=config['inppo_value_lr'],
            task_lr=config['task_lr'],
            gamma=config['gamma'],
            gae_lambda=config.get('gae_lambda', 0.95),
            clip_param=config['clip_param'],
            coeff_ent=config['coeff_ent'],
            inppo_trajectory_length=config['inppo_trajectory_length']
        )
        
   
        self.crpo_agent = CRPOAgent(
            connection_policy=connection_policy,
            task_layer=task_layer,
            env=env,
            device=device,
            graph_state=graph_state,
            crpo_policy_e_lr= config['crpo_policy_e_lr'],
            crpo_samples_size= config['crpo_samples_size'],
            clip_param=config['clip_param'],
            coeff_ent=config['coeff_ent'],
            crpo_group_size=config['crpo_group_size']
        )
        
   
        self.task_optimizer = optim.Adam(task_layer.parameters(), lr=config['task_lr'])
        
        self.crpo_agent.kl_threshold = config['connection_threshold']
        self.best_node_count = None
        self.best_prompt_features = None
    
    def collect_stage2_trajectories(self, inppo_incremental_steps, graph_batch):
        self.task_layer.eval()
        self.connection_policy.eval()
        nodes,rewards=self.inppo_agent.collect_trajectories(inppo_incremental_steps, graph_batch, self.connection_policy)
        return nodes,rewards
    
    def update_stage2(self):
        self.node_policy.train()
        self.critic.train()
        self.connection_policy.eval()
        self.task_layer.eval()
        return self.inppo_agent.update(self.config['connection_threshold'])
    
    def optimize_stage1_connections(self, graph_batch):
        self.node_policy.eval()   
        self.critic.eval()
        self.task_layer.eval()
        self.connection_policy.train()
        self.inppo_agent.collect_trajectories(self.config['inppo_incremental_steps'], graph_batch, self.connection_policy, eval_flag=True)
        node_count = self.env.current_prompt_nodes
        prompt_features = self.env.current_prompt_features
        return self.crpo_agent.optimize_connections(graph_batch, node_count, prompt_features)
    
    def update_task(self, inppo_incremental_steps, graph_batch, train=True):
        self.task_layer.train()
        self.node_policy.eval()   
        self.critic.eval()
        self.connection_policy.eval()
       
        with torch.no_grad():
            state,nodes=self.inppo_agent.collect_trajectories(inppo_incremental_steps,graph_batch, self.connection_policy,eval_flag=True,initialize=True)
       
        if train:
            if self.graph_state:
                graph_embs = state['graph_embs']
                logits= self.task_layer(graph_embs)
            else:
                central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]
                central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]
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
       
