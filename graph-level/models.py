import torch
import torch.nn as nn
import torch.nn.functional as F

class TaskLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, graph_emb):
        x = F.relu(self.fc1(graph_emb))
        return self.fc2(x)

class Critic(nn.Module):
    def __init__(self, graph_dim):
        super().__init__()
        
        self.linear = nn.Sequential(
            nn.Linear(graph_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.linear[0].reset_parameters()
        self.linear[2].reset_parameters()

    def forward(self, embs):
        state_value = self.linear(embs).squeeze()
        return state_value 
    
class PromptNodePolicy(nn.Module):
    def __init__(self, connection_policy,hidden_node_dim, prompt_dim,max_prompt_nodes, num_classes, device):
        super().__init__()
        self.device = device
        self.max_prompt_nodes = max_prompt_nodes

    
        self.prompt_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),
            nn.ReLU(),
            nn.Linear(128, max_prompt_nodes *prompt_dim),
        )
        self.prompt_actor[0].reset_parameters()
        self.prompt_actor[2].reset_parameters()
        
  
        self.prompt_std_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),
            nn.ReLU(),
            nn.Linear(128, max_prompt_nodes * prompt_dim),
        )

        self.node_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),  
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        self.node_actor[0].reset_parameters()
        self.node_actor[2].reset_parameters()

    def policy_parameters(self):
        return list(self.node_actor.parameters()) + list(self.prompt_actor.parameters()) + list(self.prompt_std_actor.parameters())

    def distributions(self, graph_embs):
        graph_mean = graph_embs.mean(dim=0, keepdim=True)
        node_dist = torch.distributions.Categorical(logits=self.node_actor(graph_mean).squeeze(0))
        mean = self.prompt_actor(graph_mean).view(self.max_prompt_nodes, -1)
        std = self.prompt_std_actor(graph_mean).view(self.max_prompt_nodes, -1).exp()
        return node_dist, torch.distributions.Normal(mean, std)

    def next_count(self, node_count, action):
        return max(1, min(self.max_prompt_nodes, node_count + 2 * int(action) - 1))

    def joint_entropy(self, node_dist, prompt_dist, node_count):
        feature_entropy = prompt_dist.entropy().sum(dim=-1).cumsum(dim=0)
        counts = [self.next_count(node_count, action) for action in range(2)]
        return node_dist.entropy() + sum(node_dist.probs[action] * feature_entropy[count - 1] for action, count in enumerate(counts))

    def forward(self, graph_embs, node_count):
        node_dist, prompt_dist = self.distributions(graph_embs)
        node_sample = node_dist.sample()
        count = self.next_count(node_count, node_sample)
        prompt_features = prompt_dist.sample()[:count]
        feature_dist = torch.distributions.Normal(prompt_dist.loc[:count], prompt_dist.scale[:count])
        log_prob = node_dist.log_prob(node_sample) + feature_dist.log_prob(prompt_features).sum()
        entropy = self.joint_entropy(node_dist, prompt_dist, node_count)
        return node_sample, log_prob, entropy, prompt_features

    def evaluate(self, graph_embs, node_count, action):
        node_sample, prompt_features = action
        node_dist, prompt_dist = self.distributions(graph_embs)
        count = self.next_count(node_count, node_sample)
        feature_dist = torch.distributions.Normal(prompt_dist.loc[:count], prompt_dist.scale[:count])
        log_prob = node_dist.log_prob(node_sample) + feature_dist.log_prob(prompt_features).sum()
        return log_prob, self.joint_entropy(node_dist, prompt_dist, node_count)

    def kl_divergence(self, old_policy, graph_embs, node_count):
        with torch.no_grad():
            old_node, old_prompt = old_policy.distributions(graph_embs)
        node_dist, prompt_dist = self.distributions(graph_embs)
        feature_kl = torch.distributions.kl_divergence(old_prompt, prompt_dist).sum(dim=-1).cumsum(dim=0)
        return torch.distributions.kl_divergence(old_node, node_dist) + sum(old_node.probs[action] * feature_kl[self.next_count(node_count, action) - 1] for action in range(2))

class GraphRelationalPolicy(nn.Module):
    def __init__(self, node_dim, device):
        super().__init__()
        self.device = device
        
        self.edge_predictor = nn.Sequential(
            nn.Linear(node_dim * 2, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, 1),
            nn.Sigmoid()
        )
        self.edge_predictor[0].reset_parameters()
        self.edge_predictor[2].reset_parameters()

        self.attr_actor=nn.Sequential(
            nn.Linear(node_dim * 2,node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, node_dim),
        )
        self.attr_actor[0].reset_parameters()
        self.attr_actor[2].reset_parameters()

    def forward(self, node_embeddings, prompt_embeddings, training=True, actions=None):
        num_nodes = node_embeddings.size(0)
        num_prompt = prompt_embeddings.size(0)
        prompt_expand = prompt_embeddings.unsqueeze(1).expand(-1, num_nodes, -1)  
        node_expand = node_embeddings.unsqueeze(0).expand(num_prompt, -1, -1)  
        pair_embs = torch.cat([prompt_expand, node_expand], dim=-1)               
        probs_pn = self.edge_predictor(pair_embs).squeeze(-1)                      
        attrs_pn=self.attr_actor(pair_embs)
        prompt_expand2 = prompt_embeddings.unsqueeze(1).expand(-1, num_prompt, -1)  
        prompt_expand3 = prompt_embeddings.unsqueeze(0).expand(num_prompt, -1, -1) 
        pair_embs_prompt = torch.cat([prompt_expand2, prompt_expand3], dim=-1)    
        probs_pp = self.edge_predictor(pair_embs_prompt).squeeze(-1)                
        attrs_pp=self.attr_actor(pair_embs_prompt)
        eye_mask = torch.eye(num_prompt, device=self.device)
        probs_pp = probs_pp * (1 - eye_mask)
        connection_probs = torch.cat([probs_pn, probs_pp], dim=1) 
        mask = torch.cat([
            torch.ones_like(connection_probs[..., :node_embeddings.shape[-2]]),
            torch.triu(torch.ones_like(probs_pp), diagonal=1)
        ], dim=-1).bool()
        connection_dist = torch.distributions.Bernoulli(probs=connection_probs)
        if actions is not None:
            connection_samples = actions
        elif training:
            connection_samples = connection_dist.sample()
    
        else:
            connection_samples = (connection_probs > 0.5).float()

        connection_samples = connection_samples * mask
        connection_log_probs = (connection_dist.log_prob(connection_samples) * mask).sum(dim=(-2, -1))
        connection_entropy = (connection_dist.entropy() * mask).sum(dim=(-2, -1))
        self.connection_probs = connection_probs
        self.connection_mask = mask
        return connection_samples, connection_log_probs, connection_entropy,attrs_pn,attrs_pp

    def kl_divergence(self, old_probs):
        old_dist = torch.distributions.Bernoulli(probs=old_probs)
        new_dist = torch.distributions.Bernoulli(probs=self.connection_probs)
        return (torch.distributions.kl_divergence(old_dist, new_dist) * self.connection_mask).sum(dim=(-2, -1))
