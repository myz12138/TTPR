import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
def orthogonal_init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)


def xavier_init(layer):
    nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain('relu'))
    nn.init.constant_(layer.bias, 0)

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
    

    def forward(self, node_embeddings, prompt_embeddings, training=True, actions=None):

        B, N, D = node_embeddings.shape
        P, Dp = prompt_embeddings.shape
        assert D == Dp
      
        prompt_expand = prompt_embeddings.unsqueeze(0).unsqueeze(2).expand(B, P, N, D)  # [B, P, N, D]
        node_expand = node_embeddings.unsqueeze(1).expand(B, P, N, D)                   # [B, P, N, D]
        pair_embs_nodes = torch.cat([prompt_expand, node_expand], dim=-1)                # [B, P, N, 2D]
        probs_nodes = self.edge_predictor(pair_embs_nodes).squeeze(-1)                   # [B, P, N]

      
        prompt_expand1 = prompt_embeddings.unsqueeze(0).unsqueeze(2).expand(B, P, P, D)  # [B, P, P, D]
        prompt_expand2 = prompt_embeddings.unsqueeze(0).unsqueeze(1).expand(B, P, P, D)  # [B, P, P, D]
        pair_embs_prompt = torch.cat([prompt_expand1, prompt_expand2], dim=-1)           # [B, P, P, 2D]
        probs_prompt = self.edge_predictor(pair_embs_prompt).squeeze(-1)                 # [B, P, P]
        eye_mask = torch.eye(P, device=self.device).unsqueeze(0)                         # [1, P, P]
        probs_prompt = probs_prompt * (1 - eye_mask)                                   

        connection_probs = torch.cat([probs_nodes, probs_prompt], dim=2)                 # [B, P, N+P]

        mask = torch.cat([
            torch.ones_like(connection_probs[..., :node_embeddings.shape[-2]]),
            torch.triu(torch.ones_like(probs_prompt), diagonal=1)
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
        return connection_samples, connection_log_probs, connection_entropy

  
    def kl_divergence(self, old_probs):
        old_dist = torch.distributions.Bernoulli(probs=old_probs)
        new_dist = torch.distributions.Bernoulli(probs=self.connection_probs)
        return (torch.distributions.kl_divergence(old_dist, new_dist) * self.connection_mask).sum(dim=(-2, -1))
