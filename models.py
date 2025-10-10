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
        self.connection_policy=connection_policy
    
        self.prompt_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),
            nn.ReLU(),
            nn.Linear(128, max_prompt_nodes *prompt_dim),
        )

        self.node_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),  
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    
    def forward(self, graph_embs):

        graph_mean = graph_embs.mean(dim=0, keepdim=True)
        node_sample, action_log_prob, node_entropys = self.action_node(graph_mean)
        prompt_features = self.action_prompt(graph_mean)
       
        return node_sample, action_log_prob, node_entropys, prompt_features
    
    def action_node(self, graph_mean):
        action_logits = self.node_actor(graph_mean)
        action_dist = torch.distributions.Categorical(logits=action_logits)
        action_sample = action_dist.sample()
        action_log_prob = action_dist.log_prob(action_sample)
        node_entropys = action_dist.entropy()
        return action_sample, action_log_prob, node_entropys

    def action_prompt(self, graph_mean):
        prompt_features = self.prompt_actor(graph_mean)
        prompt_features = prompt_features.view(self.max_prompt_nodes, -1)
        return prompt_features
    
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
    

    def forward(self, node_embeddings, prompt_embeddings, training=True):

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

        connection_dist = torch.distributions.Bernoulli(probs=connection_probs)
        if training:
            connection_samples = connection_dist.sample()
        else:
            connection_samples = (connection_probs > 0.5).float()

        connection_log_probs = connection_dist.log_prob(connection_samples).mean(dim=(1, 2))  # [B]
        connection_entropy = connection_dist.entropy().mean(dim=(1, 2))                       # [B]

        return connection_samples, connection_log_probs, connection_entropy

  