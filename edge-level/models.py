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
        self.connection_policy=connection_policy
    
        self.prompt_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),
            nn.ReLU(),
            nn.Linear(128, max_prompt_nodes *prompt_dim),
        )
        self.prompt_actor[0].reset_parameters()
        self.prompt_actor[2].reset_parameters()
        
  
        self.node_actor = nn.Sequential(
            nn.Linear(hidden_node_dim, 128),  
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        self.node_actor[0].reset_parameters()
        self.node_actor[2].reset_parameters()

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
        return action_sample, action_log_prob.squeeze(-1), node_entropys.squeeze(-1)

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
        self.edge_predictor[0].reset_parameters()
        self.edge_predictor[2].reset_parameters()

        self.attr_actor=nn.Sequential(
            nn.Linear(node_dim * 2,node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, node_dim),
        )
        self.attr_actor[0].reset_parameters()
        self.attr_actor[2].reset_parameters()

    def forward(self, node_embeddings, prompt_embeddings, training=True):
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
        connection_dist = torch.distributions.Bernoulli(probs=connection_probs)
        if training:
            connection_samples = connection_dist.sample()
    
        connection_log_probs = connection_dist.log_prob(connection_samples).mean()
        connection_entropy = connection_dist.entropy().mean()
        return connection_samples, connection_log_probs, connection_entropy,attrs_pn,attrs_pp
