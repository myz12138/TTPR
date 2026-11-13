import torch
import numpy as np
import torch.nn as nn
from torch_geometric.data import Data, Batch
import torch.nn.functional as F

class GraphPromptEnv(nn.Module):
    def __init__(self, gnn, train_loader, val_loader, test_loader, 
                 max_prompt_nodes, num_classes, device):
        super().__init__()
    
        self.gnn = gnn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.max_prompt_nodes = max_prompt_nodes
        self.num_classes = num_classes
        self.device = device
        

        self.current_prompt_nodes = None
        self.current_prompt_features = None
        
    def reset(self, connection_policy, graph_batch, initialize=False):
        if initialize or self.current_prompt_nodes is None:
            self.current_prompt_nodes = (self.max_prompt_nodes + 1) // 2
            self.current_prompt_features = torch.randn(self.current_prompt_nodes, self.gnn.emb_dim, device=self.device)
        return self.reset_with_connection_policy(connection_policy, graph_batch)
    
    def reset_with_connection_policy(self, connection_policy, graph_batch, deterministic=True):
        graph_batch = graph_batch.to(self.device)
        self.current_adj = []
        self.current_attr = []
        self.max_attr = []

        log_probs, entropys=[],[]
        self.connection_actions, self.connection_probs = [], []
        all_add_attr=[]
        for i in range(graph_batch.num_graphs):
            adj = graph_batch[i].edge_index.clone()
            attr = graph_batch[i].edge_attr.clone()
            self.current_adj.append(adj)
            self.current_attr.append(attr)
            self.max_attr.append(3)

            with torch.no_grad():
                node_emb = self.gnn.get_emb(graph_batch[i].x)
          
            connections, log_probs_i, entropys_i,attrs_pn,attrs_pp = connection_policy(
                node_emb, 
                
                self.current_prompt_features,
                training=True
            )
            self.connection_actions.append(connections.detach())
            self.connection_probs.append(connection_policy.connection_probs.detach())
            log_probs.append(log_probs_i)
            entropys.append(entropys_i)

            num_nodes = graph_batch[i].num_nodes
            num_edges= graph_batch[i].edge_index.size(1)
           
            add_attr=[torch.zeros((attrs_pn.size(-1))).to(self.device)]
            for j in range(connections.size(0)):
                prompt_idx = num_nodes + j
                for k in range(num_nodes):
                    if connections[j, k] == 1:
                        add_edge = torch.tensor(
                            [[prompt_idx, k], [k, prompt_idx]], device=self.device
                        ).t()
                        self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)
                        add_attr.append(attrs_pn[j,k])
                        add_attr.append(attrs_pn[j,k])
                        
                for k in range(j + 1, connections.size(0)):
                    if j != k and connections[j, num_nodes + k] == 1:
                        other_prompt_idx = num_nodes + k
                        add_edge = torch.tensor(
                            [[prompt_idx, other_prompt_idx], [other_prompt_idx, prompt_idx]],
                            device=self.device
                        ).t()
                        self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)

                        add_attr.append(attrs_pp[j,k])
                        add_attr.append(attrs_pp[j,k])
                       
            all_add_attr.append(torch.stack(add_attr))        
        log_probs, entropys = torch.stack(log_probs), torch.stack(entropys)
        return self._get_state(graph_batch,all_add_attr), log_probs, entropys
    

    def step_with_node_policy(self, connection_policy, action, graph_batch):
        node_action, prompt_features_from_policy = action
     
        if node_action == 0 and self.current_prompt_nodes > 1:
            self.current_prompt_nodes -= 1
        elif node_action == 1 and self.current_prompt_nodes < self.max_prompt_nodes:
            self.current_prompt_nodes += 1

        self.current_prompt_features =prompt_features_from_policy[:self.current_prompt_nodes]
        new_state, _, _ = self.reset_with_connection_policy(connection_policy, graph_batch, deterministic=True)
        return new_state
    
    def _get_state(self, graph_batch,all_add_attr):
        graph_embs, new_node_embs, ori_node_embs = [], [], []
        for i in range(graph_batch.num_graphs):    
            num_nodes = graph_batch[i].num_nodes
            with torch.no_grad():
                node_emb = self.gnn.get_emb(graph_batch[i].x)
            combined_emb = torch.cat([node_emb, self.current_prompt_features], dim=0)
            ori_node_embs.append(node_emb)

            batch_indices = torch.zeros(num_nodes+self.current_prompt_nodes, dtype=torch.long, device=self.device)
            
            with torch.no_grad():
                new_node_emb = self.gnn(combined_emb, self.current_adj[i], self.current_attr[i],all_add_attr[i])
                graph_emb = self.gnn.get_graph_emb(new_node_emb, batch_indices)
              
            new_node_embs.append(new_node_emb)
            graph_embs.append(graph_emb.squeeze(0))

        graph_embs = torch.stack(graph_embs)
        return {
            'ori_node_embs': ori_node_embs,
            'new_node_embs': new_node_embs,
            'graph_embs': graph_embs,
            'adj': self.current_adj,
            'prompt_nodes': self.current_prompt_nodes,
            'prompt_features': self.current_prompt_features
        }
