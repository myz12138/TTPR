import torch
import numpy as np
from torch_geometric.data import Data, Batch
import torch.nn.functional as F
from torch_geometric.utils import coalesce
import torch.nn as nn
class GraphPromptEnv:
    def __init__(self, gnn, train_loader, val_loader, test_loader, 
                 max_prompt_nodes, num_classes, device):
        
        self.gnn = gnn
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.max_prompt_nodes = max_prompt_nodes
        self.num_classes = num_classes
        self.device = device
        
        # Global prompt state
        self.current_prompt_nodes = None
        self.current_prompt_features = None
        # self.prompt_feature_params = nn.Parameter(
        #     torch.randn(max_prompt_nodes, gnn.input_dim, device=device) * 0.1
        # )
        
    def reset(self, connection_policy, graph_batch):

        #if self.current_prompt_nodes != None:
        self.current_prompt_nodes = torch.randint(1, self.max_prompt_nodes+1, 
                                            (1,), device=self.device).item()

        #self.current_prompt_features = self.prompt_feature_params[:self.current_prompt_nodes]
        self.current_prompt_features = torch.randn((self.current_prompt_nodes, 
                                            self.gnn.input_dim), 
                                            device=self.device, requires_grad=True)
        return self.reset_with_connection_policy(connection_policy, graph_batch,deterministic=True)
    
    # 新增: 使用连接策略重置环境
    def reset_with_connection_policy(self, connection_policy, graph_batch,deterministic=True):
        """
        使用GRPO的连接策略重置环境，适用于第二阶段
        """
        graph_batch = graph_batch.to(self.device)
        
        # Initialize adjacency matrices
        self.current_adj = []
        central_node_emb=[graph_batch[i].x[graph_batch[i].subgraph_idx] for i in range(graph_batch.num_graphs)]
        connections,log_probs, entropys = connection_policy(
                        torch.stack(central_node_emb), 
                        self.current_prompt_features,
                        training=True
                    )
        
        
        for i in range(graph_batch.num_graphs):
            adj = graph_batch[i].edge_index.clone()
            self.current_adj.append(adj)

            central_node_index=graph_batch[i].subgraph_idx
            
         
            # 应用连接到图中
            num_nodes =1#graph_batch[i].num_nodes
            for j in range(connections.size(1)):  # 遍历每个提示节点
                prompt_idx = num_nodes + j
                
                # 连接到原图节点
                if connections[i,j, 0] == 1:
                    add_edge = torch.tensor([[prompt_idx,central_node_index], [central_node_index, prompt_idx]], 
                                            device=self.device).t()
                    self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)
                
                
                # 连接到其他提示节点
                for k in range(connections.size(1)):
                    if j != k and connections[i,j, num_nodes + k] == 1:
                        other_prompt_idx = num_nodes + k
                        add_edge = torch.tensor([[prompt_idx, other_prompt_idx], 
                                               [other_prompt_idx, prompt_idx]], 
                                               device=self.device).t()
                        self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)
            
            #self.current_adj[i]= coalesce(self.current_adj[i])
            
        
        # 获取状态
        return self._get_state(graph_batch),log_probs, entropys
    


    def step_with_node_policy(self, connection_policy,action,graph_batch):
        node_action, prompt_features = action
        
        # 1.Update global prompt node count
        if node_action == 0 and self.current_prompt_nodes > 1:  # remove
            self.current_prompt_nodes -= 1
            
        elif node_action == 1 and self.current_prompt_nodes < self.max_prompt_nodes:  # add
            self.current_prompt_nodes += 1
            
        # 2.Update global prompt features
        self.current_prompt_features = prompt_features[:self.current_prompt_nodes] 
        #self.current_prompt_features =self.prompt_feature_params[:self.current_prompt_nodes]
        new_state,_,_=self.reset_with_connection_policy(connection_policy, graph_batch,deterministic=True)

        return new_state
    
    # 新增: 使用GRPO连接策略执行步骤
    

    def _get_state(self, graph_batch):
        graph_embs,new_node_embs,ori_node_embs=[],[],[]
        for i in range( graph_batch.num_graphs):    
            num_nodes =  graph_batch[i].num_nodes
            
            combined_emb = torch.cat([graph_batch[i].x, self.current_prompt_features], dim=0)
            ori_node_embs.append(graph_batch[i].x)
            
            # Create new batch indices
            batch_indices = torch.zeros(num_nodes+self.current_prompt_nodes, dtype=torch.long, device=self.device)
            
            with torch.no_grad():
                new_node_emb,graph_emb = self.gnn(combined_emb, self.current_adj[i], batch_indices)
              
            new_node_embs.append(new_node_emb[0])
            graph_embs.append(graph_emb.squeeze(0))
            
            
        central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
        central_node_embs=[new_node_embs[i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
        central_node_embs=torch.stack(central_node_embs)

        graph_embs = torch.stack(graph_embs)
        return {
            'ori_node_embs':ori_node_embs,
            'new_node_embs':new_node_embs,
            'central_node_embs':central_node_embs,
            'graph_embs': graph_embs,
            'adj': self.current_adj,
            'prompt_nodes': self.current_prompt_nodes,
            'prompt_features': self.current_prompt_features
        }
    

    def _ori_state(self, graph_batch):
        graph_embs,new_node_embs=[],[]
        for i in range( graph_batch.num_graphs):    
            num_nodes =  graph_batch[i].num_nodes
            
            batch_indices = torch.zeros(num_nodes, dtype=torch.long, device=self.device)
            
            with torch.no_grad():
                new_node_emb,graph_emb = self.gnn(graph_batch[i].x,graph_batch[i].edge_index , batch_indices)
              
            new_node_embs.append(new_node_emb[0])
            graph_embs.append(graph_emb.squeeze(0))
            
            
        central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
        central_node_embs=[new_node_embs[i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
        central_node_embs=torch.stack(central_node_embs)

        graph_embs = torch.stack(graph_embs)
        return central_node_embs,graph_embs

