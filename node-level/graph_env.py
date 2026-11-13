import torch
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
 
        self.current_prompt_nodes = None
        self.current_prompt_features = None
   
        
    def reset(self, connection_policy, graph_batch, initialize=False):
        if initialize or self.current_prompt_nodes is None:
            self.current_prompt_nodes = (self.max_prompt_nodes + 1) // 2
            self.current_prompt_features = torch.randn(self.current_prompt_nodes, self.gnn.input_dim, device=self.device)
        return self.reset_with_connection_policy(connection_policy, graph_batch)

    def reset_with_connection_policy(self, connection_policy, graph_batch,deterministic=True):
 
        graph_batch = graph_batch.to(self.device)
        self.current_adj = []
        central_node_emb=[graph_batch[i].x[graph_batch[i].subgraph_idx] for i in range(graph_batch.num_graphs)]
        connections,log_probs, entropys = connection_policy(
                        torch.stack(central_node_emb), 
                        self.current_prompt_features,
                        training=True)
        
        
        self.connection_actions = connections.detach()
        self.connection_probs = connection_policy.connection_probs.detach()
        for i in range(graph_batch.num_graphs):
            adj = graph_batch[i].edge_index.clone()
            self.current_adj.append(adj)
            central_node_index=graph_batch[i].subgraph_idx
            num_nodes = graph_batch[i].num_nodes
            for j in range(connections.size(1)): 
                prompt_idx = num_nodes + j
                if connections[i,j, 0] == 1:
                    add_edge = torch.tensor([[prompt_idx,central_node_index], [central_node_index, prompt_idx]], 
                                            device=self.device).t()
                    self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)
                
                for k in range(j + 1, connections.size(1)):
                    if j != k and connections[i,j, 1 + k] == 1:
                        other_prompt_idx = num_nodes + k
                        add_edge = torch.tensor([[prompt_idx, other_prompt_idx], 
                                               [other_prompt_idx, prompt_idx]], 
                                               device=self.device).t()
                        self.current_adj[i] = torch.cat([self.current_adj[i], add_edge], dim=-1)
    
        return self._get_state(graph_batch),log_probs, entropys
    


    def step_with_node_policy(self, connection_policy,action,graph_batch):
        node_action, prompt_features = action
        if node_action == 0 and self.current_prompt_nodes > 1:  
            self.current_prompt_nodes -= 1
            
        elif node_action == 1 and self.current_prompt_nodes < self.max_prompt_nodes: 
            self.current_prompt_nodes += 1

        self.current_prompt_features = prompt_features[:self.current_prompt_nodes] 
        new_state,_,_=self.reset_with_connection_policy(connection_policy, graph_batch,deterministic=True)
        return new_state
    
    def _get_state(self, graph_batch):
        graph_embs,new_node_embs,ori_node_embs=[],[],[]
        for i in range( graph_batch.num_graphs):    
            num_nodes =  graph_batch[i].num_nodes
            combined_emb = torch.cat([graph_batch[i].x, self.current_prompt_features], dim=0)
            ori_node_embs.append(graph_batch[i].x)
            batch_indices = torch.zeros(num_nodes+self.current_prompt_nodes, dtype=torch.long, device=self.device)
            with torch.no_grad():
                new_node_emb,graph_emb = self.gnn(combined_emb, self.current_adj[i], batch_indices)
            new_node_embs.append(new_node_emb[0])
            graph_embs.append(graph_emb.squeeze(0))
            
        central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]
        central_node_embs=[new_node_embs[i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]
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
    