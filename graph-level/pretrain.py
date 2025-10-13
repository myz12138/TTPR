import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from torch_geometric.nn import global_mean_pool
from torch.optim import Adam
from tqdm import tqdm
from gnn_wrapper import PromptedGNN  
import numpy as np

class PreTrainer:
    def __init__(self, gnn_model, device, pretrain_method='graphcl'):
        self.gnn = gnn_model
        self.device = device
        self.pretrain_method = pretrain_method
        self.setup_pretrain_method()
        
    def setup_pretrain_method(self):
        if self.pretrain_method == 'contextpred':
            self.context_pred_head = nn.Sequential(
                nn.Linear(self.gnn.emb_dim * 2, self.gnn.emb_dim),
                nn.ReLU(),
                nn.Linear(self.gnn.emb_dim, 1)
            ).to(self.device)
            self.criterion = nn.BCEWithLogitsLoss()
            
        elif self.pretrain_method == 'graphcl':
            self.projection_head = nn.Sequential(
                nn.Linear(self.gnn.emb_dim, self.gnn.emb_dim),
                nn.ReLU(),
                nn.Linear(self.gnn.emb_dim, self.gnn.emb_dim)
            ).to(self.device)
            self.criterion = nn.CosineSimilarity()
            
        elif self.pretrain_method == 'infomax':
            self.discriminator = nn.Bilinear(self.gnn.emb_dim, self.gnn.emb_dim, 1).to(self.device)
            self.criterion = nn.BCEWithLogitsLoss()
            
        elif self.pretrain_method == 'masking':
            self.mask_token = nn.Parameter(torch.zeros(1, self.gnn.emb_dim)).to(device)
            nn.init.xavier_uniform_(self.mask_token.data)
            self.mask_pred_head = nn.Linear(self.gnn.emb_dim,9).to(self.device)
            self.criterion = nn.CrossEntropyLoss()
            
    def train(self, train_loader, epochs, lr=0.001):
        optimizer = Adam(self.gnn.parameters(), lr=lr)
        
        for epoch in range(epochs):
            self.gnn.train()
            total_loss = 0
            
            for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
                batch = batch.to(self.device)
                optimizer.zero_grad()
                
                if self.pretrain_method == 'contextpred':
                    loss = self.contextpred_pretrain(batch)
                elif self.pretrain_method == 'graphcl':
                    loss = self.graphcl_pretrain(batch)
                elif self.pretrain_method == 'infomax':
                    loss = self.infomax_pretrain(batch)
                elif self.pretrain_method == 'masking':
                    loss = self.masking_pretrain(batch)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            print(f'Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}')
    
    def contextpred_pretrain(self, batch):
      
        center_nodes = torch.randint(0, batch.num_nodes, (batch.num_nodes//10,))
        context_nodes = []
        labels = []
        
        for node in center_nodes:
   
            pos_context = self.sample_context_nodes(node, batch.edge_index, k=3)
            neg_context = self.sample_negative_nodes(node, batch.num_nodes, k=3)
            
            context_nodes.extend(pos_context + neg_context)
            labels.extend([1]*len(pos_context) + [0]*len(neg_context))
        
  
        node_embs, _ = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        
 
        center_embs = node_embs[center_nodes].repeat_interleave(6, dim=0)
        context_embs = node_embs[context_nodes]
        pred = self.context_pred_head(torch.cat([center_embs, context_embs], dim=-1))
        
    
        labels = torch.tensor(labels, dtype=torch.float32).to(self.device)
        return self.criterion(pred.squeeze(), labels)
    
    def graphcl_pretrain(self, batch):
      
        view1 = self.generate_augmented_view(batch)
        view2 = self.generate_augmented_view(batch)
        
   
        _, graph_emb1 = self.gnn(view1.x, view1.edge_index, view1.edge_attr, view1.batch)
        _, graph_emb2 = self.gnn(view2.x, view2.edge_index, view2.edge_attr, view2.batch)
        
    
        z1 = self.projection_head(graph_emb1)
        z2 = self.projection_head(graph_emb2)
        
 
        sim_matrix = torch.mm(z1, z2.t()) / 0.1
        labels = torch.arange(z1.size(0)).to(self.device)
        loss = F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.t(), labels)
        return loss
    
 
    def infomax_pretrain(self, batch):
   
        node_embs, graph_emb = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        

        pos_pairs = self.discriminator(graph_emb[batch.batch], node_embs)
        pos_labels = torch.ones(pos_pairs.size(0), 1).to(self.device)
        
 
        neg_graph_emb = graph_emb[torch.randperm(graph_emb.size(0))]
        neg_pairs = self.discriminator(neg_graph_emb[batch.batch], node_embs)
        neg_labels = torch.zeros(neg_pairs.size(0), 1).to(self.device)
        
  
        all_pairs = torch.cat([pos_pairs, neg_pairs], dim=0)
        all_labels = torch.cat([pos_labels, neg_labels], dim=0)
        return self.criterion(all_pairs, all_labels)
    

    def masking_pretrain(self, batch):
   
        mask_ratio = 0.15
        num_mask = int(batch.x.size(0) * mask_ratio)
        mask_idx = torch.randperm(batch.x.size(0))[:num_mask]
        

        original_x = batch.x.clone()
        batch.x[mask_idx] = 0 
        
 
        node_embs, _ = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        
    
        pred = self.mask_pred_head(node_embs[mask_idx] + self.mask_token)
        labels = original_x[mask_idx, 0] 
        
        return self.criterion(pred, labels)
    

    def sample_context_nodes(self, center_node, edge_index, k=3):
     
      
        neighbors = edge_index[1][edge_index[0] == center_node].unique()
        neighbors = neighbors[neighbors != center_node]  
        

        if len(neighbors) < k:
            if len(neighbors) == 0:
   
                all_nodes = torch.unique(edge_index)
                candidates = all_nodes[all_nodes != center_node]
                if len(candidates) > 0:
                    selected = candidates[torch.randperm(len(candidates))[:k]].tolist()
                else:
                
                    selected = [center_node] * k
            else:
               
                repeats = k // len(neighbors) + 1
                selected = neighbors.repeat(repeats)[:k].tolist()
        else:
            
            selected = neighbors[torch.randperm(len(neighbors))[:k]].tolist()
        
        return selected

    
    def sample_negative_nodes(self, center_node, num_nodes, k=3):

        candidates = torch.arange(num_nodes)
        candidates = candidates[candidates != center_node] 
        
        if len(candidates) < k:
           
            repeats = k // len(candidates) + 1
            selected = candidates.repeat(repeats)[:k].tolist()
        else:
         
            selected = candidates[torch.randperm(len(candidates))[:k]].tolist()
        
        return selected

    
  

    def generate_augmented_view(self, data, aug='random', aug_ratio=0.1):
      
        aug_data = data.clone()
        
        if aug == 'dropN':
            aug_data = self.drop_nodes(aug_data, aug_ratio)
        elif aug == 'permE':
            aug_data = self.permute_edges(aug_data, aug_ratio)
        elif aug == 'maskN':
            aug_data = self.mask_nodes(aug_data, aug_ratio)
        elif aug == 'random':
            n = np.random.randint(2)
            if n == 0:
                aug_data = self.drop_nodes(aug_data, aug_ratio)
            elif n == 1:
                aug_data = self.permute_edges(aug_data, aug_ratio)
            else:
                raise ValueError('Invalid augmentation type')
        
        return aug_data

    def drop_nodes(self, data, aug_ratio):
      
        node_num = len(data.x)
        edge_num = data.edge_index.size(1)
        drop_num = int(node_num * aug_ratio)


        idx_perm = np.random.permutation(node_num)
        idx_drop = idx_perm[:drop_num]
        idx_nondrop = idx_perm[drop_num:]
        idx_nondrop.sort()
        
      
        idx_dict = {idx_nondrop[n]: n for n in range(len(idx_nondrop))}
        
 
        edge_index = data.edge_index.cpu().numpy()
        edge_attr = data.edge_attr.cpu().numpy() if 'edge_attr' in data else None
    
        keep_edge_mask = [
            (not edge_index[0, n] in idx_drop) and 
            (not edge_index[1, n] in idx_drop)
            for n in range(edge_num)
        ]
        

        new_edge_index = [
            [idx_dict[edge_index[0, n]], idx_dict[edge_index[1, n]]] 
            for n in range(edge_num) if keep_edge_mask[n]
        ]
        
        data.edge_index = torch.tensor(new_edge_index).transpose(0, 1).to(device)
        
        if edge_attr is not None:
            data.edge_attr = torch.tensor(edge_attr[keep_edge_mask]).to(device)
        

        data.x = data.x[idx_nondrop]
        
   
        if hasattr(data, 'batch'):
            data.batch = data.batch[idx_nondrop]
        
        return data

    def permute_edges(self, data, aug_ratio):
     
        edge_num = data.edge_index.size(1)
        permute_num = int(edge_num * aug_ratio)
        
   
        idx_keep = np.random.choice(
            edge_num, 
            edge_num - permute_num, 
            replace=False
        )
        

        data.edge_index = data.edge_index[:, idx_keep]
        
        if 'edge_attr' in data:
            data.edge_attr = data.edge_attr[idx_keep]
        

        return data

    def mask_nodes(self, data, aug_ratio):
        
        node_num = data.x.size(0)
        mask_num = int(node_num * aug_ratio)

        token = data.x.mean(dim=0)

        idx_mask = np.random.choice(node_num, mask_num, replace=False)
        data.x[idx_mask] = token.clone().detach()
        

        return data



if __name__ == "__main__":
    from loader import MoleculeDataset
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    

    dataset = MoleculeDataset('./Prompt-RL3/graph_level/dataset/bbbp', dataset='bbbp')
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    gnn = PromptedGNN(gnn_layers=2, emb_dim=300, JK="last").to(device)
    

    pretrain_methods = ['contextpred' ]
    
    for method in pretrain_methods:
        print(f"\nStarting {method} pretraining...")
        trainer = PreTrainer(gnn, device, method)
        trainer.train(train_loader, epochs=50)
        
        torch.save(gnn.state_dict(), f'./Prompt-RL3/graph_level/pretrain_gnn/pretrained_{method}.pth')
