import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from torch_geometric.nn import global_mean_pool
from torch.optim import Adam
from tqdm import tqdm
from gnn_wrapper import PromptedGNN  # 假设这是你的GNN模型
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
    
    # ContextPred预训练方法
    def contextpred_pretrain(self, batch):
        # 中心节点和上下文节点采样
        center_nodes = torch.randint(0, batch.num_nodes, (batch.num_nodes//10,))
        context_nodes = []
        labels = []
        
        for node in center_nodes:
            # 采样正负上下文节点
            pos_context = self.sample_context_nodes(node, batch.edge_index, k=3)
            neg_context = self.sample_negative_nodes(node, batch.num_nodes, k=3)
            
            context_nodes.extend(pos_context + neg_context)
            labels.extend([1]*len(pos_context) + [0]*len(neg_context))
        
        # 获取节点表示
        node_embs, _ = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        
        # 预测
        center_embs = node_embs[center_nodes].repeat_interleave(6, dim=0)
        context_embs = node_embs[context_nodes]
        pred = self.context_pred_head(torch.cat([center_embs, context_embs], dim=-1))
        
        # 计算损失
        labels = torch.tensor(labels, dtype=torch.float32).to(self.device)
        return self.criterion(pred.squeeze(), labels)
    
    # GraphCL预训练方法
    def graphcl_pretrain(self, batch):
        # 生成两种视图
        view1 = self.generate_augmented_view(batch)
        view2 = self.generate_augmented_view(batch)
        
        # 获取图表示
        _, graph_emb1 = self.gnn(view1.x, view1.edge_index, view1.edge_attr, view1.batch)
        _, graph_emb2 = self.gnn(view2.x, view2.edge_index, view2.edge_attr, view2.batch)
        
        # 投影头
        z1 = self.projection_head(graph_emb1)
        z2 = self.projection_head(graph_emb2)
        
        # NT-Xent损失
        sim_matrix = torch.mm(z1, z2.t()) / 0.1
        labels = torch.arange(z1.size(0)).to(self.device)
        loss = F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.t(), labels)
        return loss
    
    # InfoMax预训练方法
    def infomax_pretrain(self, batch):
        # 获取节点和图表示
        node_embs, graph_emb = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        
        # 正样本对
        pos_pairs = self.discriminator(graph_emb[batch.batch], node_embs)
        pos_labels = torch.ones(pos_pairs.size(0), 1).to(self.device)
        
        # 负样本对
        neg_graph_emb = graph_emb[torch.randperm(graph_emb.size(0))]
        neg_pairs = self.discriminator(neg_graph_emb[batch.batch], node_embs)
        neg_labels = torch.zeros(neg_pairs.size(0), 1).to(self.device)
        
        # 计算损失
        all_pairs = torch.cat([pos_pairs, neg_pairs], dim=0)
        all_labels = torch.cat([pos_labels, neg_labels], dim=0)
        return self.criterion(all_pairs, all_labels)
    
    # Masking预训练方法
    def masking_pretrain(self, batch):
        # 随机mask 15%的节点
        mask_ratio = 0.15
        num_mask = int(batch.x.size(0) * mask_ratio)
        mask_idx = torch.randperm(batch.x.size(0))[:num_mask]
        
        # 保存原始特征并应用mask
        original_x = batch.x.clone()
        batch.x[mask_idx] = 0  # 可以用特殊token代替
        
        # 获取节点表示
        node_embs, _ = self.gnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        node_embs = torch.cat(node_embs, dim=0)
        
        # 预测被mask的节点类型
        pred = self.mask_pred_head(node_embs[mask_idx] + self.mask_token)
        labels = original_x[mask_idx, 0]  # 原子类型
        
        return self.criterion(pred, labels)
    
    # 辅助方法
    def sample_context_nodes(self, center_node, edge_index, k=3):
       
        """采样上下文节点，确保总是返回k个节点"""
        # 获取所有邻居节点
        neighbors = edge_index[1][edge_index[0] == center_node].unique()
        neighbors = neighbors[neighbors != center_node]  # 排除自环
        
        # 如果邻居不足，先使用所有邻居，然后随机重复或添加随机节点补足
        if len(neighbors) < k:
            if len(neighbors) == 0:
                # 如果没有邻居，随机选择k个非中心节点
                all_nodes = torch.unique(edge_index)
                candidates = all_nodes[all_nodes != center_node]
                if len(candidates) > 0:
                    selected = candidates[torch.randperm(len(candidates))[:k]].tolist()
                else:
                    # 极端情况下图中只有1个节点，返回k个自己（虽然不合理但保证不报错）
                    selected = [center_node] * k
            else:
                # 有部分邻居但不足k个，先使用所有邻居，然后随机重复补足
                repeats = k // len(neighbors) + 1
                selected = neighbors.repeat(repeats)[:k].tolist()
        else:
            # 邻居足够，随机选择k个
            selected = neighbors[torch.randperm(len(neighbors))[:k]].tolist()
        
        return selected

    
    def sample_negative_nodes(self, center_node, num_nodes, k=3):
        """采样负样本节点，确保总是返回k个节点"""
        candidates = torch.arange(num_nodes)
        candidates = candidates[candidates != center_node]  # 排除中心节点
        
        if len(candidates) < k:
            # 如果候选不足，随机重复补足
            repeats = k // len(candidates) + 1
            selected = candidates.repeat(repeats)[:k].tolist()
        else:
            # 随机选择k个
            selected = candidates[torch.randperm(len(candidates))[:k]].tolist()
        
        return selected

    
    # def generate_augmented_view(self,data,aug='random', aug_ratio=0.1):
    #     # 数据增强方法
    #     aug_data = data.clone()
        
    #     # # 节点特征扰动
    #     # if torch.rand(1) < 0.2:
    #     #     noise = torch.randn_like(aug_batch.x) * 0.1
    #     #     aug_batch.x = aug_batch.x + noise
        
    #     # # 边丢弃
    #     # if torch.rand(1) < 0.2:
    #     #     edge_mask = torch.rand(aug_batch.edge_index.size(1)) > 0.1
    #     #     aug_batch.edge_index = aug_batch.edge_index[:, edge_mask]
    #     #     aug_batch.edge_attr = aug_batch.edge_attr[edge_mask]
        
    #     # # 子图采样
    #     # if torch.rand(1) < 0.2:
    #     #     # 实现子图采样逻辑
    #     #     pass
    #     if aug == 'dropN':
    #         aug_data = self.drop_nodes(aug_data, aug_ratio)

    #     elif aug == 'permE':
    #         aug_data =self.permute_edges(aug_data, aug_ratio)
    #     elif aug == 'maskN':
    #         aug_data = self.mask_nodes(aug_data, aug_ratio)
    #     elif aug == 'random':
    #         n = np.random.randint(2)
    #         if n == 0:
    #             aug_data = self.drop_nodes(aug_data, aug_ratio)
    #         elif n ==1:
    #             aug_data = self.permute_edges(aug_data, aug_ratio)
    #         else:
    #             print('augmentation error')
    #             assert False
    #     return aug_data

    def generate_augmented_view(self, data, aug='random', aug_ratio=0.1):
        """生成增强视图，保持edge_attr与edge_index的一致性"""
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
        """丢弃节点并同步更新edge_index、edge_attr和batch"""
        node_num = len(data.x)
        edge_num = data.edge_index.size(1)
        drop_num = int(node_num * aug_ratio)

        # 随机选择要丢弃的节点
        idx_perm = np.random.permutation(node_num)
        idx_drop = idx_perm[:drop_num]
        idx_nondrop = idx_perm[drop_num:]
        idx_nondrop.sort()  # 保持原始顺序
        
        # 创建节点索引映射
        idx_dict = {idx_nondrop[n]: n for n in range(len(idx_nondrop))}
        
        # 处理边和边属性
        edge_index = data.edge_index.cpu().numpy()
        edge_attr = data.edge_attr.cpu().numpy() if 'edge_attr' in data else None
        
        # 筛选保留的边（两端节点都未被丢弃的边）
        keep_edge_mask = [
            (not edge_index[0, n] in idx_drop) and 
            (not edge_index[1, n] in idx_drop)
            for n in range(edge_num)
        ]
        
        # 更新edge_index和edge_attr
        new_edge_index = [
            [idx_dict[edge_index[0, n]], idx_dict[edge_index[1, n]]] 
            for n in range(edge_num) if keep_edge_mask[n]
        ]
        
        data.edge_index = torch.tensor(new_edge_index).transpose(0, 1).to(device)
        
        if edge_attr is not None:
            data.edge_attr = torch.tensor(edge_attr[keep_edge_mask]).to(device)
        
        # 更新节点特征
        data.x = data.x[idx_nondrop]
        
        # 更新batch信息（关键修改）
        if hasattr(data, 'batch'):
            data.batch = data.batch[idx_nondrop]
        
        return data

    def permute_edges(self, data, aug_ratio):
        """边置换，保持edge_attr与edge_index同步（不影响batch）"""
        edge_num = data.edge_index.size(1)
        permute_num = int(edge_num * aug_ratio)
        
        # 随机选择要保留的边
        idx_keep = np.random.choice(
            edge_num, 
            edge_num - permute_num, 
            replace=False
        )
        
        # 更新edge_index和edge_attr
        data.edge_index = data.edge_index[:, idx_keep]
        
        if 'edge_attr' in data:
            data.edge_attr = data.edge_attr[idx_keep]
        
        # batch信息不需要修改
        return data

    def mask_nodes(self, data, aug_ratio):
        """掩码节点特征，不影响图结构和batch信息"""
        node_num = data.x.size(0)
        mask_num = int(node_num * aug_ratio)
        
        # 创建掩码token
        token = data.x.mean(dim=0)
        
        # 随机选择要掩码的节点
        idx_mask = np.random.choice(node_num, mask_num, replace=False)
        data.x[idx_mask] = token.clone().detach()
        
        # batch信息不需要修改
        return data


# 使用示例
if __name__ == "__main__":
    from loader import MoleculeDataset# 假设有这个数据集类
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载BBBP数据集
    dataset = MoleculeDataset('./Prompt-RL3/graph_level/dataset/bbbp', dataset='bbbp')
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 初始化GNN模型
    gnn = PromptedGNN(gnn_layers=2, emb_dim=300, JK="last").to(device)
    
    # 选择预训练方法
    pretrain_methods = ['contextpred' ]#,'graphcl', 'infomax','masking'
    
    for method in pretrain_methods:
        print(f"\nStarting {method} pretraining...")
        trainer = PreTrainer(gnn, device, method)
        trainer.train(train_loader, epochs=50)
        
        # 保存预训练模型
        torch.save(gnn.state_dict(), f'./Prompt-RL3/graph_level/pretrain_gnn/pretrained_{method}.pth')
