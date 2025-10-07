# topology_prompt_main.py

import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from utils import get_data_attribute, load_graph_loader
from gnn_wrapper import GNN
import torch_geometric
# --------------- 读取你已有的函数和类 -----------------
# from data_utils import 
# from gnn_model import GNN  # 你已有的 GNN 类

# ----------- Prompt 节点模块 --------------
class PromptLearner(nn.Module):
    def __init__(self, num_prompt, hidden_dim):
        super().__init__()
        self.prompt_emb = nn.Parameter(torch.randn(num_prompt, hidden_dim))
        nn.init.xavier_uniform_(self.prompt_emb.data)

    def forward(self):
        return self.prompt_emb  # shape: [P, hidden_dim]


# ----------- 任务层（冻结GNN后接） ----------
class TaskHead(nn.Module):
    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        return self.linear(x)


# ----------- 将 prompt 节点融合进原图 ----------
def build_prompt_graph(original_data, prompt_emb, threshold, device):
    """
    original_data: PyG Data 对象 (包含 x, edge_index)
    prompt_emb: [P, hidden_dim]
    threshold: float
    return: new_x, new_edge_index
    """
    import torch_geometric
    from torch_geometric.utils import to_dense_adj, dense_to_sparse

    N = original_data.x.size(0)
    P = prompt_emb.size(0)

    # 生成新节点特征
    new_x = torch.cat([original_data.x, prompt_emb], dim=0)  # [N+P, hidden_dim]

    # 原有边
    edge_index = original_data.edge_index.clone()

    # 计算相似度
    src_feat = original_data.x  # [N, hidden_dim]
    prompt_feat = prompt_emb    # [P, hidden_dim]

    sim_np = torch.matmul(prompt_feat, src_feat.t())  # [P, N], 点积相似度
    src_nodes = []
    tgt_nodes = []

    # prompt -> 原节点的连边
    for pi in range(P):
        for ni in range(N):
            if sim_np[pi, ni] >= threshold:
                src_nodes.append(N + pi)  # prompt 节点索引
                tgt_nodes.append(ni)
                src_nodes.append(ni)
                tgt_nodes.append(N + pi)

    # prompt -> prompt 连边
    sim_pp = torch.matmul(prompt_feat, prompt_feat.t())  # [P, P]
    for i in range(P):
        for j in range(P):
            if i != j and sim_pp[i, j] >= threshold:
                src_nodes.append(N + i)
                tgt_nodes.append(N + j)

    if len(src_nodes) > 0:
        extra_edges = torch.tensor([src_nodes, tgt_nodes], dtype=torch.long, device=device)
        new_edge_index = torch.cat([edge_index, extra_edges], dim=1)
    else:
        new_edge_index = edge_index

    return new_x, new_edge_index


# ----------- 主训练流程 ----------
def train_epoch(model, prompt_learner, gnn, data_loader, optimizer, device, threshold):
    model.train()
    prompt_learner.train()
    total_loss = 0
    criterion = nn.BCEWithLogitsLoss()

    for idx, batch in enumerate( data_loader):
        batch = batch.to(device)
        optimizer.zero_grad()

        # 获取可学习 prompt
        prompt_emb = prompt_learner()  # [P, hidden_dim]

        # 构造新图
        new_x, new_edge_index = build_prompt_graph(batch, prompt_emb, threshold, device)

        # 用冻结的 GNN 计算节点表示
        with torch.no_grad():
            node_emb = gnn(new_x, new_edge_index)

        # 图级表示（这里用 mean pooling 举例）
        
        batch_index = torch.zeros(node_emb.size(0)+prompt_emb.size(0), dtype=torch.long, device=device)
        graph_emb = torch_geometric.nn.global_mean_pool(node_emb, batch_index)

        logits = model(graph_emb)
        loss = criterion(logits, batch.y.float())

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(data_loader.dataset)


@torch.no_grad()
def eval_epoch(model, prompt_learner, gnn, data_loader, device, threshold):
    model.eval()
    prompt_learner.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0
    total_correct = 0
    total_num = 0

    import torch_geometric
    for batch in data_loader:
        batch = batch.to(device)

        prompt_emb = prompt_learner()
        new_x, new_edge_index = build_prompt_graph(batch, prompt_emb, threshold, device)

        with torch.no_grad():
            node_emb = gnn(new_x, new_edge_index)

        if hasattr(batch, 'batch'):
            batch_index = batch.batch
        else:
            batch_index = torch.zeros(node_emb.size(0), dtype=torch.long, device=device)
        graph_emb = torch_geometric.nn.global_mean_pool(node_emb, batch_index)

        logits = model(graph_emb)
        loss = criterion(logits, batch.y.float())
        total_loss += loss.item() * batch.num_graphs

        preds = (torch.sigmoid(logits) > 0.5).long()
        correct = (preds == batch.y.long()).all(dim=1).sum().item()
        total_correct += correct
        total_num += batch.num_graphs

    return total_loss / len(data_loader.dataset), total_correct / total_num


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataname', type=str, default='Cora')
    parser.add_argument('--train_data_path', type=str, default='induced_train_graph_min5_max150_4shot10.pkl')
    parser.add_argument('--val_data_path', type=str, default='induced_val_graph_min5_max150_4shot10.pkl')
    parser.add_argument('--test_data_path', type=str, default='induced_test_graph_min5_max150_4shot10.pkl')
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--val_batch_size', type=int, default=128)
    parser.add_argument('--gnn_hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_layers', type=int, default=2)
    parser.add_argument('--gnn_type', type=str, default='GCN')
    parser.add_argument('--drop_ratio', type=float, default=0.5)
    parser.add_argument('--num_prompt_nodes', type=int, default=5)
    parser.add_argument('--edge_threshold', type=float, default=0.5)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--pre_train_path', type=str, default='./Prompt-RL3/node_level3/pre_trained_gnn/Cora/GPPT_Cora_GIN2_svd100_hid128(lr0.01_1_e100).pth')
    parser.add_argument('--save_dir', type=str, default='./ckpt')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # 数据属性读取
    input_dim, num_tasks = get_data_attribute(args.dataname)

    # 读取数据
    train_loader, val_loader, test_loader = load_graph_loader(
        args.dataname, args.train_data_path, args.val_data_path, args.test_data_path,
        device, args.train_batch_size, args.val_batch_size
    )

    # 初始化并加载预训练 GNN
    gnn = GNN(input_dim=input_dim, hid_dim=args.gnn_hidden_dim,
              out_dim=args.gnn_hidden_dim,
              gcn_layer_num=args.gnn_layers,
              gnn_type=args.gnn_type,
              drop_ratio=args.drop_ratio,
              device=device)
    gnn.load_state_dict(torch.load(args.pre_train_path, map_location=device), strict=False)
    gnn.to(device)
    gnn.eval()
    for p in gnn.parameters():
        p.requires_grad = False

    # Prompt 节点学习器 & 任务层
    prompt_learner = PromptLearner(args.num_prompt_nodes, input_dim).to(device)
    task_head = TaskHead(args.gnn_hidden_dim, num_tasks).to(device)

    optimizer = torch.optim.Adam(
        list(prompt_learner.parameters()) + list(task_head.parameters()),
        lr=args.lr
    )

    best_val_acc = 0
    os.makedirs(args.save_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.save_dir, 'best_model.pt')

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(task_head, prompt_learner, gnn, train_loader, optimizer, device, args.edge_threshold)
        val_loss, val_acc = eval_epoch(task_head, prompt_learner, gnn, val_loader, device, args.edge_threshold)

        print(f"Epoch [{epoch}/{args.epochs}] TrainLoss: {train_loss:.4f} ValLoss: {val_loss:.4f} ValAcc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'prompt_learner': prompt_learner.state_dict(),
                'task_head': task_head.state_dict()
            }, best_ckpt_path)
            print(f"Best model saved with acc {best_val_acc:.4f}")

    # 测试集评估（加载最优模型）
    ckpt = torch.load(best_ckpt_path, map_location=device)
    prompt_learner.load_state_dict(ckpt['prompt_learner'])
    task_head.load_state_dict(ckpt['task_head'])

    test_loss, test_acc = eval_epoch(task_head, prompt_learner, gnn, test_loader, device, args.edge_threshold)
    print(f"TestLoss: {test_loss:.4f} TestAcc: {test_acc:.4f}")


if __name__ == '__main__':
    main()
