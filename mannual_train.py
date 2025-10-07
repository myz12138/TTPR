# main.py
import os
import argparse
import random
from typing import Tuple, Dict, List, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_undirected

import numpy as np
from sklearn.metrics import f1_score, accuracy_score

# ---- 你已有的模块 ----
from gnn_wrapper import GNN
from models import TaskLayer
from utils import load_graph_loader, get_data_attribute


# =========================
# 参数
# =========================
def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataname', type=str, default='PubMed')
    parser.add_argument('--train_data_path', type=str, default='induced_train_graph_min50_max300_2_shot_10.pkl')
    parser.add_argument('--val_data_path', type=str, default='induced_val_graph_min50_max300_2_shot_10.pkl')
    parser.add_argument('--test_data_path', type=str, default='induced_test_graph_min50_max300_2_shot_10.pkl')
    parser.add_argument('--graph_state', type=bool, default=True)

    parser.add_argument('--device', type=str, default='1')   # GPU id

    parser.add_argument('--pretrained_path', type=str,
                        default="./Prompt-RL3/node_level3/pre_trained_gnn/PubMed/Gprompt_PubMed_GIN2_svd100_hid128(lr0.01_0_e100).pth")
    parser.add_argument('--pretrained_method', type=str, default='Gprompt')

    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--val_batch_size', type=int, default=100)

    parser.add_argument('--task_lr', type=float, default=1e-2)
    parser.add_argument('--prompt_lr', type=float, default=1e-2)

    parser.add_argument('--task_hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_hidden_dim', type=int, default=128)

    parser.add_argument('--drop_ratio', type=float, default=0.5)
    parser.add_argument('--gnn_layers', type=int, default=2)
    parser.add_argument('--gnn_type', type=str, default='GCN')

    parser.add_argument('--seed', type=int, nargs='+', default=[1, 2, 3])

    # 提示与拓扑微调控制
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--num_prompts', type=int, default=3)
    parser.add_argument('--center_edge_thresh', type=float, default=0.5)
    parser.add_argument('--prompt_edge_thresh', type=float, default=0.7)
    parser.add_argument('--update_prompt', type=int, default=1)
    parser.add_argument('--eval_every', type=int, default=1)
    parser.add_argument('--save_root', type=str, default='./Prompt-RL3/node_level3')

    return parser.parse_args()


# =========================
# 工具函数
# =========================
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(arg_device: str) -> torch.device:
    if torch.cuda.is_available():
        try:
            return torch.device(f'cuda:{int(arg_device)}')
        except Exception:
            return torch.device('cuda')
    return torch.device('cpu')


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if a.dim() == 1: a = a.unsqueeze(0)
    if b.dim() == 1: b = b.unsqueeze(0)
    a = a / (a.norm(dim=-1, keepdim=True) + eps)
    b = b / (b.norm(dim=-1, keepdim=True) + eps)
    return torch.mm(a, b.t())


def infer_center_indices(batch: Batch) -> torch.Tensor:
    num_graphs = int(batch.num_graphs)
    device = batch.x.device
    if hasattr(batch, 'center_idx'):
        c_local = getattr(batch, 'center_idx')
        if isinstance(c_local, torch.Tensor):
            c_local = c_local.to(device).view(-1)
        else:
            c_local = torch.tensor(c_local, device=device).view(-1)
        centers = []
        ptr = batch.ptr
        for i in range(num_graphs):
            centers.append(int(ptr[i].item() + c_local[i].item()))
        return torch.tensor(centers, device=device, dtype=torch.long)
    if hasattr(batch, 'center_mask'):
        mask = getattr(batch, 'center_mask').to(device)
        centers = []
        ptr = batch.ptr
        for i in range(num_graphs):
            s, e = int(ptr[i].item()), int(ptr[i+1].item())
            idx = torch.where(mask[s:e])[0]
            centers.append(s if idx.numel() == 0 else s + int(idx[0].item()))
        return torch.tensor(centers, device=device, dtype=torch.long)
    return batch.ptr[:-1].to(device)


def gather_center_labels(batch: Batch, centers: torch.Tensor) -> torch.Tensor:
    y = batch.y
    if y is None:
        raise RuntimeError("Batch has no 'y' labels.")
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, device=batch.x.device)
    if y.dim() == 1:
        if y.size(0) == batch.x.size(0): return y[centers]
        if y.size(0) == batch.num_graphs: return y
    if y.dim() == 2:
        if y.size(0) == batch.x.size(0): return y[centers]
        if y.size(0) == batch.num_graphs: return y
    raise RuntimeError(f"Cannot infer y shape: {tuple(y.shape)}")


def classify_loss_and_metrics(logits: torch.Tensor, y_true: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    if y_true.dim() == 1 and y_true.dtype in (torch.long, torch.int64, torch.int32):
        loss = F.cross_entropy(logits, y_true)
        preds = logits.argmax(-1).detach().cpu().numpy()
        y_np = y_true.detach().cpu().numpy()
        return loss, {
            'acc': accuracy_score(y_np, preds),
            'f1_macro': f1_score(y_np, preds, average='macro', zero_division=0)
        }
    else:
        loss = F.binary_cross_entropy_with_logits(logits, y_true.float())
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        y_np = y_true.detach().cpu().numpy()
        return loss, {
            'acc': (preds == y_np).all(axis=1).mean(),
            'f1_macro': f1_score(y_np, preds, average='macro', zero_division=0)
        }


# ------- 递归收集张量 + 选择 prefer_dim=gnn.out_dim 的节点级结果 -------
def _flatten_tensors(struct: Any, acc: List[torch.Tensor]):
    if isinstance(struct, torch.Tensor):
        acc.append(struct); return
    if isinstance(struct, (list, tuple)):
        for v in struct: _flatten_tensors(v, acc)
        return
    if isinstance(struct, dict):
        # 优先常见键
        for k in ['out', 'last', 'final', 'node', 'node_emb', 'h_node', 'hs', 'H', 'x', 'feat', 'hidden', 'emb', 'outputs']:
            if k in struct: _flatten_tensors(struct[k], acc)
        for v in struct.values(): _flatten_tensors(v, acc)
        return
    # 尝试属性
    for attr in dir(struct):
        if attr.startswith('_'): continue
        try:
            _flatten_tensors(getattr(struct, attr), acc)
        except Exception:
            pass


_first_print_flag = {'done': False}
def safe_forward_gnn(gnn: nn.Module, data: Data, prefer_dim: Optional[int]) -> torch.Tensor:
    def _call(fn):
        try: return fn()
        except Exception: return None

    out = _call(lambda: gnn(data))
    if out is None:
        out = _call(lambda: gnn(data.x, data.edge_index, getattr(data, 'batch', None)))
    if out is None and hasattr(gnn, 'return_node_emb'):
        old = getattr(gnn, 'return_node_emb', False)
        try:
            setattr(gnn, 'return_node_emb', True)
            out = _call(lambda: gnn(data))
        finally:
            try: setattr(gnn, 'return_node_emb', old)
            except Exception: pass
    if out is None and hasattr(gnn, 'get_node_embeddings') and callable(getattr(gnn, 'get_node_embeddings')):
        out = _call(lambda: gnn.get_node_embeddings(data))

    # 收集候选
    if isinstance(out, torch.Tensor) and out.dim() == 2:
        cand = [out]
    else:
        cand = []
        _flatten_tensors(out, cand)

    N = data.x.size(0)
    G = int(getattr(data, 'num_graphs', 1))
    node_cands = [t for t in cand if isinstance(t, torch.Tensor) and t.dim() == 2 and t.size(0) == N]
    graph_cands = [t for t in cand if isinstance(t, torch.Tensor) and t.dim() == 2 and t.size(0) == G]

    # 1) 优先选择 prefer_dim 的节点级向量（期望 128）
    if prefer_dim is not None:
        pref = [t for t in node_cands if t.size(1) == prefer_dim]
        if len(pref) > 0:
            H = pref[0]
            if not _first_print_flag['done']:
                print(f"[safe_forward_gnn] pick NODE @ dim={H.size(1)} (prefer={prefer_dim})")
                _first_print_flag['done'] = True
            return H

    # 2) 选节点级里维度最大的
    if len(node_cands) > 0:
        node_cands.sort(key=lambda t: (t.size(1), t.is_floating_point()), reverse=True)
        H = node_cands[0]
        if not _first_print_flag['done']:
            print(f"[safe_forward_gnn] pick NODE @ dim={H.size(1)} (prefer={prefer_dim} not found)")
            _first_print_flag['done'] = True
        return H

    # 3) 回退图级（下游再想办法）
    if len(graph_cands) > 0:
        graph_cands.sort(key=lambda t: (t.size(1), t.is_floating_point()), reverse=True)
        H = graph_cands[0]
        if not _first_print_flag['done']:
            print(f"[safe_forward_gnn] fallback GRAPH @ dim={H.size(1)}")
            _first_print_flag['done'] = True
        return H

    shapes = [tuple(t.shape) for t in cand if isinstance(t, torch.Tensor)]
    raise RuntimeError(f"GNN 输出未包含可用 2D 张量。候选 shapes={shapes}, 期望首维 N={N} 或 G={G}。")


# =========================
# 提示子图构造器
# =========================
class PromptTopoAugmenter(nn.Module):
    def __init__(self, input_dim: int, num_prompts: int,
                 center_edge_thresh: float = 0.5,
                 prompt_edge_thresh: float = 0.7,
                 device: torch.device = torch.device('cpu')):
        super().__init__()
        self.K = int(num_prompts)
        self.D = int(input_dim)
        self.center_edge_thresh = float(center_edge_thresh)
        self.prompt_edge_thresh = float(prompt_edge_thresh)
        self.device = device

        self.prompt_vectors = nn.Parameter(torch.randn(self.K, self.D))
        nn.init.xavier_uniform_(self.prompt_vectors)

        self._cached_pp_edges = None  # (2, E)

    @torch.no_grad()
    def _recompute_prompt_prompt_edges(self):
        P = self.prompt_vectors.detach()
        sim = cosine_similarity(P, P)  # [K,K]
        mask = (sim >= self.prompt_edge_thresh) & (~torch.eye(self.K, dtype=torch.bool, device=sim.device))
        src, dst = torch.where(mask)
        edge_index = torch.stack([src, dst], dim=0)
        self._cached_pp_edges = to_undirected(edge_index)

    def _ensure_pp_edges(self):
        if self._cached_pp_edges is None:
            self._recompute_prompt_prompt_edges()

    def maybe_refresh_topology(self):
        self._recompute_prompt_prompt_edges()

    def augment(self, batch: Batch) -> Data:
        self._ensure_pp_edges()

        device = batch.x.device
        x = batch.x
        E0 = batch.edge_index.to(device)
        N0 = x.size(0)
        G = int(batch.num_graphs)
        ptr = batch.ptr
        centers = infer_center_indices(batch)

        P = self.prompt_vectors.to(device)  # [K,D_in]
        x_prompts = P.unsqueeze(0).expand(G, self.K, self.D).reshape(G * self.K, self.D)
        x_aug = torch.cat([x, x_prompts], dim=0)

        # batch 向量
        if hasattr(batch, 'batch') and batch.batch is not None:
            batch_vec = batch.batch.to(device)
        else:
            batch_vec = torch.zeros(N0, dtype=torch.long, device=device)
            for i in range(G):
                s, e = int(ptr[i].item()), int(ptr[i + 1].item())
                batch_vec[s:e] = i
        prompt_batch = torch.arange(G, device=device).repeat_interleave(self.K)
        batch_aug = torch.cat([batch_vec, prompt_batch], dim=0)

        # 边
        ei_list = [E0]
        pp = self._cached_pp_edges
        for i in range(G):
            s, e = int(ptr[i].item()), int(ptr[i + 1].item())
            center = int(centers[i].item())
            p_off = N0 + i * self.K

            # center <-> prompts
            x_center = x[center]
            sim_c = cosine_similarity(self.prompt_vectors, x_center).view(-1)  # [K]
            mask = sim_c >= self.center_edge_thresh
            if mask.any():
                ps = torch.nonzero(mask, as_tuple=False).view(-1)
                src = torch.full((ps.numel(),), center, dtype=torch.long, device=device)
                dst = p_off + ps
                ei_list.append(torch.stack([src, dst], dim=0))
                ei_list.append(torch.stack([dst, src], dim=0))

            # prompt <-> prompt (copy + offset)
            if pp is not None and pp.numel() > 0:
                ei_list.append(pp + p_off)

        edge_index_aug = torch.cat(ei_list, dim=1)
        edge_index_aug = to_undirected(edge_index_aug)

        data_aug = Data(x=x_aug, edge_index=edge_index_aug)
        data_aug.batch = batch_aug
        if hasattr(batch, 'y'): data_aug.y = batch.y
        data_aug.ptr = ptr
        data_aug.num_graphs = G
        data_aug._centers = centers.detach().clone().long().to(device)
        data_aug._N0 = N0
        data_aug._K = self.K
        return data_aug


# =========================
# 训练 / 评估
# =========================
def train_one_epoch(gnn: nn.Module, task_layer: nn.Module, augmenter: PromptTopoAugmenter,
                    loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> Dict[str, float]:
    gnn.eval()
    task_layer.train()
    total_loss = total_acc = total_f1 = 0.0
    total_cnt = 0
    prefer_dim = getattr(gnn, 'out_dim', None)

    for batch in loader:
        batch = batch.to(device)
        data_aug = augmenter.augment(batch)
        with torch.no_grad():
            H = safe_forward_gnn(gnn, data_aug, prefer_dim=prefer_dim)

        # 节点级 / 图级
        if H.size(0) == int(data_aug.num_graphs):
            h_center = H
            centers = data_aug._centers
        else:
            centers = data_aug._centers.to(H.device).long().view(-1)
            h_center = torch.index_select(H, 0, centers)

        logits = task_layer(h_center)
        y_center = gather_center_labels(batch, centers)

        loss, metrics = classify_loss_and_metrics(logits, y_center)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        bsz = h_center.size(0)
        total_loss += float(loss.item()) * bsz
        total_acc  += float(metrics['acc']) * bsz
        total_f1   += float(metrics['f1_macro']) * bsz
        total_cnt  += bsz

        augmenter.maybe_refresh_topology()

    return {
        'loss': total_loss / max(total_cnt, 1),
        'acc': total_acc / max(total_cnt, 1),
        'f1_macro': total_f1 / max(total_cnt, 1),
    }


@torch.no_grad()
def evaluate_split(gnn: nn.Module, task_layer: nn.Module, augmenter: PromptTopoAugmenter,
                   loader: DataLoader, device: torch.device) -> Dict[str, float]:
    gnn.eval(); task_layer.eval()
    prefer_dim = getattr(gnn, 'out_dim', None)
    all_logits, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        data_aug = augmenter.augment(batch)
        H = safe_forward_gnn(gnn, data_aug, prefer_dim=prefer_dim)

        if H.size(0) == int(data_aug.num_graphs):
            h_center = H
            centers = data_aug._centers
        else:
            centers = data_aug._centers.to(H.device).long().view(-1)
            h_center = torch.index_select(H, 0, centers)

        logits = task_layer(h_center)
        y_center = gather_center_labels(batch, centers)
        all_logits.append(logits.detach().cpu())
        all_labels.append(y_center.detach().cpu())

    if not all_logits:
        return {'acc': 0.0, 'f1_macro': 0.0}

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)

    if labels.dim() == 1 and labels.dtype in (torch.long, torch.int64, torch.int32):
        preds = logits.argmax(-1).numpy()
        y_np = labels.numpy()
        return {
            'acc': float(accuracy_score(y_np, preds)),
            'f1_macro': float(f1_score(y_np, preds, average='macro', zero_division=0))
        }
    else:
        probs = torch.sigmoid(logits).numpy()
        preds = (probs >= 0.5).astype(int)
        y_np = labels.numpy()
        return {
            'acc': float((preds == y_np).all(axis=1).mean()),
            'f1_macro': float(f1_score(y_np, preds, average='macro', zero_division=0))
        }


# =========================
# 核心：提取并保存“经过 GNN 的中心向量 + 全局提示向量(128)”
# =========================
@torch.no_grad()
def extract_embeddings_with_prompt_global(
    gnn: nn.Module,
    augmenter: PromptTopoAugmenter,
    loader: DataLoader,
    device: torch.device
) -> Dict[str, torch.Tensor]:
    """
    返回：
      center_embeddings: [N_total, D]
      labels:            [N_total] / [N_total, C]
      prompt_per_graph:  [M, K, D]  （若取不到节点级嵌入则为 None）
      prompt_global:     [K, D]     —— 必定给出（节点级可用则为 per_graph 均值，否则用“仅提示子图”过 GNN）
    """
    gnn.eval()
    prefer_dim = getattr(gnn, 'out_dim', None)

    all_center, all_labels = [], []
    per_graph_prompt = []  # 每个子图的 K 个提示（节点级才有）

    # ------- 主路径：在“增广子图”上取节点级嵌入 -------
    node_level_available = True
    for batch in loader:
        batch = batch.to(device)
        data_aug = augmenter.augment(batch)
        H = safe_forward_gnn(gnn, data_aug, prefer_dim=prefer_dim)

        G = int(data_aug.num_graphs)
        K = int(getattr(data_aug, '_K', augmenter.K))

        # 中心节点
        if H.size(0) == G:
            # 仅图级 => 后面仍可得到 prompt_global（通过提示-only 子图），但 per_graph_prompt 不可得
            node_level_available = False
            h_center = H
            centers = data_aug._centers
        else:
            centers = data_aug._centers.to(H.device).long().view(-1)
            h_center = torch.index_select(H, 0, centers)

            # 提示节点（每个子图的 K 个）
            N0 = int(getattr(data_aug, '_N0'))
            for i in range(G):
                p_off = N0 + i * K
                idx = torch.arange(p_off, p_off + K, device=H.device, dtype=torch.long)
                per_graph_prompt.append(H[idx].detach().cpu())  # [K, D]

        y_center = gather_center_labels(batch, centers)
        all_center.append(h_center.detach().cpu())
        all_labels.append(y_center.detach().cpu())

    center_embeddings = torch.cat(all_center, dim=0) if all_center else None
    labels = torch.cat(all_labels, dim=0) if all_labels else None

    # ------- 计算 prompt_global: [K, D]，保证输出 128 维 -------
    if node_level_available and len(per_graph_prompt) > 0:
        prompt_per_graph = torch.stack(per_graph_prompt, dim=0)  # [M, K, D]
        prompt_global = prompt_per_graph.mean(dim=0)             # [K, D]
    else:
        prompt_per_graph = None
        # 回退：构建“提示-only 子图”过 GNN，得到 [K, D]
        augmenter._ensure_pp_edges()
        P = augmenter.prompt_vectors.to(device)  # [K, D_in]
        ei = augmenter._cached_pp_edges
        if ei is None or ei.numel() == 0:
            # 若阈值导致没有提示间边，构造自连接避免空图
            self_loop = torch.arange(augmenter.K, device=device).unsqueeze(0).repeat(2, 1)
            ei = self_loop
        prompt_only = Data(x=P, edge_index=ei.to(device))
        prompt_only.batch = torch.zeros(P.size(0), dtype=torch.long, device=device)
        H_prompt = safe_forward_gnn(gnn, prompt_only, prefer_dim=prefer_dim)  # 期望 [K, 128]
        if H_prompt.size(0) != augmenter.K:
            # 极端兜底：若仍不匹配，则线性升维到 prefer_dim
            D_out = prefer_dim if prefer_dim is not None else H_prompt.size(1)
            if H_prompt.size(1) != D_out:
                W = torch.empty(H_prompt.size(1), D_out, device=device)
                nn.init.xavier_uniform_(W)
                H_prompt = H_prompt @ W
        prompt_global = H_prompt.detach().cpu()

    # 最终返回
    return {
        'center_embeddings': center_embeddings,     # [N_total, 128]
        'labels': labels,
        'prompt_per_graph': prompt_per_graph,       # [M, K, 128] 或 None
        'prompt_global_embeddings': prompt_global   # [K, 128] —— 总是存在
    }


# =========================
# 训练主流程
# =========================
def run_once(args, seed: int):
    set_global_seed(seed)
    device = get_device(args.device)

    # 目录
    save_dir = os.path.join(args.save_root, 'prompt_topo_finetune', args.dataname, f'seed_{seed}')
    os.makedirs(save_dir, exist_ok=True)
    emb_dir = os.path.join(save_dir, 'embeddings')
    os.makedirs(emb_dir, exist_ok=True)

    # 数据
    input_dim, num_tasks = get_data_attribute(args.dataname)
    train_loader, val_loader, test_loader = load_graph_loader(
        args.dataname, args.train_data_path, args.val_data_path, args.test_data_path,
        device, args.train_batch_size, args.val_batch_size
    )

    # 预训练 GNN（冻结）
    gnn = GNN(
        input_dim=input_dim, hid_dim=args.gnn_hidden_dim,
        out_dim=args.gnn_hidden_dim, gcn_layer_num=args.gnn_layers,
        gnn_type=args.gnn_type, drop_ratio=args.drop_ratio, device=device
    ).to(device)
    state = torch.load(args.pretrained_path, map_location=device)
    gnn.load_state_dict(state, strict=False)
    gnn.eval()
    for p in gnn.parameters(): p.requires_grad = False

    # 任务层
    task_layer = TaskLayer(
        input_dim=getattr(gnn, 'out_dim', args.gnn_hidden_dim),
        hidden_dim=args.task_hidden_dim,
        num_classes=num_tasks
    ).to(device)

    # 提示增广器
    augmenter = PromptTopoAugmenter(
        input_dim=input_dim,
        num_prompts=args.num_prompts,
        center_edge_thresh=args.center_edge_thresh,
        prompt_edge_thresh=args.prompt_edge_thresh,
        device=device
    ).to(device)

    # 优化器
    if int(args.update_prompt) == 1:
        optimizer = torch.optim.Adam([
            {'params': task_layer.parameters(), 'lr': args.task_lr},
            {'params': [augmenter.prompt_vectors], 'lr': args.prompt_lr}
        ])
    else:
        optimizer = torch.optim.Adam([{'params': task_layer.parameters(), 'lr': args.task_lr}])

    # 训练 + 早停保存
    best_val = -1.0
    best_task_path = os.path.join(save_dir, 'best_task_layer.pth')

    # 新的保存文件（最优）
    best_train_vecs = os.path.join(emb_dir, 'best_train_gnn_vectors.pt')
    best_val_vecs   = os.path.join(emb_dir, 'best_val_gnn_vectors.pt')
    best_test_vecs  = os.path.join(emb_dir, 'best_test_gnn_vectors.pt')
    best_prompt_global = os.path.join(emb_dir, 'best_prompt_global_embeddings.pt')  # 仅 [K,128]

    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(gnn, task_layer, augmenter, train_loader, optimizer, device)
        log_msg = f"[Seed {seed}] Epoch {epoch:03d} | Train loss {tr['loss']:.4f} acc {tr['acc']:.4f} f1 {tr['f1_macro']:.4f}"

        if epoch % args.eval_every == 0:
            va = evaluate_split(gnn, task_layer, augmenter, val_loader, device)
            log_msg += f" | Val acc {va['acc']:.4f} f1 {va['f1_macro']:.4f}"

            if va['f1_macro'] > best_val:
                best_val = va['f1_macro']
                # 1) 保存最优任务层
                torch.save(task_layer.state_dict(), best_task_path)
                # 2) 保存“经过 GNN 后”的中心向量 + 全局提示向量（保证 128 维）
                train_vecs = extract_embeddings_with_prompt_global(gnn, augmenter, train_loader, device)
                val_vecs   = extract_embeddings_with_prompt_global(gnn, augmenter, val_loader, device)
                test_vecs  = extract_embeddings_with_prompt_global(gnn, augmenter, test_loader, device)
                torch.save(train_vecs, best_train_vecs)
                torch.save(val_vecs,   best_val_vecs)
                torch.save(test_vecs,  best_test_vecs)
                # 3) 额外单存一份全局提示 [K,128]，便于直接读取
                torch.save(test_vecs['prompt_global_embeddings'], best_prompt_global)

        print(log_msg)

    # 结束后，再导出“最终一次”的结果（兼容之前脚本）
    final_train = extract_embeddings_with_prompt_global(gnn, augmenter, train_loader, device)
    final_val   = extract_embeddings_with_prompt_global(gnn, augmenter, val_loader, device)
    final_test  = extract_embeddings_with_prompt_global(gnn, augmenter, test_loader, device)

    # 旧格式：中心向量 + 标签（供旧可视化脚本使用）
    torch.save({'embeddings': final_train['center_embeddings'], 'labels': final_train['labels']},
               os.path.join(emb_dir, 'train_center_embeddings.pt'))
    torch.save({'embeddings': final_val['center_embeddings'], 'labels': final_val['labels']},
               os.path.join(emb_dir, 'val_center_embeddings.pt'))
    torch.save({'embeddings': final_test['center_embeddings'], 'labels': final_test['labels']},
               os.path.join(emb_dir, 'test_center_embeddings.pt'))

    # 最终也额外存一份全局提示 [K,128]
    torch.save(final_test['prompt_global_embeddings'],
               os.path.join(emb_dir, 'final_prompt_global_embeddings.pt'))

    print(f"[Seed {seed}] Saved best vectors to:\n  {best_train_vecs}\n  {best_val_vecs}\n  {best_test_vecs}\n"
          f"  {best_prompt_global}")
    return {'save_dir': save_dir}


def main():
    args = set_args()
    last = None
    for s in args.seed:
        last = run_once(args, int(s))
    if last:
        print("Saved under:", last['save_dir'])


if __name__ == "__main__":
    main()
