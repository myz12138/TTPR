# visualize_simple.py (pretty)
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from sklearn.manifold import TSNE   # 也可换成 PCA: from sklearn.decomposition import PCA

# ====== 可调的少量常量（不暴露为命令行参数）======
FIGSIZE = (8.8, 7.2)
TITLE_FONTSIZE = 22
AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 18
LEGEND_FONTSIZE = 16
NODE_SIZE = 24
PROMPT_SIZE = 260
EDGE_DRAW_MAX = 80     # 随机抽取的连线条数
RANDOM_STATE = 42
FONT_PATH = './Prompt-RL3/node_level_inner/Times_New_Roman.ttf'  # 有就用；没有就自动忽略

# ====== 样式：尽可能接近你给的示例 =======
plt.rcParams['text.color'] = '#000000'
plt.rcParams['axes.labelcolor'] = '#000000'
plt.rcParams['xtick.color'] = '#000000'
plt.rcParams['ytick.color'] = '#000000'

try:
    fm.fontManager.addfont(FONT_PATH)
    TNR_PROP = fm.FontProperties(fname=FONT_PATH)
    plt.rcParams['font.family'] = 'Times New Roman'
except Exception:
    TNR_PROP = fm.FontProperties()  # fallback

def l2_normalize(a: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return a / n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_root', type=str, default='./Prompt-RL3/node_level3')
    parser.add_argument('--dataname', type=str, default='Cora')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--sample', type=int, default=500)
    args = parser.parse_args()

    # 路径
    base = os.path.join(args.save_root, 'prompt_topo_finetune', args.dataname, f'seed_{args.seed}')
    emb_dir = os.path.join(base, 'embeddings')
    vis_dir = os.path.join(base, 'visuals')
    os.makedirs(vis_dir, exist_ok=True)

    # 读取测试集中心节点 h1（GNN + fc1+ReLU 后）
    test_fp = os.path.join(emb_dir, 'test_center_h1.pt')  # {'embeddings': [N,H], 'labels': ...}
    te = torch.load(test_fp, map_location='cpu')
    X_nodes = te['embeddings'].detach().cpu().numpy()   # [N, H]
    y = te['labels']
    y = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    y = y.argmax(axis=1).astype(int) if y.ndim == 2 else y.astype(int)

    # 读取全局提示 h1
    best_prompt_fp  = os.path.join(emb_dir, 'best_prompt_global_h1.pt')
    final_prompt_fp = os.path.join(emb_dir, 'final_prompt_global_h1.pt')
    try:
        X_prompt = torch.load(best_prompt_fp, map_location='cpu').detach().cpu().numpy()  # [K, H]
    except Exception:
        X_prompt = torch.load(final_prompt_fp, map_location='cpu').detach().cpu().numpy()
    K = int(X_prompt.shape[0])

    # 采样节点
    rng = np.random.default_rng(RANDOM_STATE)
    n_total = X_nodes.shape[0]
    take = min(args.sample, n_total)
    idx = rng.choice(n_total, size=take, replace=False)
    X_nodes = X_nodes[idx]
    y = y[idx]

    # 计算“每个节点最相似的提示”用于连线（在高维 h1 空间按余弦相似度）
    Xn_norm = l2_normalize(X_nodes)
    Xp_norm = l2_normalize(X_prompt)
    sim = Xn_norm @ Xp_norm.T                                # [n, K]
    top_prompt_idx = sim.argmax(axis=1)                      # [n]

    # 合并降维到2D（同一投影空间）
    X_all = np.concatenate([X_nodes, X_prompt], axis=0)

    # --- 使用 t-SNE（你也可换成 PCA：把下面两行注释掉，改成 PCA 即可）---
    X2 = TSNE(n_components=2, perplexity=30, learning_rate="auto",
              init="pca", random_state=RANDOM_STATE).fit_transform(X_all)
    title_method = "t-SNE 2D"

    # 如果想用 PCA，只需：
    # from sklearn.decomposition import PCA
    # X2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_all)
    # title_method = "PCA 2D"

    Xn2, Xp2 = X2[:X_nodes.shape[0]], X2[X_nodes.shape[0]:]

    # ====== 绘图 ======
    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE)

    # 色板（最多取 tab20 的 20 种）
    cmap = plt.get_cmap('tab20')
    classes = np.unique(y)
    colors = {c: cmap(i % 20) for i, c in enumerate(classes)}

    # 先画节点
    for c in classes:
        m = (y == c)
        if m.any():
            ax.scatter(
                Xn2[m, 0], Xn2[m, 1],
                s=NODE_SIZE,
                c=[colors[c]],
                alpha=0.80,
                linewidths=0.2,
                edgecolors='white',
                label=f"Class {int(c)}"
            )

    # 再画提示（大号星形，空心黑边）
    if K > 0:
        ax.scatter(
            Xp2[:, 0], Xp2[:, 1],
            s=PROMPT_SIZE,
            marker='*',
            linewidths=1.1,
            edgecolors='black',
            facecolors='none',
            alpha=0.95,
            label='Prompt (global)'
        )
    for i in range(Xn2.shape[0]):
        j = int(top_prompt_idx[i])
        ax.plot([Xn2[i, 0], Xp2[j, 0]], [Xn2[i, 1], Xp2[j, 1]],
                lw=0.6, alpha=0.18, color='gray', zorder=0)
    # # 画一小部分连线（节点 -> 其最相似提示）
    # draw_n = min(EDGE_DRAW_MAX, Xn2.shape[0])
    # subset = rng.choice(Xn2.shape[0], size=draw_n, replace=False)
    # for i in subset:
    #     j = int(top_prompt_idx[i])
    #     ax.plot([Xn2[i, 0], Xp2[j, 0]], [Xn2[i, 1], Xp2[j, 1]],
    #             lw=0.8, alpha=0.25, color='gray')

    # 坐标与标题
    ax.set_xlabel('Dim 1', fontproperties=TNR_PROP, fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel('Dim 2', fontproperties=TNR_PROP, fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(f"{args.dataname} | seed {args.seed} | {title_method}",
                 fontproperties=TNR_PROP, fontsize=TITLE_FONTSIZE, pad=10)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontproperties(TNR_PROP)

    # 顶部合并图例（去重）
    handles, labels = ax.get_legend_handles_labels()
    uniq_h, uniq_l = [], []
    seen = set()
    for h, lb in zip(handles, labels):
        if lb not in seen:
            uniq_h.append(h); uniq_l.append(lb); seen.add(lb)
    legend_prop = fm.FontProperties(fname=FONT_PATH, size=LEGEND_FONTSIZE) if os.path.exists(FONT_PATH) \
                  else fm.FontProperties(size=LEGEND_FONTSIZE)
    fig.legend(uniq_h, uniq_l, loc='upper center', bbox_to_anchor=(0.5, 0.985),
               ncol=min(len(uniq_l), 6), columnspacing=0.8, handletextpad=0.4,
               frameon=False, prop=legend_prop)

    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.10, right=0.98)
    out_png = os.path.join(vis_dir, 'emb2d_pretty.png')
    out_pdf = os.path.join(vis_dir, 'emb2d_pretty.pdf')
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[viz] saved -> {out_png}\n[viz] saved -> {out_pdf}")

if __name__ == '__main__':
    main()
