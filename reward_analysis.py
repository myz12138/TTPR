import os
import torch
import pandas as pd
import matplotlib.pyplot as plt

import os
import re
import torch
import pandas as pd

def load_all_rewards(reward_dir):
    """
    从 reward_dir 读取所有 epoch 的 rewards，返回 DataFrame 和完整 rewards 结构
    支持文件名类似 'rewards_epoch_1.pt' 或 'rewards_GPPT_epoch_1.pt'
    """
    all_data = []
    all_rewards_grpo = {}
    all_rewards_ppo = {}

    reward_files = [f for f in os.listdir(reward_dir) if f.endswith(".pt")]

    # 用正则匹配 epoch 数字
    def extract_epoch(fname):
        match = re.search(r'epoch_(\d+)\.pt$', fname)
        if match:
            return int(match.group(1))
        else:
            return -1  # 找不到就排在最后（或忽略）

    # 只保留能解析出 epoch 的文件
    reward_files = [(f, extract_epoch(f)) for f in reward_files]
    reward_files = [(f, e) for f, e in reward_files if e != -1]

    # 按 epoch 排序
    reward_files.sort(key=lambda x: x[1])

    for fname, epoch in reward_files:
        data = torch.load(os.path.join(reward_dir, fname), map_location='cpu')
        grpo_rewards = data['grpo_rewards'].numpy().tolist()
        ppo_rewards = data['ppo_rewards'].numpy().tolist()

        all_data.append({
            'epoch': epoch,
            'grpo_mean': sum(grpo_rewards) / len(grpo_rewards) if len(grpo_rewards) > 0 else 0,
            'ppo_mean': sum(ppo_rewards) / len(ppo_rewards) if len(ppo_rewards) > 0 else 0
        })
        all_rewards_grpo[epoch] = grpo_rewards
        all_rewards_ppo[epoch] = ppo_rewards

    df = pd.DataFrame(all_data)
    return df, all_rewards_grpo, all_rewards_ppo


def plot_scatter_rewards(all_rewards, model_name, save_path=None):
    """
    画奖励随 epoch 的变化（每个 reward 都是一个散点）
    all_rewards: {epoch: list(reward)}
    model_name: 'GRPO' or 'PPO'
    """
    plt.figure(figsize=(8,5))
    for epoch, rewards in all_rewards.items():
        plt.scatter([epoch]*len(rewards), rewards, alpha=0.6, s=10)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title(f'{model_name} Rewards per Epoch (All Points)', fontsize=14)
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 {model_name} 散点奖励图已保存到 {save_path}")
    else:
        plt.show()


def plot_histograms(all_rewards, model_name, output_dir):
    """
    画每个 epoch 的奖励直方图
    """
    os.makedirs(output_dir, exist_ok=True)
    for epoch, rewards in all_rewards.items():
        plt.figure()
        plt.hist(rewards, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Reward')
        plt.ylabel('Frequency')
        plt.title(f'{model_name} Rewards Distribution - Epoch {epoch}')
        plt.grid(True)

        save_path = os.path.join(output_dir, f"{model_name.lower()}_hist_epoch_{epoch}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    print(f"✅ {model_name} 各 Epoch 直方图已保存到 {output_dir}")


def plot_mean_curve(df, model_name, save_path=None):
    """
    画平均奖励曲线
    """
    plt.figure(figsize=(8,5))
    plt.plot(df['epoch'], df[f'{model_name.lower()}_mean'], marker='o', label=f'{model_name} Mean Reward')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Reward')
    plt.title(f'{model_name} Mean Reward Trend')
    plt.grid(True)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 {model_name} 平均奖励曲线图已保存到 {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    # ===== 修改路径 =====
    reward_dir="./Prompt-RL3/node_level3/logs/rewards/Photo"  # 保存 reward_epoch_X.pt 的文件夹
    output_base = "./Prompt-RL3/node_level3/logs/rewards/Photo/reward_plots"

    os.makedirs(output_base, exist_ok=True)

    # 读取数据
    df, all_rewards_grpo, all_rewards_ppo = load_all_rewards(reward_dir)
    df.to_csv(os.path.join(output_base, "rewards_summary.csv"), index=False)
    print(f"✅ 奖励统计已保存到 {output_base}/rewards_summary.csv")

    # ===== GRPO 可视化 =====
    plot_mean_curve(df, 'GRPO', "grpo_mean_curve.png")
    plot_scatter_rewards(all_rewards_grpo, 'GRPO',  "grpo_scatter.png")
    plot_histograms(all_rewards_grpo, 'GRPO',  "grpo_histograms")

    # ===== PPO 可视化 =====
    plot_mean_curve(df, 'PPO',"ppo_mean_curve.png")
    plot_scatter_rewards(all_rewards_ppo, 'PPO', "ppo_scatter.png")
    plot_histograms(all_rewards_ppo, 'PPO', "ppo_histograms")



