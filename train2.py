import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
from datetime import datetime
from utils import load_graph_loader,get_data_attribute,load_checkpoint
from gnn_wrapper import GNN
from graph_env import GraphPromptEnv
from models import PromptNodePolicy,TaskLayer,Critic,GraphRelationalPolicy
from rl_agent import MultiStageAgent
from torch_geometric.data import Data, Batch
from sklearn.metrics import f1_score,roc_auc_score
import copy
import argparse
import random
import time
from datetime import timedelta
def set_global_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def print_current_seeds():
    # Python随机种子
    print(f"Python random seed: {random.getstate()[1][0]}")
    
    # NumPy随机种子
    print(f"NumPy random seed: {np.random.get_state()[1][0]}")
    
    # PyTorch随机种子
    print(f"PyTorch random seed: {torch.initial_seed()}")
    print(f"PyTorch CUDA随机种子: {torch.cuda.initial_seed()}")
    
    # 如果有CUDA设备
    if torch.cuda.is_available():
        print(f"CUDA随机状态: {torch.cuda.get_rng_state()}")


    

def train_rl_gnn(dataname, pre_train_path, device, args):
    
    
    input_dim,num_tasks=get_data_attribute(dataname)
    train_loader, val_loader, test_loader = load_graph_loader(dataname,args.train_data_path,args.val_data_path,args.test_data_path,device,args.train_batch_size,args.val_batch_size) 
    # Initialize components
    gnn = GNN(input_dim=input_dim, hid_dim=args.gnn_hidden_dim, 
              out_dim=args.gnn_hidden_dim, 
              gcn_layer_num=args.gnn_layers, 
              gnn_type=args.gnn_type,
              drop_ratio=args.drop_ratio,
              device=device)
    gnn.load_state_dict(torch.load(pre_train_path, map_location=device), strict=False)
    gnn.eval()
    
  
    
    # Initialize environment and models
    env = GraphPromptEnv(gnn, train_loader, val_loader, test_loader,
                        args.max_prompt_nodes, num_tasks, device)
    
    connection_policy = GraphRelationalPolicy(
        node_dim=input_dim,
        device=device,
    ).to(device)

    #节点数量和表征学习的Actor (PPO)
    node_policy =PromptNodePolicy(connection_policy=connection_policy,
                        hidden_node_dim=gnn.out_dim,
                        prompt_dim=gnn.input_dim,
                       max_prompt_nodes=args.max_prompt_nodes,
                       num_classes=num_tasks,
                       device=device).to(device)
    
    critic = Critic(graph_dim=gnn.out_dim).to(device)
    
    

    task_layer = TaskLayer(input_dim=gnn.out_dim,
                          hidden_dim=args.task_hidden_dim,
                          num_classes=num_tasks).to(device)
    
    # 创建多阶段代理
    agent = MultiStageAgent(
        node_policy=node_policy, 
        critic=critic,
        connection_policy=connection_policy,
        task_layer=task_layer, 
        env=env, 
        device=device,
        graph_state=args.graph_state,
        config={
            # PPO配置
            'agent_a_lr': args.agent_a_lr,
            'agent_v_lr': args.agent_v_lr,
            'task_lr': args.task_lr,
            'agent_p_lr':args.agent_p_lr,
            'gamma': args.gamma,
            'sparse_lambda': args.sparse_lambda,
            'clip_param': args.clip_param,
            'coeff_ent_node': args.coeff_ent_node,
            'coeff_ent_edge': args.coeff_ent_edge,
            'ppo_epoch': args.ppo_epoch,
            'minibatch_size': args.minibatch_size,
            
            # GRPO配置
            'grpo_lr': args.agent_e_lr,  # 可以使用相同的学习率或单独设置
            'grpo_iterations': 5,  # GRPO迭代次数
            'connection_samples': args.connection_samples,  # 每次迭代采样的连接模式数量
            'connection_threshold': 0.5,  # 推理时的连接阈值
            'grpo_kl_beta':0.1,
            'grpo_batch':args.grpo_batch
        }
    )
    print(args.checkpoint_eval)
    if args.checkpoint_eval:
        best_node_count, best_node_feature = load_checkpoint(
                "./Prompt-RL3/node_level3/logs/{}/{}_best_model_{}_shot_{}.pt".format(args.dataname,args.dataname,args.pretrained_method,args.shot_number),  # 保存的文件路径
                device,
                node_policy,
                critic,
                connection_policy,
                task_layer
                )
        train_acc ,train_f1= evaluate(args,env, agent, train_loader,connection_policy, best_node_count,best_node_feature)
        val_acc,val_f1 = evaluate(args,env, agent, val_loader,connection_policy,best_node_count,best_node_feature)
        test_acc,test_f1 = evaluate(args,env, agent, test_loader,connection_policy,best_node_count,best_node_feature)
        print(f'-----------------------------------------------------------------------------------------------------')
        print(f' best_train_acc:{train_acc} | best_val_acc:{val_acc} | best_test_acc:{test_acc} ')
        print(f'-----------------------------------------------------------------------------------------------------')
        
        print(f' best_train_f1:{train_f1} |  best_val_f1:{val_f1} |  best_test_f1:{test_f1}')
        print(f'-----------------------------------------------------------------------------------------------------')
        return val_acc,val_f1,test_acc,test_f1
    else:
        # Setup logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"./Prompt-RL3/node_level3/logs/model/{dataname}/{dataname}_{timestamp}"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)
        torch.autograd.set_detect_anomaly(True)
        
        # Training loop
        print(f'start training!!!!!!!!!')
        best_val_acc, best_test_acc,best_val_f1,best_test_f1 = 0, 0, 0, 0
        
        env.current_prompt_nodes = torch.randint(1, env.max_prompt_nodes+1, 
                                                (1,), device=device, requires_grad=False).item()

        # env.current_prompt_features =env.prompt_feature_params[:env.current_prompt_nodes]
        env.current_prompt_features = torch.randn((env.current_prompt_nodes, 
                                                env.gnn.input_dim), 
                                                device=device, requires_grad=False)
    
        # 第一阶段: 使用GRPO优化连接关系
        print("Stage 1: Optimizing connection patterns with GRPO...")
        
        total_start_time = time.time()
        for epoch in range(args.num_epochs):
            start_time = time.time()
            all_graphs = []
            epoch_rewards_grpo = []  # 用于存储扁平化后的 GRPO reward
            epoch_rewards_ppo = []   # 用于存储扁平化后的 PPO reward
            for eposide in range(args.num_episodes):
                for idx, train_batch in enumerate(train_loader):
                    all_graphs.extend(train_batch.to_data_list())
                    
                    # 使用GRPO优化连接关系
                    
                    
                    rewards_grpo=agent.optimize_stage1_connections(train_batch)
                    if isinstance(rewards_grpo, list):
                        rewards_grpo = torch.cat(rewards_grpo, dim=0).detach().cpu() 
                    epoch_rewards_grpo.append(rewards_grpo)
                    print(f'Stage 1 - Optimized connections for graph batch:{idx}')
                    
                # # # 每个epoch更新任务层
                

                # # 第二阶段: 使用PPO学习节点数量和表征
                print("Stage 2: Learning node count and representations with PPO...")
                
                
                for idx, train_batch in enumerate(train_loader):
                    
                    
                    # 收集轨迹 (仅使用节点动作)
                    nodes,rewards_ppo = agent.collect_stage2_trajectories(args.num_steps, train_batch)
                    rewards_ppo = rewards_ppo.flatten().detach().cpu()
                    epoch_rewards_ppo.append(rewards_ppo)
                    print(f'Stage 2 - Finish collected trajectories for graph batch:{idx}, trajectories:{nodes}')
                    
                    # 更新策略
                    agent.update_stage2()

            
            # ====== 在 epoch 结束或指定间隔保存 rewards ======
            # 合并这个 epoch 所有 batch 的 reward 成 “数据集级别的 reward”
            dataset_rewards_grpo = torch.cat(epoch_rewards_grpo, dim=0)  # shape: (total_GRPO_rewards_in_epoch, )
            dataset_rewards_ppo = torch.cat(epoch_rewards_ppo, dim=0)    # shape: (total_PPO_rewards_in_epoch, )

            # 每个 epoch 保存一次，如果想每隔 5 个 epoch 保存一次，将 if 条件改为 (epoch+1) % 5 == 0
            if (epoch + 1) % 5== 0:
                save_dir = f"./Prompt-RL3/node_level3/logs/rewards/{dataname}"
                os.makedirs(save_dir, exist_ok=True)
                torch.save({
                    'epoch': epoch + 1,
                    'grpo_rewards': dataset_rewards_grpo,
                    'ppo_rewards': dataset_rewards_ppo
                }, f"{save_dir}/rewards_{args.pretrained_method}_epoch_{epoch+1}.pt")

            full_batch = Batch.from_data_list(all_graphs) 
            for epo,train_batch in enumerate(train_loader):
                _ = agent.update_task(args.num_steps, train_batch, train=True)
            epoch_time = time.time()-start_time
            epoch_time=str(timedelta(seconds=int(epoch_time)))
            best_node_count,best_node_feature,nodes=agent.update_task(args.num_steps, full_batch, train=False)
           
            print(f'epoch:{epoch} |  start_time:{start_time} | epoch_time:{epoch_time} ')
            # 评估
            train_acc ,train_f1= evaluate(args,env, agent, train_loader,connection_policy, best_node_count,best_node_feature)
            val_acc,val_f1 = evaluate(args,env, agent, val_loader,connection_policy,best_node_count,best_node_feature)
            test_acc,test_f1 = evaluate(args,env, agent, test_loader,connection_policy,best_node_count,best_node_feature)
            print(f'-----------------------------------------------------------------------------------------------------')
            print(f'Epoch:{epoch} | train_acc:{train_acc} | val_acc:{val_acc} | test_acc:{test_acc} ')
            print(f'-----------------------------------------------------------------------------------------------------')
            
            print(f'Epoch:{epoch} | train_f1:{train_f1} |  val_f1:{val_f1} |  test_f1:{test_f1}')
            print(f'-----------------------------------------------------------------------------------------------------')
            writer.add_scalar('stage2/train_acc/train_f1', train_acc,train_f1, epoch)
            writer.add_scalar('stage2/val_acc/val_f1', val_acc,val_f1, epoch)
            writer.add_scalar('stage2/test_acc/test_f1',test_acc,test_f1, epoch)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                best_val_f1 = val_f1
                best_test_f1 = test_f1

                # torch.save({
                #     'node_policy': node_policy.state_dict(),
                #     'critic': critic.state_dict(),
                #     'connection_policy': connection_policy.state_dict(),
                #     'task_layer': task_layer.state_dict(),
                #     # 新增保存最佳提示节点数量和特征
                #     'best_node_count': best_node_count,
                #     'best_node_feature': best_node_feature.cpu()  # 保存到 CPU，避免加载设备不匹配
                # }, f"./Prompt-RL3/node_level3/logs/model/{args.dataname}/{args.dataname}_best_model_{args.pretrained_method}_shot_{args.shot_number}.pt")

            print(f"Training epoch:{epoch} | best validation acc: {best_val_acc:.4f} | best_Test acc: {best_test_acc:.4f} | best_Val f1:{best_val_f1} | best_Test f1:{best_test_f1}")
                
        return best_val_acc,best_val_f1,best_test_acc,best_test_f1
def evaluate(args,env, agent, loader,connection_policy,best_node_count,best_node_feature):
    agent.critic.eval() 
    agent.node_policy.eval()
    agent.connection_policy.eval()
    agent.task_layer.eval()

    total = 0
    correct = 0
    
    all_pred,all_label=[],[]
    with torch.no_grad():
        for epo,graph_batch in enumerate(loader):
            env.current_prompt_nodes,env.current_prompt_features=best_node_count,best_node_feature
                # 在第二阶段，使用连接策略生成连接
            state,_,_ = env.reset_with_connection_policy(connection_policy, graph_batch,deterministic=False)

            if args.graph_state:
                graph_embs=state['graph_embs']
                logits = agent.task_layer(graph_embs)
            else:
                central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]#new
                central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]#new
                central_node_embs=torch.stack(central_node_embs)
                
                logits =agent.task_layer(central_node_embs)
            
            # Get labels
            labels = torch.cat([g.y for g in graph_batch.to_data_list()])
            
            # Compute accuracy
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_pred.append(predicted.detach().cpu())
            all_label.append(labels.detach().cpu())
            macro_f1 = f1_score(predicted.cpu().numpy(), labels.cpu().numpy(), average='macro')
           

        y_true = torch.cat(all_label).numpy()
        y_pred = torch.cat(all_pred).numpy()
        macro_f1=f1_score(y_true, y_pred, average='macro')
    return correct / total,macro_f1

def set_args():
    parser = argparse.ArgumentParser()
    # 原有参数保持不变
    parser.add_argument('--dataname', type=str, default='Photo')
    parser.add_argument('--checkpoint_eval', type=bool, default=False,help='whether load checkpoint or retrain')
    
    parser.add_argument('--train_data_path', type=str, default='induced_train_graph_min200_max2000_2_shot_10.pkl')   
    parser.add_argument('--val_data_path', type=str, default='induced_val_graph_min200_max2000_2_shot_10.pkl')  
    parser.add_argument('--test_data_path', type=str, default='induced_test_graph_min200_max2000_2_shot_10.pkl')   
    parser.add_argument('--graph_state', type=bool, default=True, help='')

    parser.add_argument('--device', type=str, default='1', help='Which gpu to use if any')

    parser.add_argument('--sh_mode', type=int, default=1, help='0 for printing detailed training process; 1 for only printing results')
    parser.add_argument('--pretrained_path', type=str, default="./Prompt-RL3/node_level3/pre_trained_gnn/Photo/Gprompt_Photo_GIN2_svd100_hid128(lr0.005_0_e100).pth" , help='name of pretrain_gnn_file')
    parser.add_argument('--pretrained_method', type=str, default='Gprompt', help='name of pretrain_gnn_file')

    #  shot
    parser.add_argument('--connection_samples', type=int, default=64)
    parser.add_argument('--grpo_batch', type=int, default=16, help='')
    parser.add_argument('--shot_number', type=int, default=10)
    parser.add_argument('--max_prompt_nodes', type=int, default=10)
    parser.add_argument('--num_episodes', type=int, default=1, help='')
    parser.add_argument('--num_epochs', type=int, default=30, help='all_train_epochsy')

    parser.add_argument('--num_steps', type=int, default=50, help='steps for collect trajectories')
    parser.add_argument('--minibatch_size', type=int, default=20, help='')
    
    
    parser.add_argument('--train_batch_size', type=int, default=16, help='Training batch size')#bbbp:10
    parser.add_argument('--val_batch_size', type=int, default=100, help='Validation and testing batch size')
    # lr
    parser.add_argument('--agent_a_lr', type=float, default=5e-3, help='')#bbbp:1e-4
    parser.add_argument('--agent_e_lr', type=float, default=5e-3, help='')#bbbp:1e-4
    parser.add_argument('--agent_v_lr', type=float, default=5e-3, help='')#bbbp:1e-4
    parser.add_argument('--agent_p_lr', type=float, default=5e-3, help='')#bbbp:1e-4
    parser.add_argument('--task_lr', type=float, default=1e-2, help='')#bbbp:5e-3
    parser.add_argument('--clip_param', type=float, default=0.2, help='clamp of new_log_prob/old_log_prob')
    parser.add_argument('--coeff_ent_node', type=float, default=0.01, help='')
    parser.add_argument('--coeff_ent_edge', type=float, default=0.01, help='')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discounted of future rewards (Always between 0 and 1, close to 1)')
    parser.add_argument('--sparse_lambda', type=float, default=0.01, help='Discounted of future rewards (Always between 0 and 1, close to 1)')
    
    # gnn
    parser.add_argument('--task_hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_hidden_dim', type=int, default=128)
  
    parser.add_argument('--drop_ratio', type=float, default=0.5, help='Dropout ratio')
    parser.add_argument('--graph_pooling', type=str, default="mean", help='Graph level pooling (sum, mean, max, set2set, attention)')
    parser.add_argument('--JK', type=str, default="last", help='How the node features across layers are combined. last, sum, max or concat')
    parser.add_argument('--gnn_layers', type=int, default=2, help='Number of GNN message passing layers')
    parser.add_argument('--gnn_type', type=str, default='GCN', help='Type of GNN ')
  
    parser.add_argument('--ppo_epoch', type=int, default=1, help='')
    parser.add_argument('--task_epoch', type=int, default=1, help='Number of MLP layers of the tasknet (1, 2, 3)')
    parser.add_argument('--seed', type=int, nargs='+', default=[1,2,3],
                    help='List of seeds to run')

    args = parser.parse_args()
    return args
if __name__ == "__main__":
   
    best_val_acc,best_val_f1,best_test_acc,best_test_f1=[],[],[],[]
    args = set_args()
    
    device = torch.device('cuda:'+args.device if torch.cuda.is_available() else 'cpu')
    for seed in args.seed:
        
        set_global_seed(seed)
        seed_val_acc,seed_val_f1,seed_test_acc,seed_test_f1=\
                                                    train_rl_gnn(args.dataname,args.pretrained_path, device, args)  
        print(f"Training seed:{seed} | best validation acc: {seed_val_acc:.4f} | best_Test acc: {seed_test_acc:.4f} | best_Val f1:{seed_val_f1:.4f} | best_Test f1:{seed_test_f1:.4f}")
        best_val_acc.append(seed_val_acc)
        best_val_f1.append(seed_val_f1)
        best_test_acc.append(seed_test_acc)
        best_test_f1.append(seed_test_f1)
    
    mean_best_val_acc,mean_best_val_f1,mean_best_test_acc,mean_best_test_f1=sum(best_val_acc)/len(best_val_acc),sum(best_val_f1)/len(best_val_f1),sum(best_test_acc)/len(best_test_acc),sum(best_test_f1)/len(best_test_f1)
    var_best_val_acc,var_best_val_f1,var_best_test_acc,var_best_test_f1= max(mean_best_val_acc-min(best_val_acc),max(best_val_acc)-mean_best_val_acc),\
                                                                        max(mean_best_val_f1-min(best_val_f1),max(best_val_f1)-mean_best_val_f1),\
                                                                           max(mean_best_test_acc-min(best_test_acc),max(best_test_acc)-mean_best_test_acc),\
                                                                            max(mean_best_test_f1-min(best_test_f1),max(best_test_f1)-mean_best_test_f1),
    print(f"Training finished!! | best validation acc: {mean_best_val_acc:.4f}| best_Test acc: {mean_best_test_acc:.4f} | best_Val f1:{mean_best_val_f1:.4f} | best_Test f1:{mean_best_test_f1:.4f} ")
    print(f"Training finished!! | var validation acc: {var_best_val_acc:.4f}| best_Test acc: {var_best_test_acc:.4f} | best_Val f1:{var_best_val_f1:.4f} | best_Test f1:{var_best_test_f1:.4f} ")