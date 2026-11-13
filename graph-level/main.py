import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import torch.optim as optim
from datetime import datetime
from utils import data_preprocess,train_loaders_process,compute_auc
from gnn_wrapper import PromptedGNN,GNNBasedNet
from graph_env import GraphPromptEnv
from models import PromptNodePolicy,Critic,GraphRelationalPolicy
from rl_agent import  MultiStageAgent
from torch_geometric.data import Data, Batch
import argparse
import torch.nn as nn
import random

criterion = nn.BCEWithLogitsLoss(reduction="none")

def set_global_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)      
    torch.cuda.manual_seed(seed)   
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_rl_gnn(seed,dataname, pre_train_path, device, args):
 
    set_global_seed(args.dataseed)
    train_dataset, val_loader, test_loader, _, num_tasks = data_preprocess(args)
    train_loader = train_loaders_process(args, train_dataset)
        
    
    gnn = PromptedGNN(gnn_layers=args.gnn_layers, 
                      emb_dim=args.emb_dim,
                      drop_ratio=args.drop_ratio).to(device)
    gnn.load_state_dict(torch.load(pre_train_path, map_location=device), strict=False)
    
    gnn.eval()
    
    set_global_seed(seed)
    env = GraphPromptEnv(gnn, train_loader, val_loader, test_loader,
                        args.max_prompt_nodes, num_tasks, device)
    
    connection_policy = GraphRelationalPolicy(
        node_dim=args.emb_dim,
        device=device,
    ).to(device)

    node_policy =PromptNodePolicy(connection_policy=connection_policy,
                        hidden_node_dim=args.emb_dim,
                        prompt_dim=args.emb_dim,
                       max_prompt_nodes=args.max_prompt_nodes,
                       num_classes=num_tasks,
                       device=device).to(device)
    
    critic = Critic(graph_dim=args.emb_dim).to(device)
    
    task_layer = GNNBasedNet(emb_dim=args.emb_dim, gnn_layers=args.gnn_layers, num_tasks=num_tasks,
                             head_layer=2, task_hidden_dim=args.task_hidden_dim).to(device)

    agent = MultiStageAgent(
        node_policy=node_policy, 
        critic=critic,
        connection_policy=connection_policy,
        task_layer=task_layer, 
        env=env, 
        device=device,
        config={
            'inppo_policy_lr': args.inppo_policy_lr,
            'inppo_value_lr': args.inppo_value_lr,
            'task_lr': args.task_lr,
            'gamma': args.gamma,
            'gae_lambda': args.gae_lambda,
            'clip_param': args.clip_param,
            'coeff_ent': args.coeff_ent,
            'connection_threshold': 0.01,
            'inppo_trajectory_length': args.inppo_trajectory_length,
            'inppo_incremental_steps': args.inppo_incremental_steps,
            'crpo_policy_e_lr': args.crpo_policy_e_lr, 
            'crpo_samples_size': args.crpo_samples_size, 
            'crpo_group_size':args.crpo_group_size
        }
    )
    
    if args.checkpoint_eval:
        ckpt = torch.load(f"./logs/model/{dataname}/{dataname}_best_model_{args.gnn_file}_shot_{args.shot_number}.pt",
                          map_location=device)
        node_policy.load_state_dict(ckpt['node_policy'])
        critic.load_state_dict(ckpt['critic'])
        connection_policy.load_state_dict(ckpt['connection_policy'])
        task_layer.load_state_dict(ckpt['task_layer'])
        best_node_count = ckpt['best_node_count']
        best_node_feature = ckpt['best_node_feature'].to(device)

        train_auc, _ = evaluate(env, agent, train_loader, connection_policy, best_node_count, best_node_feature)
        val_auc, _ = evaluate(env, agent, val_loader, connection_policy, best_node_count, best_node_feature)
        test_auc, _ = evaluate(env, agent, test_loader, connection_policy, best_node_count, best_node_feature)

        print(f"[Eval only] train_auc={train_auc} | val_auc={val_auc} | test_auc={test_auc}")
        return val_auc, test_auc, 0
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"./logs/model/{dataname}/{dataname}_{timestamp}"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)
    
        print(f'start training!!!!!!!!!')
        best_val_auc, best_test_auc= 0, 0
        env.current_prompt_nodes = (env.max_prompt_nodes + 1) // 2
        
        env.current_prompt_features=torch.randn((env.current_prompt_nodes, 
                                                env.gnn.emb_dim), 
                                                device=device, requires_grad=True)
        for epoch in range(args.num_epochs):
            all_graphs = []
            print("Stage 1: Optimizing connection patterns with CRPO...")
            for idx, train_batch in enumerate(train_loader):
                all_graphs.extend(train_batch.to_data_list())
                
                _=agent.optimize_stage1_connections(train_batch)
                print(f'Stage 1 - Optimized connections for graph batch:{idx}')
                
            print("Stage 2: Learning node count and representations with INPPO...")

            for idx, train_batch in enumerate(train_loader):
                nodes,_= agent.collect_stage2_trajectories(args.inppo_incremental_steps, train_batch)
                print(f'Stage 2 - Finish collected trajectories for graph batch:{idx}, trajectories:{nodes}')
                agent.update_stage2()

            node_count, prompt_features = env.current_prompt_nodes, env.current_prompt_features
            full_batch = Batch.from_data_list(all_graphs) 
            for epo,train_batch in enumerate(train_loader):
                _ = agent.update_task(args.inppo_incremental_steps, train_batch, train=True)
            
            best_node_count, best_node_feature, _ = agent.update_task(args.inppo_incremental_steps, full_batch, train=False)

         
            train_auc ,train_loss= evaluate(env, agent, train_loader,connection_policy, best_node_count,best_node_feature)
            val_auc,val_loss = evaluate(env, agent, val_loader,connection_policy,best_node_count,best_node_feature)
            test_auc,test_loss = evaluate(env, agent, test_loader, connection_policy,best_node_count,best_node_feature)
            
            print(f'-----------------------------------------------------------------------------------------------------')
            print(f'Epoch:{epoch} | train_auc:{train_auc} | val_auc:{val_auc} | test_auc:{test_auc} ')
            print(f'-----------------------------------------------------------------------------------------------------')
            
            print(f'Epoch:{epoch} | train_f1:{train_loss} |  val_f1:{val_loss} |  test_loss:{test_loss}')
            print(f'-----------------------------------------------------------------------------------------------------')
            writer.add_scalar('stage2/train_acc/train_f1', train_auc,epoch)
            writer.add_scalar('stage2/val_acc/val_f1', val_auc, epoch)
            writer.add_scalar('stage2/test_acc/test_f1',test_auc, epoch)
            
            env.current_prompt_nodes, env.current_prompt_features = node_count, prompt_features
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_test_auc = test_auc
                torch.save({
                    'node_policy': node_policy.state_dict(),
                    'critic': critic.state_dict(),
                    'connection_policy': connection_policy.state_dict(),
                    'task_layer': task_layer.state_dict(),
                    'best_node_count': best_node_count,
                    'best_node_feature': best_node_feature.cpu()
                }, f"./logs/model/{dataname}/{dataname}_best_model_{args.gnn_file}_shot_{args.shot_number}.pt")
        
            print(f"Training .| best validation auc: {best_val_auc:.4f} | best_Test acc: {best_test_auc:.4f} ")
        return best_val_auc, best_test_auc, 0
    


def tasknet_loss(data, logit):
    y = data.y.view(logit.shape).type(data.x.dtype)
    is_valid = y**2 > 0
    if torch.sum(is_valid) == 0:
        return None

    task_loss = criterion(logit, (y+1)/2)  
    task_loss = torch.where(is_valid, task_loss, torch.zeros(task_loss.shape).to(task_loss.dtype).to(task_loss.device))
    task_loss = torch.sum(task_loss) / torch.sum(is_valid)
    return task_loss
        
def evaluate(env, agent, loader,connection_policy,best_node_count,best_node_feature):
    agent.critic.eval() 
    agent.node_policy.eval()
    agent.connection_policy.eval()
    agent.task_layer.eval()
    
    logits, labels,all_loss = [], [],[]
    with torch.no_grad():
        for epo,graph_batch in enumerate(loader):
            env.current_prompt_nodes,env.current_prompt_features=best_node_count,best_node_feature
            state,_,_ = env.reset_with_connection_policy(connection_policy, graph_batch,deterministic=False)
            logit = agent.task_layer(state['graph_embs'])
            
            if logit.dim() < 2:
                logit = logit.unsqueeze(1)
            all_loss+=agent.inppo_agent.tasknet_loss(graph_batch, logit, keep_loss_dim=True).reshape(-1).tolist()
            logits.append(logit.detach().cpu())
            label = torch.cat([g.y for g in graph_batch.to_data_list()]).view(logit.shape)
            labels.append(label.detach().cpu())
    
        y_true = torch.cat(labels)
        y_pred = torch.cat(logits)
        
        auc = compute_auc(y_pred, y_true)
        all_loss=sum(all_loss)/len(all_loss)
    return auc,all_loss

def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='bbbp')
    parser.add_argument('--dataseed', type=int, default=0)
    parser.add_argument('--dir_path', type=str, default='./dataset',help='dir of datapath.')
    parser.add_argument('--checkpoint_eval', type=bool, default=False)
    parser.add_argument('--pretrained_path', type=str, default='./pretrained_models/infomax.pth', help='name of pretrain_gnn_file.')
    parser.add_argument('--device', type=str, default='0', help='Which gpu to use if any.')
    parser.add_argument('--shot_number', type=int, default=50,help='Number of shot.')
    parser.add_argument('--max_prompt_nodes', type=int, default=5, choices=[3, 5, 7, 9, 11],help='Max prompt node count.')
    parser.add_argument('--num_epochs', type=int, default=50,help='Number of training epochs.')
    parser.add_argument('--crpo_samples_size', type=int, default=64, choices=[2, 4, 8, 16, 32, 64],help='Number of connection patterns K sampled per input.')
    parser.add_argument('--crpo_group_size', type=int, default=10, choices=[5, 10, 15, 20],help='Minibatch size for CRPO updates.')
    parser.add_argument('--inppo_incremental_steps', type=int, default=20, choices=[5, 10, 15, 20, 25, 30],help='Number of node-policy rollout steps L.')
    parser.add_argument('--inppo_trajectory_length', type=int, default=20, choices=[5, 10, 15, 20],help='Minibatch size for INPPO updates.')
    parser.add_argument('--train_loader_size', type=int, default=16,help='training batch size.')
    parser.add_argument('--val_loader_size', type=int, default=100, help='Validation and testing batch size.')
    parser.add_argument('--inppo_policy_lr', type=float, default=5e-3, help='Learning rate of the policy Πn and Πn update by inppo.')
    parser.add_argument('--inppo_value_lr', type=float, default=5e-3, help='Learning rate of the value function (critic) update by inppo.')
    parser.add_argument('--crpo_policy_e_lr', type=float, default=5e-3, help='Learning rate of the policy Πe update by crpo.')
    parser.add_argument('--task_lr', type=float, default=1e-2, help='Learning rate of the tasknet')
    parser.add_argument('--task_hidden_dim', type=int, default=128, choices=[128, 256], help='Hidden dimension of the task head.')
    parser.add_argument('--emb_dim', type=int, default=300,help='dim of Molecule nodes.')
    parser.add_argument('--clip_param', type=float, default=0.2, help='clamp of new_log_prob/old_log_prob.')
    parser.add_argument('--coeff_ent', type=float, default=0.01, help='coeff parameter of entropy loss.')
    parser.add_argument('--gae_lambda', type=float, default=0.95, choices=[0.90, 0.95, 1.00], help='GAE coefficient lambda.')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discounted of future rewards.')
    parser.add_argument('--drop_ratio', type=float, default=0.5, help='Dropout ratio.')
    parser.add_argument('--graph_pooling', type=str, default="mean", help='Graph level pooling (sum, mean, max, set2set, attention).')
    parser.add_argument('--JK', type=str, default="last", help='How the node features across layers are combined. last, sum, max or concat.')
    parser.add_argument('--gnn_layers', type=int, default=5, help='Number of GNN message passing layers.')
    parser.add_argument('--gnn_type', type=str, default='GCN', help='Type of GNN.')
    parser.add_argument('--seed', type=int, nargs='+', default=[1,2,3,4,5],
                    help='List of seeds to run')

    args = parser.parse_args()
    args.gnn_file = os.path.splitext(os.path.basename(args.pretrained_path))[0]
    return args

if __name__ == "__main__":
    args = set_args()
    device = torch.device('cuda:' + args.device if torch.cuda.is_available() else 'cpu')

    best_val_auc, best_test_auc = [], []

    for seed in args.seed:
        seed_val_auc, seed_test_auc, _ = train_rl_gnn(seed, args.dataset, args.pretrained_path, device, args)
        #print(f"Training seed:{seed} | best validation auc: {seed_val_auc:.4f} | best_Test auc: {seed_test_auc:.4f}")
        best_val_auc.append(seed_val_auc)
        best_test_auc.append(seed_test_auc)


    mean_best_val_auc = sum(best_val_auc) / len(best_val_auc)
    mean_best_test_auc = sum(best_test_auc) / len(best_test_auc)
    std_best_val_auc = np.std(best_val_auc, ddof=0)
    std_best_test_auc = np.std(best_test_auc, ddof=0)

    print(f"Training finished!! | mean val_auc: {mean_best_val_auc:.4f} | mean test_auc: {mean_best_test_auc:.4f}")
    print(f"Std val_auc: {std_best_val_auc:.4f} | std test_auc: {std_best_test_auc:.4f}")