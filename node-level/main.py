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
from torch_geometric.data import Batch
from sklearn.metrics import f1_score,roc_auc_score
import argparse
import random
from datetime import timedelta
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def train_rl_gnn(dataname, pre_train_path, device, args):
    
    input_dim,num_tasks=get_data_attribute(dataname)
    train_loader, val_loader, test_loader = load_graph_loader(dataname,args.train_data_path,args.val_data_path,args.test_data_path,device,args.train_batch_size,args.val_batch_size) 
    gnn = GNN(input_dim=input_dim, hid_dim=args.gnn_hidden_dim, 
              out_dim=args.gnn_hidden_dim, 
              gcn_layer_num=args.gnn_layers, 
              gnn_type=args.gnn_type,
              drop_ratio=args.drop_ratio,
              device=device)
    gnn.load_state_dict(torch.load(pre_train_path, map_location=device), strict=False)
    gnn.eval()
    
    env = GraphPromptEnv(gnn, train_loader, val_loader, test_loader,
                        args.max_prompt_nodes, num_tasks, device)
    
    connection_policy = GraphRelationalPolicy(
        node_dim=input_dim,
        device=device,
    ).to(device)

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
    
    agent = MultiStageAgent(
        node_policy=node_policy, 
        critic=critic,
        connection_policy=connection_policy,
        task_layer=task_layer, 
        env=env, 
        device=device,
        graph_state=args.graph_state,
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
        best_node_count, best_node_feature = load_checkpoint(
                "./logs/model/{}/{}_best_model_{}_shot_{}.pt".format(args.dataname,args.dataname,args.pretrained_method,args.shot_number),  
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
    
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"./logs/model/{dataname}/{dataname}_{timestamp}"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)
        torch.autograd.set_detect_anomaly(True)
    
        print(f'start training!!!!!!!!!')
        best_val_acc, best_test_acc,best_val_f1,best_test_f1 = 0, 0, 0, 0
        
        env.current_prompt_nodes = (env.max_prompt_nodes + 1) // 2

        env.current_prompt_features = torch.randn((env.current_prompt_nodes, 
                                                env.gnn.input_dim), 
                                                device=device, requires_grad=False)
    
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
            
           
            best_node_count,best_node_feature,nodes=agent.update_task(args.inppo_incremental_steps, full_batch, train=False)
           

            
            train_acc ,train_f1= evaluate(args,env, agent, train_loader,connection_policy, best_node_count,best_node_feature)
            val_acc,val_f1 = evaluate(args,env, agent, val_loader,connection_policy,best_node_count,best_node_feature)
            test_acc,test_f1 = evaluate(args,env, agent, test_loader,connection_policy,best_node_count,best_node_feature)
            print(f'-----------------------------------------------------------------------------------------------------')
            print(f'Epoch:{epoch} | train_acc:{train_acc} | val_acc:{val_acc} | test_acc:{test_acc} ')
            print(f'-----------------------------------------------------------------------------------------------------')
            
            print(f'Epoch:{epoch} | train_f1:{train_f1} |  val_f1:{val_f1} |  test_f1:{test_f1}')
            print(f'-----------------------------------------------------------------------------------------------------')
            writer.add_scalar('stage2/train_acc', train_acc, epoch)
            writer.add_scalar('stage2/train_f1', train_f1, epoch)
            writer.add_scalar('stage2/val_acc', val_acc, epoch)
            writer.add_scalar('stage2/val_f1', val_f1, epoch)
            writer.add_scalar('stage2/test_acc', test_acc, epoch)
            writer.add_scalar('stage2/test_f1', test_f1, epoch)
            
            env.current_prompt_nodes, env.current_prompt_features = node_count, prompt_features
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                best_val_f1 = val_f1
                best_test_f1 = test_f1

                torch.save({
                    'node_policy': node_policy.state_dict(),
                    'critic': critic.state_dict(),
                    'connection_policy': connection_policy.state_dict(),
                    'task_layer': task_layer.state_dict(),
                    'best_node_count': best_node_count,
                    'best_node_feature': best_node_feature.cpu()  
                }, f"./logs/model/{args.dataname}/{args.dataname}_best_model_{args.pretrained_method}_shot_{args.shot_number}.pt")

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
            state,_,_ = env.reset_with_connection_policy(connection_policy, graph_batch,deterministic=False)

            if args.graph_state:
                graph_embs=state['graph_embs']
                logits = agent.task_layer(graph_embs)
            else:
                central_nodes=[graph_batch[i].subgraph_idx.item() for i in range(graph_batch.num_graphs)]
                central_node_embs=[state['new_node_embs'][i][central_nodes[i]] for i in range(graph_batch.num_graphs) ]
                central_node_embs=torch.stack(central_node_embs)
                logits =agent.task_layer(central_node_embs)
            
            labels = torch.cat([g.y for g in graph_batch.to_data_list()])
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
    parser.add_argument('--dataname', type=str, default='Photo')
    parser.add_argument('--checkpoint_eval', type=bool, default=False,help='whether load checkpoint or retrain')
    parser.add_argument('--train_data_path', type=str, default='induced_train_graph_min200_max2000_2_shot_10.pkl')   
    parser.add_argument('--val_data_path', type=str, default='induced_val_graph_min200_max2000_2_shot_10.pkl')  
    parser.add_argument('--test_data_path', type=str, default='induced_test_graph_min200_max2000_2_shot_10.pkl')   
    parser.add_argument('--device', type=str, default='1', help='Which gpu to use if any.')
    parser.add_argument('--pretrained_path', type=str, default=".Photo/Gprompt_Photo_GIN2_svd100_hid128(lr0.005_0_e100).pth" , help='name of pretrain_gnn_file.')
    parser.add_argument('--pretrained_method', type=str, default='Gprompt', help='name of pretrain method.')
    parser.add_argument('--shot_number', type=int, default=10,help='Number of shot for each class')
    parser.add_argument('--max_prompt_nodes', type=int, default=5, choices=[3, 5, 7, 9, 11],help='Max prompt node count.')
    parser.add_argument('--graph_state', type=bool, default=True,help='whether use subgraph embs as state.')
    parser.add_argument('--num_epochs', type=int, default=50,help='Number of training epochs.')
    parser.add_argument('--crpo_samples_size', type=int, default=64, choices=[2, 4, 8, 16, 32, 64],help='Number of connection patterns K sampled per input.')
    parser.add_argument('--crpo_group_size', type=int, default=10, choices=[5, 10, 15, 20],help='Minibatch size for CRPO updates.')
    parser.add_argument('--inppo_incremental_steps', type=int, default=20, choices=[5, 10, 15, 20, 25, 30],help='Number of node-policy rollout steps L.')
    parser.add_argument('--inppo_trajectory_length', type=int, default=20, choices=[5, 10, 15, 20],help='Minibatch size for INPPO updates.')
    parser.add_argument('--train_batch_size', type=int, default=16,help='training batch size.')
    parser.add_argument('--val_batch_size', type=int, default=100, help='Validation and testing batch size.')
    parser.add_argument('--inppo_policy_lr', type=float, default=5e-3, help='Learning rate of the policy Πn and Πn update by inppo.')
    parser.add_argument('--inppo_value_lr', type=float, default=5e-3, help='Learning rate of the value function (critic) update by inppo.')
    parser.add_argument('--crpo_policy_e_lr', type=float, default=5e-3, help='Learning rate of the policy Πe update by crpo.')
    parser.add_argument('--task_lr', type=float, default=1e-2, help='Learning rate of the tasknet')
    parser.add_argument('--clip_param', type=float, default=0.2, help='clamp of new_log_prob/old_log_prob.')
    parser.add_argument('--coeff_ent', type=float, default=0.01, help='coeff parameter of entropy loss.')
    parser.add_argument('--gae_lambda', type=float, default=0.95, choices=[0.90, 0.95, 1.00], help='GAE coefficient lambda.')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discounted of future rewards.')
    parser.add_argument('--task_hidden_dim', type=int, default=128,help='dim of hidden layers of the tasknet.')
    parser.add_argument('--gnn_hidden_dim', type=int, default=128,help='dim of hidden layers of the gnn.')
    parser.add_argument('--drop_ratio', type=float, default=0.5, help='Dropout ratio.')
    parser.add_argument('--graph_pooling', type=str, default="mean", help='Graph level pooling (sum, mean, max, set2set, attention).')
    parser.add_argument('--JK', type=str, default="last", help='How the node features across layers are combined. last, sum, max or concat.')
    parser.add_argument('--gnn_layers', type=int, default=2, help='Number of GNN message passing layers.')
    parser.add_argument('--gnn_type', type=str, default='GCN', help='Type of GNN.')
    parser.add_argument('--seed', type=int, nargs='+', default=[1,2,3,4,5],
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
        #print(f"Training seed:{seed} | best validation acc: {seed_val_acc:.4f} | best_Test acc: {seed_test_acc:.4f} | best_Val f1:{seed_val_f1:.4f} | best_Test f1:{seed_test_f1:.4f}")
        best_val_acc.append(seed_val_acc)
        best_val_f1.append(seed_val_f1)
        best_test_acc.append(seed_test_acc)
        best_test_f1.append(seed_test_f1)
    
    mean_best_val_acc,mean_best_val_f1,mean_best_test_acc,mean_best_test_f1=sum(best_val_acc)/len(best_val_acc),sum(best_val_f1)/len(best_val_f1),sum(best_test_acc)/len(best_test_acc),sum(best_test_f1)/len(best_test_f1)
    std_best_val_acc = np.std(best_val_acc, ddof=0)
    std_best_val_f1 = np.std(best_val_f1, ddof=0)
    std_best_test_acc = np.std(best_test_acc, ddof=0)
    std_best_test_f1 = np.std(best_test_f1, ddof=0)
    print(f"Training finished!! | best validation acc: {mean_best_val_acc:.4f}| best_Test acc: {mean_best_test_acc:.4f} | best_Val f1:{mean_best_val_f1:.4f} | best_Test f1:{mean_best_test_f1:.4f} ")
    print(f"Training finished!! | std validation acc: {std_best_val_acc:.4f}| best_Test acc: {std_best_test_acc:.4f} | best_Val f1:{std_best_val_f1:.4f} | best_Test f1:{std_best_test_f1:.4f} ")
