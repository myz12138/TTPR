import os
import numpy as np
import torch
from copy import deepcopy
from torch_geometric.data import Data
from torch_geometric.loader.cluster import ClusterData
import torch
from sklearn.decomposition import TruncatedSVD
from typing import List
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import Planetoid,Amazon,Flickr
from torch_geometric.transforms import SVDFeatureReduction
import pickle
import torch.nn.functional as F
import pandas as pd
print(torch.__version__)     
print(torch.version.cuda)  
seed = 0

SVD_DIM=100
svd = TruncatedSVD(n_components=SVD_DIM, random_state=42)
device= torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
def get_data_attribute(dataname):
    if dataname in ['PubMed', 'CiteSeer', 'Cora']:
        dataset = Planetoid(root='dataset/Planetoid', name=dataname)#pre_transform=SVDFeatureReduction(svd_dim)
    elif dataname in ['Computers', 'Photo']:
        dataset = Amazon(root='dataset/Amazon', name=dataname)
    elif dataname=='Flickr':
        dataset = Flickr(root='dataset/Flickr')
    else:
        print('error')
    input_dim =SVD_DIM
    num_classes = dataset.num_classes
    return input_dim,num_classes


def load_graph_loader(dataname,train_data_path,val_data_path,test_data_path,device,train_batch_size,val_batch_size):
    file_train_path= os.path.join('./Prompt-RL3/node_level3/split_datas/'+dataname+'/',train_data_path)
    file_val_path= os.path.join('./Prompt-RL3/node_level3/split_datas/'+dataname+'/',val_data_path)
    file_test_path= os.path.join('./Prompt-RL3/node_level3/split_datas/'+dataname+'/',test_data_path)
    with open(file_train_path, 'rb') as f:
        train_graph_list = pickle.load(f)

    print("start  open val file!!!")
    with open(file_val_path, 'rb') as f:
        val_graph_list = pickle.load(f)

    print("start  open test file!!!")
    with open(file_test_path, 'rb') as f:
        test_graph_list = pickle.load(f)
    
    train_graph_list=[graph.to(device) for graph in train_graph_list]
    val_graph_list=[graph.to(device) for graph in val_graph_list]
    test_graph_list=[graph.to(device) for graph in test_graph_list]

    for i in train_graph_list:
        print(f'train_graph_nodes:{i.x.shape[0]}')
    
    
    
    loader_train = DataLoader(train_graph_list, batch_size = train_batch_size, shuffle=True)
    loader_val = DataLoader(val_graph_list, batch_size =val_batch_size, shuffle=False)
    loader_test=DataLoader(test_graph_list, batch_size = val_batch_size, shuffle=False)
    
    return loader_train,loader_val,loader_test


def load_data_pretrain(dataname, device,pretrain_method,num_parts=None):
    if dataname in ['PubMed', 'CiteSeer', 'Cora']:
        dataset = Planetoid(root='dataset/Planetoid', name=dataname)
    elif dataname in ['Computers', 'Photo']:
        dataset = Amazon(root='dataset/Amazon', name=dataname)
    elif dataname=='Flickr':
        dataset = Flickr(root='dataset/Flickr')
    else:
        print('error')
    data=dataset[0]
    print(data)
    x = torch.from_numpy(svd.fit_transform(data.x.detach()))
    data = Data(x=x, edge_index=data.edge_index,y=data.y)
    input_dim = data.x.shape[1]
    output_dim = dataset.num_classes

    print(data,output_dim)

    if pretrain_method in ['GPPT','Gprompt']:        
        return data,input_dim,output_dim
    elif pretrain_method in ['GraphCL','SimGRACE']:
        # import copy
        # data_copy = copy.deepcopy(data) 
        graph_list = list(ClusterData(data=data, num_parts=num_parts, save_dir='./Prompt-RL3/node_level3/pre_trained_gnn/{}/'.format(dataname)))
        graph_list = [graph.to(device) for graph in graph_list]  
        print(f'Num of graph data for pre_train!!!:{len(graph_list)}')
        return graph_list,input_dim,output_dim
    else:
        print('error pretrain method!!')


def load_checkpoint(checkpoint_path, device,
                    node_policy, critic, connection_policy, task_layer):
    """
    加载训练好的模型以及对应的最佳提示节点设置
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    node_policy.load_state_dict(checkpoint['node_policy'])
    critic.load_state_dict(checkpoint['critic'])
    connection_policy.load_state_dict(checkpoint['connection_policy'])
    task_layer.load_state_dict(checkpoint['task_layer'])

    best_node_count = checkpoint['best_node_count']
    best_node_feature = checkpoint['best_node_feature'].to(device)

    print(f"✅ 模型和最佳提示信息已加载: 节点数={best_node_count}")

    return best_node_count, best_node_feature


def mkdir(path):
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
        print("create folder {}".format(path))
    else:
        print("folder exists! {}".format(path))

# #[Question]
# #used in pre-train.py
def gen_ran_output(data, model):
    vice_model = deepcopy(model)
    for (vice_name, vice_model_param), (name, param) in zip(vice_model.named_parameters(), model.named_parameters()):
        if vice_name.split('.')[0] == 'projection_head':
            vice_model_param.data = param.data
        else:
            vice_model_param.data = param.data + 0.1 * torch.normal(0, torch.ones_like(param.data) * param.data.std())
    z2 = vice_model.forward_cl(data.x, data.edge_index, data.batch)

    return z2
    
def load_partitions(load_dir: str) -> List[Data]:
    """
    加载分区结果
    
    参数:
        load_dir: 加载目录路径
        
    返回:
        分区列表
    """
    partitions = []
    partition = torch.load(f"{load_dir}/metis.pt",weights_only=False)
    partitions.append(partition)
    return partitions

def graph_views(data, aug='random', aug_ratio=0.1):
    if aug == 'dropN':
        data = drop_nodes(data, aug_ratio)

    elif aug == 'permE':
        data = permute_edges(data, aug_ratio)
    elif aug == 'maskN':
        data = mask_nodes(data, aug_ratio)
    elif aug == 'random':
        n = np.random.randint(2)
        if n == 0:
            data = drop_nodes(data, aug_ratio)
        elif n ==1:
            data = permute_edges(data, aug_ratio)
        else:
            print('augmentation error')
            assert False
    return data

def drop_nodes(data, aug_ratio):
    node_num = len(data.x)
    _, edge_num = data.edge_index.size()
    drop_num = int(node_num * aug_ratio)

    idx_perm = np.random.permutation(node_num)

    idx_drop = idx_perm[:drop_num]
    idx_nondrop = idx_perm[drop_num:]
    idx_nondrop.sort()
    idx_dict = {idx_nondrop[n]: n for n in list(range(idx_nondrop.shape[0]))}
    
    edge_index = data.edge_index.cpu().numpy()

    edge_index = [[idx_dict[edge_index[0, n]], idx_dict[edge_index[1,n]]] for n in range(edge_num) if
                  (not edge_index[0, n] in idx_drop) and (not edge_index[1,n] in idx_drop)]
    try:
        data.edge_index = torch.tensor(edge_index).transpose_(0,1).to(device)
        data.x = data.x[idx_nondrop]
    except:
        data = data
    return data

def permute_edges(data, aug_ratio):
    """
    only change edge_index, all the other keys unchanges and consistent
    """
    node_num = len(data.x)
    _, edge_num = data.edge_index.size()
    permute_num = int(edge_num * aug_ratio)
    edge_index = data.edge_index.cpu().numpy()

    idx_delete = np.random.choice(edge_num, (edge_num - permute_num), replace=False)
    data.edge_index = data.edge_index[:, idx_delete]

    return data

def mask_nodes(data, aug_ratio):
    node_num, feat_dim = data.x.size()
    mask_num = int(node_num * aug_ratio)
    token = data.x.mean(dim=0)
    idx_mask = np.random.choice(node_num, mask_num, replace=False)
    data.x[idx_mask] = token.clone().detach()

    return data

def act(x=None, act_type='leakyrelu'):
    if act_type == 'leakyrelu':
        if x is None:
            return torch.nn.LeakyReLU()
        else:
            return F.leaky_relu(x)
    elif act_type == 'tanh':
        if x is None:
            return torch.nn.Tanh()
        else:
            return torch.tanh(x)

# def load_graph_list(dataname,shot_number,device,train_batch_size,val_batch_size,svd_dim,sample_d,sample_u,top_k):
#     data,input_dim,num_classes=load_data_train(dataname,svd_dim)
#     dir_path='./Prompt-RL3/split_datas/'+dataname+'/'
    
#     train_list,val_list,test_list=node_sample(data, shot_number, num_classes=num_classes,val_max_num=100,val_ratio=0.2)
    
#     train_graph_list,val_graph_list,test_graph_list=split_induced_graphs(shot_number,train_list,val_list,test_list,data,dir_path, device, sample_d,sample_u,top_k,resplit=True)
#     # node_num=[]
#     # for graph in induced_graph_list:
#     #     node_num.append(graph.x.shape[0])

    
    
#     loader_train = DataLoader(train_graph_list, batch_size = train_batch_size, shuffle=True)
#     loader_val = DataLoader(val_graph_list, batch_size =val_batch_size, shuffle=False)
#     loader_test=DataLoader(test_graph_list, batch_size = val_batch_size, shuffle=False)
    
#     return loader_train,loader_val,loader_test,input_dim,num_classes



# def load_data_train(dataname):
#     if dataname in ['PubMed', 'CiteSeer', 'Cora']:
#         dataset = Planetoid(root='dataset/Planetoid', name=dataname)#pre_transform=SVDFeatureReduction(svd_dim)
#     elif dataname in ['Computers', 'Photo']:
#         dataset = Amazon(root='dataset/Amazon', name=dataname)
#     elif dataname=='Flickr':
#         dataset = Flickr(root='dataset/Flickr')
#     else:
#         print('error')
#     data=dataset[0]
    
#     x = torch.from_numpy(svd.fit_transform(data.x.detach()))
#     data = Data(x=x, edge_index=data.edge_index,y=data.y)
#     input_dim = data.x.shape[1]
#     num_classes = dataset.num_classes
#     print(data,num_classes)  
#     return data,input_dim,num_classes
    





# # used in prompt.py


# def __seeds_list__(nodes):
#     split_size = max(5, int(nodes.shape[0] / 400))
#     seeds_list = list(torch.split(nodes, split_size))
#     if len(seeds_list) < 400:
#         print('len(seeds_list): {} < 400, start overlapped split'.format(len(seeds_list)))
#         seeds_list = []
#         while len(seeds_list) < 400:
#             split_size = random.randint(3, 5)
#             seeds_list_1 = torch.split(nodes, split_size)
#             seeds_list = seeds_list + list(seeds_list_1)
#             nodes = nodes[torch.randperm(nodes.shape[0])]
#     shuffle(seeds_list)
#     seeds_list = seeds_list[0:400]

#     return seeds_list

# def __dname__(p, task_id):
#     if p == 0:
#         dname = 'task{}.meta.train.support'.format(task_id)
#     elif p == 1:
#         dname = 'task{}.meta.train.query'.format(task_id)
#     elif p == 2:
#         dname = 'task{}.meta.test.support'.format(task_id)
#     elif p == 3:
#         dname = 'task{}.meta.test.query'.format(task_id)
#     else:
#         raise KeyError
    
#     return dname

# def __pos_neg_nodes__(labeled_nodes, node_labels, i:int):
#     pos_nodes = labeled_nodes[node_labels[:, i] == 1]
#     pos_nodes = pos_nodes[torch.randperm(pos_nodes.shape[0])]
#     neg_nodes = labeled_nodes[node_labels[:, i] == 0]
#     neg_nodes = neg_nodes[torch.randperm(neg_nodes.shape[0])]
#     return pos_nodes, neg_nodes

# def __induced_graph_list_for_graphs__(seeds_list, label, p, num_nodes, potential_nodes, ori_x, same_label_edge_index,
#                                       smallest_size, largest_size):
#     seeds_part_list = seeds_list[p * 100:(p + 1) * 100]
#     induced_graph_list = []
#     for seeds in seeds_part_list:

#         subset, _, _, _ = k_hop_subgraph(node_idx=torch.flatten(seeds), num_hops=1, num_nodes=num_nodes,
#                                          edge_index=same_label_edge_index, relabel_nodes=True)
#         temp_hop = 1
#         while len(subset) < smallest_size and temp_hop < 5:
#             temp_hop = temp_hop + 1
#             subset, _, _, _ = k_hop_subgraph(node_idx=torch.flatten(seeds), num_hops = temp_hop, num_nodes=num_nodes,
#                                             edge_index=same_label_edge_index, relabel_nodes = True)
            
#         if len(subset) < smallest_size:
#             need_node_num = smallest_size - len(subset)
#             candidate_nodes = torch.from_numpy(np.setdiff1d(potential_nodes.numpy(), subset.numpy()))

#             candidate_nodes = candidate_nodes[torch.randperm(candidate_nodes.shape[0])][0:need_node_num]

#             subset = torch.cat([torch.flatten(subset), torch.flatten(candidate_nodes)])

#         if len(subset) > largest_size:
#             # directly downsample?
#             subset = subset[torch.randperm(subset.shape[0])][0:largest_size - len(seeds)]
#             subset = torch.unique(torch.cat([torch.flatten(seeds), subset]))

#         sub_edge_index, _ = subgraph(subset, same_label_edge_index, num_nodes=num_nodes, relabel_nodes=True)

#         x = ori_x[subset]
#         graph = Data(x=x, edge_index=sub_edge_index, y=label)
#         induced_graph_list.append(graph)
    
#     return induced_graph_list

