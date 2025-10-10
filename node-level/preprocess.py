import os
import numpy as np
import random
import torch
from copy import deepcopy
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, k_hop_subgraph
import torch.nn.functional as F
import torch
from sklearn.decomposition import TruncatedSVD
import random
from torch_geometric.datasets import Planetoid,Amazon,Flickr
import pickle
import argparse 
SVD_DIM=100
svd = TruncatedSVD(n_components=SVD_DIM, random_state=42)


def load_data_train(dataname):
    if dataname in ['PubMed', 'CiteSeer', 'Cora']:
        dataset = Planetoid(root='dataset/Planetoid', name=dataname)#pre_transform=SVDFeatureReduction(svd_dim)
    elif dataname in ['Computers', 'Photo']:
        dataset = Amazon(root='dataset/Amazon', name=dataname)
    elif dataname=='Flickr':
        dataset = Flickr(root='dataset/Flickr')
    else:
        print('error')
    data=dataset[0]
    
    x = torch.from_numpy(svd.fit_transform(data.x.detach()))
    data = Data(x=x, edge_index=data.edge_index,y=data.y)
    num_classes = dataset.num_classes
    print(data,num_classes)  
    return data,num_classes


def node_sample(data, shot_number,num_classes):
   
    labels = data.y.to('cpu')
    train_idx = []
    all_indices = torch.arange(data.num_nodes)
    remaining_indices = all_indices.clone()
    for i in range(num_classes):
        class_indices = all_indices[labels == i]
        class_indices = class_indices[torch.randperm(class_indices.size(0))]
        selected = class_indices[:shot_number]
        train_idx.append(selected)
        remaining_indices = remaining_indices[~torch.isin(remaining_indices, selected)]
    
    train_idx = torch.cat(train_idx)
    train_idx = train_idx[torch.randperm(train_idx.size(0))]
    remaining_indices = remaining_indices[torch.randperm(remaining_indices.size(0))]
    val_idx =remaining_indices[:500]
    test_idx =remaining_indices[500:1000] 
    train_list,val_list,test_list=train_idx.tolist(), val_idx.tolist(), test_idx.tolist()
    return train_list,val_list,test_list


def split_induced_graphs(shot_number,train_list,val_list,test_list,data, dir_path,  smallest_size, largest_size,top_k):
    file_train_path = os.path.join(dir_path, 'induced_train_graph_min'+str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'_shot_'+str(shot_number)+'.pkl')
    file_val_path = os.path.join(dir_path,'induced_val_graph_min'+ str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'_shot_'+str(shot_number)+'.pkl')
    file_test_path = os.path.join(dir_path, 'induced_test_graph_min'+ str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'_shot_'+str(shot_number)+'.pkl')
    all_list=train_list+val_list+test_list
    
    saved_train_graph_list,saved_val_graph_list,saved_test_graph_list=[],[],[]
            
    
    for index in all_list:
        current_label = data.y[index].item()
        current_hop=top_k

        subset, _, _, _ = k_hop_subgraph(node_idx=index, num_hops=current_hop,
                                            edge_index=data.edge_index, relabel_nodes=True)
        subset = subset


        
        while len(subset) < smallest_size and current_hop < 5:
            current_hop += 1
            subset, _, _, _ = k_hop_subgraph(node_idx=index, num_hops=current_hop,
                                                edge_index=data.edge_index)
        
        
        if len(subset) < smallest_size:
            need_node_num = smallest_size - len(subset)  
            pos_nodes = torch.argwhere(data.y == int(current_label))
            pos_nodes = pos_nodes.to('cpu')
            subset = subset.to('cpu')
            candidate_nodes = torch.from_numpy(np.setdiff1d(pos_nodes.numpy(), subset.numpy()))
            candidate_nodes = candidate_nodes[torch.randperm(candidate_nodes.shape[0])][0:need_node_num]
            subset = torch.cat([torch.flatten(subset), torch.flatten(candidate_nodes)])

        if len(subset) > largest_size:
            subset = subset[torch.randperm(subset.shape[0])][0:largest_size - 1]
            subset = torch.unique(torch.cat([torch.LongTensor([index]), torch.flatten(subset)]))

        
        sub_edge_index, _ = subgraph(subset, data.edge_index, relabel_nodes=True)
        sub_edge_index = sub_edge_index

        x = data.x
        x=x[subset]
        node_idx_in_subset = (subset == index).nonzero().item()
        induced_graph = Data(x=x, edge_index=sub_edge_index, y=current_label, graph_idx = index,subgraph_idx=node_idx_in_subset)
        
        if index in train_list:
            saved_train_graph_list.append(deepcopy(induced_graph).to('cpu'))
        elif index in val_list:
            saved_val_graph_list.append(deepcopy(induced_graph).to('cpu'))
        else:
            saved_test_graph_list.append(deepcopy(induced_graph).to('cpu'))
    
            

    
    if not os.path.exists(dir_path):
        os.makedirs(dir_path) 
    with open(file_train_path, 'wb') as f:
        pickle.dump(saved_train_graph_list, f)
        print("induced graph data has been write into " + file_train_path)

    with open(file_val_path, 'wb') as f:
        pickle.dump(saved_val_graph_list, f)
        print("induced graph data has been write into " + file_val_path)
        
    with open(file_test_path, 'wb') as f:
        pickle.dump(saved_test_graph_list, f)
        print("induced graph data has been write into " + file_test_path)
            
    return 

def main():
    args = set_args()
    seed_everything(args.seed)
    
    data,num_classes=load_data_train(args.dataset)
    dir_path='./Prompt-RL3/node_level3/split_datas/'+args.dataset+'/'
    
    train_list,val_list,test_list=node_sample(data,args.shot_number, num_classes=num_classes)
    
    split_induced_graphs(args.shot_number,train_list,val_list,test_list,data,dir_path, args.min_node_num_limit,args.max_node_num_limit,args.top_k)
    


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='Cora')
    parser.add_argument('--top_k', type=int, default=2, help='hop instance of sampling for subgraph')
    parser.add_argument('--shot_number', type=int, default=10, help='Number of samples for each class')
    parser.add_argument('--min_node_num_limit', type=int, default=5, help='the least neighbors in subgraphs')
    parser.add_argument('--max_node_num_limit', type=int, default=200,help='the largest neighbors in subgraphs')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    args = parser.parse_args(args=[
        # '--dataset', 'Cora',  '--top_k', '4', '--shot_number', '10',
        # '--min_node_num_limit', '5', '--max_node_num_limit', '150',

        '--dataset', 'CiteSeer',  '--top_k', '3', '--shot_number', '10',
        '--min_node_num_limit', '20', '--max_node_num_limit', '150',

        # '--dataset', 'PubMed',  '--top_k', '2', '--shot_number', '10',
        # '--min_node_num_limit', '50', '--max_node_num_limit', '300',

        # '--dataset', 'Computers',  '--top_k', '2', '--shot_number', '10',
        # '--min_node_num_limit', '100', '--max_node_num_limit', '1000',

        # '--dataset', 'Photo',  '--top_k', '2', '--shot_number', '10',
        # '--min_node_num_limit', '200', '--max_node_num_limit', '2000',
        

    ])
    return args


if __name__ == "__main__":
    print('PID[{}]'.format(os.getpid()))
    main()