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

print(torch.__version__)     
print(torch.version.cuda)  


SVD_DIM=100
svd = TruncatedSVD(n_components=SVD_DIM, random_state=42)
device= torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
def get_data_attribute(dataname):
    if dataname in ['PubMed', 'CiteSeer', 'Cora']:
        dataset = Planetoid(root='dataset/Planetoid', name=dataname)
    elif dataname in ['Computers', 'Photo']:
        dataset = Amazon(root='dataset/Amazon', name=dataname)
    else:
        print('error dataset')
    input_dim =SVD_DIM
    num_classes = dataset.num_classes
    return input_dim,num_classes


def load_graph_loader(dataname,train_data_path,val_data_path,test_data_path,device,train_batch_size,val_batch_size):
    file_train_path= os.path.join('./split_datas/'+dataname+'/',train_data_path)
    file_val_path= os.path.join('./split_datas/'+dataname+'/',val_data_path)
    file_test_path= os.path.join('./split_datas/'+dataname+'/',test_data_path)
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

    # for i in train_graph_list:
    #     print(f'train_graph_nodes:{i.x.shape[0]}')
    
    
    loader_train = DataLoader(train_graph_list, batch_size = train_batch_size, shuffle=True)
    loader_val = DataLoader(val_graph_list, batch_size =val_batch_size, shuffle=False)
    loader_test=DataLoader(test_graph_list, batch_size = val_batch_size, shuffle=False)
    
    return loader_train,loader_val,loader_test


def load_data_pretrain(dataname, device,pretrain_method):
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
    else:
        return 
   


def load_checkpoint(checkpoint_path, device,
                    node_policy, critic, connection_policy, task_layer):

    checkpoint = torch.load(checkpoint_path, map_location=device)

    node_policy.load_state_dict(checkpoint['node_policy'])
    critic.load_state_dict(checkpoint['critic'])
    connection_policy.load_state_dict(checkpoint['connection_policy'])
    task_layer.load_state_dict(checkpoint['task_layer'])

    best_node_count = checkpoint['best_node_count']
    best_node_feature = checkpoint['best_node_feature'].to(device)

    print(f"✅ Finish loading the best models!")

    return best_node_count, best_node_feature


def mkdir(path):
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
        print("create folder {}".format(path))
    else:
        print("folder exists! {}".format(path))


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

