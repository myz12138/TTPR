import random
# from collections import defaultdict
import pickle as pk
from torch_geometric.utils import subgraph, k_hop_subgraph
import torch
import numpy as np
from torch_geometric.transforms import SVDFeatureReduction
from torch_geometric.datasets import Planetoid, Amazon
from torch_geometric.data import Data, Batch
import random
import os
from copy import deepcopy

from torch_geometric.utils import subgraph, k_hop_subgraph
from torch_geometric.data import Data
import numpy as np
import pickle

def graph_split(graph_list, shot_num):
    r"""A data object describing a homogeneous graph.
      The data object can hold node-level, link-level and graph-level attributes.
      In general, :class:`~torch_geometric.data.Data` tries to mimic the
      behavior of a regular :python:`Python` dictionary.
      In addition, it provides useful functionality for analyzing graph
      structures, and provides basic PyTorch tensor functionalities.
      See `here <https://pytorch-geometric.readthedocs.io/en/latest/get_started/
      introduction.html#data-handling-of-graphs>`__ for the accompanying
      tutorial.

      .. code-block:: python

          from torch_geometric.data import Data

          data = Data(x=x, edge_index=edge_index, ...)

          # Add additional arguments to `data`:
          data.train_idx = torch.tensor([...], dtype=torch.long)
          data.test_mask = torch.tensor([...], dtype=torch.bool)

          # Analyzing the graph structure:
          data.num_nodes
          >>> 23

          data.is_directed()
          >>> False

          # PyTorch tensor functionality:
          data = data.pin_memory()
          data = data.to('cuda:0', non_blocking=True)

      Args:
          x (torch.Tensor, optional): Node feature matrix with shape
              :obj:`[num_nodes, num_node_features]`. (default: :obj:`None`)
          edge_index (LongTensor, optional): Graph connectivity in COO format
              with shape :obj:`[2, num_edges]`. (default: :obj:`None`)
          edge_attr (torch.Tensor, optional): Edge feature matrix with shape
              :obj:`[num_edges, num_edge_features]`. (default: :obj:`None`)
          y (torch.Tensor, optional): Graph-level or node-level ground-truth
              labels with arbitrary shape. (default: :obj:`None`)
          pos (torch.Tensor, optional): Node position matrix with shape
              :obj:`[num_nodes, num_dimensions]`. (default: :obj:`None`)
          time (torch.Tensor, optional): The timestamps for each event with shape
              :obj:`[num_edges]` or :obj:`[num_nodes]`. (default: :obj:`None`)
          **kwargs (optional): Additional attributes.
      """

    class_datasets = {}
    for data in graph_list:
        label = data.y
        if label not in class_datasets:
            class_datasets[label] = []
        class_datasets[label].append(data)

    train_data = []
    remaining_data = []
    for label, data_list in class_datasets.items():
        train_data.extend(data_list[:shot_num])
        random.shuffle(train_data)
        remaining_data.extend(data_list[shot_num:])

    # 将剩余的数据 1：9 划分为测试集和验证集
    random.shuffle(remaining_data)
    val_dataset_size = len(remaining_data) // 9
    val_dataset = remaining_data[:val_dataset_size]
    test_dataset = remaining_data[val_dataset_size:]
    return train_data, test_dataset, val_dataset

def induced_graphs(data, smallest_size=10, largest_size=30):

    induced_graph_list = []

    for index in range(data.x.size(0)):
        current_label = data.y[index].item()

        current_hop = 2
        subset, _, _, _ = k_hop_subgraph(node_idx=index, num_hops=current_hop,
                                            edge_index=data.edge_index, relabel_nodes=True)
        
        while len(subset) < smallest_size and current_hop < 5:
            current_hop += 1
            subset, _, _, _ = k_hop_subgraph(node_idx=index, num_hops=current_hop,
                                                edge_index=data.edge_index)
            
        if len(subset) < smallest_size:
            need_node_num = smallest_size - len(subset)
            pos_nodes = torch.argwhere(data.y == int(current_label)) 
            candidate_nodes = torch.from_numpy(np.setdiff1d(pos_nodes.numpy(), subset.numpy()))
            candidate_nodes = candidate_nodes[torch.randperm(candidate_nodes.shape[0])][0:need_node_num]
            subset = torch.cat([torch.flatten(subset), torch.flatten(candidate_nodes)])

        if len(subset) > largest_size:
            subset = subset[torch.randperm(subset.shape[0])][0:largest_size - 1]
            subset = torch.unique(torch.cat([torch.LongTensor([index]), torch.flatten(subset)]))

        sub_edge_index, _ = subgraph(subset, data.edge_index, relabel_nodes=True)

        x = data.x[subset]

        induced_graph = Data(x=x, edge_index=sub_edge_index, y=current_label)
        induced_graph_list.append(induced_graph)
        # print(index)
    return induced_graph_list

def split_induced_graphs(shot_number,train_list,val_list,test_list,data, dir_path, device, smallest_size, largest_size,top_k=2,resplit=True):
    file_train_path = os.path.join(dir_path, str(shot_number)+'induced_train_graph_min'+str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'.pkl')
    file_val_path = os.path.join(dir_path, str(shot_number)+'induced_val_graph_min'+ str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'.pkl')
    file_test_path = os.path.join(dir_path, str(shot_number)+'induced_test_graph_min'+ str(smallest_size) +'_max'+str(largest_size)+'_'+str(top_k)+'.pkl')
    all_list=train_list+val_list+test_list
    
    if resplit:
        induced_graph_list = []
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
                need_node_num = smallest_size - len(subset)   # Test data may leak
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
            #induced_graph_list.append(induced_graph)
            

    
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
            

    print("start  open train file!!!")
    with open(file_train_path, 'rb') as f:
        induced_train_graph_list = pickle.load(f)

    print("start  open val file!!!")
    with open(file_val_path, 'rb') as f:
        induced_val_graph_list = pickle.load(f)

    print("start  open test file!!!")
    with open(file_test_path, 'rb') as f:
        induced_test_graph_list = pickle.load(f)
    
    induced_train_graph_list=[graph.to(device) for graph in induced_train_graph_list]
    induced_val_graph_list=[graph.to(device) for graph in induced_val_graph_list]
    induced_test_graph_list=[graph.to(device) for graph in induced_test_graph_list]

    for i in induced_train_graph_list:
        print(f'train_graph_nodes:{i.x.shape[0]}')
    return induced_train_graph_list,induced_val_graph_list,induced_test_graph_list