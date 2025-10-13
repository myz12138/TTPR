
import torch
import torch
from sklearn.decomposition import TruncatedSVD
from torch_geometric.loader import DataLoader
from splitters import scaffold_split_fewshot
from loader import MoleculeDataset
import pandas as pd
from sklearn.metrics import roc_auc_score
print(torch.__version__)     
print(torch.version.cuda)     

SVD_DIM=100
svd = TruncatedSVD(n_components=SVD_DIM, random_state=42)

def data_preprocess(args):
    if args.dataset == "tox21":
        max_node_num = 132
        num_tasks = 12
    elif args.dataset == "hiv":
        max_node_num = 222
        num_tasks = 1
    elif args.dataset == "pcba":
        num_tasks = 128
    elif args.dataset == "muv":
        num_tasks = 17
        max_node_num = 46
    elif args.dataset == "bace":
        max_node_num = 97
        num_tasks = 1
    elif args.dataset == "bbbp":
        max_node_num = 132
        num_tasks = 1
    elif args.dataset == "toxcast":
        num_tasks = 617
        max_node_num = 124
    elif args.dataset == "sider":
        num_tasks = 27
        max_node_num = 492
    elif args.dataset == "clintox":
        max_node_num = 136
        num_tasks = 2
    else:
        raise ValueError("Invalid dataset name.")

    dataset = MoleculeDataset(args.dir_path+'/' + args.dataset, dataset=args.dataset)
    print("{} | {}-shots |  dataseed:{} | runseed:{} | device:{}".format(
          args.dataset, args.shot_number,  args.dataseed, args.seed, args.device))
    smiles_list = pd.read_csv(args.dir_path+'/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
    train_dataset, val_dataset, test_dataset = scaffold_split_fewshot(dataset, smiles_list, null_value=0, number_train=args.shot_number, 
                                                                        frac_valid=0.1, frac_test=0.1, seed=args.seed)

    print("TRAIN #-1: {}  #1: {}  #-1/#1: {:.4f}".format((torch.cat([data.y for data in train_dataset])==-1).sum(),
                                                         (torch.cat([data.y for data in train_dataset])==1).sum(),
                                                         (torch.cat([data.y for data in train_dataset])==-1).sum()/(torch.cat([data.y for data in train_dataset])==1).sum()))
    print("VAL   #-1: {}  #1: {}  #-1/#1: {:.4f}".format((torch.cat([data.y for data in val_dataset])==-1).sum(),
                                                        (torch.cat([data.y for data in val_dataset])==1).sum(),
                                                        (torch.cat([data.y for data in val_dataset])==-1).sum()/(torch.cat([data.y for data in val_dataset])==1).sum()))
    print("TEST  #-1: {}  #1: {}  #-1/#1: {:.4f}".format((torch.cat([data.y for data in test_dataset])==-1).sum(),
                                                        (torch.cat([data.y for data in test_dataset])==1).sum(),
                                                        (torch.cat([data.y for data in test_dataset])==-1).sum()/(torch.cat([data.y for data in test_dataset])==1).sum()))
    
    all_y = torch.cat([d.y for d in train_dataset]).view(len(train_dataset),-1)
    label_dist_list = []
    for task_id in range(num_tasks):
        task_y = all_y[:, task_id]
        label_dist_list.append(( (task_y==-1).sum().item(), (task_y==1).sum().item(), (task_y==0).sum().item() ))
    all_label_ratio_list = [ldl[0]/ldl[1] if ldl[0]*ldl[1] != 0 else None for ldl in label_dist_list]
    valid_label_ratio_list = []
    for alr in all_label_ratio_list:
        if alr is not None:
            valid_label_ratio_list.append(alr)
    mean_label_ratio = sum(valid_label_ratio_list) / len(valid_label_ratio_list) if len(valid_label_ratio_list) else float("inf")
    print("Train Valid Task Ratio: {:.4f} ({}/{})".format(len(valid_label_ratio_list)/num_tasks, len(valid_label_ratio_list), num_tasks))
    print("Train Mean Imbalance Ratio(#-1/#1): {:.4f}".format(mean_label_ratio))
    print("Dataset: {} | Train: {}  Val: {}  Test: {}".format(len(dataset), len(train_dataset), len(val_dataset), len(test_dataset)))
    train_nodes = torch.tensor([d.num_nodes for d in train_dataset]).float()
    val_nodes = torch.tensor([d.num_nodes for d in val_dataset]).float()
    test_nodes = torch.tensor([d.num_nodes for d in test_dataset]).float()
    print("Min Max Mean Median # nodes: {:.0f} {:.0f} {:.2f} {:.2f} | {:.0f} {:.0f} {:.2f} {:.2f} | {:.0f} {:.0f} {:.2f} {:.2f}".format(
        train_nodes.min(), train_nodes.max(), train_nodes.mean(), train_nodes.median(),
        val_nodes.min(), val_nodes.max(), val_nodes.mean(), val_nodes.median(),
        test_nodes.min(), test_nodes.max(), test_nodes.mean(), test_nodes.median()))

    val_dataset = sorted(val_dataset, key=lambda data: data.num_nodes)
    val_loader = DataLoader(val_dataset, batch_size=args.val_loader_size, shuffle=False)
    test_dataset = sorted(test_dataset, key=lambda data: data.num_nodes)
    test_loader = DataLoader(test_dataset, batch_size=args.val_loader_size, shuffle=False)
    
    max_node_num = max([train_nodes.max(), val_nodes.max(), test_nodes.max()]).long().item()
    return train_dataset, val_loader, test_loader, max_node_num, num_tasks


def train_loaders_process(args, train_dataset: MoleculeDataset, overlap_ratio=0.2):
    train_dataset = train_dataset.shuffle()
    batch_size = args.train_loader_size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    return train_loader


def compute_auc(score, y, info="", first=False):
    if score.size(0) == 0:
        return -1
     
    auc_list = []
    for i in range(y.shape[1]):
        is_valid = y[:, i]**2 > 0
        label = ((y[is_valid, i] + 1) / 2).long()
        if torch.sum(label==0) > 0 and torch.sum(label==1) > 0:
            auc_list.append(roc_auc_score(label, score[is_valid, i]))
        else:
            pass
    
    if info == "Total_AUC" and len(auc_list) < y.shape[1] and first:
        print("\tSome targets are missing! Missing ratio:{:.6f}".format(1 - float(len(auc_list))/y.shape[1]))

    return sum(auc_list)/len(auc_list) * 100 if len(auc_list)>0 else -1

