
import torch
from torch_geometric.nn import GCNConv, global_mean_pool, GATConv, TransformerConv
from torch_geometric.data import Batch, Data
from utils import act
import torch.nn.functional as F
class GNN(torch.nn.Module):
    def __init__(self, input_dim, hid_dim, out_dim=None, gcn_layer_num=2, drop_ratio=0.5,pool=None, gnn_type='GCN',device=None):
        super().__init__()
        self.input_dim=input_dim
        self.hid_dim=hid_dim
        self.out_dim=out_dim
        self.drop_ratio=drop_ratio
        if gnn_type == 'GCN':
            GraphConv = GCNConv
        elif gnn_type == 'GAT':
            GraphConv = GATConv
        elif gnn_type == 'TransformerConv':
            GraphConv = TransformerConv
        else:
            raise KeyError('gnn_type can be only GAT, GCN and TransformerConv')
        
        self.gnn_type = gnn_type
        if hid_dim is None:
            hid_dim = int(0.618 * input_dim) #2333 golden cut 
        if out_dim is None:
            out_dim = hid_dim
        if gcn_layer_num < 2:
            raise ValueError('GNN layer_num should >=2 but you set {}'.format(gcn_layer_num))
        elif gcn_layer_num == 2:
            self.conv_layers = torch.nn.ModuleList([GraphConv(input_dim, out_dim).to(device), GraphConv(hid_dim, out_dim).to(device)])
        else:
            layers = [GraphConv(input_dim, hid_dim).to(device)]
            for i in range(gcn_layer_num - 2):
                layers.append(GraphConv(hid_dim, hid_dim).to(device))
            layers.append(GraphConv(hid_dim, out_dim).to(device))
            self.conv_layers = torch.nn.ModuleList(layers)
        
        if pool is None:
            self.pool = global_mean_pool
        else:
            self.pool = pool
    
    def forward(self, x, edge_index, batch=None):
        x=x.float()
        for conv in self.conv_layers[0: -1]:
            #[Question]
            x = conv(x, edge_index)
            x = act(x)
            x = F.dropout(x,training=self.training)
        
        node_emb = self.conv_layers[-1](x, edge_index)
        if batch==None:
            return node_emb
        else:
            graph_emb = self.pool(node_emb, batch.long())
            batch_counts = torch.bincount(batch.long())
            node_embs_list = torch.split(node_emb, batch_counts.tolist(), dim=0)
            return node_embs_list,graph_emb
    
    def pool(self, x, batch):
        """图级池化"""
        return self.pool(x, batch)
    
    def save(self, path):
        torch.save(self.state_dict(), path)
    
    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device))


