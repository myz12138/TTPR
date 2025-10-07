import torch
import torch.optim as optim
from torch.autograd import Variable 
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from random import shuffle
import random
from utils import gen_ran_output, load_data_pretrain, mkdir, graph_views
import torch.nn.functional as F
import torch
from gnn_wrapper import GNN


class GraphCL(torch.nn.Module):
    def __init__(self, gnn, hid_dim=16):
        super(GraphCL, self).__init__()
        self.gnn = gnn
        self.projection_head = torch.nn.Sequential(torch.nn.Linear(hid_dim, hid_dim),
                                                   torch.nn.ReLU(inplace=True),
                                                   torch.nn.Linear(hid_dim, hid_dim))
    
    def forward_cl(self, x, edge_index, batch):
        _,x = self.gnn(x, edge_index, batch)
        x = self.projection_head(x)
        return x
    
    def loss_cl(self, x1, x2):
        T = 0.1
        batch_size, _ =x1.size()
        x1_abs = x1.norm(dim=1)
        x2_abs = x2.norm(dim=1)
        sim_matrix = torch.einsum('ik, jk->ij', x1, x2) / torch.einsum('i, j->ij', x1_abs, x2_abs)
        sim_matrix = torch.exp(sim_matrix / T)
        pos_sim = sim_matrix[range(batch_size), range(batch_size)]
        loss = pos_sim / ((sim_matrix.sum(dim=1) - pos_sim) + 1e-4)
        loss = - torch.log(loss).mean()+10
        return loss

class PreTrain(torch.nn.Module):
    def __init__(self, device,pretext="GraphCL", gnn_type='TransformerConv',
                 input_dim=None, hid_dim=None, gln=2):
        super(PreTrain, self).__init__()
        self.device=device
        self.pretext = pretext
        self.gnn_type = gnn_type
        self.input_dim=input_dim
        self.hid_dim=hid_dim
        self.gnn = GNN(input_dim = input_dim, hid_dim = hid_dim, gcn_layer_num=gln, pool=None,
                       gnn_type = gnn_type)
        
        if pretext in ['GraphCL', 'SimGRACE']:
            self.model = GraphCL(self.gnn, hid_dim = hid_dim).to(device)
        else:
            raise ValueError("pretext should be GraphCL, SimGRACE")
    
    def get_loader(self, graph_list, batch_size,
                   aug1=None, aug2=None, aug_ratio = None, pretext="GraphCL"):
        if len(graph_list) % batch_size == 1:
            raise KeyError("batch_size {} makes the last batch only contain 1 graph, \n which will trigger a zero bug in GraphCL!")
        
        if pretext == 'GraphCL':
            shuffle(graph_list)
            if aug1 is None:
                aug1 = random.sample(['dropN', 'permE', 'maskN'], k=1)
            if aug2 is None:
                aug2 = random.sample(['dropN', 'permE', 'maskN'], k=1)
            if aug_ratio is None:
                aug_ratio = random.randint(1,3) * 1.0 / 10 #0.1 0.2 0.3

            print("===graph views: {} and {} with aug_ratio: {}".format(aug1, aug2, aug_ratio))

            view_list_1 = []
            view_list_2 = []
            for g in graph_list:
                view_g = graph_views(data=g, aug=aug1, aug_ratio=aug_ratio)
                view_g = Data(x=view_g.x, edge_index=view_g.edge_index)
                view_list_1.append(view_g)
                view_g = graph_views(data=g, aug=aug2, aug_ratio=aug_ratio)
                view_g = Data(x=view_g.x, edge_index=view_g.edge_index)
                view_list_2.append(view_g)
            
            loader1 = DataLoader(view_list_1, batch_size = batch_size, shuffle=False) #must set shuffle =False [Question]
            loader2 = DataLoader(view_list_2, batch_size=batch_size, shuffle=False) #mush shuffle = False
            return loader1, loader2
        elif pretext == 'SimGRACE':
            loader = DataLoader(graph_list, batch_size= batch_size, shuffle=False)
            return loader, None # if pretext ==SimGRACE, loader2 is None [Question] what is the simGRACE
        else:
            raise ValueError("pretext should be GraphCL, SimGRACE")
        
    def train_simgrace(self, model, loader, optimizer):
        model.train()
        train_loss_accum = 0
        total_step = 0 
        for step, data in enumerate(loader):
            optimizer.zero_grad()
            x2 = gen_ran_output(data, model)
            x1 = model.forward_cl(data.x, data.edge_index, data.batch)
            x2 = Variable(x2.detach().data, requires_grad = False)
            loss = model.loss_cl(x1, x2)
            loss.backward()
            optimizer.step()
            train_loss_accum += float(loss.detach().cpu().item())
            total_step = total_step +1 
        return train_loss_accum  / total_step
    
    def train_graphcl(self, model, loader1, loader2, optimizer):
        model.train()
        train_loss_accum = 0
        total_step = 0
        for step, batch in enumerate(zip(loader1, loader2)):
            batch1, batch2 = batch
            optimizer.zero_grad()
            x1 = model.forward_cl(batch1.x, batch1.edge_index, batch1.batch)
            x2 = model.forward_cl(batch2.x, batch2.edge_index, batch2.batch)
            loss = model.loss_cl(x1, x2)
            
            print(f'step:{step},loss:{loss}')
            loss.backward()
            optimizer.step()
            train_loss_accum += float(loss.detach().cpu().item())
            total_step = total_step + 1 
        return train_loss_accum / total_step
    
    def train(self, dataname, graph_list, batch_size = 10, aug1='dropN', aug2="permE", aug_ratio=None, lr=0.01,
              decay=0.0001, epochs=10):
        
        print('start training {} | {} | {}...'.format(dataname,self.pretext, gnn_type))
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay = decay)
        train_loss_min = 1000000
        loader1, loader2 = self.get_loader(graph_list, batch_size, aug1=aug1, aug2=aug2,
                                           pretext=self.pretext)
        for epoch in range(1, epochs + 1):
            
            if self.pretext == 'GraphCL':
                train_loss = self.train_graphcl(self.model, loader1, loader2, optimizer)
            elif self.pretext == 'SimGRACE':
                train_loss = self.train_simgrace(self.model, loader1, optimizer)
            else:
                raise ValueError("pretext should be GraphCL, SimGRACE")
            
            print("***epoch: {}/{} | train_loss: {:.8}".format(epoch, epochs, train_loss))

            if train_loss_min > train_loss:
                train_loss_min = train_loss
                self.model.cpu()
                torch.save(self.model.gnn.state_dict(),
                        "./Prompt-RL3/node_level3/pre_trained_gnn/{}/{}_{}_{}_svd{}_hid{}.pth".format(dataname,dataname, self.pretext, self.gnn_type,self.input_dim,self.hid_dim))
                print("+++model saved ! {}.{}.{}.pth".format(dataname, self.pretext, self.gnn_type))
                self.model.to(device)
if __name__ =='__main__':
    dataname = 'Photo'#Cora,CiteSeer,PubMed,Computers,Photo
    mkdir('./Prompt-RL3/node_level3/pre_trained_gnn/'+dataname+'/')
    device= torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    pretrain_method = 'SimGRACE' #SimGRACEGraphCL
    hid_dim=128
    gnn_type = "GCN"
    
    num_parts=2000
    graph_list,input_dim,output_dim= load_data_pretrain(dataname,device,pretrain_method,num_parts=num_parts)
    print(input_dim,output_dim)
    pt = PreTrain(device,pretrain_method, gnn_type, input_dim=input_dim, hid_dim=hid_dim, gln=2)

    
    pt.train(dataname, graph_list, batch_size=10, aug1='dropN', aug2 ='permE', aug_ratio=None, lr=0.001, decay=0.0001, epochs=200)
    


           
#     data=data.to(device)
#     induced_graph_list=split_induced_graphs(data,dir_path='./TAG_data/'+dataname+'/',device=device,flag='1')
#     train_graph_list,val_graph_list,test_graph_list=node_sample(data,induced_graph_list, 50, num_classes=7)
    
#     model_save_dir = './TAG_data/saved_models/' + dataname + '/'
#     mkdir(model_save_dir)
#     #微调模型构建
#     pipe= Pipeline(input_dim=200, hid_dim=200,dataname=dataname,token_num=10).to(device)
#     loader_train = DataLoader(train_graph_list, batch_size = 10, shuffle=False)
#     loader_val = DataLoader(val_graph_list, batch_size = 200, shuffle=False)
#     loader_test=DataLoader(test_graph_list, batch_size = 200, shuffle=False,
#                                  )
#     criterion = torch.nn.CrossEntropyLoss()
#     optimizer = optim.Adam(pipe.parameters(), lr=0.01)
#     # 训练参数
#     num_epochs = 10
#     best_acc = 0.0
#     patience = 5  # Early stopping patience
#     epochs_without_improvement = 0
    
#     pipe.train()
#     for epoch in range(num_epochs):
#         pipe.train()
#         epoch_loss = 0.0
#         for step, batch in enumerate(loader_train):
#             optimizer.zero_grad()
#             pre = pipe(batch)
#             loss = criterion(pre, batch.y.to(device))
#             loss.backward()
#             optimizer.step()
#             if step%100==0:
#                 print(f'loss:',loss)
#             epoch_loss += loss.item()
        
#         # 计算平均训练损失
#         avg_train_loss = epoch_loss / len(loader_train)
#         print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}')
        
#         # 在验证集上评估
#         pipe.eval()
#         val_correct = 0
#         val_total = 0
#         with torch.no_grad():
#             for batch in loader_val:
#                 pre = pipe(batch)
#                 predictions = pre.argmax(dim=1)
#                 labels = batch.y.to(device)
#                 val_total += labels.numel()
#                 val_correct += (predictions == labels).sum().item()
#         val_acc = val_correct / val_total if val_total > 0 else 0
#         print(f'Validation Accuracy: {val_acc:.4f}')
        
#         # 保存最佳模型
#         if val_acc > best_acc:
#             best_acc = val_acc
#             torch.save(pipe.state_dict(), os.path.join(model_save_dir, 'best_model.pth'))
#             print(f'Best model saved with accuracy: {best_acc:.4f}')
#             epochs_without_improvement = 0
#         else:
#             epochs_without_improvement += 1
        
#         # Early stopping
#         if epochs_without_improvement >= patience:
#             print(f'Early stopping at epoch {epoch+1}')
#             break
    
#     # 使用最佳模型进行测试
#     pipe.load_state_dict(torch.load(os.path.join(model_save_dir, 'best_model.pth')))
#     pipe.eval()
#     test_correct = 0
#     test_total = 0
#     with torch.no_grad():
#         for batch in loader_test:
#             pre = pipe(batch)
#             predictions = pre.argmax(dim=1)
#             labels = batch.y.to(device)
#             test_total += labels.numel()
#             test_correct += (predictions == labels).sum().item()
#     test_acc = test_correct / test_total if test_total > 0 else 0
#     print(f'Test Accuracy: {test_acc:.4f}')


# class GNN(torch.nn.Module):
#     def __init__(self, input_dim, hid_dim=None, out_dim=None, gcn_layer_num=2, pool=None, gnn_type='GAT'):
#         super().__init__()

#         if gnn_type == 'GCN':
#             GraphConv = GCNConv
#         elif gnn_type == 'GAT':
#             GraphConv = GATConv
#         elif gnn_type == 'TransformerConv':
#             GraphConv = TransformerConv
#         else:
#             raise KeyError('gnn_type can be only GAT, GCN and TransformerConv')
        
#         self.gnn_type = gnn_type
#         if hid_dim is None:
#             hid_dim = int(0.618 * input_dim)  # Golden ratio
#         if out_dim is None:
#             out_dim = hid_dim
#         if gcn_layer_num < 2:
#             raise ValueError('GNN layer_num should be >=2 but you set {}'.format(gcn_layer_num))
        
#         # 定义 GNN 层
#         if gcn_layer_num == 2:
#             self.conv_layers = torch.nn.ModuleList([
#                 GraphConv(input_dim, out_dim).to(device),
#                 GraphConv(hid_dim, out_dim).to(device)
#             ])
#         else:
#             layers = [GraphConv(input_dim, hid_dim).to(device)]
#             for _ in range(gcn_layer_num - 2):
#                 layers.append(GraphConv(hid_dim, hid_dim).to(device))
#             layers.append(GraphConv(hid_dim, out_dim).to(device))
#             self.conv_layers = torch.nn.ModuleList(layers)
        
#         # 定义每层的映射向量
#         #self.mapping_vectors = torch.nn.ParameterList([
#             #torch.nn.Parameter(torch.ones(layer.in_channels)) for layer in self.conv_layers
#         #])
#         self.mapping_vectors=torch.nn.Linear(input_dim,input_dim).to(device)
               
#         if pool is None:
#             self.pool = global_mean_pool
#         else:
#             self.pool = pool
    
#     def forward(self, x, edge_index, batch):
#         x = self.mapping_vectors(x).float()
#         for i, conv in enumerate(self.conv_layers[:-1]):
#             # x = x * self.mapping_vectors[i]  # 逐元素点乘映射向量
#             x = conv(x, edge_index)
#             x = F.relu(x)
#             x = F.dropout(x, training=self.training)
        
#         node_emb = self.conv_layers[-1](x , edge_index)  # 最后一层也应用映射向量
#         graph_emb = self.pool(node_emb, batch.long())
#         return node_emb, graph_emb