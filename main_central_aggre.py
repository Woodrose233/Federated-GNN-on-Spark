import torch
from torch_geometric.loader import DataLoader
import torch.optim as optim
import torch.nn.functional as F
from gnn import GNN

from tqdm import tqdm
import argparse
import time
import numpy as np

### importing OGB
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator

### 引入该库，用于聚合
from collections import OrderedDict

cls_criterion = torch.nn.BCEWithLogitsLoss()
reg_criterion = torch.nn.MSELoss()

# 评估函数，评价模型的查准率等
def eval(model, device, loader, evaluator):
    model.eval()
    y_true = []
    y_pred = []

    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        batch = batch.to(device)

        if batch.x.shape[0] == 1:
            pass
        else:
            with torch.no_grad():
                pred = model(batch)

            y_true.append(batch.y.view(pred.shape).detach().cpu())
            y_pred.append(pred.detach().cpu())

    y_true = torch.cat(y_true, dim = 0).numpy()
    y_pred = torch.cat(y_pred, dim = 0).numpy()

    input_dict = {"y_true": y_true, "y_pred": y_pred}

    return evaluator.eval(input_dict)

def fed_avg_aggregate(model_files):
    """FedAvg聚合,动态计算权重"""
    
    # 1. 收集所有客户端信息
    all_checkpoints = []
    sample_counts = []
    
    for model_file in model_files:
        checkpoint = torch.load(model_file)
        all_checkpoints.append(checkpoint)
        sample_counts.append(checkpoint['num_samples'])
    
    # 2. 计算总数据量和权重
    total_samples = sum(sample_counts)
    print(f"总训练样本: {total_samples}")
    print(f"各客户端样本: {sample_counts}")
    
    # 3. 加权聚合
    global_dict = OrderedDict()
    
    for i, checkpoint in enumerate(all_checkpoints):
        client_dict = checkpoint['model_state_dict']
        weight = sample_counts[i] / total_samples
        
        print(f"客户端 {checkpoint['client_id']}: {weight:.3f} 权重")
        
        for key in client_dict:
            if i == 0:  # 第一个客户端初始化
                global_dict[key] = client_dict[key] * weight
            else:  # 后续客户端累加
                global_dict[key] += client_dict[key] * weight
    
    return global_dict, total_samples, sample_counts

def main():
    # Training settings
    # 看似很长，但是都是参数。用于带参数启动，readme中有初步解释
    parser = argparse.ArgumentParser(description='GNN baselines on ogbgmol* data with Pytorch Geometrics')
    parser.add_argument('--device', type=int, default=0,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--gnn', type=str, default='gin-virtual',
                        help='GNN gin, gin-virtual, or gcn, or gcn-virtual (default: gin-virtual)')
    parser.add_argument('--drop_ratio', type=float, default=0.5,
                        help='dropout ratio (default: 0.5)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5)')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='dimensionality of hidden units in GNNs (default: 300)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='input batch size for training (default: 32)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epochs to train (default: 100)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='number of workers (default: 0)')
    # 重点关注一下数据集怎样被使用
    parser.add_argument('--dataset', type=str, default="ogbg-molhiv",
                        help='dataset name (default: ogbg-molhiv)')

    parser.add_argument('--feature', type=str, default="full",
                        help='full feature or simple feature')
    parser.add_argument('--filename', type=str, default="",
                        help='filename to output result (default: )')
    args = parser.parse_args()

    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    ### automatic dataloading and splitting
    # 从网络上下载数据集。这里需要改为从本地获取数据集，其他的不需要改变
    dataset_path = './my_ogb_data'
    # dataset = PygGraphPropPredDataset(name = args.dataset)
    dataset = PygGraphPropPredDataset(name = "ogbg-molbbbp",root = dataset_path)

    if args.feature == 'full':
        pass 
    elif args.feature == 'simple':
        print('using simple feature')
        # only retain the top two node/edge features
        dataset.data.x = dataset.data.x[:,:2]
        dataset.data.edge_attr = dataset.data.edge_attr[:,:2]

    split_idx = dataset.get_idx_split()
    print(split_idx)

    ### automatic evaluator. takes dataset name as input
    evaluator = Evaluator(args.dataset)

    # 根据划分，构建训练集、验证集、测试集
    train_loader = DataLoader(dataset[split_idx["train"]], batch_size=args.batch_size, shuffle=True, num_workers = args.num_workers)
    valid_loader = DataLoader(dataset[split_idx["valid"]], batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)
    test_loader = DataLoader(dataset[split_idx["test"]], batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)

    # to(device)是根据计算机情况选择使用cuda加速或者使用CPU计算。model是某种参数设定的GNN模型
    if args.gnn == 'gin':
        global_model = GNN(gnn_type = 'gin', num_tasks = dataset.num_tasks, num_layer = args.num_layer, emb_dim = args.emb_dim, drop_ratio = args.drop_ratio, virtual_node = False).to(device)
    elif args.gnn == 'gin-virtual':
        global_model = GNN(gnn_type = 'gin', num_tasks = dataset.num_tasks, num_layer = args.num_layer, emb_dim = args.emb_dim, drop_ratio = args.drop_ratio, virtual_node = True).to(device)
    elif args.gnn == 'gcn':
        global_model = GNN(gnn_type = 'gcn', num_tasks = dataset.num_tasks, num_layer = args.num_layer, emb_dim = args.emb_dim, drop_ratio = args.drop_ratio, virtual_node = False).to(device)
    elif args.gnn == 'gcn-virtual':
        global_model = GNN(gnn_type = 'gcn', num_tasks = dataset.num_tasks, num_layer = args.num_layer, emb_dim = args.emb_dim, drop_ratio = args.drop_ratio, virtual_node = True).to(device)
    else:
        raise ValueError('Invalid GNN type')

    # 实际使用
    model_files = []
    for i in range(4):  # 假设4个客户端
        model_files.append(f'client_{i}_model.pt') # 在同文件夹寻找各个节点的参数

    global_state, total_samples, sample_counts = fed_avg_aggregate(model_files) # 通过函数计算聚合结果

    

    # 保存全局模型
    global_model.load_state_dict(global_state)
    # 尝试测试聚合效果：
    print('Evaluating...')
    train_perf = eval(global_model, device, train_loader, evaluator)
    valid_perf = eval(global_model, device, valid_loader, evaluator)
    test_perf = eval(global_model, device, test_loader, evaluator)

    print({'Train': train_perf, 'Validation': valid_perf, 'Test': test_perf})

    torch.save(global_model.state_dict(), 'global_model.pt')
    if not args.filename == '':
        torch.save({'Val': valid_perf, 'Test': test_perf, 'Train': train_perf}, args.filename)
    print(f"\n聚合完成！")
    print(f"实际数据量分布: {sample_counts}")
    print(f"总样本数: {total_samples}")


if __name__ == "__main__":
    main()
