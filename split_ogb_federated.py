# split_ogb_federated.py
import os
import json
import numpy as np
import torch
import pandas as pd
import gzip
from ogb.graphproppred import PygGraphPropPredDataset
from pathlib import Path
import shutil
import argparse
from typing import Dict, List, Tuple

def load_ogb_split_indices(dataset_path: str, split_name: str = 'scaffold') -> Dict[str, np.ndarray]:
    """
    加载OGB原始分割索引
    
    参数：
    - dataset_path: 数据集路径，如 'dataset/ogbg_molbbbp'
    - split_name: 分割名称，如 'scaffold'
    
    返回：
    - 包含 'train', 'valid', 'test' 索引的字典
    """
    split_dir = os.path.join(dataset_path, 'split', split_name)
    
    indices = {}
    
    for split_type in ['train', 'valid', 'test']:
        csv_gz_path = os.path.join(split_dir, f'{split_type}.csv.gz')
        
        if not os.path.exists(csv_gz_path):
            raise FileNotFoundError(f"Split file not found: {csv_gz_path}")
        
        # 读取gzip压缩的CSV文件
        with gzip.open(csv_gz_path, 'rt') as f:
            df = pd.read_csv(f, header=None)
        
        # 提取索引（第一列）
        indices[split_type] = df[0].values
    
    return indices

def create_iid_federated_split(
    original_split: Dict[str, np.ndarray],
    num_clients: int = 4,
    seed: int = 42
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    基于原始分割创建IID联邦分割
    
    参数：
    - original_split: 原始分割字典
    - num_clients: 客户端数量
    - seed: 随机种子
    
    返回：
    - 联邦分割字典，包含每个客户端的分割
    """
    np.random.seed(seed)
    
    train_indices = original_split['train'].copy()
    np.random.shuffle(train_indices)
    
    # 将训练集均匀分配到客户端
    client_splits = np.array_split(train_indices, num_clients)
    
    # 构建联邦分割结构
    federated_split = {
        'global': {
            'valid': original_split['valid'],
            'test': original_split['test']
        }
    }
    
    for i in range(num_clients):
        federated_split[f'client_{i}'] = {
            'train': client_splits[i]
        }
    
    return federated_split

def create_non_iid_federated_split(
    dataset: PygGraphPropPredDataset,
    original_split: Dict[str, np.ndarray],
    num_clients: int = 4,
    alpha: float = 0.5,
    seed: int = 42
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    创建非IID联邦分割（基于标签分布）
    
    参数：
    - dataset: OGB数据集对象
    - original_split: 原始分割
    - num_clients: 客户端数量
    - alpha: 狄利克雷分布的参数，控制非IID程度
    - seed: 随机种子
    """
    np.random.seed(seed)
    from numpy.random import dirichlet
    
    train_indices = original_split['train'].copy()
    
    # 获取训练集的标签
    labels = []
    for idx in train_indices:
        data = dataset[idx]
        labels.append(data.y.item())
    
    labels = np.array(labels)
    
    # 获取类别数
    num_classes = len(np.unique(labels))
    
    # 使用狄利克雷分布创建非IID分割
    label_distribution = []
    for k in range(num_classes):
        label_distribution.append(dirichlet([alpha] * num_clients))
    
    # 为每个客户端分配索引
    client_indices = [[] for _ in range(num_clients)]
    
    for idx, label in zip(train_indices, labels):
        # 根据标签分布选择客户端
        probs = [label_distribution[label][c] for c in range(num_clients)]
        probs = np.array(probs) / np.sum(probs)
        client = np.random.choice(num_clients, p=probs)
        client_indices[client].append(idx)
    
    # 构建联邦分割结构
    federated_split = {
        'global': {
            'valid': original_split['valid'],
            'test': original_split['test']
        }
    }
    
    for i in range(num_clients):
        federated_split[f'client_{i}'] = {
            'train': np.array(client_indices[i])
        }
    
    return federated_split

def save_federated_split(
    federated_split: Dict,
    output_dir: str,
    dataset_name: str,
    split_method: str = 'iid',
    seed: int = 42
) -> None:
    """
    保存联邦分割到文件系统
    
    保持与OGB类似的格式，但扩展为联邦版本
    """
    # 创建输出目录结构
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存全局配置
    config = {
        'dataset': dataset_name,
        'split_method': split_method,
        'num_clients': sum(1 for k in federated_split.keys() if k.startswith('client_')),
        'seed': seed,
        'created_at': str(pd.Timestamp.now())
    }
    
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # 保存分割文件
    for key, split_dict in federated_split.items():
        if key == 'global':
            # 保存全局验证和测试集
            for split_type, indices in split_dict.items():
                csv_path = output_dir / f'{split_type}.csv'
                pd.DataFrame(indices).to_csv(csv_path, index=False, header=False)
                
                # 压缩为gzip格式（可选）
                csv_gz_path = output_dir / f'{split_type}.csv.gz'
                with gzip.open(csv_gz_path, 'wt') as f:
                    pd.DataFrame(indices).to_csv(f, index=False, header=False)
        else:
            # 保存客户端分割
            client_dir = output_dir / key
            client_dir.mkdir(exist_ok=True)
            
            for split_type, indices in split_dict.items():
                csv_path = client_dir / f'{split_type}.csv'
                pd.DataFrame(indices).to_csv(csv_path, index=False, header=False)
                
                # 压缩为gzip格式（可选）
                csv_gz_path = client_dir / f'{split_type}.csv.gz'
                with gzip.open(csv_gz_path, 'wt') as f:
                    pd.DataFrame(indices).to_csv(f, index=False, header=False)
    
    print(f"Federated split saved to: {output_dir}")

def create_ogb_style_federated_split(
    dataset_name: str = 'ogbg-molbbbp',
    num_clients: int = 4,
    split_method: str = 'iid',
    alpha: float = 0.5,
    seed: int = 42,
    output_dir: str = 'federated_splits'
) -> Dict:
    """
    创建OGB风格的联邦分割
    
    参数：
    - dataset_name: 数据集名称
    - num_clients: 客户端数量
    - split_method: 分割方法 ('iid' 或 'non_iid')
    - alpha: 非IID程度参数
    - seed: 随机种子
    - output_dir: 输出目录
    
    返回：
    - 联邦分割字典
    """
    print(f"Creating federated split for {dataset_name}")
    print(f"Method: {split_method}, Clients: {num_clients}, Seed: {seed}")
    
    # 获取数据集文件夹名
    folder_name = dataset_name.replace('-', '_')
    dataset_path = Path('dataset') / folder_name
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")
    
    # 1. 加载原始分割
    print("Loading original OGB split...")
    original_split = load_ogb_split_indices(str(dataset_path), split_name='scaffold')
    
    print(f"Original split sizes:")
    for split_type, indices in original_split.items():
        print(f"  {split_type}: {len(indices)} samples")
    
    # 2. 加载数据集以获取标签（用于非IID分割）
    dataset = None
    if split_method == 'non_iid':
        print("Loading dataset for label information...")
        dataset = PygGraphPropPredDataset(name=dataset_name, root='dataset')
    
    # 3. 创建联邦分割
    print(f"Creating {split_method.upper()} federated split...")
    
    if split_method == 'iid':
        federated_split = create_iid_federated_split(
            original_split, num_clients, seed
        )
    elif split_method == 'non_iid':
        if dataset is None:
            raise ValueError("Dataset must be loaded for non-IID split")
        federated_split = create_non_iid_federated_split(
            dataset, original_split, num_clients, alpha, seed
        )
    else:
        raise ValueError(f"Unknown split method: {split_method}")
    
    # 4. 验证分割
    print("\nFederated split verification:")
    print(f"  Global valid: {len(federated_split['global']['valid'])} samples")
    print(f"  Global test: {len(federated_split['global']['test'])} samples")
    
    total_train_samples = 0
    for i in range(num_clients):
        client_key = f'client_{i}'
        client_samples = len(federated_split[client_key]['train'])
        total_train_samples += client_samples
        print(f"  {client_key}: {client_samples} training samples")
    
    print(f"  Total training samples: {total_train_samples}")
    
    # 5. 保存分割
    save_federated_split(
        federated_split,
        output_dir=os.path.join(output_dir, f'{dataset_name}_{split_method}'),
        dataset_name=dataset_name,
        split_method=split_method,
        seed=seed
    )
    
    return federated_split

def create_client_loader_template(dataset_name: str, num_clients: int, output_dir: str):
    """
    创建客户端数据加载器模板
    """
    template = f'''#!/usr/bin/env python3
"""
联邦学习客户端数据加载器 - 基于OGB风格的分割
数据集: {dataset_name}
客户端数量: {num_clients}
"""

import os
import pandas as pd
import gzip
import numpy as np
import torch
from torch_geometric.data import DataLoader
from ogb.graphproppred import PygGraphPropPredDataset
from pathlib import Path
from typing import List, Optional

class OGBFederatedLoader:
    """
    OGB风格的联邦学习数据加载器
    
    使用原始的CSV.GZ分割文件，保持与OGB相同的格式
    """
    
    def __init__(
        self,
        dataset_name: str = "{dataset_name}",
        split_root: str = "{output_dir}",
        client_id: int = 0,
        split_method: str = "iid",
        seed: int = 42
    ):
        """
        初始化客户端数据加载器
        
        参数：
        - dataset_name: 数据集名称
        - split_root: 分割文件根目录
        - client_id: 客户端ID (0-{num_clients-1})
        - split_method: 分割方法 ('iid' 或 'non_iid')
        - seed: 随机种子
        """
        self.dataset_name = dataset_name
        self.split_root = Path(split_root)
        self.client_id = client_id
        self.split_method = split_method
        self.seed = seed
        
        # 加载完整数据集
        self._load_dataset()
        
        # 加载分割索引
        self._load_split_indices()
        
        print(f"Client {{client_id}} loaded:")
        print(f"  Training samples: {{len(self.train_indices)}}")
        print(f"  Validation samples: {{len(self.valid_indices)}}")
        print(f"  Test samples: {{len(self.test_indices)}}")
    
    def _load_dataset(self) -> None:
        """加载完整的OGB数据集"""
        self.dataset = PygGraphPropPredDataset(
            name=self.dataset_name,
            root='dataset'
        )
    
    def _load_split_indices(self) -> None:
        """加载分割索引"""
        split_dir = self.split_root / f"{{self.dataset_name}}_{{self.split_method}}"
        
        # 加载客户端训练索引
        client_dir = split_dir / f"client_{{self.client_id}}"
        train_csv_gz = client_dir / "train.csv.gz"
        
        if train_csv_gz.exists():
            with gzip.open(train_csv_gz, 'rt') as f:
                df = pd.read_csv(f, header=None)
            self.train_indices = df[0].values
        else:
            raise FileNotFoundError(f"Client split not found: {{train_csv_gz}}")
        
        # 加载全局验证和测试索引
        for split_type in ['valid', 'test']:
            csv_gz_path = split_dir / f"{{split_type}}.csv.gz"
            with gzip.open(csv_gz_path, 'rt') as f:
                df = pd.read_csv(f, header=None)
            setattr(self, f"{{split_type}}_indices", df[0].values)
    
    def get_train_loader(
        self,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> DataLoader:
        """获取训练数据加载器"""
        return self._create_loader(self.train_indices, batch_size, shuffle, num_workers)
    
    def get_valid_loader(
        self,
        batch_size: int = 32,
        shuffle: bool = False,
        num_workers: int = 0
    ) -> DataLoader:
        """获取验证数据加载器"""
        return self._create_loader(self.valid_indices, batch_size, shuffle, num_workers)
    
    def get_test_loader(
        self,
        batch_size: int = 32,
        shuffle: bool = False,
        num_workers: int = 0
    ) -> DataLoader:
        """获取测试数据加载器"""
        return self._create_loader(self.test_indices, batch_size, shuffle, num_workers)
    
    def _create_loader(
        self,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool,
        num_workers: int
    ) -> DataLoader:
        """创建PyG DataLoader"""
        # 创建数据子集
        data_list = [self.dataset[i] for i in indices]
        
        # 创建DataLoader
        loader = DataLoader(
            data_list,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )
        
        return loader
    
    def get_dataset_stats(self) -> dict:
        """获取数据集统计信息"""
        # 获取训练集标签分布
        train_labels = [self.dataset[i].y.item() for i in self.train_indices]
        unique, counts = np.unique(train_labels, return_counts=True)
        label_dist = dict(zip(unique, counts))
        
        return {{
            'client_id': self.client_id,
            'dataset': self.dataset_name,
            'total_samples': len(self.dataset),
            'train_samples': len(self.train_indices),
            'valid_samples': len(self.valid_indices),
            'test_samples': len(self.test_indices),
            'train_label_distribution': label_dist
        }}
    
    def get_subset(self, split_type: str = 'train') -> List:
        """获取指定分割的数据子集（原始数据对象列表）"""
        indices = getattr(self, f"{{split_type}}_indices")
        return [self.dataset[i] for i in indices]


def main():
    """使用示例"""
    print("OGB联邦学习数据加载器示例")
    print("=" * 50)
    
    # 创建加载器
    for client_id in range({num_clients}):
        loader = OGBFederatedLoader(
            dataset_name="{dataset_name}",
            split_root="{output_dir}",
            client_id=client_id,
            split_method="iid"
        )
        
        stats = loader.get_dataset_stats()
        print(f"\\nClient {{client_id}}:")
        print(f"  Training samples: {{stats['train_samples']}}")
        print(f"  Label distribution: {{stats['train_label_distribution']}}")
        
        # 创建数据加载器
        train_loader = loader.get_train_loader(batch_size=32)
        
        # 遍历一个批次
        for batch in train_loader:
            print(f"  Batch info: {{batch.num_graphs}} graphs")
            print(f"    Node features: {{batch.x.shape}}")
            print(f"    Edges: {{batch.edge_index.shape[1]}}")
            print(f"    Labels: {{batch.y.shape}}")
            break
    
    print("\\n" + "=" * 50)
    print("数据加载完成！")

if __name__ == "__main__":
    main()
'''
    
    template_path = os.path.join(output_dir, 'client_loader_template.py')
    with open(template_path, 'w') as f:
        f.write(template)
    
    print(f"\n客户端加载器模板已创建: {template_path}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='创建OGB数据集的联邦学习分割',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 创建4个客户端的IID分割
  python split_ogb_federated.py --dataset ogbg-molbbbp --num_clients 4 --split_method iid
  
  # 创建非IID分割
  python split_ogb_federated.py --dataset ogbg-molbbbp --num_clients 4 --split_method non_iid --alpha 0.5
        """
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='ogbg-molbbbp',
        help='OGB数据集名称 (默认: ogbg-molbbbp)'
    )
    
    parser.add_argument(
        '--num_clients',
        type=int,
        default=4,
        help='客户端数量 (默认: 4)'
    )
    
    parser.add_argument(
        '--split_method',
        type=str,
        choices=['iid', 'non_iid'],
        default='iid',
        help='分割方法: iid (独立同分布) 或 non_iid (非独立同分布) (默认: iid)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='非IID分割的狄利克雷分布参数，越小越不均衡 (默认: 0.5)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子 (默认: 42)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='federated_splits',
        help='输出目录 (默认: federated_splits)'
    )
    
    parser.add_argument(
        '--create_template',
        action='store_true',
        help='创建客户端加载器模板'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("OGB数据集联邦学习分割工具")
    print("=" * 60)
    print(f"数据集: {args.dataset}")
    print(f"客户端数量: {args.num_clients}")
    print(f"分割方法: {args.split_method}")
    if args.split_method == 'non_iid':
        print(f"非IID参数 (alpha): {args.alpha}")
    print(f"随机种子: {args.seed}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    
    # 创建分割
    federated_split = create_ogb_style_federated_split(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        split_method=args.split_method,
        alpha=args.alpha,
        seed=args.seed,
        output_dir=args.output_dir
    )
    
    # 如果需要，创建客户端加载器模板
    if args.create_template:
        full_output_dir = os.path.join(
            args.output_dir, 
            f'{args.dataset}_{args.split_method}'
        )
        create_client_loader_template(
            args.dataset,
            args.num_clients,
            full_output_dir
        )
    
    print(f"\n{'='*60}")
    print("分割完成！")
    print(f"输出目录: {args.output_dir}/{args.dataset}_{args.split_method}")
    print(f"\n目录结构:")
    print(f"  config.json                 # 配置文件")
    print(f"  valid.csv.gz                # 全局验证集索引")
    print(f"  test.csv.gz                 # 全局测试集索引")
    for i in range(args.num_clients):
        print(f"  client_{i}/train.csv.gz      # 客户端{i}训练集索引")
    print(f"\n使用建议:")
    print(f"  1. 将整个目录复制到所有节点")
    print(f"  2. 在每个节点运行: python client_loader_template.py")
    print(f"  3. 修改client_id参数指定不同的客户端")
    print(f"{'='*60}")
    
    return federated_split

if __name__ == "__main__":
    main()