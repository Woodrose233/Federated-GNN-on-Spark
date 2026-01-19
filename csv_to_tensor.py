# 本文件为草稿，包含三个函数，用于从本地加载数据集划分
# 1. 加载单个CSV.GZ文件
def load_csv_gz_tensor(path):
    with gzip.open(path, 'rt') as f:
        return torch.tensor(pd.read_csv(f, header=None)[0].values, dtype=torch.long)

# 2. 加载客户端分割
def load_client_split(split_dir, client_id):
    p = Path(split_dir)
    return {
        'train': load_csv_gz_tensor(p/f"client_{client_id}/train.csv.gz"),
        'valid': load_csv_gz_tensor(p/"global_valid.csv.gz"),
        'test': load_csv_gz_tensor(p/"global_test.csv.gz")
    }

# 3. 加载全局分割
def load_global_split(split_dir):
    p = Path(split_dir)
    return {
        'train': torch.tensor([], dtype=torch.long),  # 空训练集
        'valid': load_csv_gz_tensor(p/"global_valid.csv.gz"),
        'test': load_csv_gz_tensor(p/"global_test.csv.gz")
    }