## Federated GNN Training with Spark
    A distributed federated learning system for Graph Neural Networks using Apache Spark. Enables collaborative training of GIN models on molecular graph data across multiple nodes without sharing raw data.
### Key Features
- Federated Learning: Centralized FedAvg algorithm for privacy-preserving training
- Graph Neural Networks: GIN model for molecular property prediction (OGB molbbbp dataset)
- Spark Cluster: Multi-node deployment on VM cluster (1 master + 4 workers)
- Distributed Training: Automatic dataset partitioning and model synchronization
### Tech Stack
- PyTorch 2.0, PyTorch Geometric 2.3, OGB 1.3.6
- Apache Spark
- Python 3.9.25
### Quick Start
- Virtual Machine Images Download
- Download Link: https://pan.baidu.com/s/1F7zTjDrS_RZgIfEG7V8owA
- Extraction Code: qv5u
### Usage Instructions:
1. First download and extract the mastertestnode VM package
2. Import into VirtualBox using the import function
3. Download the cluster files and register them in VirtualBox
4. The cluster was created using linked cloning from the mastertest node

For technical issues, contact: flowerofcat@163.com or chenqingen111@gmail.com
### Installation & Setup
``` bash
# Install dependencies
pip install torch==2.0.0 torch-geometric==2.3.0 ogb==1.3.6 tqdm==4.60.0 numpy==1.21.0

# Configure Spark cluster with SSH passwordless login
# Deploy across multiple VMs (1 master + 4 workers)
```
### Training
``` bash
# Run federated training with node-specific parameters
python main.py --node_id [NODE_ID] --fed_round [ROUNDS] --data_path [DATA_PATH]
```

### Project Structure
- main.py: Federated training script with GIN model
- spark_scripts/: Cluster management scripts
- dataset/: Local dataset partitions for each node
- models/: Federated model parameters and checkpoints

Big Data Technology Course Project, Spring 2025 - Group 24