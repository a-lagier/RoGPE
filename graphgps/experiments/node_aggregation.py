import torch
import numpy as np
from torch_scatter import scatter
from graphgps.loader.master_loader import preformat_OGB_Graph

dataset = preformat_OGB_Graph("../../datasets/", 'ogbg-molbbbp')

data = dataset[10]
data.edge_weight = torch.ones(data.edge_index.size(1))


def add_k_hop_edge_index(data, k=2):
    # TODO implement this function in transform/rogpe.py / Add different base_weight : Laplacian, normalized adjacency...
    if k <= 1:
        return data
    
    base_src, base_dest = data.edge_index
    base_weight = data.edge_weight

    k_paths = data.edge_index
    k_weight = data.edge_weight
    for k_ in range(2, k + 1):
        src_idx, dest_idx = torch.where(k_paths[1][:, None] == base_src[None, :])

        src = k_paths[0][src_idx]
        dest = base_dest[dest_idx]
        
        k_paths = torch.stack([src, dest], dim=0)

        # Delete duplicates
        unique_paths, unique_inv = np.unique(k_paths.numpy(), axis=1, return_inverse=True)
        k_paths = torch.tensor(unique_paths)

        k_weight = scatter(k_weight[src_idx] * base_weight[dest_idx], torch.tensor(unique_inv), reduce="sum")

        data[f"edge_index_{k_}"] = k_paths
        data[f"edge_weight_{k_}"] = k_weight
    
    return data

data = add_k_hop_edge_index(data, k=5)