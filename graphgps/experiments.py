import logging
import os
import os.path as osp
import time

import numpy as np
import torch
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.utils import to_dense_adj
import matplotlib.pyplot as plt


def rogpe_angle_comparison_experiments(dataset, model):
    data = dataset[0]
    n = data.num_nodes

    _ = model(data)

    adj = to_dense_adj(data.edge_index).view(n,n)

    if cfg.posenc_RoGPE.duplicate_angles:
        t1, t2 = data.node_rotation_angles, data.node_rotation_angles
        t1_indep, t2_indep = data.node_rotation_angles_indep, data.node_rotation_angles_indep
    else:
        t1, t2 = data.query_rotation_angles, data.key_rotation_angles
        t1_indep, t2_indep = data.query_rotation_angles_indep, data.key_rotation_angles_indep
    
    print(cfg.posenc_RoGPE.gamma.gamma_weight)

    def similarity_func(X1, X2, sim_func="dot"):
        # X of dimension (number of nodes, dim_angles)
        out = None
        if sim_func == "dot":
            out =  X1 @ X2.transpose(0,1)
        elif sim_func == "norm":
            norm_1 = X1.pow(2).sum(dim=1)
            norm_1_1 = norm_1.view(-1, 1).repeat_interleave(n, dim=-1)
            
            norm_2 = X2.pow(2).sum(dim=1)
            norm_2_1 = norm_2.view(-1, 1).repeat_interleave(n, dim=-1)
            out =  norm_1_1 + norm_2_1.transpose(0,1) - 2 * (X1 @ X2.transpose(0,1))

        out_range = out.max() - out.min()
        out = out - out.min()
        out /= out_range

        return out

    angles_diff_norm = similarity_func(t1, t2, sim_func="norm")
    angles_diff_norm_indep = similarity_func(t1_indep, t2_indep, sim_func="norm")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 7))

    im1 = ax1.imshow(adj)
    plt.colorbar(im1, ax=ax1)
    ax1.set_title("Adjacency matrix")
    im3 = ax3.imshow(angles_diff_norm.detach().numpy())
    plt.colorbar(im3, ax=ax3)
    ax3.set_title("Angles similarity")
    im4 = ax4.imshow(angles_diff_norm_indep.detach().numpy())
    plt.colorbar(im4, ax=ax4)
    ax4.set_title("Angles similarity without convolution")

    plt.tight_layout()
    plt.show()

def rogpe_angle_experiments(dataset, model):
    data = dataset[0]
    n = data.num_nodes

    _ = model(data)

    adj = to_dense_adj(data.edge_index).view(n,n)

    if cfg.posenc_RoGPE.duplicate_angles:
        t1, t2 = data.node_rotation_angles, data.node_rotation_angles
    else:
        t1, t2 = data.query_rotation_angles, data.key_rotation_angles
    
    def similarity_func(X1, X2, sim_func="dot"):
        # X of dimension (number of nodes, dim_angles)
        if sim_func == "dot":
            return X1 @ X2.transpose(0,1)
        elif sim_func == "norm":
            norm_1 = X1.pow(2).sum(dim=1)
            norm_1_1 = norm_1.view(-1, 1).repeat_interleave(n, dim=-1)
            
            norm_2 = X2.pow(2).sum(dim=1)
            norm_2_1 = norm_2.view(-1, 1).repeat_interleave(n, dim=-1)
            return norm_1_1 + norm_2_1.transpose(0,1) - 2 * (X1 @ X2.transpose(0,1))

    angles_diff_norm = similarity_func(t1, t2, sim_func="norm")

    attn = data.attn_without_rotation[:, 0, : :].view(n,n)
    attn_rot = data.attn_with_rotation[:, 0, : :].view(n,n)

    print((attn - attn_rot).abs().mean(), attn.mean())
    print(t1, t2)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 7))

    im1 = ax1.imshow(adj)
    plt.colorbar(im1, ax=ax1)
    ax1.set_title("Adjacency matrix")
    im2 = ax2.imshow(angles_diff_norm.detach().numpy())
    plt.colorbar(im2, ax=ax2)
    ax2.set_title("Angles similarity")
    im3 = ax3.imshow(attn.detach().numpy())
    plt.colorbar(im3, ax=ax3)
    ax3.set_title("Attention without rotation with" + r' $\mu$' + f'={round(attn.mean().item(), 5)}' + r' and $\sigma$' + f'={round(attn.std().item(), 5)}')
    im4 = ax4.imshow((attn_rot - attn).detach().numpy())
    plt.colorbar(im4, ax=ax4)
    ax4.set_title("Attention change after rotation with" + r' $\mu$' + f'={round(attn_rot.mean().item(), 5)}' + r' and $\sigma$' + f'={round(attn_rot.std().item(), 5)}')

    plt.tight_layout()
    plt.show()

def eval_split(logger, loader, model, split='val'):
    model.eval()
    list_pred_score = []
    for batch in loader:
        batch.split = split
        batch.to(torch.device(cfg.accelerator))
        pred, true = model(batch)
        loss, pred_score = compute_loss(pred, true)
        list_pred_score.append(pred_score.detach().to('cpu', non_blocking=True))
    return torch.cat(list_pred_score)

def loss_distribution(loggers, loaders, model):
    num_splits = len(loggers)
    split_names = ['train', 'val', 'test']
    perf = [[] for _ in range(num_splits)]
    cur_epoch = 0

    pred_scores = [eval_split(loggers[i], loaders[i], model,
                   split=split_names[i]) for i in range(0, num_splits)]
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    ax1.hist(pred_scores[0], color='red', label=split_names[0], density=True)
    ax2.hist(pred_scores[1], color='blue', label=split_names[1], density=True)
    ax3.hist(pred_scores[2], color='green', label=split_names[2], density=True)
    ax1.legend()
    ax2.legend()
    ax3.legend()
    ax1.grid()
    ax2.grid()
    ax3.grid()

    plt.tight_layout()
    plt.show()