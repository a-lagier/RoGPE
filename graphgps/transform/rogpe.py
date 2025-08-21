# ------------------------ : new rwpse ----------------
from typing import Union, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch_geometric as pyg
from torch_geometric.data import Data, HeteroData
from torch_geometric.transforms import BaseTransform
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_scatter import scatter, scatter_add, scatter_max
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix, to_dense_adj
from torch_geometric.utils.num_nodes import maybe_num_nodes

from torch_geometric.graphgym.config import cfg
import torch_sparse
from torch_sparse import SparseTensor


def add_node_attr(data: Data, value: Any,
                  attr_name: Optional[str] = None) -> Data:
    if attr_name is None:
        if 'x' in data:
            x = data.x.view(-1, 1) if data.x.dim() == 1 else data.x
            data.x = torch.cat([x, value.to(x.device, x.dtype)], dim=-1)
        else:
            data.x = value
    else:
        data[attr_name] = value

    return data


def degree(index, num_nodes = None, dtype = None):
    r"""Computes the (unweighted) degree of a given one-dimensional index
    tensor.

    Args:
        index (LongTensor): Index tensor.
        num_nodes (int, optional): The number of nodes, *i.e.*
            :obj:`max_val + 1` of :attr:`index`. (default: :obj:`None`)
        dtype (:obj:`torch.dtype`, optional): The desired data type of the
            returned tensor.

    :rtype: :class:`Tensor`

    Example:
        >>> row = torch.tensor([0, 1, 0, 2, 0])
        >>> degree(row, dtype=torch.long)
        tensor([3, 1, 1])
    """
    N = maybe_num_nodes(index, num_nodes)
    out = torch.zeros((N, ), dtype=dtype, device=index.device)
    one = torch.ones((index.size(0), ), dtype=out.dtype, device=out.device)
    return out.scatter_add_(0, index, one)


def add_k_hop_edge_index(data, edge_weight=None, k=2):
    if k < 1:
        return data

    base_src, base_dest = data.edge_index

    # Process the base edge_weight
    if edge_weight == 'binary_ego_network':
        base_weight = torch.ones(data.edge_index.size(1), dtype=torch.bool)
    elif edge_weight == 'normalized_adjacency':
        out_inv_deg = 1. / degree(data.edge_index[0])
        in_inv_deg = 1. / degree(data.edge_index[1])
        base_weight = out_inv_deg[base_src] * in_inv_deg[base_dest]
    elif edge_weight == 'laplacian':
        # add self edges in the edge_index ?
        # we assume that the original graph is loop-free
        N = data.num_nodes

        out_inv_deg = 1. / degree(data.edge_index[0])
        in_inv_deg = 1. / degree(data.edge_index[1])
        base_weight = out_inv_deg[base_src] * in_inv_deg[base_dest]

        self_loops = torch.arange(N, dtype=torch.int)
        base_src, base_dest = torch.cat([base_src, self_loops]), torch.cat([base_dest, self_loops])

        minus_self_loop = torch.ones(N)
        base_weight = torch.cat([-base_weight, minus_self_loop])
    else:
        raise ValueError(f'\'{edge_weight}\' is not a recognized edge weight for gamma aggregation')

    data['edge_weight_1'] = base_weight.unsqueeze(1)
    data['edge_index_1'] = torch.cat([base_src, base_dest], dim=0).view(2, -1)

    k_paths = torch.cat([base_src, base_dest], dim=0).view(2, -1)
    k_weight = base_weight
    for k_ in range(2, k + 1):
        src_idx, dest_idx = torch.where(k_paths[1][:, None] == base_src[None, :])

        src = k_paths[0][src_idx]
        dest = base_dest[dest_idx]
        
        k_paths = torch.stack([src, dest], dim=0)

        # Delete duplicates
        unique_paths, unique_inv = np.unique(k_paths.numpy(), axis=1, return_inverse=True)
        k_paths = torch.tensor(unique_paths)

        k_weight = scatter(k_weight[src_idx] * base_weight[dest_idx], torch.tensor(unique_inv), reduce='sum')

        data[f'edge_index_{k_}'] = k_paths
        data[f'edge_weight_{k_}'] = k_weight.unsqueeze(1)

    return data


def eigvec_normalizer(EigVecs, EigVals, normalization="L2", eps=1e-12):
    """
    Implement different eigenvector normalizations.
    """

    EigVals = EigVals.unsqueeze(0)

    if normalization == "L1":
        # L1 normalization: eigvec / sum(abs(eigvec))
        denom = EigVecs.norm(p=1, dim=0, keepdim=True)

    elif normalization == "L2":
        # L2 normalization: eigvec / sqrt(sum(eigvec^2))
        denom = EigVecs.norm(p=2, dim=0, keepdim=True)

    elif normalization == "abs-max":
        # AbsMax normalization: eigvec / max|eigvec|
        denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values

    elif normalization == "wavelength":
        # AbsMax normalization, followed by wavelength multiplication:
        # eigvec * pi / (2 * max|eigvec| * sqrt(eigval))
        denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = denom * eigval_denom * 2 / np.pi

    elif normalization == "wavelength-asin":
        # AbsMax normalization, followed by arcsin and wavelength multiplication:
        # arcsin(eigvec / max|eigvec|)  /  sqrt(eigval)
        denom_temp = torch.max(EigVecs.abs(), dim=0, keepdim=True).values.clamp_min(eps).expand_as(EigVecs)
        EigVecs = torch.asin(EigVecs / denom_temp)
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = eigval_denom

    elif normalization == "wavelength-soft":
        # AbsSoftmax normalization, followed by wavelength multiplication:
        # eigvec / (softmax|eigvec| * sqrt(eigval))
        denom = (F.softmax(EigVecs.abs(), dim=0) * EigVecs.abs()).sum(dim=0, keepdim=True)
        eigval_denom = torch.sqrt(EigVals)
        eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
        denom = denom * eigval_denom

    else:
        raise ValueError(f"Unsupported normalization `{normalization}`")

    denom = denom.clamp_min(eps).expand_as(EigVecs)
    EigVecs = EigVecs / denom

    return EigVecs

def get_lap_decomp_stats(evals, evects, max_freqs, eigvec_norm='L2'):
    """Compute Laplacian eigen-decomposition-based PE stats of the given graph.

    Args:
        evals, evects: Precomputed eigen-decomposition
        max_freqs: Maximum number of top smallest frequencies / eigenvecs to use
        eigvec_norm: Normalization for the eigen vectors of the Laplacian
    Returns:
        Tensor (num_nodes, max_freqs, 1) eigenvalues repeated for each node
        Tensor (num_nodes, max_freqs) of eigenvector values per node
    """
    N = len(evals)  # Number of nodes, including disconnected nodes.

    # Keep up to the maximum desired number of frequencies.
    idx = evals.argsort()[:max_freqs]
    evals, evects = evals[idx], np.real(evects[:, idx])
    evals = torch.from_numpy(np.real(evals)).clamp_min(0)

    # Normalize and pad eigen vectors.
    evects = torch.from_numpy(evects).float()
    evects = eigvec_normalizer(evects, evals, normalization=eigvec_norm)
    if N < max_freqs:
        EigVecs = F.pad(evects, (0, max_freqs - N), value=0.)
    else:
        EigVecs = evects

    # Pad and save eigenvalues.
    if N < max_freqs:
        EigVals = F.pad(evals, (0, max_freqs - N), value=0.).unsqueeze(0)
    else:
        EigVals = evals.unsqueeze(0)
    EigVals = EigVals.repeat(N, 1).unsqueeze(2)

    return EigVals, EigVecs

def get_rw_landing_probs(ksteps, edge_index, edge_weight=None,
                         num_nodes=None, space_dim=0):
    """Compute Random Walk landing probabilities for given list of K steps.

    Args:
        ksteps: List of k-steps for which to compute the RW landings
        edge_index: PyG sparse representation of the graph
        edge_weight: (optional) Edge weights
        num_nodes: (optional) Number of nodes in the graph
        space_dim: (optional) Estimated dimensionality of the space. Used to
            correct the random-walk diagonal by a factor `k^(space_dim/2)`.
            In euclidean space, this correction means that the height of
            the gaussian distribution stays almost constant across the number of
            steps, if `space_dim` is the dimension of the euclidean space.

    Returns:
        2D Tensor with shape (num_nodes, len(ksteps)) with RW landing probs
    """
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    num_nodes = maybe_num_nodes(edge_index, num_nodes)
    source, dest = edge_index[0], edge_index[1]
    deg = scatter(edge_weight, source, dim=0, dim_size=num_nodes, reduce='sum')  # Out degrees.
    deg_inv = deg.pow(-1.)
    deg_inv.masked_fill_(deg_inv == float('inf'), 0)

    if edge_index.numel() == 0:
        P = edge_index.new_zeros((1, num_nodes, num_nodes))
    else:
        # P = D^-1 * A
        P = torch.diag(deg_inv) @ to_dense_adj(edge_index, max_num_nodes=num_nodes)  # 1 x (Num nodes) x (Num nodes)
    rws = []
    if ksteps == list(range(min(ksteps), max(ksteps) + 1)):
        # Efficient way if ksteps are a consecutive sequence (most of the time the case)
        Pk = P.clone().detach().matrix_power(min(ksteps))
        for k in range(min(ksteps), max(ksteps) + 1):
            rws.append(torch.diagonal(Pk, dim1=-2, dim2=-1) * \
                       (k ** (space_dim / 2)))
            Pk = Pk @ P
    else:
        # Explicitly raising P to power k for each k \in ksteps.
        for k in ksteps:
            rws.append(torch.diagonal(P.matrix_power(k), dim1=-2, dim2=-1) * \
                       (k ** (space_dim / 2)))
    rw_landing = torch.cat(rws, dim=0).transpose(0, 1)  # (Num nodes) x (K steps)

    return rw_landing


def compute_structure_coefficients(data, cfg):
    """
        Structure coefficients : count the number of nodes of degree d at distance k

        Invalid : the number of coefficient vary depending on the graph
    """


    # fetch number of coefficient to compute
    k = cfg.posenc_RoGPE.coeffs.k_hop
    output_shape = (k, cfg.max_degree)
    n_coeffs = output_shape[0] * output_shape[1]
    cfg.posenc_RoGPE.coeffs.n_coeffs = n_coeffs

    n = data.num_nodes
    edge_index, edge_weight = data.edge_index, data.edge_weight

    adj = SparseTensor.from_edge_index(edge_index, edge_weight,
                                       sparse_sizes=(n, n)
                                       )
    deg = adj.sum(dim=1)
    adj = adj.to_dense()

    # compute coefficients
    coeffs_ = torch.zeros((n, *output_shape))
    neighbors_array = torch.eye(n)
    for k_ in range(k):
        neighbors_array = adj @ neighbors_array
        neighbors_k = torch.nonzero(neighbors_array)
        neighbors_k[:,1] = deg[neighbors_k[:,1]]

        neighbors_k = neighbors_k.cpu().numpy()

        d, c = np.unique(neighbors_k, axis=0, return_counts=True)
        # TODO vectorize the loop
        for d_, c_ in zip(d, c):
            i,degree = d_
            coeffs_[i, k_, int(degree)] = int(c_)

    coeffs_ = coeffs_.view(-1, n_coeffs)

    return coeffs_


def compute_distance_coefficients(data, cfg):
    """
        Distance coefficient : compute the number of nodes at distance k_ <= k for every node
    """

    # fetch number of coefficient to compute
    n = data.num_nodes
    k = cfg.posenc_RoGPE.coeffs.k_hop

    output_shape = (k,)
    cfg.posenc_RoGPE.coeffs.n_coeffs = k

    edge_index, edge_weight = data.edge_index, data.edge_weight
    adj = SparseTensor.from_edge_index(edge_index, edge_weight,
                                       sparse_sizes=(n, n)
                                       ).to_dense().bool()

    # compute the coefficients
    coeffs_ = torch.zeros(n,*output_shape)
    for k_ in range(k):
        coeffs_[:,k_] = adj.sum(dim=1)
        adj = adj.float() @ adj.float()
        adj = adj.bool()

    return coeffs_

def compute_random_walk_coefficients(data, cfg):
    """
        Random walk coefficient : compute the random walk coefficient based on RRWP positional encoding
    """
   # fetch number of coefficient to compute
    n = data.num_nodes
    walk_length = cfg.posenc_RoGPE.coeffs.k_hop

    output_shape = (walk_length - 1,)
    cfg.posenc_RoGPE.coeffs.n_coeffs = walk_length - 1

    coeffs_ = get_rw_landing_probs(range(1, walk_length), data.edge_index, num_nodes=n)

    return coeffs_

def compute_eigen_coefficients(data, cfg):
    """
        Eigen coefficients : compute eigenvectors/values
    """
    # fetch number of coefficient to compute
    n = data.num_nodes
    d = cfg.posenc_RoGPE.coeffs.k_hop # to be changed

    output_shape = (d,)
    cfg.posenc_RoGPE.coeffs.n_coeffs = d

    if data.is_undirected():
        undir_edge_index = data.edge_index
    else:
        undir_edge_index = to_undirected(data.edge_index)

    L = to_scipy_sparse_matrix(
        *get_laplacian(undir_edge_index, normalization="sym", num_nodes=n)
    )
    evals_sn, evects_sn = np.linalg.eigh(L.toarray())
    eigvals, eigvecs = get_lap_decomp_stats(
        evals=evals_sn, evects=evects_sn,
        max_freqs=d+1)

    eigvals = eigvals.reshape(eigvecs.shape)

    eigvecs = eigvecs[:, 1:]
    eigvals = eigvals[:, 1:]

    # coeffs_ = torch.cat([eigvecs, eigvals], dim=1)

    coeffs_ = eigvecs

    coeffs_[coeffs_.isnan()] = 0.

    return coeffs_

def compute_spe_coefficients(data, cfg):
    """
        SPE coefficients : compute eigenvectors/values
    """
    # fetch number of coefficient to compute
    n = data.num_nodes
    d = cfg.posenc_RoGPE.coeffs.k_hop # to be changed

    output_shape = (2*d,)
    cfg.posenc_RoGPE.coeffs.n_coeffs = 2*d

    if data.is_undirected():
        undir_edge_index = data.edge_index
    else:
        undir_edge_index = to_undirected(data.edge_index)

    L = to_scipy_sparse_matrix(
        *get_laplacian(undir_edge_index, normalization="sym", num_nodes=n)
    )
    evals_sn, evects_sn = np.linalg.eigh(L.toarray())
    eigvals, eigvecs = get_lap_decomp_stats(
        evals=evals_sn, evects=evects_sn,
        max_freqs=d)

    eigvals = eigvals.reshape(eigvecs.shape)

    data.eigvecs = eigvecs

    data.eigvals = eigvals[0].unsqueeze(0)

    return eigvecs

def add_rogpe(data, cfg, attr_name_coeffs="coeffs"):
    """
        coeff_function takes as input data and cfg and return a (n x M) tensor
    """

    coeff_function = None
    coeff_func_name = cfg.posenc_RoGPE.coeffs.func_name
    if coeff_func_name == "structure":
        coeff_function = compute_structure_coefficients
    elif coeff_func_name == "distance":
        coeff_function = compute_distance_coefficients
    elif coeff_func_name == "random_walk":
        coeff_function = compute_random_walk_coefficients
    elif coeff_func_name == "eigen":
        coeff_function = compute_eigen_coefficients
    elif coeff_func_name == "spe":
        # special case 
        coeff_function = compute_spe_coefficients
    else:
        raise ValueError(f"Unknown coeff function name {coeff_func_name}")


    if not cfg.posenc_RoGPE.coeffs.other_pe:
        coeffs = coeff_function(data, cfg)
        data = add_node_attr(data, coeffs, attr_name=attr_name_coeffs)
    
    # adapting Sun et al. 2023
    angle_dim = cfg.gt.dim_hidden // 2
    if cfg.posenc_RoGPE.mult_term:
        data.degree = degree(data.edge_index[0], num_nodes=data.num_nodes)
        g = 0.4
        T = torch.arange(0, angle_dim) / angle_dim
        T = (T + g)/(1. + g)
        T = T[None, :].pow(data.degree[:,None])
        data.mult_term = T
    else:
        data.mult_term = torch.ones(data.num_nodes, angle_dim)

    data = add_k_hop_edge_index(data, cfg.posenc_RoGPE.gamma.gamma_weight, cfg.posenc_RoGPE.gamma.gamma_range)

    return data