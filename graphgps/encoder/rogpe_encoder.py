
'''
    The RoGPE encoder for GPS
'''
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import (
    register_edge_encoder,
    register_node_encoder,
)
from torch_geometric.utils import unbatch
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_scatter import scatter
import warnings

from time import time

from graphgps.network.mlp import MLP, MultiMLP, MultiFrequencyMLP
from graphgps.network.deepset import DeepSets, MultiDeepSets
from graphgps.network.gin import GIN

def aggregate_k_hop(batch, angles, k, aggregation='sum'):
    device = torch.device(angles.device)
    if k < 1:
        return angles

    f = lambda k : np.exp(-k)

    enhanced_angles = angles
    step_k = torch.zeros_like(enhanced_angles).to(device)
    cumsum = torch.ones((enhanced_angles.size(0), 1)).to(device)
    cumsum_temp = torch.zeros_like(cumsum).to(device)

    row, col = batch['edge_index_1']
    weight = batch['edge_weight_1']

    scatter(angles[col] * f(1) * weight[col], row, out=step_k, dim=0, reduce=aggregation)
    scatter((weight[col] * f(1)).abs(), row, out=cumsum_temp, dim=0, reduce='sum')

    cumsum += cumsum_temp
    enhanced_angles += step_k

    for k_ in range(2, k + 1):
        row, col = batch[f'edge_index_{k_}']
        weight = batch[f'edge_weight_{k_}']

        scatter(angles[col] * f(k_) * weight[col], row, out=step_k, dim=0, reduce=aggregation)
        scatter((weight[col] * f(k_)).abs(), row, out=cumsum_temp, dim=0, reduce='sum')

        cumsum += cumsum_temp
        enhanced_angles += step_k   

    # enhanced_angles = enhanced_angles / cumsum

    return enhanced_angles

class AngleNetwork(nn.Module):

    def __init__(self, network, **kwargs):
        super().__init__()
        self.fc = network(**kwargs)
        self.final_activation = nn.Tanh()
        self.factor = nn.Parameter(torch.tensor([cfg.posenc_RoGPE.phis.angle_factor])) #learnable
        #self.factor = cfg.posenc_RoGPE.phis.angle_factor #fixed

    def forward(self, X):
        return np.pi * self.final_activation(self.factor * self.fc(X))

    @property
    def out_dims(self) -> int:
        return self.fc.out_dims
#
#
#
#
# Encoders for coefficients methods in RoGPE
#
#
#
#

@register_node_encoder('RoGPE')
class RoGPENodeEncoder(torch.nn.Module):
    """
        RoGPE encoder for coeffs : given coefficient, compute the rotation angle for each node
    """

    def __init__(self, dim_emb=0, expand_x=False):
        super().__init__()

        param_gen = cfg.posenc_RoGPE
        param_coeffs = cfg.posenc_RoGPE.coeffs
        param_phis = cfg.posenc_RoGPE.phis
        param_gamma = cfg.posenc_RoGPE.gamma

        # general parameters
        self.non_overlapping_rotation = param_gen.non_overlapping_rotation
        self.input_pe_dim = param_coeffs.input_pe_dim
        self.input_pe_name = self.choose_input_pe(param_coeffs.input_pe) if param_coeffs.other_pe else 'coeffs'
        self.duplicate_angles = param_gen.duplicate_angles

        # model parameters
        self.in_dim = param_coeffs.n_coeffs if not param_coeffs.other_pe else param_coeffs.input_pe_dim
        self.angle_model_out_dim = cfg.gt.dim_hidden // 2 if not self.non_overlapping_rotation else (cfg.gt.dim_hidden - self.input_pe_dim) // 2
        self.out_dim = cfg.gt.dim_hidden // 2
        self.n_layers = param_phis.phis_layers
        self.hidden_dim = param_phis.phis_hidden_dim
        self.use_bias = True
        self.dropout = param_phis.dropout
        self.use_bn = param_gen.use_bn
        self.angle_model = param_phis.angle_model

        # aggregtation parameters
        self.gamma_aggregate = param_gamma.gamma_aggregation
        self.gamma_range = param_gamma.gamma_range

        if self.duplicate_angles:
            self.fc = self.choose_model(param_phis)
            self.fc_1 = nn.Identity()
            self.fc_2 = nn.Identity()
        else:
            self.fc = nn.Identity()
            self.fc_1 = self.choose_model(param_phis)
            self.fc_2 = self.choose_model(param_phis)

        print(f"RoGPE node encoding model has {params_count(self)} parameters")

    def choose_input_pe(self, input_pe_name):
        if input_pe_name in ['RWSE', 'HKdiagSE', 'ElstaticSE']:
            return 'pestat_' + input_pe_name
        
        if input_pe_name in ['LapPE']:
            return 'pestat_' + input_pe_name
        
        return 'coeffs'

    def choose_model(self, param_phis):
        fc = None
        if self.angle_model == 'MLP':
            fc = AngleNetwork(MLP, n_layers=self.n_layers, in_dims=self.in_dim, hidden_dims=self.hidden_dim,
                          out_dims=self.angle_model_out_dim, use_bn=self.use_bn, activation=param_phis.phis_activation, dropout_prob=self.dropout)
        elif self.angle_model == 'DeepSet':
            fc = AngleNetwork(DeepSets, in_dim=self.in_dim, hidden_dim=self.hidden_dim, out_dim=self.angle_model_out_dim,
                               n_layers=self.n_layers)
        elif self.angle_model == 'MultiMLP':
            fc = AngleNetwork(MultiMLP, n_layers=self.n_layers, in_dims=self.in_dim, hidden_dims=self.hidden_dim,
                          out_dims=self.angle_model_out_dim, use_bn=self.use_bn, activation=param_phis.phis_activation, dropout_prob=self.dropout,
                          n_models=param_phis.n_phis, model_aggregation=param_phis.phis_aggregate)
        elif self.angle_model == 'MultiDeepSets':
            fc = AngleNetwork(MultiDeepSets, n_layers=self.n_layers, in_dims=self.in_dim, hidden_dims=self.hidden_dim,
                          out_dims=self.angle_model_out_dim, use_bn=self.use_bn, activation=param_phis.phis_activation, dropout_prob=self.dropout,
                          n_models=param_phis.n_phis, model_aggregation=param_phis.phis_aggregate)
        elif self.angle_model == 'MultiFrequencyMLP':
            fc = AngleNetwork(MultiFrequencyMLP, n_layers=self.n_layers, in_dims=self.in_dim, hidden_dims=self.hidden_dim,
                          out_dims=self.angle_model_out_dim, use_bn=self.use_bn, activation=param_phis.phis_activation, dropout_prob=self.dropout,
                          n_models=param_phis.n_phis)
        else:
            raise ValueError(f'{self.angle_model} is not a known model')
        
        return fc
    
    def forward(self, batch):
        if sum([p.isnan().sum() for p in self.parameters()]):
            warnings.warn("Nan parameters has been found in node angle network model")

        X = batch.get(self.input_pe_name)

        if self.duplicate_angles:
            # Compute nodes angles
            X = self.fc(X)

            #debug
            # batch.node_rotation_angles_indep = X.clone()

            # Enhance nodes angles by aggregating them with their neighbors'
            X = aggregate_k_hop(batch, X, self.gamma_range, self.gamma_aggregate)

            if self.non_overlapping_rotation:
                X = torch.cat((X, torch.zeros((X.size(0), self.input_pe_dim // 2), device=X.device)), dim=1)

            batch.node_rotation_angles = X
        else:
            # Compute nodes angles
            X_1 = self.fc_1(X)
            X_2 = self.fc_2(X)

            # debug
            # batch.query_rotation_angles_indep = X_1.clone()
            # batch.key_rotation_angles_indep = X_2.clone()

            # Enhance nodes angles by aggregating them with their neighbors'
            X_1 = aggregate_k_hop(batch, X_1, self.gamma_range, self.gamma_aggregate)
            X_2 = aggregate_k_hop(batch, X_2, self.gamma_range, self.gamma_aggregate)

            if self.non_overlapping_rotation:
                X_1 = torch.cat((X_1, torch.zeros((X_1.size(0), self.input_pe_dim // 2), device=X_1.device)), dim=1)
                X_2 = torch.cat((X_2, torch.zeros((X_2.size(0), self.input_pe_dim // 2), device=X_2.device)), dim=1)

            batch.query_rotation_angles = X_1
            batch.key_rotation_angles = X_2

        return batch

    def __repr__(self):
        return f"{self.__class__.__name__}" \
               f"{self.fc.__repr__()}," \
               f"{self.fc_1.__repr__()}, " \
               f"{self.fc_2.__repr__()}"
