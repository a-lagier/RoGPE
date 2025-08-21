import torch
from torch import nn
import warnings


class DeepSets(nn.Module):
    layers: nn.ModuleList

    def __init__(self, n_layers: int, in_dims: int, hidden_dims: int, out_dims: int, activation: str) -> None:
        super().__init__()

        self.layers = nn.ModuleList()
        prev_dims = in_dims
        for _ in range(n_layers - 1):
            layer = DeepSetsLayer(prev_dims, hidden_dims, activation)
            self.layers.append(layer)
            prev_dims = hidden_dims

        # layer = DeepSetsLayer(hidden_dims, out_dims, activation='id') # drop last activation
        layer = DeepSetsLayer(prev_dims, out_dims, activation)
        self.layers.append(layer)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        :param X: Input feature matrix. [B, N, D_in]
        :return: Output feature matrix. [B, N, D_out]
        """
        for layer in self.layers:
            X = layer(X)   # [B, N, D_hid] or [B, N, D_out]
        return X           # [B, N, D_out]


class DeepSetsLayer(nn.Module):
    fc_one: nn.Linear
    fc_all: nn.Linear
    activation: nn.Module

    def __init__(self, in_dims: int, out_dims: int, activation: str) -> None:
        super().__init__()
        self.fc_curr = nn.Linear(in_dims, out_dims, bias=True)
        self.fc_all = nn.Linear(in_dims, out_dims, bias=False)

        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=False)
        elif activation == 'id':
            self.activation = nn.Identity()
        else:
            raise ValueError("Invalid activation!")

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        :param X: Input feature matrix. [B, N, D_in]
        :return: Output feature matrix. [B, N, D_out]
        """
        Z_curr = self.fc_curr(X)                          # [B, N, D_out]
        Z_all = self.fc_all(X.sum(dim=1, keepdim=True))   # [B, 1, D_out]
        # Z_all = self.fc_all(X.max(dim=1, keepdim=True)[0])   # [B, 1, D_out]
        X = Z_curr + Z_all                                # [B, N, D_out]
        return self.activation(X)                         # [B, N, D_out]

class MultiDeepSets(nn.Module):
    def __init__(
        self, n_layers: int, in_dims: int, hidden_dims: int, out_dims: int, use_bn: bool, activation: str,
        dropout_prob: float, norm_type: str = "batch", n_models: int = 5, model_aggregation: str = "none"
    ) -> None:
        super().__init__()

        self.n_models = out_dims if model_aggregation == "none" else n_models
        self.model_aggregation = model_aggregation
        model_out_dim = 1 if model_aggregation == "none" else out_dims


        self.models = nn.ModuleList()
        for _ in range(self.n_models):
            model = DeepSets(in_dim=in_dims, hidden_dim=hidden_dims, 
                        out_dim=model_out_dim, n_layers=n_layers, activation='relu')
            self.models.append(model)


    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        :param X: Input feature matrix. [***, D_in]
        :return: Output feature matrix. [***, D_out]
        """
        output = []
        for model in self.models:
            output.append(model(X).unsqueeze(-1))      # [***, 1 or D_out]
        
        X = torch.cat(output, dim=-1)

        if self.model_aggregation == "sum":
            X = torch.sum(X, dim=-1)
        elif self.model_aggregation == "mean":
            X = torch.mean(X, dim=-1)
        elif self.model_aggregation == "none":
            pass

        return X
