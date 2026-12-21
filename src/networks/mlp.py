import warnings
from typing import Any, List

import torch
import torch.nn as nn
from torch.nn.functional import normalize


class Normalize(nn.Module):
    def forward(self, x):
        return normalize(x)


class MeanCenter(nn.Module):
    def forward(self, x):
        return x - x.mean(dim=0, keepdim=True)


class RunningMeanCenter(nn.Module):
    def __init__(self, num_features: int, momentum: float = 0.99):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(1, num_features))

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0, keepdim=True)
            self.running_mean.mul_(self.momentum).add_(batch_mean.detach(), alpha=1 - self.momentum)
            mean = batch_mean
        else:
            mean = self.running_mean
        return x - mean


def make_last_layer(last_layer: str | nn.Module | None, num_features: int) -> nn.Module | None:
    if isinstance(last_layer, str):
        if last_layer == "mean":
            return MeanCenter()
        if last_layer == "runningmean":
            return RunningMeanCenter(num_features)
        if last_layer == "batchnorm":
            return nn.BatchNorm1d(num_features, affine=False)
        if last_layer == "layernorm":
            return nn.LayerNorm(num_features, elementwise_affine=False)
        raise ValueError(
            f"Unsupported last_layer='{last_layer}'. "
            "Expected one of: 'mean', 'runningmean', 'batchnorm', 'layernorm'."
        )
    return last_layer


class MLP(nn.Module):
    def __init__(
            self,
            dims: List[int],
            activation: bool | nn.Module = True,
            normalization: bool | nn.Module = True,
            last_layer: str | nn.Module | None = None,
            normalize_first: int = -1,
            dropout: float = 0.0,
            bias: bool | None = None,
            pool: str | nn.Module | None = None
    ):
        r"""Generic and customizable multi-layer perceptron

        Args:
            dims: list of channels of each layer.
                For a d-deep MLP, d+1 channels should be provided (input channels + one per layer)
            activation: activation function between each linear layer.
                True stands for inplace ReLU and False for no activation at all.
            normalization: normalization between each layer (batchnorm, layernorm...).
                True stands for BatchNorm1d and False for no normalization at all.
            last_layer: eventual final layer applied after the last linear layer.
                Can be an `nn.Module` or one of: "mean", "runningmean", "batchnorm", "layernorm".
            bias: whether linear layers should have bias. By default, we add bias when there is no normalization.
                The last layer always have a bias.
        """
        super().__init__()
        dims = list(dims)

        self.in_dim = dims[0]
        self.out_dim = dims[-1]
        self.pool = self._make_pool(pool)

        if len(dims) <= 2:
            if activation or normalization:
                warnings.warn(f"Defined an MLP with only {len(dims)-1} layers. "
                              f"`activation_fn` and `norm_fn` will be ignored.")

        # define activation layer
        if activation is True:
            activation = nn.ReLU(inplace=True)

        # define batch-norm layer
        if normalization is True:
            normalization = nn.BatchNorm1d
        elif isinstance(normalization, nn.Module):
            normalization = normalization.__class__

        last_layer = make_last_layer(last_layer, self.out_dim)

        # useless to add bias just before a batch-norm layer but add the option for completeness
        if bias is None:
            bias = not normalization

        layers = []

        output_dim = dims.pop()

        for i in range(len(dims) - 1):
            in_dim, out_dim = dims[i], dims[i+1]
            layers.append(nn.Linear(in_dim, out_dim, bias=bias))
            if i == normalize_first:
                layers.append(Normalize())
            else:
                if normalization:
                    layers.append(normalization(out_dim))
                if activation:
                    layers.append(activation)
                if dropout > 0:
                    layers.append(nn.Dropout(p=dropout))

        layers.append(nn.Linear(dims.pop(), output_dim, bias=True))

        if last_layer is not None:
            layers.append(last_layer)

        self.sequential = nn.Sequential(*layers)

    @staticmethod
    def _make_pool(pool: str | nn.Module | None) -> nn.Module | None:
        if pool is None or pool is False:
            return None
        if isinstance(pool, nn.Module):
            return pool
        if not isinstance(pool, str):
            raise TypeError(f"Unsupported pool={pool!r}. Expected None, str, or nn.Module.")

        pool = pool.lower()
        if pool in {"avg", "mean"}:
            return GeMPool(p=1.0, learn_p=False)
        if pool == "gem":
            return GeMPool()
        raise ValueError("Unsupported pool. Expected one of: 'avg', 'mean', 'gem'.")

    def forward(self, x):
        if self.pool is not None:
            x = self.pool(x)
        return self.sequential(x)


def _unpack_sequence_input(x: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    if torch.is_tensor(x):
        return x, None

    if isinstance(x, tuple):
        if len(x) == 0:
            raise ValueError("Cannot pool an empty sequence input.")
        mask = x[1] if len(x) > 1 else None
        return x[0], mask

    raise TypeError(
        f"Unsupported sequence input type {type(x)!r}. "
        "Expected a Tensor or a (tensor, mask) tuple."
    )


def _expand_mask(mask: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None

    mask = mask.to(device=x.device)
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    return mask.to(dtype=x.dtype)


class GeMPool(nn.Module):
    def __init__(
            self,
            p: float = 3.0,
            learn_p: bool = True,
            eps: float = 1e-6,
            min_p: float = 1e-6,
            dim: int = -2
    ):
        super().__init__()
        self.eps = eps
        self.min_p = min_p
        self.dim = dim

        p = torch.tensor(float(p))
        if learn_p:
            self.p = nn.Parameter(p)
        else:
            self.register_buffer("p", p)

    def forward(self, x):
        x, mask = _unpack_sequence_input(x)
        if x.ndim <= 2:
            return x

        p = self.p.clamp_min(self.min_p)
        powered = x.sign() * x.abs().clamp_min(self.eps).pow(p)

        mask = _expand_mask(mask, x)
        if mask is None:
            pooled = powered.mean(dim=self.dim)
        else:
            powered = powered * mask
            denom = mask.sum(dim=self.dim).clamp_min(torch.finfo(x.dtype).eps)
            pooled = powered.sum(dim=self.dim) / denom

        return pooled.sign() * pooled.abs().clamp_min(self.eps).pow(1.0 / p)
