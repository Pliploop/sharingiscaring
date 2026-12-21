from typing import List

import torch
import torch.nn as nn

from src.networks.mlp import _unpack_sequence_input, make_last_layer


def _make_activation(activation: bool | str | nn.Module):
    if activation is True:
        return "gelu"
    if activation is False:
        return nn.Identity()
    return activation


def _make_norm(normalization: bool | nn.Module, dim: int) -> nn.Module:
    if normalization is True:
        return nn.LayerNorm(dim)
    if normalization is False:
        return nn.Identity()
    if isinstance(normalization, nn.Module):
        return normalization
    raise TypeError(f"Unsupported normalization={normalization!r}. Expected bool or nn.Module.")


def _make_padding_mask(mask: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None

    mask = mask.to(device=x.device)
    if mask.ndim == 3 and mask.size(-1) == 1:
        mask = mask.squeeze(-1)
    if mask.shape != x.shape[:2]:
        raise ValueError(f"Expected mask shape {x.shape[:2]}, got {mask.shape}.")

    cls_mask = torch.ones(mask.size(0), 1, device=mask.device, dtype=torch.bool)
    mask = torch.cat([cls_mask, mask.bool()], dim=1)
    return ~mask


class TransformerProjector(nn.Module):
    def __init__(
            self,
            dims: List[int],
            depth: int = 2,
            num_heads: int = 8,
            mlp_ratio: float = 4.0,
            dropout: float = 0.0,
            activation: bool | str | nn.Module = True,
            normalization: bool | nn.Module = True,
            last_layer: str | nn.Module | None = None,
            norm_first: bool = True,
            bias: bool = True
    ):
        super().__init__()
        dims = list(dims)
        if len(dims) < 2:
            raise ValueError("TransformerProjector expects dims=[in_dim, ..., out_dim].")
        if depth < 1:
            raise ValueError("TransformerProjector depth must be >= 1.")

        self.in_dim = dims[0]
        self.out_dim = dims[-1]
        self.model_dim = dims[1] if len(dims) > 2 else self.out_dim
        if self.model_dim % num_heads != 0:
            raise ValueError(f"model_dim={self.model_dim} must be divisible by num_heads={num_heads}.")

        self.input_proj = nn.Identity() if self.in_dim == self.model_dim else nn.Linear(self.in_dim, self.model_dim, bias=bias)
        self.cls_token = nn.Parameter(torch.empty(1, 1, self.model_dim))

        layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=num_heads,
            dim_feedforward=int(self.model_dim * mlp_ratio),
            dropout=dropout,
            activation=_make_activation(activation),
            batch_first=True,
            norm_first=norm_first,
            bias=bias,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = _make_norm(normalization, self.model_dim)
        self.output_proj = nn.Identity() if self.model_dim == self.out_dim else nn.Linear(self.model_dim, self.out_dim, bias=True)
        self.last_layer = make_last_layer(last_layer, self.out_dim)

        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x, mask = _unpack_sequence_input(x)
        if x.ndim == 2:
            x = x.unsqueeze(1)
            mask = None
        elif x.ndim != 3:
            raise ValueError(f"TransformerProjector expects a 2D or 3D tensor, got shape {x.shape}.")

        x = self.input_proj(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x, src_key_padding_mask=_make_padding_mask(mask, x[:, 1:]))
        x = self.output_proj(self.norm(x[:, 0]))

        if self.last_layer is not None:
            x = self.last_layer(x)
        return x
