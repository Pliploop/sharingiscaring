import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import os


log = logging.getLogger(__name__)


class NormalizeLastDim(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


def _map_embedding(x, fn):
    if isinstance(x, tuple):
        return (fn(x[0]), *x[1:])
    return fn(x)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if x.ndim <= 2:
        return x

    if mask is None:
        return x.mean(dim=-2)

    mask = mask.to(device=x.device)
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=x.dtype)

    pooled = (x * mask).sum(dim=-2)
    denom = mask.sum(dim=-2).clamp_min(torch.finfo(x.dtype).eps)
    return pooled / denom


def _as_embedding_tensor(x):
    if isinstance(x, tuple):
        mask = x[1] if len(x) > 1 else None
        return _masked_mean(x[0], mask)
    return _masked_mean(x)


class SiameseArm(nn.Module):
    def __init__(
            self,
            encoder: nn.Module,
            projector: nn.Module | None = None,
            transform: nn.Module | None = None,
            normalize_representations: bool = False,
            normalize_projections: bool = False,
            normalize_predictions: bool | None = None,
            freeze_encoder: bool = False,
            checkpoint_path: str | None = None
    ):
        super(SiameseArm, self).__init__()

        # networks
        self.encoder = encoder
        self.projector = projector
        self.transform = transform or nn.Identity()

        # normalizations
        self.normalize_y = NormalizeLastDim() if normalize_representations else nn.Identity()
        self.normalize_z = NormalizeLastDim() if normalize_projections else nn.Identity()
        if normalize_predictions is None:
            self.normalize_q = self.normalize_z
        else:
            self.normalize_q = NormalizeLastDim() if normalize_predictions else nn.Identity()

        if checkpoint_path:
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))["state_dict"]
                try:
                    self.load_state_dict(checkpoint)
                except RuntimeError as e:
                    log.warning(e)
                    self.load_state_dict(checkpoint, strict=False)
            else:
                log.warning(f"Checkpoint not found at {checkpoint_path}")

        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            for p, param in self.encoder.named_parameters():
                param.requires_grad = False

    def forward(self, x, return_dict=False, fine_grained=False):
        if self.freeze_encoder:
            self.encoder.eval()  # Lightning by default puts everything in training mode during training

        try:
            y = self.encoder(x, return_dict=return_dict)
        except TypeError as exc:
            if "unexpected keyword argument 'return_dict'" not in str(exc):
                raise
            y = self.encoder(x)
        y_fine = None

        if isinstance(y, dict):
            y_fine = y.get("fine")
            y = self.normalize_y(y["pooled"])
        else:
            y = _map_embedding(y, self.normalize_y)

        if self.projector is None:
            return _as_embedding_tensor(y), None, None

        z = self.projector(y)
        z = self.normalize_z(z)

        q = self.transform(z)
        q = self.normalize_q(q)

        if y_fine is not None:
            y_fine = self.normalize_y(y_fine)
            return _as_embedding_tensor(y), z, q, y_fine, None, None

        return _as_embedding_tensor(y), z, q

    @property
    def out_features(self):
        if hasattr(self.projector, "out_dim"):
            return self.projector.out_dim
        return self.projector.weight.size(1)
