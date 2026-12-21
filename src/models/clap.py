from typing import Type

import torch
import torch.nn as nn

from .base import BaseModule


class CLAP(BaseModule):
    """Contrastive (InfoNCE, CLIP-style) dual encoder: SiameseArm towers, loss on the projections (`CLAPLoss`, gathered
    across ranks). Evaluation by callbacks through `retrieval_features` (FullPoolRetrieval); no validation_step."""

    retrieval_pairs = [("projection", "za", "zt", ("t2a", "a2t"))]

    def __init__(self, audio_encoder: nn.Module, text_encoder: nn.Module, loss_fn: nn.Module, optimizer: Type,
                 scheduler: Type | None = None, compile: bool = False, **kwargs):
        super().__init__(audio_encoder, text_encoder, loss_fn, optimizer, scheduler, compile, **kwargs)
        self.save_hyperparameters(ignore=["audio_encoder", "text_encoder", "loss_fn", "optimizer", "scheduler"])

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        xa, xt, *_ = batch
        _, za, _ = self.audio_encoder(xa)
        _, zt, _ = self.text_encoder(xt)
        loss_dict = self.loss_fn(za, zt)
        self.log_dict({f"loss/train/{k}": v for k, v in loss_dict.items()})
        self.log("loss/train/temperature", self.loss_fn.logit_scale.detach())
        return loss_dict["total_loss"]

    @torch.no_grad()
    def retrieval_features(self, xa=None, xt=None) -> dict:
        out = {}
        if xa is not None:
            out["za"] = self.audio_encoder(xa)[1]
        if xt is not None:
            out["zt"] = self.text_encoder(xt)[1]
        return out
