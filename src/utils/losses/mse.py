import torch
import torch.nn as nn
import torch.nn.functional as F


class MSELoss(nn.Module):
    r"""
    """
    def __init__(self,
                 ssl_weight: float = 0.5,
                 normalize_targets: bool = False,
                 normalize_predictions: bool = False):
        super(MSELoss, self).__init__()
        self.ssl_weight = ssl_weight  # if 1, only multimodal loss, if 0, only unimodal loss
        self.normalize_z = F.normalize if normalize_targets else nn.Identity()
        self.normalize_q = F.normalize if normalize_predictions else nn.Identity()

    def forward(self, q_a: torch.Tensor | None, q_t: torch.Tensor | None, z_a_ema: torch.Tensor, z_t_ema: torch.Tensor):
        r"""Computation of the byol loss
        """
        z_a_ema = F.normalize(z_a_ema)
        z_t_ema = F.normalize(z_t_ema)
        target = self.normalize_z((z_a_ema + z_t_ema) / 2)
        
        if q_a is not None:
            q_a = self.normalize_q(q_a)
            audio_loss = F.mse_loss(q_a, target)
        else:
            audio_loss = self.zeros(target)

        if q_t is not None:
            q_t = self.normalize_q(q_t)
            text_loss = F.mse_loss(q_t, target)
        else:
            text_loss = self.zeros(target)

        all_loss = audio_loss + text_loss
        
        out_ = {
            "audio_loss": audio_loss,
            "text_loss": text_loss,
            "total_loss": all_loss
        }
        
        return out_
    
    def zeros(self, q):
        return torch.zeros((), dtype=q.dtype, device=q.device)
