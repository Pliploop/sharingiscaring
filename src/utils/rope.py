import logging
from typing import Literal

import torch
import torch.nn as nn


log = logging.getLogger(__name__)


class VisionRotaryEmbedding(nn.Module):
    """
    ONNX-safe 2D RoPE (real-only implementation).
    Strongly inspired by Naver's RoPE-ViT.
    See https://github.com/naver-ai/rope-vit/blob/main/models/vit_rope.py

    Supports:
        - axial (deterministic)
        - mixed (learnable per-head)

    Assumptions:
        height is fixed
        width varies
        input shape: [B, N, H, D]
        N = height * width
        D % 4 == 0
    """
    def __init__(self, head_dim: int, freq_patches: int, num_heads: int,
                 rope_type: Literal["axial", "mixed"] = "axial",
                 theta: float = 10000.0):
        super().__init__()

        assert rope_type in ["axial", "mixed"]
        assert head_dim % 4 == 0

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.freq_patches = freq_patches
        self.rope_type = rope_type

        self.freq_dim = head_dim // 4
        self.half_dim = head_dim // 2

        # Base frequency bands (never change)
        base_freqs = 1.0 / (
            theta ** (torch.arange(0, self.freq_dim).float() / self.freq_dim)
        )
        self.register_buffer("base_freqs", base_freqs)

        # Mixed mode learnable params
        if rope_type == "mixed":
            freqs_x_all = []
            freqs_y_all = []

            for _ in range(num_heads):
                angle = torch.rand(1) * 2 * torch.pi

                fx = torch.cat(
                    [base_freqs * torch.cos(angle),
                     base_freqs * torch.cos(torch.pi / 2 + angle)],
                    dim=-1,
                )
                fy = torch.cat(
                    [base_freqs * torch.sin(angle),
                     base_freqs * torch.sin(torch.pi / 2 + angle)],
                    dim=-1,
                )

                freqs_x_all.append(fx)
                freqs_y_all.append(fy)

            self.freqs_x = nn.Parameter(torch.stack(freqs_x_all, dim=0))
            self.freqs_y = nn.Parameter(torch.stack(freqs_y_all, dim=0))

        # Cache
        self._cached_width = None
        self._cached_cos = None
        self._cached_sin = None

    # -----------------------------------------------------
    # Build sin/cos for given width
    # -----------------------------------------------------
    def _build_cache(self, T: int, device):
        F = self.freq_patches
        N = T * F

        index = torch.arange(N, device=device).float()
        f = index % F
        t = torch.div(index, F, rounding_mode="floor")

        if self.rope_type == "axial":
            freqs_f = torch.outer(f, self.base_freqs)
            freqs_t = torch.outer(t, self.base_freqs)

            phase = torch.cat([freqs_f, freqs_t], dim=-1)  # [N, D/2]

            cos = torch.cos(phase).view(1, N, 1, self.half_dim)
            sin = torch.sin(phase).view(1, N, 1, self.half_dim)

        else:  # mixed
            phase_f = f[:, None, None] * self.freqs_x[None, :, :]
            phase_t = t[:, None, None] * self.freqs_y[None, :, :]

            phase = phase_f + phase_t  # [N, H, D/2]

            cos = torch.cos(phase).unsqueeze(0)
            sin = torch.sin(phase).unsqueeze(0)

        return cos, sin

    def _gather_cached_cos_sin(self, mask: torch.Tensor):
        batch_size, num_kept = mask.shape[0], int(mask[0].sum().item())
        num_heads = self.num_heads if self.rope_type == "mixed" else 1
        
        cos = self._cached_cos.expand(batch_size, -1, -1, -1)
        sin = self._cached_sin.expand(batch_size, -1, -1, -1)
        gather_mask = mask.unsqueeze(-1).unsqueeze(-1)

        cos = cos.masked_select(gather_mask).view(batch_size, num_kept, num_heads, self.half_dim)
        sin = sin.masked_select(gather_mask).view(batch_size, num_kept, num_heads, self.half_dim)

        return cos, sin

    # -----------------------------------------------------
    # Forward
    # -----------------------------------------------------
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        x: [B, N, H, D]
        """

        B, N, H, D = x.shape
        if mask is None:
            T = N // self.freq_patches
        else:
            mask = mask.to(device=x.device, dtype=torch.bool)
            T = mask.size(1) // self.freq_patches

        if (self._cached_width != T) or (self._cached_cos is None):
            cos, sin = self._build_cache(T, x.device)
            self._cached_cos = cos
            self._cached_sin = sin
            self._cached_width = T

        if mask is None:
            cos = self._cached_cos
            sin = self._cached_sin
        else:
            cos, sin = self._gather_cached_cos_sin(mask)

        # Split into even/odd pairs
        x = x.view(B, N, H, self.half_dim, 2)
        x_even, x_odd = x.unbind(dim=-1)

        # Apply rotation
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        out = torch.stack((out_even, out_odd), dim=-1)
        out = out.view(B, N, H, D)

        return out
