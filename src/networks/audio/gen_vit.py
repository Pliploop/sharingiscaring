"""Pre-norm RoPE Transformer for the GenRQ family (BEST-RQ-2.1/2.2 block recipe), assembled from timm layers.

timm `AttentionRope` (QK-norm, bias-free, prefix tokens left unrotated), `SwiGLU`, `RmsNorm`, `DropPath`; RoPE
angles from arbitrary per-sample patch indices (`rope_cos_sin`, as in `WaveformViT`), so masked or dropped layouts
keep their true positions. Register tokens are prefix tokens: they carry no position, so attention to them is
translation invariant and they exist even when no patch is visible. Inputs are token embeddings, so the caller decides
what each position holds (a tokenized patch, a noised patch, a learned mask token).
"""
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
from timm.layers import DropPath, Mlp, RmsNorm, SwiGLU
from timm.layers.attention import AttentionRope

from src.networks.audio.wave_vit import rope_cos_sin


class GenBlock(nn.Module):
    """timm pre-norm residual block: RmsNorm -> AttentionRope(QK-norm, no biases) -> RmsNorm -> SwiGLU(no biases).

    With `cond_dim`, DiT's adaLN-zero: a per-token conditioning vector y (flow time, later + text) gives a shift and
    scale after each norm and a gate on each residual branch; the gates start at zero, so every block starts as the
    identity."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, num_prefix_tokens: int, drop_path: float = 0.0,
                 cond_dim: int | None = None):
        super().__init__()
        self.norm1 = RmsNorm(dim)
        self.attn = AttentionRope(dim, num_heads, qkv_bias=False, proj_bias=False, qk_norm=True,
                                  norm_layer=nn.LayerNorm, num_prefix_tokens=num_prefix_tokens, rotate_half=True)
        self.norm2 = RmsNorm(dim)
        self.mlp = SwiGLU(dim, hidden_features=int(dim * mlp_ratio), bias=False, align_to=64)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim)) if cond_dim else None

    def forward(self, x: torch.Tensor, rope: torch.Tensor, y: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.ada is None:
            x = x + self.drop_path(self.attn(self.norm1(x), rope=rope, attn_mask=mask))
            return x + self.drop_path(self.mlp(self.norm2(x)))
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(y).chunk(6, dim=-1)
        x = x + self.drop_path(gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1, rope=rope, attn_mask=mask))
        return x + self.drop_path(gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2))


class TimeEmbedding(nn.Module):
    """t in [0, 1] (any shape) -> (..., dim): sinusoidal features of 1000 t through a timm Mlp (DiT embedder)."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = Mlp(freq_dim, hidden_features=dim, out_features=dim, act_layer=nn.SiLU)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        angles = 1000.0 * t.float()[..., None] * freqs
        return self.mlp(torch.cat([angles.cos(), angles.sin()], dim=-1))


class _AdaLNResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(width, hidden_features=width, out_features=width, act_layer=nn.SiLU)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(y).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowHead(nn.Module):
    """Per-token flow head (MAR's `SimpleMLPAdaLN`, Li et al. 2024, with an x-prediction output): maps a noisy target
    token x_t, its flow time t and a conditioning vector c (the predictor output at that slot) to the clean target."""

    def __init__(self, target_dim: int, cond_dim: int, width: int = 1024, depth: int = 3):
        super().__init__()
        self.inp = nn.Linear(target_dim, width)
        self.cond = nn.Linear(cond_dim, width)
        self.time = TimeEmbedding(width)
        self.blocks = nn.ModuleList([_AdaLNResBlock(width) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, target_dim)
        for layer in (self.ada[1], self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x_t (..., target_dim), t (...), c (..., cond_dim) -> x̂ (..., target_dim)."""
        y = self.time(t) + self.cond(c)
        h = self.inp(x_t)
        for block in self.blocks:
            h = block(h, y)
        shift, scale = self.ada(y).chunk(2, dim=-1)
        return self.out(self.norm(h) * (1 + scale) + shift)


class GenViT(nn.Module):
    """Transformer over token embeddings (B, K, D) at patch indices (B, K), with `num_registers` learned register
    tokens. Callers may pass further prefix tokens (e.g. another network's registers); all prefix tokens are unrotated,
    so `num_prefix_tokens` (registers + external prefix) is fixed at construction."""

    def __init__(
        self,
        dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop_path: float = 0.0,
        num_registers: int = 4,
        num_external_prefix: int = 0,
        rope_theta: float = 10000.0,
        grad_checkpoint: bool = False,
        cond_dim: int | None = None,
    ):
        super().__init__()
        self.dim, self.head_dim, self.rope_theta = dim, dim // num_heads, rope_theta
        self.grad_checkpoint = grad_checkpoint  # recompute each block in backward (large generators)
        self.num_registers, self.num_external_prefix = num_registers, num_external_prefix
        self.registers = nn.Parameter(torch.zeros(1, num_registers, dim)) if num_registers else None
        prefix = num_registers + num_external_prefix
        rates = [drop_path * i / max(depth - 1, 1) for i in range(depth)]  # linearly increasing stochastic depth
        self.blocks = nn.ModuleList([GenBlock(dim, num_heads, mlp_ratio, prefix, r, cond_dim) for r in rates])
        self.norm = RmsNorm(dim)
        # adaLN-zero (`cond_dim`): conditioning y per token in every block and a final shift/scale (DiT's FinalLayer)
        self.cond_dim = cond_dim
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * dim)) if cond_dim else None
        if self.registers is not None:
            nn.init.trunc_normal_(self.registers, std=0.02)
        for m in self.blocks.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
        for m in [b.ada[1] for b in self.blocks if b.ada is not None] + ([self.ada[1]] if self.ada else []):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def rope(self, positions: torch.Tensor) -> torch.Tensor:
        """(B, K) patch indices -> timm rotate-half RoPE table (B, 1, K, 2 * head_dim) = [sin, cos]."""
        cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta)  # (B, 1, K, head_dim / 2)
        return torch.cat([sin, sin, cos, cos], dim=-1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, prefix: torch.Tensor | None = None,
                return_layers: bool = False, cond: torch.Tensor | None = None,
                prefix_cond: torch.Tensor | None = None, context: torch.Tensor | None = None,
                context_mask: torch.Tensor | None = None):
        """x (B, K, D) at `positions` (B, K); `prefix` (B, num_external_prefix, D) if configured. Returns
        (prefix outputs (B, R, D) with registers first, tokens (B, K, D)[, hidden]) where hidden holds the residual
        stream before the first block and after each block (full sequences, prefix first).

        With `cond_dim`: `cond` (B, K, cond_dim) conditions each token (e.g. its own flow time, so clean context and
        noised slots differ), `prefix_cond` (B, cond_dim) all prefix tokens (e.g. the clip's flow time).

        `context` (B, L, D) (e.g. text tokens) joins the sequence after the tokens, unrotated (identity RoPE) and
        conditioned like the prefix; `context_mask` (B, L) marks its valid tokens (padding and dropped text are never
        attended to). Its outputs are not returned."""
        B, K = x.shape[:2]
        head = [self.registers.expand(B, -1, -1).to(x.dtype)] if self.registers is not None else []
        if self.num_external_prefix:
            if prefix is None or prefix.size(1) != self.num_external_prefix:
                raise ValueError(f"Expected {self.num_external_prefix} prefix tokens.")
            head.append(prefix.to(x.dtype))
        R = self.num_registers + self.num_external_prefix
        L = 0 if context is None else context.size(1)
        x = torch.cat(head + [x] + ([context.to(x.dtype)] if L else []), dim=1)
        rope = self.rope(positions)
        mask = None
        if L:  # text tokens: sin 0, cos 1 (no rotation); keys masked where padded or dropped
            rope = torch.cat([rope, torch.cat([rope.new_zeros(B, 1, L, rope.size(-1) // 2),
                                               rope.new_ones(B, 1, L, rope.size(-1) // 2)], -1)], 2)
            if not bool(context_mask.all()):  # no padding: no mask, so attention can use the flash kernel
                keep = torch.cat([context_mask.new_ones(B, R + K), context_mask], 1)
                mask = keep[:, None, None, :]
        y = None
        if self.cond_dim:
            if cond is None or ((R or L) and prefix_cond is None):
                raise ValueError("An adaLN GenViT needs `cond` per token and `prefix_cond` for its prefix tokens.")
            y = cond if not (R or L) else torch.cat(
                [prefix_cond[:, None].expand(-1, R, -1), cond, prefix_cond[:, None].expand(-1, L, -1)], 1)
            y = y.to(x.dtype)
        hidden = [x]
        for block in self.blocks:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, rope, y, mask, use_reentrant=False)
            else:
                x = block(x, rope, y, mask)
            hidden.append(x)
        x = self.norm(x)
        if self.ada is not None:
            shift, scale = self.ada(y).chunk(2, dim=-1)
            x = x * (1 + scale) + shift
        out = (x[:, :R], x[:, R:R + K])
        return (*out, hidden) if return_layers else out
