"""Raw-waveform ViT: wav2vec2-style conv patch tokenizer + pre-norm RoPE Transformer with a [cls] token."""
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class ChannelLayerNorm(nn.LayerNorm):
    """LayerNorm over channels of a (N, C, T) tensor, as in wav2vec2's `layer_norm` feature extractor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class ConvPatchEmbed(nn.Module):
    r"""Strided conv feature encoder (wav2vec2 / HuBERT / WavLM family) applied to each waveform patch independently.

    Every kernel equals its stride, so one patch of `prod(strides)` samples maps to exactly one token and
    patches never see their neighbours. This lets callers drop patches *before* running the frontend.
    """

    def __init__(
        self,
        strides: Sequence[int],
        channels: Sequence[int],
        embed_dim: int,
        checkpoint: bool = False,
        checkpoint_chunk: int = 4096,
    ):
        super().__init__()
        # Recompute conv activations in backward, chunk by chunk: they cost ~0.4 MB per patch, and a single
        # checkpoint over all patches would rebuild them all at once in backward (dense-target models embed
        # every patch: ~77k per step for LeAudioJEPA at batch 256).
        self.checkpoint = checkpoint
        self.checkpoint_chunk = checkpoint_chunk
        if len(strides) != len(channels):
            raise ValueError("strides and channels must have the same length.")
        self.patch_size = math.prod(strides)

        layers, c_in = [], 1
        for s, c_out in zip(strides, channels):
            layers += [nn.Conv1d(c_in, c_out, kernel_size=s, stride=s, bias=False), ChannelLayerNorm(c_out), nn.GELU()]
            c_in = c_out
        self.convs = nn.Sequential(*layers)
        # wav2vec2 feature projection
        self.proj = nn.Sequential(nn.LayerNorm(c_in), nn.Linear(c_in, embed_dim))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """(..., patch_size) -> (..., embed_dim)"""
        *lead, p = patches.shape
        if p != self.patch_size:
            raise ValueError(f"Expected patches of {self.patch_size} samples, got {p}.")
        x = patches.reshape(-1, 1, p)
        if self.checkpoint and torch.is_grad_enabled():
            x = torch.cat([torch.utils.checkpoint.checkpoint(self.convs, chunk, use_reentrant=False)
                           for chunk in x.split(self.checkpoint_chunk)])
        else:
            x = self.convs(x)
        x = x.squeeze(-1)
        return self.proj(x).view(*lead, -1)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """1D RoPE angles for arbitrary (e.g. masked) patch indices (B, N) -> cos, sin of shape (B, 1, N, head_dim / 2).

    Angles are computed from the indices themselves, so there is no maximum length and kept tokens keep
    their true position after random dropping.
    """
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    angles = positions.float()[:, None, :, None] * inv_freq  # fp32: exact enough for indices up to ~1e5
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on (B, H, N, head_dim), computed in fp32."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class RoPEAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 2:
            raise ValueError("embed_dim must split into an even head_dim.")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, attn_mask=attn_mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-norm Transformer block with RoPE self-attention."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RoPEAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask)
        return x + self.mlp(self.norm2(x))


class WaveformViT(nn.Module):
    def __init__(
        self,
        patch_embed: ConvPatchEmbed,
        embed_dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        rope_theta: float = 10000.0,
        attn_mode: str = "full",
    ):
        super().__init__()
        if attn_mode not in ("full", "readout", "block_causal"):
            raise ValueError(f"Unknown attn_mode {attn_mode!r}.")
        self.attn_mode = attn_mode
        self.patch_embed = patch_embed
        self.patch_size = patch_embed.patch_size
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.rope_theta = rope_theta
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.blocks.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def _attn_mask(self, positions: torch.Tensor) -> torch.Tensor | None:
        """Boolean (B, 1, 1 + K, 1 + K) mask, True = may attend (official LeVJEPA `attn_mode`).

        readout:      [cls] reads every token, patches never read [cls]
        block_causal: readout, and a patch reads only patches at the same or earlier time (true indices, so it
                      holds after random dropping)
        """
        if self.attn_mode == "full":
            return None
        B, K = positions.shape
        mask = torch.ones(B, K + 1, K + 1, dtype=torch.bool, device=positions.device)
        mask[:, 1:, 0] = False
        if self.attn_mode == "block_causal":
            mask[:, 1:, 1:] = positions[:, :, None] >= positions[:, None, :]
        return mask[:, None]

    def patchify(self, wav: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B, T // patch_size, patch_size); a trailing partial patch is dropped."""
        n = wav.size(-1) // self.patch_size
        return wav[..., : n * self.patch_size].unflatten(-1, (n, self.patch_size))

    def forward(self, patches: torch.Tensor, positions: torch.Tensor, return_layers: bool = False):
        """patches (B, K, P) at patch indices `positions` (B, K) -> ([cls] (B, D), patch tokens (B, K, D)).

        With `return_layers`, also returns the residual stream before the first block and after every block
        (depth + 1 tensors of shape (B, 1 + K, D), [cls] first).
        """
        x = self.patch_embed(patches)
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1).to(x.dtype), x], dim=1)
        # [cls] sits at the centre of its view, so every attention score depends only on position differences:
        # the encoder is translation invariant and never sees absolute indices (length extension, local crops).
        attn_mask = self._attn_mask(positions)
        positions = positions.float()
        positions = torch.cat([positions.mean(dim=1, keepdim=True), positions], dim=1)
        cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta)
        hidden = [x]
        for block in self.blocks:
            x = block(x, cos, sin, attn_mask)
            hidden.append(x)
        x = self.norm(x)
        if return_layers:
            return x[:, 0], x[:, 1:], hidden
        return x[:, 0], x[:, 1:]


class TokenPredictor(nn.Module):
    """Narrow RoPE transformer predicting token embeddings at target positions from context tokens
    (the I-JEPA / AudioJEPA predictor). Positions are patch indices, so any masking pattern works."""

    def __init__(
        self,
        in_dim: int,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        out_dim: int | None = None,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.head_dim = dim // num_heads
        self.rope_theta = rope_theta
        self.proj_in = nn.Linear(in_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([Block(dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, out_dim or in_dim)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, context: torch.Tensor, context_pos: torch.Tensor, target_pos: torch.Tensor) -> torch.Tensor:
        """context (B, Kc, in_dim) at patch indices context_pos (B, Kc) -> predictions (B, Kt, out_dim) at target_pos."""
        x = self.proj_in(context)
        x = torch.cat([x, self.mask_token.expand(x.size(0), target_pos.size(1), -1).to(x.dtype)], dim=1)
        cos, sin = rope_cos_sin(torch.cat([context_pos, target_pos], dim=1), self.head_dim, self.rope_theta)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.proj_out(self.norm(x)[:, context.size(1):])
