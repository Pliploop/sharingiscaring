import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from omegaconf import ListConfig
from timm.layers import RotaryEmbeddingCat
from timm.models.eva import EvaBlock


class RoPEViT(nn.Module):
    """Pre-LN ViT encoder over a token sequence (timm EvaBlocks, fused SDPA) with rotary position embeddings, no
    absolute ones, QK-norm (per-head LayerNorm on queries and keys, before RoPE) and LayerScale, as the repo's ViT5.

    RoPE table rows: 0 = no rotation (the [cls] slot); then, with `grid` = [rows, cols], the 2D rows of a patch grid
    (row-major, as a flattened conv patch embedding); then `max_len` 1D rows (text), from `text_offset`. Sequences
    mixing modalities (a shared encoder, a concatenated predictor) pass each token's row in `positions`.

    forward(x, attention_mask=None, positions=None, return_layers=None): x (B, N, D); attention_mask (B, N) True =
    valid key; positions (B, N) table rows, default arange(N) ([cls] at 0, then content in the first section), so token
    subsets (JEPA context gathering) keep their positions. With `return_layers`, the outputs of those blocks (0-based,
    before the final norm) instead of the normed, projected output."""

    def __init__(self, embed_dim: int = 768, depth: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0,
                 grid: list[int] | None = None, max_len: int = 512, dim_in: int | None = None,
                 dim_out: int | None = None, drop_path: float = 0.0, qkv_bias: bool = True,
                 grad_checkpointing: bool = False, qk_norm: bool = True, init_values: float | None = 1e-4):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.embed_dim, self.dim_in, self.dim_out, self.num_layers = embed_dim, dim_in, dim_out, depth
        self.proj_in = nn.Linear(dim_in, embed_dim) if dim_in is not None and dim_in != embed_dim else None
        self.blocks = nn.ModuleList([
            EvaBlock(embed_dim, num_heads, qkv_bias=qkv_bias, mlp_ratio=mlp_ratio, num_prefix_tokens=0,
                     drop_path=drop_path * i / max(depth - 1, 1), init_values=init_values) for i in range(depth)])
        head_dim = embed_dim // num_heads
        if qk_norm:  # EvaBlock does not forward qk_norm; EvaAttention applies q_norm / k_norm unconditionally
            for blk in self.blocks:
                blk.attn.q_norm, blk.attn.k_norm = nn.LayerNorm(head_dim), nn.LayerNorm(head_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, dim_out) if dim_out is not None and dim_out != embed_dim else None
        rows = [torch.cat([torch.zeros(1, head_dim), torch.ones(1, head_dim)], 1)]  # identity: sin = 0, cos = 1
        if grid:
            rows.append(RotaryEmbeddingCat(head_dim, in_pixels=False, feat_shape=list(grid)).get_embed())
        self.text_offset = sum(r.size(0) for r in rows)
        if max_len:  # timm's RotaryEmbeddingCat fails on 1D shapes; same [sin | cos] interleaved layout
            freq = 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
            ang = (torch.arange(max_len).float()[:, None] * freq).repeat_interleave(2, -1)
            rows.append(torch.cat([ang.sin(), ang.cos()], -1))
        self.register_buffer("rope_table", torch.cat(rows, 0), persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):  # timm ViT / Eva init
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None,
                positions: torch.Tensor | None = None, return_layers=None):
        if self.proj_in is not None:
            x = self.proj_in(x)
        B, N, _ = x.shape
        if N == 0:  # JEMPAv1's fully masked cross queries encode no context tokens
            if return_layers is not None:
                return [x.new_zeros(B, 0, self.embed_dim) for _ in return_layers]
            return x.new_zeros(B, 0, self.dim_out or self.embed_dim)
        if positions is None:
            positions = torch.arange(N, device=x.device).expand(B, N)
        rope = self.rope_table[positions][:, None].to(x.dtype)  # (B, 1, N, 2 * head_dim): broadcast over heads
        if attention_mask is None:
            mask = None
        elif attention_mask.ndim == 2:
            mask = attention_mask.bool()[:, None, None, :]
        else:
            mask = attention_mask.bool()
        layers = []
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, rope=rope, attn_mask=mask, use_reentrant=False)
            else:
                x = blk(x, rope=rope, attn_mask=mask)
            if return_layers is not None and i in return_layers:
                layers.append(x)
        if return_layers is not None:
            return layers
        x = self.norm(x)
        return self.proj_out(x) if self.proj_out is not None else x


class TokenTower(nn.Module):
    """Frontend tokens (patchified log-mel or token embeddings) -> learned [cls] -> RoPEViT, for dual encoders (CLAP,
    SLAP through SiameseArm). Returns the (B, D) mean of the valid content tokens, or the [cls] output.
    mask_ratio (float or [low, high], drawn per step): in training passes with gradients, that share of each row's valid
    content tokens is dropped before the backbone (FLIP-style, kept tokens keep their RoPE positions), as MJEMPA's
    student context. EMA targets (no_grad) and evaluation see the full input."""

    def __init__(self, frontend: nn.Module, backbone: RoPEViT, pool: str = "mean", mask_ratio=None):
        super().__init__()
        assert pool in ("mean", "cls")
        self.frontend, self.backbone, self.pool = frontend, backbone, pool
        self.mask_ratio = tuple(mask_ratio) if isinstance(mask_ratio, (list, tuple, ListConfig)) else mask_ratio
        self.cls_token = nn.Parameter(torch.randn(1, 1, backbone.dim_in or backbone.embed_dim) * 0.02)

    @property
    def tokenizer(self):
        return getattr(self.frontend, "tokenizer", None)

    def forward(self, x, return_dict: bool = False) -> torch.Tensor:
        tokens = self.frontend(x, return_dict=False)
        B, N, _ = tokens.shape
        valid = torch.ones(B, N, dtype=torch.bool, device=tokens.device)
        if isinstance(x, dict) and x.get("attention_mask") is not None:
            valid = x["attention_mask"].bool()
        pos = torch.arange(1, N + 1, device=tokens.device).expand(B, N)
        if self.mask_ratio and self.training and torch.is_grad_enabled():
            from src.utils.masking import gather_tokens, keep_mask
            r = float(torch.empty(()).uniform_(*self.mask_ratio)) if isinstance(self.mask_ratio, tuple) else self.mask_ratio
            keep = keep_mask(valid, r)
            tokens, valid, pos = gather_tokens(tokens, keep), gather_tokens(valid, keep), gather_tokens(pos, keep)
        cls = torch.zeros(B, 1, dtype=torch.long, device=tokens.device)
        tokens = torch.cat([self.cls_token.expand(B, -1, -1).to(tokens.dtype), tokens], 1)
        valid = torch.cat([torch.ones_like(cls, dtype=torch.bool), valid], 1)
        h = self.backbone(tokens, attention_mask=valid, positions=torch.cat([cls, pos], 1))
        if self.pool == "cls":
            return h[:, 0]
        w = valid[:, 1:, None].to(h.dtype)
        return (h[:, 1:] * w).sum(1) / w.sum(1).clamp(min=1.0)
