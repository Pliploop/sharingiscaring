"""Multimodal RePR: Joint Generative and Multimodal Representation Learning via PMI Factorization.

Modality-native two-generator architecture (RDR-001, RDR-002):
  - Media generator G_I (MAR): continuous RoPE MAE decoder + FlowHead diffusion MLP (RePR exact recipe:
    x-prediction, clamped g(t) = (1-t)/max(0.33, t)^2, N=32 shared-noise MC PMI) optionally conditioned on text.
    Provides unimodal I<->I and cross-modal T->I weighted PMI.
  - Text generator G_T (Discrete AR or MaskGIT/MDLM): cross-attending Transformer decoder over discrete text tokens,
    optionally conditioned on media (with trained null-media modality dropout).
    Provides exact zero-MC I->T (and T<->T) PMI in nats.
  - Encoders E_I, E_T + Representation heads R_I, R_T: amortize graded PMI over BOTH matched pairs and K off-diagonal
    mismatched in-batch pairs (avoiding positive-only collapse and InfoNCE false-negative bias).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.eqm_energy import EqMEnergyHead
from src.networks.audio.gen_vit import FlowHead
from src.networks.rope_vit import RoPEViT
from src.utils.masking import gather_tokens, keep_mask, masked_mean_pool, sample_repr_masks


def patchify_images(images: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """Convert (B, C, H, W) images into (B, (H/P)*(W/P), C*P*P) raw patches."""
    B, C, H, W = images.shape
    assert H % patch_size == 0 and W % patch_size == 0
    gh, gw = H // patch_size, W // patch_size
    x = images.reshape(B, C, gh, patch_size, gw, patch_size)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * patch_size * patch_size)


def sample_logit_normal_t(
    shape: tuple[int, ...],
    mu: float = 1.2,
    sigma: float = 1.2,
    uniform_prob: float = 0.0,
    device: torch.device | str = "cpu",
    eps: float = 1e-4,
) -> torch.Tensor:
    """Sample flow time t in (eps, 1-eps) from logit-normal(mu, sigma) with optional uniform mixture.

    Convention (matching RePR / RAE): t=0 is clean data, t=1 is pure Gaussian noise:
      x_t = (1 - t) * x + t * noise.
    """
    z = torch.randn(shape, device=device) * sigma + mu
    t = torch.sigmoid(z)
    if uniform_prob > 0.0:
        u = torch.rand(shape, device=device)
        pick = torch.rand(shape, device=device) < uniform_prob
        t = torch.where(pick, u, t)
    return t.clamp(eps, 1.0 - eps)


def repr_g_weight(t: torch.Tensor, t_floor: float = 0.33) -> torch.Tensor:
    """RePR Table 1(f) clamped PMI timestep weighting g(t) = (1 - t) / max(t_floor, t)^2."""
    return (1.0 - t) / t.clamp(min=t_floor).pow(2)


def jit_v_loss_weight(t: torch.Tensor, t_clip: float = 0.05) -> torch.Tensor:
    """JiT / RePR v-loss weighting for x-prediction: 1 / max(t, t_clip)^2."""
    return 1.0 / t.clamp(min=t_clip).pow(2)


class CrossAttnDecoderBlock(nn.Module):
    """Pre-norm Transformer decoder block using native FlashAttention SDPA (self-attn + cross-attn + MLP)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.sa_qkv = nn.Linear(dim, 3 * dim)
        self.sa_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, dim)
        self.ca_kv = nn.Linear(dim, 2 * dim)
        self.ca_proj = nn.Linear(dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        is_causal: bool = False,
        self_valid_mask: torch.Tensor | None = None,
        mem_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        # 1. Self-attention (hits FlashAttention-2 directly when is_causal=True & self_valid_mask is None)
        h = self.norm1(x)
        qkv = self.sa_qkv(h).reshape(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if is_causal and self_valid_mask is None:
            sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            sm = None if self_valid_mask is None else self_valid_mask[:, None, None, :]
            sa = F.scaled_dot_product_attention(q, k, v, attn_mask=sm, is_causal=False)
        x = x + self.sa_proj(sa.transpose(1, 2).reshape(B, L, D))

        # 2. Cross-attention (hits FlashAttention-2 directly when mem_valid_mask is None)
        h = self.norm2(x)
        M = mem.size(1)
        cq = self.ca_q(h).reshape(B, L, H, Dh).transpose(1, 2)
        ckv = self.ca_kv(mem).reshape(B, M, 2, H, Dh).permute(2, 0, 3, 1, 4)
        ck, cv = ckv.unbind(0)
        cm = None if mem_valid_mask is None else mem_valid_mask[:, None, None, :]
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cm, is_causal=False)
        x = x + self.ca_proj(ca.transpose(1, 2).reshape(B, L, D))

        # 3. MLP
        x = x + self.mlp(self.norm3(x))
        return x


class LeTMixtureHead(nn.Module):
    """Directional von Mises-Fisher mixture likelihood head (Large Embedding Transformer, Xu et al.).

    Models target unit direction y_bar = y / ||y|| as a mixture over K learned unit codes mu_1..mu_K:
      log p~(y_bar | h) = logsumexp_k [ log q(k | h) + kappa * (mu_k^T y_bar - 1) ]
    where q(k | h) = softmax_k(bias_k + mu_k^T proj(LN(h))) and kappa is FIXED (non-learnable) so the
    dropped vMF normalizing constant log C_d(kappa) cannot be cheated and cancels identically in PMI ratios.
    """

    def __init__(self, target_dim: int, cond_dim: int, num_codes: int = 4096, kappa: float = 16.0):
        super().__init__()
        self.target_dim = target_dim
        self.cond_dim = cond_dim
        self.num_codes = num_codes
        self.kappa = float(kappa)

        self.norm = nn.LayerNorm(cond_dim)
        self.proj = nn.Linear(cond_dim, target_dim, bias=False)
        self.codebook = nn.Parameter(F.normalize(torch.randn(num_codes, target_dim), dim=-1))
        self.bias = nn.Parameter(torch.zeros(num_codes))

    @torch.no_grad()
    def init_codebook(self, unit_codes: torch.Tensor):
        """Initialize codebook from precomputed (K, target_dim) unit vectors (e.g. spherical k-means)."""
        assert unit_codes.shape == self.codebook.shape, f"Expected {tuple(self.codebook.shape)}, got {tuple(unit_codes.shape)}"
        self.codebook.copy_(F.normalize(unit_codes.to(device=self.codebook.device, dtype=self.codebook.dtype), dim=-1))
        self.bias.zero_()

    def _unit_codes(self, dtype: torch.dtype) -> torch.Tensor:
        return F.normalize(self.codebook.float(), dim=-1).to(dtype)

    def precompute_target_kernel(self, targets: torch.Tensor) -> torch.Tensor:
        """Precompute fp32 directional kernel kappa * (mu_k^T y_bar - 1) of shape (..., K)."""
        y_bar = F.normalize(targets.float(), dim=-1).to(targets.dtype)
        mu = self._unit_codes(targets.dtype)
        cos = F.linear(y_bar, mu).float()
        return self.kappa * (cos - 1.0)

    def log_prob(
        self,
        targets: torch.Tensor | None,
        cond: torch.Tensor,
        target_kernel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact unnormalized spherical mixture log-density log p~(y_bar | cond) in fp32 nats (<= 0)."""
        h = self.proj(self.norm(cond))
        mu = self._unit_codes(h.dtype)
        logits = F.linear(h, mu, self.bias.to(h.dtype)).float()
        log_q = F.log_softmax(logits, dim=-1)
        if target_kernel is None:
            assert targets is not None
            y_bar = F.normalize(targets.float(), dim=-1).to(h.dtype)
            target_kernel = self.kappa * (F.linear(y_bar, mu).float() - 1.0)
        return torch.logsumexp(log_q + target_kernel, dim=-1)

    def nll(self, targets: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood -log p~(y_bar | cond) >= 0."""
        return -self.log_prob(targets, cond)

    @torch.no_grad()
    def estimate_pmi(
        self,
        targets: torch.Tensor | None,
        cond_1: torch.Tensor,
        cond_0: torch.Tensor,
        target_kernel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact 1-pass zero-MC PMI ratio log p(y_bar | cond_1) - log p(y_bar | cond_0) in nats."""
        if target_kernel is None:
            assert targets is not None
            target_kernel = self.precompute_target_kernel(targets)
        return self.log_prob(None, cond_1, target_kernel=target_kernel) - self.log_prob(
            None, cond_0, target_kernel=target_kernel
        )


class JEMCategoricalHead(nn.Module):
    """JEM-style categorical patch head (arXiv:2610.10013): fixed-tau softmax over K=4096 unit prototypes.

    Supports:
      - InfoMax global collapse regularizer (low conditional entropy + high marginal entropy across K codes),
      - Soft categorical cross-entropy against EMA teacher targets q_T,
      - Exact 1-pass zero-MC cross-entropy PMI ratios in nats.
    """

    def __init__(self, cond_dim: int, num_codes: int = 4096, tau: float = 0.1, hidden_dim: int | None = None):
        super().__init__()
        self.cond_dim = cond_dim
        self.num_codes = num_codes
        self.tau = float(tau)
        h_dim = cond_dim if hidden_dim is None else hidden_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(cond_dim),
            nn.Linear(cond_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, cond_dim, bias=False),
        )
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_codes, cond_dim), dim=-1))

    def logits(self, cond: torch.Tensor) -> torch.Tensor:
        """Temperature-scaled cosine logits (..., K) in fp32."""
        h = F.normalize(self.mlp(cond).float(), dim=-1)
        proto = F.normalize(self.prototypes.float(), dim=-1)
        return F.linear(h, proto) / self.tau

    def probs(self, cond: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.logits(cond), dim=-1)

    def log_probs(self, cond: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.logits(cond), dim=-1)

    def soft_ce(self, target_probs: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Soft cross-entropy -sum_k q_T(k) log p_S(k | cond) per token/patch."""
        log_p = self.log_probs(cond)
        return -(target_probs.float() * log_p).sum(dim=-1)

    def expected_log_prob(self, target_probs: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Expected log-likelihood E_{k ~ q_T}[log p(k | cond)] in exact nats."""
        return -self.soft_ce(target_probs, cond)

    def global_entropy_loss(
        self, cond: torch.Tensor, w_cond: float = 0.25, w_marg: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """JEM InfoMax global regularizer: w_cond * H(p) + w_marg * (log K - H(mean(p))) >= 0."""
        log_p = self.log_probs(cond)
        p = log_p.exp()
        h_cond = -(p * log_p).sum(dim=-1).mean()
        p_marg = p.reshape(-1, self.num_codes).mean(dim=0)
        h_marg = -(p_marg * p_marg.clamp_min(1e-8).log()).sum()
        loss = w_cond * h_cond + w_marg * (math.log(self.num_codes) - h_marg)
        return loss, h_cond.detach(), h_marg.detach()

    @torch.no_grad()
    def estimate_pmi(self, target_probs: torch.Tensor, cond_1: torch.Tensor, cond_0: torch.Tensor) -> torch.Tensor:
        """Exact 1-pass zero-MC categorical PMI E_{q_T}[log p(k | cond_1) - log p(k | cond_0)] in nats."""
        lp1 = self.log_probs(cond_1)
        lp0 = self.log_probs(cond_0)
        return (target_probs.float() * (lp1 - lp0)).sum(dim=-1)


class DiscreteTextGenerator(nn.Module):
    """Conditional & unconditional text generator G_T supporting discrete AR/MDLM or continuous LeT targets."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        depth: int = 4,
        num_heads: int = 4,
        max_len: int = 128,
        mode: str = "ar",
        bos_token_id: int = 1,
        mask_token_id: int = 2,
        pad_token_id: int = 0,
        grad_checkpointing: bool = False,
        head_type: str = "discrete",
        target_dim: int | None = None,
        let_num_codes: int = 4096,
        let_kappa: float = 16.0,
    ):
        super().__init__()
        assert mode in ("ar", "mdlm")
        assert head_type in ("discrete", "let")
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_len = max_len
        self.mode = mode
        self.head_type = head_type
        self.bos_token_id = bos_token_id
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len + 1, dim) * 0.02)
        self.null_media = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossAttnDecoderBlock(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        if head_type == "discrete":
            self.lm_head = nn.Linear(dim, vocab_size, bias=False)
            self.let_head = None
        else:
            self.lm_head = None
            self.let_head = LeTMixtureHead(
                target_dim=dim if target_dim is None else target_dim,
                cond_dim=dim,
                num_codes=let_num_codes,
                kappa=let_kappa,
            )

    def _decode_hidden(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute normalized decoder hidden states (B, L, D) from raw prefix tokens (zero future leak!)."""
        B, L = input_ids.shape
        if self.mode == "ar":
            # Teacher-forced right shift: predict position k from raw [BOS, input_ids[:, :k]]
            bos = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=input_ids.device)
            dec_in = torch.cat([bos, input_ids[:, :-1]], dim=1)
            is_causal = True
            self_val = None
        else:
            dec_in = input_ids
            is_causal = False
            self_val = valid_mask

        x = self.tok_emb(dec_in) + self.pos_emb[:, :L]
        null_m = self.null_media.expand(B, 1, -1).to(x.dtype)
        if media_mem is None:
            mem = null_m
            mem_val = None
        else:
            mem = torch.cat([null_m, media_mem.to(x.dtype)], dim=1)
            if media_valid is None:
                mem_val = None
            else:
                val_null = torch.ones((B, 1), dtype=torch.bool, device=input_ids.device)
                mem_val = torch.cat([val_null, media_valid], dim=1)

        for blk in self.blocks:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, mem, is_causal, self_val, mem_val, use_reentrant=False)
            else:
                x = blk(x, mem, is_causal=is_causal, self_valid_mask=self_val, mem_valid_mask=mem_val)
        return self.norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return token logits (B, L, V) for discrete mode, or decoder hidden states (B, L, D) for LeT mode."""
        h = self._decode_hidden(input_ids, valid_mask, media_mem, media_valid)
        if self.head_type == "discrete":
            assert self.lm_head is not None
            return self.lm_head(h)
        return h

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Alias invoking `self(...)` so in-place `nn.Module.compile()` accelerates every call site."""
        return self(input_ids, valid_mask, media_mem, media_valid)

    def ar_log_probs(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-token log p(t_k | t_<k, media) of shape (B, L), zeroed on padded slots (fused CE, no fp32 VxL alloc)."""
        assert self.mode == "ar" and self.head_type == "discrete"
        B, L = text_ids.shape
        logits = self(text_ids, text_mask, media_mem, media_valid)
        tok_lp = -F.cross_entropy(logits.reshape(-1, self.vocab_size), text_ids.reshape(-1), reduction="none")
        return tok_lp.float().reshape(B, L) * text_mask.float()

    def ar_let_log_probs(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        text_targets: torch.Tensor | None,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
        target_kernel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-token LeT mixture log-density log p~(z_{t,k} | t_<k, media) of shape (B, L), zeroed on pad slots."""
        assert self.mode == "ar" and self.head_type == "let" and self.let_head is not None
        h = self(text_ids, text_mask, media_mem, media_valid)
        tok_lp = self.let_head.log_prob(text_targets, h, target_kernel=target_kernel)
        return tok_lp.float() * text_mask.float()

    def ar_let_loss(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        text_targets: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Masked mean LeT negative log-likelihood over valid token positions."""
        tok_lp = self.ar_let_log_probs(text_ids, text_mask, text_targets, media_mem=media_mem, media_valid=media_valid)
        return (-tok_lp).sum() / text_mask.float().sum().clamp(min=1.0)

    def mdlm_masked_log_probs(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        masked_positions: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-token log p(t_k | B_T, media) at `masked_positions` (B, L) bool (fused CE, zero VxL fp32 alloc)."""
        assert self.mode == "mdlm"
        B, L = text_ids.shape
        corrupted = torch.where(masked_positions, torch.full_like(text_ids, self.mask_token_id), text_ids)
        logits = self.forward_logits(corrupted, text_mask, media_mem, media_valid)
        tok_lp = -F.cross_entropy(logits.reshape(-1, self.vocab_size), text_ids.reshape(-1), reduction="none")
        return tok_lp.float().reshape(B, L) * (masked_positions & text_mask).float()

    def mdlm_partition_log_probs(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        media_mem: torch.Tensor | None = None,
        media_valid: torch.Tensor | None = None,
        n_parts: int = 3,
        part_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score every valid token EXACTLY ONCE via `n_parts` disjoint complementary masks (B, L).

        Each token t_k is conditioned on (n_parts - 1)/n_parts bidirectional surrounding text + media,
        so syntactically predictable stopwords cancel automatically in PMI without any stopword list.
        """
        assert self.mode == "mdlm" and n_parts >= 2
        B, L = text_ids.shape
        device = text_ids.device
        if part_ids is None:
            part_ids = (torch.arange(L, device=device) % n_parts)[None, :].expand(B, L)
        out = torch.zeros((B, L), device=device, dtype=torch.float32)
        for p in range(n_parts):
            m = (part_ids == p) & text_mask
            if not m.any():
                continue
            out = out + self.mdlm_masked_log_probs(text_ids, text_mask, m, media_mem=media_mem, media_valid=media_valid)
        return out * text_mask.float()


class ContinuousMARGenerator(nn.Module):
    """Continuous MAR image/latent generator G_I supporting FlowHead diffusion (RePR) or LeT directional mixture."""

    def __init__(
        self,
        patch_dim: int,
        num_patches: int,
        enc_dim: int,
        dec_dim: int = 256,
        dec_depth: int = 4,
        dec_heads: int = 4,
        flow_width: int = 512,
        flow_depth: int = 3,
        grid: list[int] | None = None,
        max_text_len: int = 128,
        t_mu: float = 1.2,
        t_sigma: float = 1.2,
        t_uniform_prob: float = 0.1,
        t_clip: float = 0.05,
        g_t_floor: float = 0.33,
        grad_checkpointing: bool = False,
        target_dim: int | None = None,
        head_type: str = "flow",
        let_num_codes: int = 4096,
        let_kappa: float = 16.0,
        jem_tau: float = 0.1,
        use_pixel_recon_head: bool = False,
    ):
        super().__init__()
        assert head_type in ("flow", "let", "jem")
        self.patch_dim = patch_dim
        self.target_dim = patch_dim if target_dim is None else target_dim
        self.head_type = head_type
        self.num_patches = num_patches
        self.dec_dim = dec_dim
        self.t_mu = t_mu
        self.t_sigma = t_sigma
        self.t_uniform_prob = t_uniform_prob
        self.t_clip = t_clip
        self.g_t_floor = g_t_floor

        self.from_enc = nn.Linear(enc_dim, dec_dim)
        self.from_text = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.null_text = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches, dec_dim) * 0.02)
        self.decoder = RoPEViT(
            embed_dim=dec_dim,
            depth=dec_depth,
            num_heads=dec_heads,
            grid=grid,
            max_len=max_text_len + 16,
            init_values=1e-4,
            grad_checkpointing=grad_checkpointing,
        )
        self.flow_head: FlowHead | None = None
        self.let_head: LeTMixtureHead | None = None
        self.jem_head: JEMCategoricalHead | None = None
        if head_type == "flow":
            self.flow_head = FlowHead(target_dim=self.target_dim, cond_dim=dec_dim, width=flow_width, depth=flow_depth)
        elif head_type == "let":
            self.let_head = LeTMixtureHead(
                target_dim=self.target_dim, cond_dim=dec_dim, num_codes=let_num_codes, kappa=let_kappa
            )
        else:
            self.jem_head = JEMCategoricalHead(cond_dim=dec_dim, num_codes=let_num_codes, tau=jem_tau)
        self.pixel_recon_head = (
            nn.Sequential(nn.LayerNorm(dec_dim), nn.Linear(dec_dim, patch_dim)) if use_pixel_recon_head else None
        )

    def decode_slots(
        self,
        visible_enc: torch.Tensor,
        visible_mask: torch.Tensor,
        text_mem: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Produce per-patch decoder conditioning states (B, N_patches, dec_dim).

        Args:
            visible_enc: (B, N_patches, enc_dim) encoded states at visible slots (ignored where ~visible_mask)
            visible_mask: (B, N_patches) bool, True = visible context patch, False = masked patch
            text_mem: optional (B, L_t, enc_dim) text encoder memory for T->I conditioning
            text_valid: optional (B, L_t) bool mask for text_mem
        """
        B, N, _ = visible_enc.shape
        device = visible_enc.device
        vis_proj = self.from_enc(visible_enc)
        mask_tok = self.mask_token.expand(B, N, -1)
        patch_seq = torch.where(visible_mask.unsqueeze(-1), vis_proj, mask_tok) + self.pos_emb[:, :N]
        patch_pos = torch.arange(1, N + 1, device=device).expand(B, N)
        patch_valid = torch.ones((B, N), dtype=torch.bool, device=device)

        null_t = self.null_text.expand(B, 1, -1)
        null_pos = torch.zeros((B, 1), dtype=torch.long, device=device)
        null_val = torch.ones((B, 1), dtype=torch.bool, device=device)
        if text_mem is None:
            cond_seq, cond_pos, cond_valid = null_t, null_pos, null_val
        else:
            L_t = text_mem.size(1)
            t_seq = self.from_text(text_mem)
            t_pos = (self.decoder.text_offset + torch.arange(L_t, device=device)).expand(B, L_t)
            t_val = torch.ones((B, L_t), dtype=torch.bool, device=device) if text_valid is None else text_valid
            cond_seq = torch.cat([null_t, t_seq], dim=1)
            cond_pos = torch.cat([null_pos, t_pos], dim=1)
            cond_valid = torch.cat([null_val, t_val], dim=1)

        seq = torch.cat([patch_seq, cond_seq], dim=1)
        pos = torch.cat([patch_pos, cond_pos], dim=1)
        # When text_mem is None (all 197 slots valid), pass attention_mask=None -> pure FlashAttention-2!
        attn_mask = None if text_mem is None else torch.cat([patch_valid, cond_valid], dim=1)
        out = self.decoder(seq, attention_mask=attn_mask, positions=pos)
        return out[:, :N]

    def mar_loss(
        self,
        targets: torch.Tensor,
        cond_slots: torch.Tensor,
        loss_mask: torch.Tensor,
        noise_repeats: int = 1,
    ) -> torch.Tensor:
        """Masked generation loss on masked patches: LeT mixture NLL, JEM categorical CE, or FlowHead v-loss."""
        if not loss_mask.any():
            return cond_slots.sum() * 0.0
        x = targets[loss_mask]  # (M, P or K)
        c = cond_slots[loss_mask]  # (M, D)
        if self.head_type == "let":
            assert self.let_head is not None
            return self.let_head.nll(x, c).mean()
        if self.head_type == "jem":
            assert self.jem_head is not None
            return self.jem_head.soft_ce(x, c).mean()
        assert self.flow_head is not None
        if noise_repeats > 1:
            x = x.repeat_interleave(noise_repeats, dim=0)
            c = c.repeat_interleave(noise_repeats, dim=0)
        t = sample_logit_normal_t(
            (x.size(0),), mu=self.t_mu, sigma=self.t_sigma, uniform_prob=self.t_uniform_prob, device=x.device
        )
        eps = torch.randn_like(x)
        x_t = (1.0 - t[:, None]) * x + t[:, None] * eps
        x_pred = self.flow_head(x_t, t, c)
        w = jit_v_loss_weight(t, t_clip=self.t_clip)
        per_patch = (x_pred - x).pow(2).mean(dim=-1)
        return (w * per_patch).mean()

    @torch.no_grad()
    def estimate_pmi(
        self,
        targets: torch.Tensor,
        cond_1: torch.Tensor,
        cond_0: torch.Tensor,
        n_mc: int = 32,
        shared_t_eps: tuple[torch.Tensor, torch.Tensor] | None = None,
        target_kernel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate patch-level PMI(cond_1 vs cond_0; targets): exact 1-pass LeT/JEM nats or N-MC FlowHead."""
        if self.head_type == "let":
            assert self.let_head is not None
            return self.let_head.estimate_pmi(targets, cond_1, cond_0, target_kernel=target_kernel)
        if self.head_type == "jem":
            assert self.jem_head is not None
            return self.jem_head.estimate_pmi(targets, cond_1, cond_0)
        assert self.flow_head is not None
        orig_shape = targets.shape[:-1]
        P = targets.size(-1)
        D = cond_1.size(-1)
        x = targets.reshape(-1, P)  # (M, P)
        c1 = cond_1.reshape(-1, D)
        c0 = cond_0.reshape(-1, D)
        M = x.size(0)

        if shared_t_eps is None:
            t = sample_logit_normal_t((M, n_mc), mu=self.t_mu, sigma=self.t_sigma, uniform_prob=0.0, device=x.device)
            eps = torch.randn((M, n_mc, P), device=x.device, dtype=x.dtype)
        else:
            t, eps = shared_t_eps

        x_rep = x[:, None, :].expand(M, n_mc, P)
        x_t = (1.0 - t[..., None]) * x_rep + t[..., None] * eps
        c1_rep = c1[:, None, :].expand(M, n_mc, D)
        c0_rep = c0[:, None, :].expand(M, n_mc, D)

        p1 = self.flow_head(x_t.reshape(-1, P), t.reshape(-1), c1_rep.reshape(-1, D)).reshape(M, n_mc, P)
        p0 = self.flow_head(x_t.reshape(-1, P), t.reshape(-1), c0_rep.reshape(-1, D)).reshape(M, n_mc, P)

        err0 = (p0 - x_rep).pow(2).sum(dim=-1)
        err1 = (p1 - x_rep).pow(2).sum(dim=-1)
        g = repr_g_weight(t, t_floor=self.g_t_floor)
        pmi = (g * (err0 - err1)).mean(dim=-1)
        return pmi.reshape(orig_shape)


@dataclass
class MRePRConfig:
    patch_dim: int = 32
    num_patches: int = 8
    grid: tuple[int, int] | None = None
    vocab_size: int = 256
    max_text_len: int = 16
    bos_token_id: int = 1
    mask_token_id: int = 2
    pad_token_id: int = 0
    # Encoder
    enc_dim: int = 128
    enc_depth: int = 3
    enc_heads: int = 4
    repr_dim: int = 64
    # MAR generator G_I
    mar_dec_dim: int = 128
    mar_dec_depth: int = 2
    mar_dec_heads: int = 4
    flow_width: int = 256
    flow_depth: int = 3
    mar_n_mc: int = 32
    mar_t_mu: float = 1.2
    mar_t_sigma: float = 1.2
    media_target_dim: int | None = None
    media_head_type: str = "flow"  # "flow" (RePR FlowHead), "let" (LeT directional mixture), or "jem" (JEM categorical)
    t2i_pmi_scale_mode: str = "n_masked"  # "n_masked", "sqrt_n_masked", or "match_i2t"
    t2i_full_mask: bool = False  # 100% mask (0 visible patches) for T->I generation & PMI (eliminates visible-patch shortcut)
    # Text generator G_T
    text_mode: str = "ar"  # "ar" or "mdlm"
    text_head_type: str = "discrete"  # "discrete" (BPE softmax) or "let" (LeT directional mixture on continuous z_T)
    text_target_dim: int | None = None
    text_dec_depth: int = 2
    text_dec_heads: int = 4
    mdlm_n_masks_eval: int = 4
    # Shared LeT / JEM settings
    let_num_codes: int = 4096
    let_kappa: float = 16.0
    pmi_mi_token_weight: bool = False  # legacy in-batch visual std token weighting
    pmi_kl_mi_weight: bool = False  # exact per-position conditional MI D_KL(P(.|t_<k,I) || P(.|t_<k)) token weight
    pmi_mi_weight_floor: float = 0.15
    block_mining: str = "random"  # "random", "hybrid_nn" (legacy biased), or "hybrid_nn_unbiased" (Pool H + i.i.d. Pool R prior)
    block_mining_min_ramp: float = 0.0  # activate hard block mining only once repr_weight_scale >= this (e.g. 1.0 post-warmup)
    mdlm_partition_pmi: bool = False  # complementary M-partition bidirectional masked PMI (auto stopword cancel)
    online_ema_mode: str = "none"  # "none", "let" (online EMA + LeT), or "jem" (online EMA + JEM categorical)
    w_pixel_recon: float = 0.0  # lightweight masked pixel reconstruction anchor for online EMA + LeT
    w_var_reg: float = 0.0  # per-channel std floor regularizer on student patches
    w_jem_global: float = 0.0  # JEM InfoMax global entropy regularizer
    w_jem_struct: float = 0.0  # JEM early-layer spatial pairwise cosine regularizer
    jem_tau: float = 0.1
    jem_early_layer: int = 2
    # Training / PMI switches
    cond_drop: float = 0.2
    k_neg: int = 3
    pmi_norm: str = "sum"  # "sum", "mean", "sqrt"
    pmi_prior_mode: str = "uncond"  # "uncond" (null_media) or "batch_lme" (leave-one-out in-batch log-mean-exp)
    repr_loss_type: str = "mse"  # "mse", "clipped_mse", "sym_kl", "sym_kl_ppmi", "vocab_pmi"
    pmi_floor: float = -2.5  # negative-tail clamp for clipped_mse / sym_kl_ppmi
    kl_temp: float = 1.0  # temperature for soft-target KL-PMI posterior q_phi
    repr_cosine: bool = False  # L2-normalize R_I, R_T with learnable scale
    text_label_smoothing: float = 0.0  # mild smoothing on G_T CE to bound contradiction nats
    mar_pmi_all_masked: bool = False  # average T->I MAR PMI over all masked slots ~keep_b
    mar_p_repeat: int = 1  # sample up to P_rep distinct masked patches for T->I MAR PMI (RePR pRepeat)
    pmi_eval_chunk: int = 256  # chunk size for no_grad cross-modal PMI target estimation (keeps VRAM bounded)
    repr_every_n_steps: int = 1  # optional lazy RePR frequency (RePR §5.5 uses 4)
    causal_text_enc: bool = False  # use causal text encoder E_T for exact RePR prefix telescoping
    w_gen_text: float = 1.0
    w_gen_media: float = 1.0
    w_i2t: float = 0.05
    w_t2i: float = 0.05
    w_i2i: float = 0.01
    w_t2t: float = 0.0
    w_vocab_pmi: float = 0.0  # orthogonal KL-weighted in-batch content VocabPMI loss (combinable with any K!)
    w_inc_i2t: float = 0.0  # RePR bootstrapped incremental cross-modal <R_I(A_I), R_T(t_<=k) - R_T(t_<k)>
    w_infonce: float = 0.0  # optional InfoNCE contrastive loss (for matched CoCa + EMA-LeT control)
    use_eqm_energy: bool = False  # replace rank-d cosine dot product with explicit EqM-E neural energy E_theta(z_x, z_q)
    eqm_hidden_dim: int = 512
    eqm_symmetric: bool = False  # Symmetric confining prior + bidirectional T->I & I->T EqM-E gradient matching
    eqm_detach_cond: bool = False  # Detach conditioning embedding in EqM loss so EqM shapes E_theta without squishing RankMe
    eqm_pmi_multiwell: bool = False  # Sample EqM targets from Bayes PMI posterior softmax(PMI/tau) over block siblings!
    eqm_pmi_temp: float = 1.0  # Temperature in nats for PMI-weighted multi-well sampling (1.0 = exact Bayes posterior)
    eqm_pmi_min_ramp: float = 1.0  # Ramp threshold before enabling off-diagonal PMI multi-well sampling (post-warmup)
    w_eqm: float = 0.0  # Equilibrium Matching gradient-shaping loss weight on E_theta
    detach_enc_for_repr: bool = False
    media_unimodal_only: bool = False  # T2 ablation: pure self-supervised visual EMA-LeT (zero text cond)
    # T3 online PMI cosine-agreement fix (RDR-014): decoupled rolling queue prior + student-mined hard support
    pmi_sparse_cosine_fix: bool = False
    pmi_queue_size: int = 2048
    pmi_prior_bank_k: int = 96
    pmi_sparse_hard_k: int = 15
    pmi_sparse_rand_k: int = 16
    media_mask_ratio_cm: tuple[float, float] = (0.0, 0.5)  # masking applied to A_I in I->T
    mar_mask_b_min: float = 0.75  # heavy masking for B_I in T->I & I<->I
    static_mar_masks: bool = False  # fixed per-row MAR counts for zero-recompile torch.compile
    grad_checkpointing: bool = False  # activation checkpointing for Base/Large models


class MultimodalRePR(nn.Module):
    """Unified Multimodal RePR: continuous MAR media generator + discrete AR/MDLM text generator + PMI encoders."""

    def __init__(self, cfg: MRePRConfig):
        super().__init__()
        self.cfg = cfg

        # Media encoder E_I
        self.patch_proj = nn.Linear(cfg.patch_dim, cfg.enc_dim)
        self.media_encoder = RoPEViT(
            embed_dim=cfg.enc_dim,
            depth=cfg.enc_depth,
            num_heads=cfg.enc_heads,
            grid=list(cfg.grid) if cfg.grid is not None else None,
            max_len=cfg.num_patches + 16,
            init_values=1e-4,
            grad_checkpointing=cfg.grad_checkpointing,
        )
        # Indicator embedding for RePR's asymmetrized unimodal increment p (App. A.3)
        self.inc_indicator = nn.Parameter(torch.randn(1, 1, cfg.enc_dim) * 0.02)

        # Text encoder E_T
        self.text_emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.text_encoder = RoPEViT(
            embed_dim=cfg.enc_dim,
            depth=cfg.enc_depth,
            num_heads=cfg.enc_heads,
            grid=None,
            max_len=cfg.max_text_len + 16,
            init_values=1e-4,
            grad_checkpointing=cfg.grad_checkpointing,
        )

        # Linear representation heads R_I, R_T (linear projection preserves zero-shot local grounding!)
        self.repr_media_cm = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.repr_text_cm = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.repr_media_uni_a = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.repr_media_uni_b = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)

        # Learnable positive scale aligning MAR weighted-MSE PMI to text-nat scale (RDR-001)
        self.log_t2i_scale = nn.Parameter(torch.zeros(()))
        # Learnable scale for optional cosine-normalized cross-modal similarity
        self.log_repr_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        # Optional Explicit Equilibrium Matching Neural Energy Field E_theta(z_x, z_q) (RDR-012)
        self.energy_head: EqMEnergyHead | None = (
            EqMEnergyHead(
                repr_dim=cfg.repr_dim,
                hidden_dim=cfg.eqm_hidden_dim,
                num_blocks=3,
                eqm_cutoff=0.6,
                eqm_grad_scale=1.0,
                init_score_scale=5.0,
                symmetric=cfg.eqm_symmetric,
            )
            if cfg.use_eqm_energy
            else None
        )

        # Optional online rolling FIFO queue for decoupled large-bank PMI marginal + student-mined hard support (T3)
        if cfg.pmi_sparse_cosine_fix:
            Q = int(cfg.pmi_queue_size)
            self.register_buffer("_pmi_q_zi", torch.zeros((Q, cfg.repr_dim), dtype=torch.float32), persistent=False)
            self.register_buffer("_pmi_q_zt", torch.zeros((Q, cfg.repr_dim), dtype=torch.float32), persistent=False)
            self.register_buffer("_pmi_q_mem", torch.zeros((Q, cfg.num_patches, cfg.enc_dim), dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_pmi_q_tids", torch.zeros((Q, cfg.max_text_len), dtype=torch.long), persistent=False)
            self.register_buffer("_pmi_q_tmask", torch.zeros((Q, cfg.max_text_len), dtype=torch.bool), persistent=False)
            self.register_buffer("_pmi_q_prior", torch.zeros((Q,), dtype=torch.float32), persistent=False)
            self.register_buffer("_pmi_q_ptr", torch.zeros((), dtype=torch.long), persistent=False)
            self.register_buffer("_pmi_q_fill", torch.zeros((), dtype=torch.long), persistent=False)

        # Generative teachers
        self.text_gen = DiscreteTextGenerator(
            vocab_size=cfg.vocab_size,
            dim=cfg.enc_dim,
            depth=cfg.text_dec_depth,
            num_heads=cfg.text_dec_heads,
            max_len=cfg.max_text_len,
            mode=cfg.text_mode,
            bos_token_id=cfg.bos_token_id,
            mask_token_id=cfg.mask_token_id,
            pad_token_id=cfg.pad_token_id,
            grad_checkpointing=cfg.grad_checkpointing,
            head_type=cfg.text_head_type,
            target_dim=cfg.text_target_dim,
            let_num_codes=cfg.let_num_codes,
            let_kappa=cfg.let_kappa,
        )
        self.media_gen = ContinuousMARGenerator(
            patch_dim=cfg.patch_dim,
            num_patches=cfg.num_patches,
            enc_dim=cfg.enc_dim,
            dec_dim=cfg.mar_dec_dim,
            dec_depth=cfg.mar_dec_depth,
            dec_heads=cfg.mar_dec_heads,
            flow_width=cfg.flow_width,
            flow_depth=cfg.flow_depth,
            grid=list(cfg.grid) if cfg.grid is not None else None,
            max_text_len=cfg.max_text_len,
            t_mu=cfg.mar_t_mu,
            t_sigma=cfg.mar_t_sigma,
            grad_checkpointing=cfg.grad_checkpointing,
            target_dim=cfg.media_target_dim,
            head_type=cfg.media_head_type,
            let_num_codes=cfg.let_num_codes,
            let_kappa=cfg.let_kappa,
            jem_tau=cfg.jem_tau,
            use_pixel_recon_head=(cfg.w_pixel_recon > 0),
        )

        # Optional online EMA target encoder (single-stage Iter-1 with online LeT or online JEM categorical heads)
        self.ema_patch_proj: nn.Linear | None = None
        self.ema_media_encoder: RoPEViT | None = None
        self.jem_head: JEMCategoricalHead | None = None
        self.ema_jem_head: JEMCategoricalHead | None = None
        if cfg.online_ema_mode in ("let", "jem"):
            self.ema_patch_proj = copy.deepcopy(self.patch_proj)
            self.ema_media_encoder = copy.deepcopy(self.media_encoder)
            self.ema_media_encoder.grad_checkpointing = False
            self.ema_patch_proj.requires_grad_(False).eval()
            self.ema_media_encoder.requires_grad_(False).eval()
            if cfg.online_ema_mode == "let":
                self.register_buffer("ema_media_mean", torch.zeros(1, 1, cfg.enc_dim))
                self.register_buffer("ema_media_var", torch.ones(1, 1, cfg.enc_dim))
                self.register_buffer("ema_stats_ready", torch.tensor(False))
                self.register_buffer("ema_codebook_ready", torch.tensor(False))
            else:
                self.jem_head = JEMCategoricalHead(cond_dim=cfg.enc_dim, num_codes=cfg.let_num_codes, tau=cfg.jem_tau)
                self.ema_jem_head = copy.deepcopy(self.jem_head)
                self.ema_jem_head.requires_grad_(False).eval()

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996):
        """Update online EMA teacher encoder (and JEM prototype head when active)."""
        if self.ema_patch_proj is None or self.ema_media_encoder is None:
            return
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.patch_proj, self.ema_patch_proj),
            (self.media_encoder, self.ema_media_encoder),
        ]
        if self.jem_head is not None and self.ema_jem_head is not None:
            pairs.append((self.jem_head, self.ema_jem_head))
        for src, dst in pairs:
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def extract_online_media_targets(
        self, patches: torch.Tensor, update_stats: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Produce online EMA media targets (standardized vectors for 'let', or K-way probs for 'jem') + optional early layer."""
        assert self.ema_patch_proj is not None and self.ema_media_encoder is not None
        B, N, _ = patches.shape
        pos = torch.arange(1, N + 1, device=patches.device).expand(B, N)
        x = self.ema_patch_proj(patches)
        if self.cfg.online_ema_mode == "jem":
            assert self.ema_jem_head is not None
            early_idx = min(max(0, self.cfg.jem_early_layer - 1), self.ema_media_encoder.num_layers - 1)
            last_idx = self.ema_media_encoder.num_layers - 1
            if early_idx == last_idx:
                h_last = self.ema_media_encoder(x, attention_mask=None, positions=pos)
                h_early = h_last
            else:
                outs = self.ema_media_encoder(x, attention_mask=None, positions=pos, return_layers=[early_idx, last_idx])
                h_early = outs[0]
                h_last = self.ema_media_encoder.norm(outs[1])
            q_t = self.ema_jem_head.probs(h_last)  # (B, N, K) fp32
            return q_t, h_early

        # Online EMA + LeT: per-channel EMA standardization + batch-0 spherical k-means codebook init
        z = self.ema_media_encoder(x, attention_mask=None, positions=pos).float()  # (B, N, D)
        if update_stats:
            b_mean = z.mean(dim=(0, 1), keepdim=True)
            b_var = z.var(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(1e-5)
            if not bool(self.ema_stats_ready.item()):
                self.ema_media_mean.copy_(b_mean)
                self.ema_media_var.copy_(b_var)
                self.ema_stats_ready.fill_(True)
            else:
                self.ema_media_mean.mul_(0.99).add_(b_mean, alpha=0.01)
                self.ema_media_var.mul_(0.99).add_(b_var, alpha=0.01)
        z_std = (z - self.ema_media_mean) / self.ema_media_var.sqrt().clamp_min(1e-4)
        if update_stats and not bool(self.ema_codebook_ready.item()) and self.media_gen.let_head is not None:
            from src.models.iter2_teacher import spherical_kmeans_init
            flat = z_std.reshape(-1, z_std.size(-1))
            codes = spherical_kmeans_init(flat, num_codes=self.media_gen.let_head.num_codes, n_iters=6, seed=17)
            self.media_gen.let_head.init_codebook(codes)
            self.ema_codebook_ready.fill_(True)
        return z_std.to(patches.dtype), None

    def _encode_media_tokens(
        self,
        patches: torch.Tensor,
        keep: torch.Tensor | None = None,
        inc_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode full or visible subset of patches.

        Returns:
            tokens: (B, K, enc_dim)
            valid: (B, K) bool
        """
        B, N, _ = patches.shape
        device = patches.device
        x = self.patch_proj(patches)
        if inc_idx is not None:
            # Add RePR incremental indicator embedding to patch p
            oh = F.one_hot(inc_idx, num_classes=N).to(x.dtype).unsqueeze(-1)
            x = x + oh * self.inc_indicator
        pos = torch.arange(1, N + 1, device=device).expand(B, N)
        if keep is None:
            valid = torch.ones((B, N), dtype=torch.bool, device=device)
            return self.media_encoder(x, attention_mask=None, positions=pos), valid
        counts = keep.sum(dim=1)
        k_max = int(counts.max().item())
        if k_max == 0:
            return x.new_zeros((B, 0, self.cfg.enc_dim)), torch.zeros((B, 0), dtype=torch.bool, device=device)
        k_min = int(counts.min().item())
        order = (~keep).long().argsort(dim=1, stable=True)[:, :k_max]
        valid_k = torch.arange(k_max, device=device)[None, :] < counts[:, None]
        x_k = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        pos_k = pos.gather(1, order)
        # When all rows have equal kept count, pass attention_mask=None so EvaBlock uses pure FlashAttention-2!
        attn_m = None if k_min == k_max else valid_k
        return self.media_encoder(x_k, attention_mask=attn_m, positions=pos_k), valid_k

    def _scatter_visible(self, enc_vis: torch.Tensor, keep: torch.Tensor, num_patches: int) -> torch.Tensor:
        """Scatter gathered visible encodings (B, K_max, D) back into full grid (B, N, D)."""
        B, k_max, D = enc_vis.shape
        full = enc_vis.new_zeros((B, num_patches, D))
        if k_max == 0:
            return full
        counts = keep.sum(dim=1)
        order = (~keep).long().argsort(dim=1, stable=True)[:, :k_max]
        valid_k = torch.arange(k_max, device=enc_vis.device)[None, :] < counts[:, None]
        vals = enc_vis * valid_k.unsqueeze(-1).to(enc_vis.dtype)
        full.scatter_(1, order.unsqueeze(-1).expand(-1, -1, D), vals)
        return full

    def _encode_text_tokens(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        B, L = text_ids.shape
        x = self.text_emb(text_ids)
        pos = torch.arange(1, L + 1, device=text_ids.device).expand(B, L)
        if self.cfg.causal_text_enc:
            tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=text_ids.device))
            # (B, 1, L, L): position q attends to k <= q where k is valid (or self if padded to avoid NaN softmax)
            key_ok = text_mask[:, None, None, :] | torch.eye(L, dtype=torch.bool, device=text_ids.device)[None, None]
            attn_mask = tril[None, None, :, :] & key_ok
            return self.text_encoder(x, attention_mask=attn_mask, positions=pos)
        return self.text_encoder(x, attention_mask=text_mask, positions=pos)

    def encode_media(self, patches: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Fast cross-modal media representation R_I^cm (B, repr_dim)."""
        toks, valid = self._encode_media_tokens(patches, keep=keep)
        pooled = masked_mean_pool(toks, valid)
        return self.repr_media_cm(pooled)

    def encode_text(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """Fast cross-modal text representation R_T^cm (B, repr_dim)."""
        toks = self._encode_text_tokens(text_ids, text_mask)
        if self.cfg.causal_text_enc:
            # Last valid token holds the full telescoped prefix R_T(t_<=L)!
            last_idx = (text_mask.sum(dim=1) - 1).clamp(min=0)
            pooled = toks[torch.arange(toks.size(0), device=toks.device), last_idx]
        else:
            pooled = masked_mean_pool(toks, text_mask)
        return self.repr_text_cm(pooled)

    def _normalize_pmi(self, raw_sum: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if self.cfg.pmi_norm == "sum":
            return raw_sum
        denom = lengths.float().clamp(min=1.0)
        if self.cfg.pmi_norm == "mean":
            return raw_sum / denom
        if self.cfg.pmi_norm == "sqrt":
            return raw_sum / denom.sqrt()
        raise ValueError(f"Unknown pmi_norm={self.cfg.pmi_norm}")

    def _sample_offdiag_indices(self, B: int, k_neg: int, device: torch.device) -> torch.Tensor:
        """Return (B, k_neg) indices j != i for each row i in 0..B-1."""
        if k_neg <= 0 or B <= 1:
            return torch.empty((B, 0), dtype=torch.long, device=device)
        k = min(k_neg, B - 1)
        offsets = torch.randperm(B - 1, device=device)[:k] + 1
        rows = torch.arange(B, device=device)[:, None]
        return (rows + offsets[None, :]) % B

    def _build_pair_indices(self, B: int, device: torch.device) -> tuple[torch.Tensor, int]:
        """Build candidate index matrix (B, C).

        For symmetric KL modes, partitions a shuffled batch into B/G square G x G blocks (G = min(k_neg + 1, B))
        so every block holds a complete square score matrix (exact same FLOPs as 1+K!) enabling both row (i2t)
        and column (t2i) soft-target KL-PMI distillation.
        """
        cfg = self.cfg
        if cfg.repr_loss_type in ("sym_kl", "sym_kl_ppmi") and cfg.k_neg > 0 and B >= 2:
            G = min(cfg.k_neg + 1, B)
            # Find largest divisor <= G so all B items partition cleanly into square G x G blocks
            while G > 1 and (B % G != 0):
                G -= 1
            perm = torch.randperm(B, device=device)
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(B, device=device)
            blocks = perm.reshape(B // G, G)  # (n_blk, G)
            blk_id = inv // G
            pair_idx = blocks[blk_id]  # (B, G) — row i sees all G texts in its block (including itself!)
            return pair_idx, G
        pos_idx = torch.arange(B, device=device)[:, None]
        neg_idx = self._sample_offdiag_indices(B, cfg.k_neg, device)
        pair_idx = torch.cat([pos_idx, neg_idx], dim=1)
        return pair_idx, 0

    def _cm_repr_loss(self, pred: torch.Tensor, target: torch.Tensor, block_g: int) -> torch.Tensor:
        """Compute cross-modal amortization loss between predicted scores (B, C) and generator PMI (B, C)."""
        cfg = self.cfg
        if cfg.repr_loss_type == "mse":
            return F.mse_loss(pred, target)
        if cfg.repr_loss_type == "clipped_mse":
            return F.mse_loss(pred, target.clamp(min=cfg.pmi_floor))
        if cfg.repr_loss_type in ("sym_kl", "sym_kl_ppmi"):
            assert block_g >= 2, "sym_kl requires k_neg >= 1 and B >= 2"
            B, G = pred.shape
            # Reshape into (B/G, G, G) square blocks using the shared block membership
            # Note: rows belonging to the same block have identical pair_idx rows; group by sorting first col of pair_idx
            S = pred.reshape(B // G, G, G)
            T = target.reshape(B // G, G, G) / cfg.kl_temp
            q_row = F.softmax(T, dim=-1)
            q_col = F.softmax(T, dim=-2)
            loss_row = -(q_row * F.log_softmax(S, dim=-1)).sum(dim=-1).mean()
            loss_col = -(q_col * F.log_softmax(S, dim=-2)).sum(dim=-2).mean()
            # Subtract target entropy so minimum loss is 0 (exact KL divergence)
            h_row = -(q_row * F.log_softmax(T, dim=-1)).sum(dim=-1).mean()
            h_col = -(q_col * F.log_softmax(T, dim=-2)).sum(dim=-2).mean()
            kl = 0.5 * ((loss_row - h_row) + (loss_col - h_col))
            if cfg.repr_loss_type == "sym_kl":
                return kl
            # Hybrid: soft-target symmetric KL + light clipped-PMI anchor for calibrated absolute nats
            ppmi = F.mse_loss(pred, target.clamp(min=cfg.pmi_floor))
            return kl + 0.1 * ppmi
        raise ValueError(f"Unknown repr_loss_type={cfg.repr_loss_type}")

    @torch.no_grad()
    def _build_hybrid_block_perm(self, r_i: torch.Tensor, r_t: torch.Tensor, G: int) -> torch.Tensor:
        """Label-free hybrid hard+random partition of 0..B-1 into B/G disjoint blocks of size G.

        Each block contains 1 seed + (G//2 - 1) most-confusable nearest neighbors in the current fast
        embedding space (off-diagonal symmetric cosine) + (G//2) random global items to keep batch_lme
        globally calibrated while sharpening decision boundaries on hard lookalikes.
        """
        B = r_i.size(0)
        device = r_i.device
        zi = F.normalize(r_i.detach().float(), dim=-1)
        zt = F.normalize(r_t.detach().float(), dim=-1)
        S = 0.5 * (zi @ zt.T + zt @ zi.T)
        S.fill_diagonal_(-1e9)

        n_blk = B // G
        n_hard = max(0, G // 2 - 1)
        order_seeds = torch.randperm(B, device=device).tolist()
        avail = torch.ones(B, dtype=torch.bool, device=device)
        blocks: list[list[int]] = []
        seed_ptr = 0
        for _ in range(n_blk):
            while not avail[order_seeds[seed_ptr]]:
                seed_ptr += 1
            s = order_seeds[seed_ptr]
            avail[s] = False
            blk = [s]
            rem_idx = avail.nonzero(as_tuple=False).squeeze(1)
            k_h = min(n_hard, rem_idx.numel())
            if k_h > 0:
                scores = S[s, rem_idx]
                top_pos = scores.topk(k_h).indices
                hard_ids = rem_idx[top_pos]
                avail[hard_ids] = False
                blk.extend(hard_ids.tolist())
            need_rand = G - len(blk)
            if need_rand > 0:
                rem_idx = avail.nonzero(as_tuple=False).squeeze(1)
                perm_r = torch.randperm(rem_idx.numel(), device=device)[:need_rand]
                rand_ids = rem_idx[perm_r]
                avail[rand_ids] = False
                blk.extend(rand_ids.tolist())
            blocks.append(blk)
        return torch.tensor([idx for b in blocks for idx in b], dtype=torch.long, device=device)

    def _sparse_cosine_fix_pmi_loss(
        self,
        r_i: torch.Tensor,
        r_t: torch.Tensor,
        media_mem: torch.Tensor,
        media_valid: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        repr_weight_scale: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Online PMI Cosine-Agreement Fix (T3 / Codex audit): decoupled rolling large-bank marginal +
        student-mined near-miss support from a 2,048-item FIFO queue + in-batch random coverage (ZERO InfoNCE).
        """
        cfg = self.cfg
        B = r_i.size(0)
        device = r_i.device
        Q = int(cfg.pmi_queue_size)
        K_prior = int(cfg.pmi_prior_bank_k)
        K_hard = int(cfg.pmi_sparse_hard_k)
        K_rand = min(int(cfg.pmi_sparse_rand_k), max(1, B - 1))
        chunk = max(1, cfg.pmi_eval_chunk)
        tau = max(cfg.kl_temp, 1e-4)

        zi_cur = F.normalize(r_i.float(), dim=-1)
        zt_cur = F.normalize(r_t.float(), dim=-1)
        scale = self.log_repr_scale.exp().clamp(0.5, 100.0)
        n_q = int(self._pmi_q_fill.item())

        def _score_pairs_ar(m_mem: torch.Tensor, t_ids: torch.Tensor, t_msk: torch.Tensor) -> torch.Tensor:
            """Score aligned (M,) image-caption pairs in no_grad chunks -> summed log p(t|x)."""
            M = m_mem.size(0)
            out = []
            with torch.no_grad():
                for s in range(0, M, chunk):
                    e = min(M, s + chunk)
                    lp = self.text_gen.ar_log_probs(
                        t_ids[s:e], t_msk[s:e], media_mem=m_mem[s:e].to(dtype=media_mem.dtype), media_valid=None
                    )
                    out.append(lp.sum(dim=1).float())
            return torch.cat(out, dim=0)

        # Warm-up first ~2 steps until queue has enough disjoint reference images for K_prior
        if n_q < max(K_prior, K_hard + 8):
            with torch.no_grad():
                # Compute in-batch leave-one-out prior over 32-blocks to seed queue priors cleanly
                G = min(32, B)
                perm = torch.randperm(B, device=device)
                blk_t = perm.reshape(B // G, G).repeat_interleave(G, dim=0)  # (B, G)
                flat_m = perm.repeat_interleave(G)
                flat_t = blk_t.reshape(-1)
                lp_blk = _score_pairs_ar(media_mem[flat_m], text_ids[flat_t], text_mask[flat_t]).double().reshape(B // G, G, G)
                eye = torch.eye(G, dtype=torch.bool, device=device)[None]
                prior_blk = torch.logsumexp(lp_blk.masked_fill(eye, -float("inf")), dim=1) - math.log(max(1, G - 1))
                prior_cur = torch.empty((B,), device=device, dtype=torch.float32)
                prior_cur[perm] = prior_blk.reshape(B).float()
                pmi_blk = (lp_blk - prior_blk[:, None, :]).reshape(B, G).float()
                # Push batch into queue
                ptr = int(self._pmi_q_ptr.item())
                idx_w = (torch.arange(B, device=device) + ptr) % Q
                self._pmi_q_zi[idx_w] = zi_cur.detach()
                self._pmi_q_zt[idx_w] = zt_cur.detach()
                self._pmi_q_mem[idx_w] = media_mem.detach().to(torch.bfloat16)
                self._pmi_q_tids[idx_w] = text_ids.detach()
                self._pmi_q_tmask[idx_w] = text_mask.detach()
                self._pmi_q_prior[idx_w] = prior_cur.detach()
                self._pmi_q_ptr.fill_((ptr + B) % Q)
                self._pmi_q_fill.fill_(min(Q, n_q + B))
            pred_blk = scale * torch.einsum("bd,bcd->bc", zi_cur[perm], zt_cur[blk_t])
            loss_warm = self._cm_repr_loss(pred_blk, pmi_blk, G)
            return loss_warm, {
                "pmi_i2t_pos": torch.diagonal(pmi_blk.reshape(B // G, G, G), dim1=1, dim2=2).mean().detach(),
                "pmi_i2t_neg": pmi_blk.mean().detach(),
            }

        # 1. Decoupled K_prior-image disjoint marginal log p_ref(t_i) for current batch's B captions
        with torch.no_grad():
            ref_q_idx = torch.randperm(n_q, device=device)[:K_prior]
            ref_mem = self._pmi_q_mem[ref_q_idx]  # (K_prior, N, D)
            # Score (K_prior, B) pairs in chunks -> logsumexp over K_prior reference images
            flat_rm = torch.arange(K_prior, device=device).repeat_interleave(B)
            flat_ct = torch.arange(B, device=device).repeat(K_prior)
            lp_ref = _score_pairs_ar(ref_mem[flat_rm], text_ids[flat_ct], text_mask[flat_ct]).double().reshape(K_prior, B)
            prior_cur = (torch.logsumexp(lp_ref, dim=0) - math.log(K_prior)).float()  # (B,)

            # Also score matched diagonal (x_i, t_i) once
            lp_diag = _score_pairs_ar(media_mem, text_ids, text_mask)  # (B,)

            # 2. Build I->T sparse support: [paired(1), student-nearest queue captions(K_hard), random batch captions(K_rand)]
            sim_i2t_q = zi_cur.detach() @ self._pmi_q_zt[:n_q].T  # (B, n_q)
            use_hard = repr_weight_scale >= cfg.block_mining_min_ramp
            if use_hard:
                hard_t_q = sim_i2t_q.topk(K_hard, dim=1).indices  # (B, K_hard)
            else:
                hard_t_q = torch.randint(0, n_q, (B, K_hard), device=device)

            # Random off-diagonal batch captions
            rand_scores_t = torch.rand((B, B), device=device)
            rand_scores_t.fill_diagonal_(-1.0)
            rand_t_b = rand_scores_t.topk(K_rand, dim=1).indices  # (B, K_rand)

            # Score I->T queue hard captions + batch random captions
            fm_h = torch.arange(B, device=device).repeat_interleave(K_hard)
            ft_h = hard_t_q.reshape(-1)
            lp_i2t_h = _score_pairs_ar(media_mem[fm_h], self._pmi_q_tids[ft_h], self._pmi_q_tmask[ft_h]).reshape(B, K_hard)
            pmi_i2t_h = lp_i2t_h - self._pmi_q_prior[hard_t_q]

            fm_r = torch.arange(B, device=device).repeat_interleave(K_rand)
            ft_r = rand_t_b.reshape(-1)
            lp_i2t_r = _score_pairs_ar(media_mem[fm_r], text_ids[ft_r], text_mask[ft_r]).reshape(B, K_rand)
            pmi_i2t_r = lp_i2t_r - prior_cur[rand_t_b]

            pmi_i2t_diag = (lp_diag - prior_cur).unsqueeze(1)  # (B, 1)
            pmi_i2t_all = torch.cat([pmi_i2t_diag, pmi_i2t_h, pmi_i2t_r], dim=1)  # (B, 1 + K_hard + K_rand)

            # 3. Build T->I sparse support: [paired(1), student-nearest queue images(K_hard), random batch images(K_rand)]
            # Note: caption marginal prior_cur[i] cancels identically across candidate images for fixed caption t_i!
            sim_t2i_q = zt_cur.detach() @ self._pmi_q_zi[:n_q].T  # (B, n_q)
            if use_hard:
                hard_i_q = sim_t2i_q.topk(K_hard, dim=1).indices  # (B, K_hard)
            else:
                hard_i_q = torch.randint(0, n_q, (B, K_hard), device=device)

            rand_scores_i = torch.rand((B, B), device=device)
            rand_scores_i.fill_diagonal_(-1.0)
            rand_i_b = rand_scores_i.topk(K_rand, dim=1).indices  # (B, K_rand)

            ft_ih = torch.arange(B, device=device).repeat_interleave(K_hard)
            fm_ih = hard_i_q.reshape(-1)
            lp_t2i_h = _score_pairs_ar(self._pmi_q_mem[fm_ih], text_ids[ft_ih], text_mask[ft_ih]).reshape(B, K_hard)

            ft_ir = torch.arange(B, device=device).repeat_interleave(K_rand)
            fm_ir = rand_i_b.reshape(-1)
            lp_t2i_r = _score_pairs_ar(media_mem[fm_ir], text_ids[ft_ir], text_mask[ft_ir]).reshape(B, K_rand)

            lp_t2i_all = torch.cat([lp_diag.unsqueeze(1), lp_t2i_h, lp_t2i_r], dim=1)  # (B, 1 + K_hard + K_rand)

            q_i2t = F.softmax(pmi_i2t_all.float() / tau, dim=1)
            q_t2i = F.softmax(lp_t2i_all.float() / tau, dim=1)

        # 4. Student logits over exact matched sparse supports (gradient flows into live batch encoders!)
        s_i2t_diag = (zi_cur * zt_cur).sum(dim=-1, keepdim=True)
        s_i2t_h = torch.einsum("bd,bkd->bk", zi_cur, self._pmi_q_zt[hard_t_q])
        s_i2t_r = torch.einsum("bd,bkd->bk", zi_cur, zt_cur[rand_t_b])
        logits_i2t = scale * torch.cat([s_i2t_diag, s_i2t_h, s_i2t_r], dim=1)

        s_t2i_diag = s_i2t_diag
        s_t2i_h = torch.einsum("bd,bkd->bk", zt_cur, self._pmi_q_zi[hard_i_q])
        s_t2i_r = torch.einsum("bd,bkd->bk", zt_cur, zi_cur[rand_i_b])
        logits_t2i = scale * torch.cat([s_t2i_diag, s_t2i_h, s_t2i_r], dim=1)

        loss_row = -(q_i2t * F.log_softmax(logits_i2t, dim=1)).sum(dim=1).mean()
        loss_col = -(q_t2i * F.log_softmax(logits_t2i, dim=1)).sum(dim=1).mean()
        loss = 0.5 * (loss_row + loss_col)

        # 5. Update rolling FIFO queue strictly AFTER computing batch loss (zero self-leakage!)
        with torch.no_grad():
            ptr = int(self._pmi_q_ptr.item())
            idx_w = (torch.arange(B, device=device) + ptr) % Q
            self._pmi_q_zi[idx_w] = zi_cur.detach()
            self._pmi_q_zt[idx_w] = zt_cur.detach()
            self._pmi_q_mem[idx_w] = media_mem.detach().to(torch.bfloat16)
            self._pmi_q_tids[idx_w] = text_ids.detach()
            self._pmi_q_tmask[idx_w] = text_mask.detach()
            self._pmi_q_prior[idx_w] = prior_cur.detach()
            self._pmi_q_ptr.fill_((ptr + B) % Q)
            self._pmi_q_fill.fill_(min(Q, n_q + B))

            ent_i2t = (-(q_i2t * q_i2t.clamp_min(1e-9).log()).sum(dim=1)).exp().mean()
            ent_t2i = (-(q_t2i * q_t2i.clamp_min(1e-9).log()).sum(dim=1)).exp().mean()
            stats = {
                "pmi_i2t_pos": pmi_i2t_diag.mean().detach(),
                "pmi_i2t_neg": pmi_i2t_all[:, 1:].mean().detach(),
                "pmi_diag_prob": (0.5 * (q_i2t[:, 0].mean() + q_t2i[:, 0].mean())).detach(),
                "pmi_offdiag_mass": (1.0 - 0.5 * (q_i2t[:, 0].mean() + q_t2i[:, 0].mean())).detach(),
                "pmi_eff_pos": (0.5 * (ent_i2t + ent_t2i)).detach(),
            }
        return loss, stats

    @torch.no_grad()
    def _build_unbiased_hybrid_block_perm(self, r_i: torch.Tensor, r_t: torch.Tensor, G: int) -> tuple[torch.Tensor, int]:
        """Exact Pool-H / Pool-R unbiased hybrid partition of 0..B-1 into B/G disjoint blocks of size G.

        Splits the batch uniformly at random into two disjoint halves BEFORE any neighbor selection:
          - Pool R (B//2 items): pure i.i.d. uniform random items split into B/G groups of G//2.
          - Pool H (B//2 items): partitioned into B/G hard-neighbor clusters of G//2 (1 seed + G//2 - 1 NNs in Pool H).
        Block b = H_b + R_b. Computing batch_lme strictly over R_b (rows >= rand_start, excluding diagonal)
        guarantees an exact unbiased marginal estimate log P(T_j) while still contrasting against hard neighbors!
        """
        B = r_i.size(0)
        device = r_i.device
        n_blk = B // G
        n_hard = G // 2
        n_rand = G - n_hard
        if n_hard < 2 or n_rand < 2:
            return torch.randperm(B, device=device), 0

        perm_all = torch.randperm(B, device=device)
        pool_h = perm_all[: n_blk * n_hard]
        pool_r = perm_all[n_blk * n_hard :]  # strictly i.i.d. uniform random half!

        zi = F.normalize(r_i.detach().float()[pool_h], dim=-1)
        zt = F.normalize(r_t.detach().float()[pool_h], dim=-1)
        S = 0.5 * (zi @ zt.T + zt @ zi.T)
        S.fill_diagonal_(-1e9)

        H = pool_h.numel()
        avail = torch.ones(H, dtype=torch.bool, device=device)
        seed_order = torch.randperm(H, device=device).tolist()
        seed_ptr = 0
        blocks: list[list[int]] = []
        pool_h_list = pool_h.tolist()
        pool_r_blocks = pool_r.reshape(n_blk, n_rand).tolist()
        for b in range(n_blk):
            while not avail[seed_order[seed_ptr]]:
                seed_ptr += 1
            s_local = seed_order[seed_ptr]
            avail[s_local] = False
            h_blk = [pool_h_list[s_local]]
            k_nn = n_hard - 1
            if k_nn > 0:
                rem_local = avail.nonzero(as_tuple=False).squeeze(1)
                top_pos = S[s_local, rem_local].topk(min(k_nn, rem_local.numel())).indices
                chosen = rem_local[top_pos]
                avail[chosen] = False
                h_blk.extend(pool_h_list[int(c)] for c in chosen.tolist())
            blocks.append(h_blk + pool_r_blocks[b])
        return torch.tensor([idx for b in blocks for idx in b], dtype=torch.long, device=device), n_hard

    @torch.no_grad()
    def _estimate_i2t_pmi_pairs(
        self,
        media_mem: torch.Tensor,
        media_valid: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        pair_text_idx: torch.Tensor,
        block_g: int = 0,
        text_targets: torch.Tensor | None = None,
        media_mem_matched: torch.Tensor | None = None,
        media_valid_matched: torch.Tensor | None = None,
        batch_lme_rand_start: int = 0,
    ) -> torch.Tensor:
        """Estimate I->T PMI for each item i against candidate texts pair_text_idx[i] (shape (B, C))."""
        B, C = pair_text_idx.shape
        L = text_ids.size(1)
        device = text_ids.device

        if self.cfg.text_mode == "ar":
            flat_t_idx = pair_text_idx.reshape(-1)
            flat_m_idx = torch.arange(B, device=device).repeat_interleave(C)
            chunk = max(1, self.cfg.pmi_eval_chunk)
            all_valid = bool(media_valid.all().item())
            use_let = self.cfg.text_head_type == "let"
            tk_all = None
            if use_let:
                assert text_targets is not None and self.text_gen.let_head is not None
                tk_all = self.text_gen.let_head.precompute_target_kernel(text_targets)
            use_mi_w = self.cfg.pmi_mi_token_weight and self.cfg.pmi_prior_mode == "batch_lme" and block_g >= 2
            use_kl_mi = self.cfg.pmi_kl_mi_weight and (not use_let) and (media_mem_matched is not None)
            w_kl_tok: torch.Tensor | None = None
            if use_kl_mi:
                # Exact per-position conditional mutual information D_KL(P(.|t_<k,I_j) || P(.|t_<k)) on B matched pairs!
                # Smooth, non-negative, bounded -> automatically downweights stopwords/SEO boilerplate with zero stopword list!
                all_val_m = media_valid_matched is None or bool(media_valid_matched.all().item())
                mv_m = None if all_val_m else media_valid_matched
                lc_m = F.log_softmax(
                    self.text_gen.forward_logits(text_ids, text_mask, media_mem=media_mem_matched, media_valid=mv_m).float(),
                    dim=-1,
                )
                lu_m = F.log_softmax(self.text_gen.forward_logits(text_ids, text_mask, media_mem=None).float(), dim=-1)
                mi_pos = (lc_m.exp() * (lc_m - lu_m)).sum(dim=-1).clamp_min(0.0) * text_mask.float()  # (B, L)
                n_v = text_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_mi = (mi_pos.sum(dim=-1, keepdim=True) / n_v).clamp_min(1e-4)
                raw_w = (mi_pos + self.cfg.pmi_mi_weight_floor * mean_mi) * text_mask.float()
                w_kl_tok = raw_w / (raw_w.sum(dim=-1, keepdim=True) / n_v).clamp_min(1e-6)  # exact mean 1.0 over valid tokens

            lp_chunks = []
            for s in range(0, flat_t_idx.numel(), chunk):
                ti = flat_t_idx[s : s + chunk]
                mi = flat_m_idx[s : s + chunk]
                mv = None if all_valid else media_valid[mi]
                if use_let:
                    tok_lp = self.text_gen.ar_let_log_probs(
                        text_ids[ti],
                        text_mask[ti],
                        None,
                        media_mem=media_mem[mi],
                        media_valid=mv,
                        target_kernel=tk_all[ti],
                    )
                else:
                    tok_lp = self.text_gen.ar_log_probs(
                        text_ids[ti], text_mask[ti], media_mem=media_mem[mi], media_valid=mv
                    )
                if use_mi_w:
                    lp_chunks.append(tok_lp)
                elif w_kl_tok is not None:
                    lp_chunks.append((tok_lp * w_kl_tok[ti]).sum(dim=1))
                else:
                    lp_chunks.append(tok_lp.sum(dim=1))

            if use_mi_w:
                G = block_g
                lp_tok = torch.cat(lp_chunks, dim=0).double().reshape(B // G, G, G, L)
                eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :, None]
                prior_tok = torch.logsumexp(lp_tok.masked_fill(eye, -float("inf")), dim=1, keepdim=True) - math.log(G - 1)
                pmi_tok = lp_tok - prior_tok
                blk_cap_idx = pair_text_idx.reshape(B // G, G, G)[:, 0, :]
                valid_tok = text_mask[blk_cap_idx].double()
                tok_std = lp_tok.std(dim=1, unbiased=False) * valid_tok
                mean_std = (tok_std.sum(dim=-1, keepdim=True) / valid_tok.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(1e-4)
                raw_w = (tok_std + self.cfg.pmi_mi_weight_floor * mean_std) * valid_tok
                w_mean = (raw_w.sum(dim=-1, keepdim=True) / valid_tok.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(1e-6)
                w_tok = raw_w / w_mean
                raw_pmi = (pmi_tok * w_tok[:, None, :, :]).sum(dim=-1).reshape(B, C).float()
            else:
                lp_cond = torch.cat(lp_chunks, dim=0).reshape(B, C)
                if self.cfg.pmi_prior_mode == "batch_lme" and block_g >= 2:
                    G = block_g
                    blk = lp_cond.double().reshape(B // G, G, G)
                    eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :]
                    if batch_lme_rand_start > 0:
                        rand_rows = torch.arange(G, device=device) >= batch_lme_rand_start
                        prior_mask = rand_rows[None, :, None] & (~eye)
                        n_prior = prior_mask.sum(dim=1).double().clamp_min(1.0)
                        prior_col = torch.logsumexp(blk.masked_fill(~prior_mask, -float("inf")), dim=1) - torch.log(n_prior)
                    else:
                        masked_blk = blk.masked_fill(eye, -float("inf"))
                        prior_col = torch.logsumexp(masked_blk, dim=1) - math.log(G - 1)
                    raw_pmi = (blk - prior_col[:, None, :]).reshape(B, C).to(lp_cond.dtype)
                else:
                    if use_let:
                        lp_uncond_all = self.text_gen.ar_let_log_probs(
                            text_ids, text_mask, None, media_mem=None, target_kernel=tk_all
                        ).sum(dim=1)
                    else:
                        lp_u_tok = self.text_gen.ar_log_probs(text_ids, text_mask, media_mem=None)
                        lp_uncond_all = (lp_u_tok * w_kl_tok).sum(dim=1) if w_kl_tok is not None else lp_u_tok.sum(dim=1)
                    lp_uncond = lp_uncond_all[pair_text_idx]
                    raw_pmi = lp_cond - lp_uncond
            return self._normalize_pmi(raw_pmi, text_mask.sum(dim=1)[pair_text_idx])

        # MDLM mode: complementary M-partition bidirectional masked PMI (zero stopword list!) or stratified draws
        N_t = text_ids.size(0)
        n_draws = max(2, self.cfg.mdlm_n_masks_eval)
        flat_t_idx = pair_text_idx.reshape(-1)
        flat_m_idx = torch.arange(B, device=device).repeat_interleave(C)
        chunk = max(1, self.cfg.pmi_eval_chunk)
        all_valid = bool(media_valid.all().item())
        lengths = text_mask.sum(dim=1).float().clamp(min=1.0)

        if self.cfg.mdlm_partition_pmi:
            # Randomly assign each caption token to one of M disjoint partitions -> every token scored ONCE
            # conditioned on (M-1)/M bidirectional surrounding text context (stopwords cancel automatically!).
            part_ids = torch.randint(0, n_draws, (N_t, L), device=device)
            lp_cond = torch.zeros((B * C,), device=device, dtype=torch.float32)
            for p in range(n_draws):
                m_all = (part_ids == p) & text_mask
                if not m_all.any():
                    continue
                for s in range(0, flat_t_idx.numel(), chunk):
                    ti = flat_t_idx[s : s + chunk]
                    mi = flat_m_idx[s : s + chunk]
                    mv = None if all_valid else media_valid[mi]
                    lp_cond[s : s + chunk] += self.text_gen.mdlm_masked_log_probs(
                        text_ids[ti], text_mask[ti], m_all[ti], media_mem=media_mem[mi], media_valid=mv
                    ).sum(dim=1)
            lp_cond = lp_cond.reshape(B, C)
            if self.cfg.pmi_prior_mode == "batch_lme" and block_g >= 2:
                G = block_g
                blk = lp_cond.double().reshape(B // G, G, G)
                eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :]
                prior_col = torch.logsumexp(blk.masked_fill(eye, -float("inf")), dim=1) - math.log(G - 1)
                raw_pmi = (blk - prior_col[:, None, :]).reshape(B, C).to(lp_cond.dtype)
            else:
                lp_u_all = self.text_gen.mdlm_partition_log_probs(
                    text_ids, text_mask, media_mem=None, n_parts=n_draws, part_ids=part_ids
                ).sum(dim=1)
                raw_pmi = lp_cond - lp_u_all[pair_text_idx]
            return self._normalize_pmi(raw_pmi, lengths[pair_text_idx])

        ratios = torch.linspace(0.25, 1.0, steps=n_draws, device=device)
        mem_rep = media_mem.repeat_interleave(C, dim=0)
        mem_val_rep = media_valid.repeat_interleave(C, dim=0)
        acc = torch.zeros((B, C), device=device, dtype=torch.float32)
        for r in ratios:
            m = (torch.rand((N_t, L), device=device) < float(r)) & text_mask
            none_masked = ~m.any(dim=1)
            if none_masked.any():
                first_valid = text_mask.float().argmax(dim=1)
                m[none_masked, first_valid[none_masked]] = True
            lp_u = self.text_gen.mdlm_masked_log_probs(text_ids, text_mask, m, media_mem=None).sum(dim=1)
            n_m = m.sum(dim=1).float().clamp(min=1.0)
            est_u = (lengths / n_m) * lp_u
            lp_c = self.text_gen.mdlm_masked_log_probs(
                text_ids[flat_t_idx], text_mask[flat_t_idx], m[flat_t_idx], media_mem=mem_rep, media_valid=mem_val_rep
            ).sum(dim=1)
            est_c = ((lengths / n_m)[flat_t_idx] * lp_c).reshape(B, C)
            acc = acc + (est_c - est_u[pair_text_idx])
        raw_pmi = acc / n_draws
        return self._normalize_pmi(raw_pmi, lengths[pair_text_idx])

    def forward(
        self,
        patches: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        repr_weight_scale: float = 1.0,
        media_targets: torch.Tensor | None = None,
        text_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """One joint training step computing generative losses + all enabled PMI factorization losses."""
        cfg = self.cfg
        B, N, _ = patches.shape
        L = text_ids.size(1)
        device = patches.device
        ema_early: torch.Tensor | None = None
        if media_targets is None and cfg.online_ema_mode in ("let", "jem"):
            m_tgt, ema_early = self.extract_online_media_targets(patches, update_stats=self.training)
        else:
            m_tgt = patches if media_targets is None else media_targets
        losses: dict[str, torch.Tensor] = {}

        # 1. Encode full media & full text (also optionally masked view A_I for cross-modal grounding)
        run_repr = (repr_weight_scale > 0.0) and (
            cfg.w_i2t > 0 or cfg.w_t2i > 0 or cfg.w_i2i > 0 or cfg.w_vocab_pmi > 0 or cfg.w_inc_i2t > 0
        )
        r_m = float(torch.empty(()).uniform_(*cfg.media_mask_ratio_cm)) if cfg.media_mask_ratio_cm[1] > 0 else 0.0
        keep_ai = keep_mask(torch.ones((B, N), dtype=torch.bool, device=device), r_m) if r_m > 0 else None
        media_toks_cm, media_valid_cm = self._encode_media_tokens(patches, keep=keep_ai)
        text_toks = (
            self._encode_text_tokens(text_ids, text_mask)
            if (run_repr or cfg.w_gen_media > 0 or cfg.w_infonce > 0)
            else None
        )

        # 1b. Optional online anti-collapse regularizers (JEM InfoMax + structural cosine, or variance floor)
        loss_aux_reg = patches.new_zeros(())
        if cfg.w_var_reg > 0:
            ch_std = media_toks_cm.float().reshape(-1, cfg.enc_dim).std(dim=0, unbiased=False)
            l_var = F.relu(1.0 - ch_std).mean()
            losses["reg_var"] = l_var
            loss_aux_reg = loss_aux_reg + cfg.w_var_reg * l_var
        if cfg.online_ema_mode == "jem" and self.jem_head is not None:
            if cfg.w_jem_global > 0:
                l_jg, h_c, h_m = self.jem_head.global_entropy_loss(media_toks_cm)
                losses["jem_global"] = l_jg
                losses["jem_h_cond"] = h_c
                losses["jem_h_marg"] = h_m
                loss_aux_reg = loss_aux_reg + cfg.w_jem_global * l_jg
            if cfg.w_jem_struct > 0 and ema_early is not None and keep_ai is None:
                u_stu = F.normalize(media_toks_cm.float(), dim=-1)
                u_ear = F.normalize(ema_early.float().detach(), dim=-1)
                s_stu = torch.bmm(u_stu, u_stu.transpose(1, 2))
                s_ear = torch.bmm(u_ear, u_ear.transpose(1, 2))
                l_js = F.mse_loss(s_stu, s_ear)
                losses["jem_struct"] = l_js
                loss_aux_reg = loss_aux_reg + cfg.w_jem_struct * l_js

        # 2. Generative loss for G_T (Discrete AR/MDLM or Continuous LeT on frozen teacher z_T) with modality dropout
        loss_gen_text = patches.new_zeros(())
        if cfg.w_gen_text > 0:
            drop_img = torch.rand((B,), device=device) < cfg.cond_drop
            val_real = media_valid_cm & (~drop_img[:, None])

            if cfg.text_head_type == "let":
                assert text_targets is not None and cfg.text_mode == "ar"
                loss_gen_text = self.text_gen.ar_let_loss(
                    text_ids, text_mask, text_targets, media_mem=media_toks_cm, media_valid=val_real
                )
            elif cfg.text_mode == "ar":
                logits_t = self.text_gen.forward_logits(text_ids, text_mask, media_mem=media_toks_cm, media_valid=val_real)
                ce = F.cross_entropy(
                    logits_t.reshape(-1, cfg.vocab_size),
                    text_ids.reshape(-1),
                    reduction="none",
                    label_smoothing=cfg.text_label_smoothing,
                )
                ce = ce.reshape(B, L) * text_mask.float()
                loss_gen_text = ce.sum() / text_mask.float().sum().clamp(min=1.0)
            else:
                u = torch.rand((B, 1), device=device).clamp(0.15, 1.0)
                m_t = (torch.rand((B, L), device=device) < u) & text_mask
                none_m = ~m_t.any(dim=1)
                if none_m.any():
                    first_v = text_mask.float().argmax(dim=1)
                    m_t[none_m, first_v[none_m]] = True
                corrupted = torch.where(m_t, torch.full_like(text_ids, cfg.mask_token_id), text_ids)
                logits_t = self.text_gen.forward_logits(corrupted, text_mask, media_mem=media_toks_cm, media_valid=val_real)
                ce = F.cross_entropy(
                    logits_t.reshape(-1, cfg.vocab_size),
                    text_ids.reshape(-1),
                    reduction="none",
                    label_smoothing=cfg.text_label_smoothing,
                )
                ce = ce.reshape(B, L) * m_t.float()
                loss_gen_text = ce.sum() / m_t.float().sum().clamp(min=1.0)
        losses["gen_text"] = loss_gen_text

        # 3. Generative loss for G_I (Continuous MAR: FlowHead or LeT mixture) with RePR views + optional text cond
        loss_gen_media = patches.new_zeros(())
        need_mar = (cfg.w_gen_media > 0) or (run_repr and (cfg.w_t2i > 0 or cfg.w_i2i > 0))
        keep_a = keep_b = keep_ab = target_p = None
        enc_b_vis = val_b = enc_b_full = dec_ab = None
        if need_mar:
            keep_a, keep_b, keep_ab, target_p = sample_repr_masks(
                B, N, min_mask_a=0.5, min_mask_b=cfg.mar_mask_b_min, device=device, static_counts=cfg.static_mar_masks
            )
            enc_b_vis, val_b = self._encode_media_tokens(patches, keep=keep_b)
            enc_b_full = self._scatter_visible(enc_b_vis, keep_b, N)

        loss_pixel_recon = patches.new_zeros(())
        if cfg.w_gen_media > 0:
            # Train MAR on BOTH (a) unimodal AB -> masked patches and (b) (B or empty, text) -> masked patches
            enc_ab_vis, _ = self._encode_media_tokens(patches, keep=keep_ab)
            enc_ab_full = self._scatter_visible(enc_ab_vis, keep_ab, N)
            dec_ab = self.media_gen.decode_slots(enc_ab_full, keep_ab, text_mem=None)
            loss_mar_uni = self.media_gen.mar_loss(m_tgt, dec_ab, ~keep_ab)

            if cfg.w_pixel_recon > 0 and self.media_gen.pixel_recon_head is not None:
                pred_pix = self.media_gen.pixel_recon_head(dec_ab[~keep_ab])
                loss_pixel_recon = F.mse_loss(pred_pix.float(), patches[~keep_ab].float())
                losses["pixel_recon"] = loss_pixel_recon

            if cfg.media_unimodal_only:
                loss_gen_media = loss_mar_uni
            else:
                drop_txt = torch.rand((B,), device=device) < cfg.cond_drop
                txt_valid_drop = text_mask & (~drop_txt[:, None])
                if cfg.t2i_full_mask:
                    # 100% masked Text->Image: 0 visible patches -> text must explain the whole image latent!
                    zero_enc = enc_b_full.new_zeros((B, N, cfg.enc_dim))
                    empty_keep = torch.zeros((B, N), dtype=torch.bool, device=device)
                    dec_bt = self.media_gen.decode_slots(zero_enc, empty_keep, text_mem=text_toks, text_valid=txt_valid_drop)
                    loss_mar_cond = self.media_gen.mar_loss(m_tgt, dec_bt, ~empty_keep)
                else:
                    dec_bt = self.media_gen.decode_slots(enc_b_full, keep_b, text_mem=text_toks, text_valid=txt_valid_drop)
                    loss_mar_cond = self.media_gen.mar_loss(m_tgt, dec_bt, ~keep_b)

                loss_gen_media = 0.5 * (loss_mar_uni + loss_mar_cond)
        losses["gen_media"] = loss_gen_media

        # 4. Representation PMI Factorization (or matched InfoNCE control) Losses
        run_infonce = cfg.w_infonce > 0
        if not run_repr and not run_infonce:
            zero = patches.new_zeros(())
            losses["repr_vocab_pmi"] = zero
            losses["repr_i2t"] = zero
            losses["repr_inc_i2t"] = zero
            losses["repr_t2i"] = zero
            losses["repr_i2i"] = zero
            losses["infonce"] = zero
            losses["total"] = (
                cfg.w_gen_text * loss_gen_text
                + cfg.w_gen_media * loss_gen_media
                + cfg.w_pixel_recon * loss_pixel_recon
                + loss_aux_reg
            )
            return losses

        assert text_toks is not None
        m_feat = media_toks_cm.detach() if cfg.detach_enc_for_repr else media_toks_cm
        t_feat = text_toks.detach() if cfg.detach_enc_for_repr else text_toks
        r_i = self.repr_media_cm(masked_mean_pool(m_feat, media_valid_cm))  # (B, d)
        if cfg.causal_text_enc:
            last_idx = (text_mask.sum(dim=1) - 1).clamp(min=0)
            r_t = self.repr_text_cm(t_feat[torch.arange(B, device=device), last_idx])
        else:
            r_t = self.repr_text_cm(masked_mean_pool(t_feat, text_mask))  # (B, d)
        if cfg.repr_cosine:
            r_i_sc = F.normalize(r_i, dim=-1) * self.log_repr_scale.exp().clamp(0.5, 100.0).sqrt()
            r_t_sc = F.normalize(r_t, dim=-1) * self.log_repr_scale.exp().clamp(0.5, 100.0).sqrt()
        else:
            r_i_sc, r_t_sc = r_i, r_t

        loss_infonce = patches.new_zeros(())
        if run_infonce:
            zm_n = F.normalize(r_i, dim=-1)
            zt_n = F.normalize(r_t, dim=-1)
            if self.energy_head is not None:
                with torch.autocast(device_type=patches.device.type, enabled=False):
                    logits_nce = self.energy_head.score_matrix(zm_n.float(), zt_n.float())
            else:
                sc_nce = self.log_repr_scale.exp().clamp(0.5, 100.0)
                logits_nce = sc_nce * (zm_n.float() @ zt_n.float().T)
            labels_nce = torch.arange(B, device=device)
            loss_infonce = 0.5 * (
                F.cross_entropy(logits_nce, labels_nce) + F.cross_entropy(logits_nce.T, labels_nce)
            )
        losses["infonce"] = loss_infonce

        if not run_repr:
            zero = patches.new_zeros(())
            losses["repr_vocab_pmi"] = zero
            losses["repr_i2t"] = zero
            losses["repr_inc_i2t"] = zero
            losses["repr_t2i"] = zero
            losses["repr_i2i"] = zero
            losses["total"] = (
                cfg.w_gen_text * loss_gen_text
                + cfg.w_gen_media * loss_gen_media
                + cfg.w_pixel_recon * loss_pixel_recon
                + loss_aux_reg
                + cfg.w_infonce * loss_infonce
            )
            return losses

        # 4a-vocab. Orthogonal KL-weighted In-Batch Content VocabPMI (strictly matched pairs, works on boilerplate + large V!)
        loss_vocab_pmi = patches.new_zeros(())
        if cfg.w_vocab_pmi > 0 or cfg.repr_loss_type == "vocab_pmi":
            with torch.no_grad():
                if cfg.text_mode == "ar":
                    lc_all = F.log_softmax(
                        self.text_gen.forward_logits(
                            text_ids, text_mask, media_mem=media_toks_cm.detach(), media_valid=media_valid_cm
                        ).float(),
                        dim=-1,
                    )
                    lu_all = F.log_softmax(
                        self.text_gen.forward_logits(text_ids, text_mask, media_mem=None).float(),
                        dim=-1,
                    )
                else:
                    all_m = torch.where(text_mask, torch.full_like(text_ids, cfg.mask_token_id), text_ids)
                    lc_all = F.log_softmax(
                        self.text_gen.forward_logits(
                            all_m, text_mask, media_mem=media_toks_cm.detach(), media_valid=media_valid_cm
                        ).float(),
                        dim=-1,
                    )
                    lu_all = F.log_softmax(
                        self.text_gen.forward_logits(all_m, text_mask, media_mem=None).float(),
                        dim=-1,
                    )
                # Automatic content-position weighting via KL(P(v|t_<k, I) || P(v|t_<k)):
                # Boilerplate/stopword positions have KL ~ 0; image-grounded content positions have KL >> 0!
                p_c = lc_all.exp()
                kl_pos = (p_c * (lc_all - lu_all)).sum(dim=-1) * text_mask.float()  # (B, L)
                w_pos = kl_pos / kl_pos.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, L)
                # Candidate vocab = unique valid tokens actually observed in this batch (no wasted unused tokens!)
                batch_toks = torch.unique(text_ids[text_mask])
                cand_v = batch_toks[batch_toks >= 3]
                if cand_v.numel() > 256:
                    # Keep top-256 highest-variance/max-PMI in-batch tokens
                    pmi_cand_tmp = (w_pos[:, :, None] * (lc_all[:, :, cand_v] - lu_all[:, :, cand_v])).sum(dim=1)
                    keep_top = pmi_cand_tmp.max(dim=0).values.topk(256).indices
                    cand_v = cand_v[keep_top]
                pmi_v = (w_pos[:, :, None] * (lc_all[:, :, cand_v] - lu_all[:, :, cand_v])).sum(dim=1)  # (B, V_b)
            if cand_v.numel() >= 2:
                v_ids = cand_v[:, None]
                v_mask = torch.ones_like(v_ids, dtype=torch.bool)
                r_t_v = self.encode_text(v_ids, v_mask)
                if cfg.repr_cosine:
                    r_t_v = F.normalize(r_t_v, dim=-1) * self.log_repr_scale.exp().clamp(0.5, 50.0).sqrt()
                pred_v = r_i_sc @ r_t_v.T  # (B, V_b)
                q_v = F.softmax(pmi_v / cfg.kl_temp, dim=-1)
                kl_v = -(q_v * (F.log_softmax(pred_v, dim=-1) - F.log_softmax(pmi_v / cfg.kl_temp, dim=-1))).sum(-1).mean()
                loss_vocab_pmi = F.mse_loss(pred_v, pmi_v.clamp(min=cfg.pmi_floor)) + kl_v
                losses["vocab_pmi_max"] = pmi_v.max(dim=1).values.mean().detach()
        losses["repr_vocab_pmi"] = loss_vocab_pmi

        # If legacy repr_loss_type=="vocab_pmi" with w_vocab_pmi==0, route through loss_i2t for backwards compat
        row_perm = None
        dec_b0_ord = None
        if cfg.repr_loss_type == "vocab_pmi":
            loss_i2t = loss_vocab_pmi if cfg.w_i2t > 0 else patches.new_zeros(())
            losses["repr_i2t"] = loss_i2t
            loss_t2i = patches.new_zeros(())
            losses["repr_t2i"] = loss_t2i
            loss_inc_i2t = patches.new_zeros(())
            losses["repr_inc_i2t"] = loss_inc_i2t
            pair_idx, block_g = None, 0
        else:
            pair_idx, block_g = self._build_pair_indices(B, device)
            row_perm = None
            dec_b0_ord = None
            batch_lme_rand_start = 0
            if block_g >= 2:
                G = block_g
                use_hard = repr_weight_scale >= cfg.block_mining_min_ramp
                if cfg.block_mining == "hybrid_nn_unbiased" and use_hard:
                    row_perm, batch_lme_rand_start = self._build_unbiased_hybrid_block_perm(r_i, r_t, G)
                elif cfg.block_mining == "hybrid_nn" and use_hard:
                    row_perm = self._build_hybrid_block_perm(r_i, r_t, G)
                else:
                    row_perm = torch.randperm(B, device=device)
                blocks = row_perm.reshape(B // G, G)
                r_i_ord = r_i_sc[row_perm]
                pair_idx = blocks.repeat_interleave(G, dim=0)
                if self.energy_head is not None:
                    with torch.autocast(device_type=patches.device.type, enabled=False):
                        zm_ord_n = F.normalize(r_i[row_perm].float(), dim=-1)
                        zt_all_n = F.normalize(r_t.float(), dim=-1)
                        zm_rep = zm_ord_n[:, None, :].expand(B, G, -1).reshape(B * G, -1)
                        zt_rep = zt_all_n[pair_idx].reshape(B * G, -1)
                        pred_cm = self.energy_head.score_pairs(zm_rep, zt_rep).reshape(B, G)
                else:
                    pred_cm = torch.einsum("bd,bcd->bc", r_i_ord, r_t_sc[pair_idx])
                media_toks_ord = media_toks_cm.detach()[row_perm]
                media_valid_ord = media_valid_cm[row_perm]
                if need_mar:
                    enc_b_ord = enc_b_full.detach()[row_perm]
                    keep_b_ord = keep_b[row_perm]
                    m_tgt_ord = m_tgt[row_perm]
                    target_p_ord = target_p[row_perm]
            else:
                r_i_ord = r_i_sc
                if self.energy_head is not None:
                    with torch.autocast(device_type=patches.device.type, enabled=False):
                        C_p = pair_idx.size(1)
                        zm_n = F.normalize(r_i.float(), dim=-1)[:, None, :].expand(B, C_p, -1).reshape(B * C_p, -1)
                        zt_n = F.normalize(r_t.float(), dim=-1)[pair_idx].reshape(B * C_p, -1)
                        pred_cm = self.energy_head.score_pairs(zm_n, zt_n).reshape(B, C_p)
                else:
                    pred_cm = torch.einsum("bd,bcd->bc", r_i_sc, r_t_sc[pair_idx])
                media_toks_ord = media_toks_cm.detach()
                media_valid_ord = media_valid_cm
                if need_mar:
                    enc_b_ord = enc_b_full.detach()
                    keep_b_ord = keep_b
                    m_tgt_ord = m_tgt
                    target_p_ord = target_p
            C = pair_idx.size(1)

            # 4a. I -> T full-caption PMI regression / KL distillation
            loss_i2t = patches.new_zeros(())
            pmi_i2t_ref: torch.Tensor | None = None
            if cfg.w_i2t > 0 and cfg.pmi_sparse_cosine_fix:
                loss_i2t, sp_stats = self._sparse_cosine_fix_pmi_loss(
                    r_i, r_t, media_toks_cm.detach(), media_valid_cm, text_ids, text_mask, repr_weight_scale
                )
                losses["repr_scale"] = self.log_repr_scale.exp().detach()
                losses.update(sp_stats)
            elif cfg.w_i2t > 0:
                pmi_i2t = self._estimate_i2t_pmi_pairs(
                    media_toks_ord,
                    media_valid_ord,
                    text_ids,
                    text_mask,
                    pair_idx,
                    block_g=block_g,
                    text_targets=text_targets,
                    media_mem_matched=media_toks_cm.detach(),
                    media_valid_matched=media_valid_cm,
                    batch_lme_rand_start=batch_lme_rand_start,
                )
                pmi_i2t_ref = pmi_i2t
                loss_i2t = self._cm_repr_loss(pred_cm, pmi_i2t, block_g)
                losses["repr_scale"] = (
                    self.energy_head.log_score_scale.exp().detach()
                    if self.energy_head is not None
                    else self.log_repr_scale.exp().detach()
                )
                if block_g >= 2:
                    diag = torch.diagonal(pmi_i2t.reshape(B // block_g, block_g, block_g), dim1=1, dim2=2)
                    losses["pmi_i2t_pos"] = diag.mean().detach()
                    losses["pmi_i2t_neg"] = pmi_i2t.mean().detach()
                else:
                    losses["pmi_i2t_pos"] = pmi_i2t[:, 0].mean().detach()
                    if C > 1:
                        losses["pmi_i2t_neg"] = pmi_i2t[:, 1:].mean().detach()
            losses["repr_i2t"] = loss_i2t

            # 4a-inc. RePR Causal Incremental Cross-Modal: <R_I(A_I), R_T(t_<=k) - R_T(t_<k)> ~= PMI(A_I, t_k | t_<k)
            loss_inc_i2t = patches.new_zeros(())
            if cfg.w_inc_i2t > 0:
                assert cfg.causal_text_enc and cfg.text_mode == "ar", "w_inc_i2t requires causal_text_enc=True, text_mode='ar'"
                with torch.no_grad():
                    lp_u_tok = self.text_gen.ar_log_probs(text_ids, text_mask, media_mem=None)  # (B, L)
                    flat_t = pair_idx.reshape(-1)
                    mem_rep = media_toks_ord.repeat_interleave(C, dim=0)
                    val_rep = media_valid_ord.repeat_interleave(C, dim=0)
                    lp_c_tok = self.text_gen.ar_log_probs(
                        text_ids[flat_t], text_mask[flat_t], media_mem=mem_rep, media_valid=val_rep
                    ).reshape(B, C, L)
                    pmi_tok = (lp_c_tok - lp_u_tok[pair_idx]).clamp(min=cfg.pmi_floor)  # (B, C, L)
                r_t_prefix = self.repr_text_cm(t_feat)  # (B, L, d) — R_T(t_<=k)
                r_t_prev = torch.cat([torch.zeros_like(r_t_prefix[:, :1]), r_t_prefix[:, :-1]], dim=1)
                delta_rt = r_t_prefix - r_t_prev  # (B, L, d): exact telescoping increments!
                # Dot product (B, C, L)
                pred_tok = torch.einsum("bd,bcld->bcl", r_i_ord, delta_rt[pair_idx])
                m_tok = text_mask[pair_idx].float()
                loss_inc_i2t = ((pred_tok - pmi_tok).pow(2) * m_tok).sum() / m_tok.sum().clamp(min=1.0)
            losses["repr_inc_i2t"] = loss_inc_i2t

            # 4b. T -> I PMI regression / KL (FlowHead, LeT directional mixture, or JEM categorical CE)
            loss_t2i = patches.new_zeros(())
            if cfg.w_t2i > 0:
                with torch.no_grad():
                    txt_d = text_toks.detach()
                    use_let_t2i = cfg.media_head_type == "let"
                    use_jem_t2i = cfg.media_head_type == "jem"
                    use_exact_t2i = use_let_t2i or use_jem_t2i
                    use_t2i_lme = use_exact_t2i and (cfg.pmi_prior_mode == "batch_lme") and (block_g >= 2)
                    flat_t = pair_idx.reshape(-1)
                    flat_m = torch.arange(B, device=device).repeat_interleave(C)
                    chunk = max(1, cfg.pmi_eval_chunk)
                    tgt_dim = self.media_gen.target_dim

                    if cfg.t2i_full_mask and use_exact_t2i:
                        # 16x FAST PATH: at 100% mask (0 visible patches), decode_slots depends ONLY on text!
                        zero_enc = enc_b_ord.new_zeros((B, N, cfg.enc_dim))
                        empty_keep = torch.zeros((B, N), dtype=torch.bool, device=device)
                        dec_t_all = self.media_gen.decode_slots(zero_enc, empty_keep, text_mem=txt_d, text_valid=text_mask)
                        p_rep = max(1, min(cfg.mar_p_repeat, N))
                        p_idx = torch.rand((B, N), device=device).argsort(dim=1)[:, :p_rep]  # (B, P_rep)
                        b_ar = torch.arange(B, device=device)[:, None]
                        p_tgt = m_tgt_ord[b_ar, p_idx]  # (B, P_rep, D_tgt or K)
                        scale_m = (
                            torch.ones((B,), device=device)
                            if cfg.t2i_pmi_scale_mode == "match_i2t"
                            else (
                                torch.full((B,), math.sqrt(float(N)), device=device)
                                if cfg.t2i_pmi_scale_mode == "sqrt_n_masked"
                                else torch.full((B,), float(N), device=device)
                            )
                        )
                        if use_let_t2i:
                            assert self.media_gen.let_head is not None
                            tk_p = self.media_gen.let_head.precompute_target_kernel(p_tgt)
                            lp_cols = [
                                self.media_gen.let_head.log_prob(
                                    None, dec_t_all[pair_idx[:, c_idx]][b_ar, p_idx], target_kernel=tk_p
                                )
                                for c_idx in range(C)
                            ]
                        else:
                            assert self.media_gen.jem_head is not None
                            lp_cols = [
                                self.media_gen.jem_head.expected_log_prob(
                                    p_tgt, dec_t_all[pair_idx[:, c_idx]][b_ar, p_idx]
                                )
                                for c_idx in range(C)
                            ]
                        lp_c_p = torch.stack(lp_cols, dim=1)  # (B, C, P_rep)
                        if use_t2i_lme:
                            G = block_g
                            blk_p = lp_c_p.double().reshape(B // G, G, G, p_rep)
                            eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :, None]
                            prior_row_p = (
                                torch.logsumexp(blk_p.masked_fill(eye, -float("inf")), dim=2, keepdim=True)
                                - math.log(G - 1)
                            )
                            pmi_p_all = (blk_p - prior_row_p).reshape(B, C, p_rep).to(lp_c_p.dtype)
                        else:
                            dec_0_1 = self.media_gen.decode_slots(zero_enc[:1], empty_keep[:1], text_mem=None).expand(B, -1, -1)
                            c0_p = dec_0_1[b_ar, p_idx]
                            if use_let_t2i:
                                assert self.media_gen.let_head is not None
                                lp_0_p = self.media_gen.let_head.log_prob(None, c0_p, target_kernel=tk_p)
                            else:
                                assert self.media_gen.jem_head is not None
                                lp_0_p = self.media_gen.jem_head.expected_log_prob(p_tgt, c0_p)
                            pmi_p_all = lp_c_p - lp_0_p[:, None, :]
                        pmi_t2i = pmi_p_all.mean(dim=-1) * scale_m[:, None]  # (B, C)
                    else:
                        dec_b0 = None if use_t2i_lme else self.media_gen.decode_slots(enc_b_ord, keep_b_ord, text_mem=None)
                        dec_b0_ord = dec_b0
                        # Pick which masked patches to integrate over: all ~keep_b, pRepeat subset, or single target_p
                        if cfg.mar_pmi_all_masked and not use_exact_t2i:
                            dec_chunks = []
                            for s in range(0, flat_t.numel(), chunk):
                                mi, ti = flat_m[s : s + chunk], flat_t[s : s + chunk]
                                dec_chunks.append(
                                    self.media_gen.decode_slots(
                                        enc_b_ord[mi], keep_b_ord[mi], text_mem=txt_d[ti], text_valid=text_mask[ti]
                                    )
                                )
                            dec_bt_pairs = torch.cat(dec_chunks, dim=0).reshape(B, C, N, -1)
                            t_mc = sample_logit_normal_t(
                                (B * N, cfg.mar_n_mc), mu=cfg.mar_t_mu, sigma=cfg.mar_t_sigma, device=device
                            )
                            eps_mc = torch.randn((B * N, cfg.mar_n_mc, tgt_dim), device=device, dtype=m_tgt.dtype)
                            pmi_cols = []
                            masked_w = (~keep_b_ord).float()
                            for c_idx in range(C):
                                pmi_p = self.media_gen.estimate_pmi(
                                    m_tgt_ord, dec_bt_pairs[:, c_idx], dec_b0, n_mc=cfg.mar_n_mc, shared_t_eps=(t_mc, eps_mc)
                                )
                                pmi_cols.append((pmi_p * masked_w).sum(dim=1))
                            pmi_t2i = torch.stack(pmi_cols, dim=1)
                        else:
                            # Sample P_rep distinct masked patches per item (RePR pRepeat — scales cleanly to 196 patches!)
                            masked_counts = (~keep_b_ord).sum(dim=1)
                            p_rep = max(1, min(cfg.mar_p_repeat, int(masked_counts.min().item())))
                            if p_rep == 1:
                                p_idx = target_p_ord[:, None]  # (B, 1)
                            else:
                                noise_p = torch.rand((B, N), device=device).masked_fill(keep_b_ord, 2.0)
                                p_idx = noise_p.argsort(dim=1)[:, :p_rep]  # (B, P_rep)
                            b_ar = torch.arange(B, device=device)[:, None]
                            p_tgt = m_tgt_ord[b_ar, p_idx]  # (B, P_rep, D_tgt or K)

                            # Gather ONLY the P_rep decoder slots per chunk so VRAM never stores (B*C, 196, D)!
                            c1_chunks = []
                            for s in range(0, flat_t.numel(), chunk):
                                mi, ti = flat_m[s : s + chunk], flat_t[s : s + chunk]
                                dec_c = self.media_gen.decode_slots(
                                    enc_b_ord[mi], keep_b_ord[mi], text_mem=txt_d[ti], text_valid=text_mask[ti]
                                )  # (chunk, N, D_dec)
                                sub_idx = p_idx[mi]  # (chunk, P_rep)
                                c1_chunks.append(dec_c[torch.arange(mi.size(0), device=device)[:, None], sub_idx])
                            c1_p = torch.cat(c1_chunks, dim=0).reshape(B, C, p_rep, -1)  # (B, C, P_rep, D_dec)

                            n_masked_f = masked_counts.float()
                            scale_m = n_masked_f.sqrt() if cfg.t2i_pmi_scale_mode == "sqrt_n_masked" else n_masked_f
                            if use_exact_t2i:
                                if use_let_t2i:
                                    assert self.media_gen.let_head is not None
                                    tk_p = self.media_gen.let_head.precompute_target_kernel(p_tgt)  # (B, P_rep, K)
                                    lp_cols = [
                                        self.media_gen.let_head.log_prob(None, c1_p[:, c_idx], target_kernel=tk_p)
                                        for c_idx in range(C)
                                    ]
                                else:
                                    assert self.media_gen.jem_head is not None
                                    lp_cols = [
                                        self.media_gen.jem_head.expected_log_prob(p_tgt, c1_p[:, c_idx])
                                        for c_idx in range(C)
                                    ]
                                lp_c_p = torch.stack(lp_cols, dim=1)  # (B, C, P_rep)
                                if use_t2i_lme:
                                    # Exact per-patch leave-one-out batch_lme over the G-1 mismatched texts (dim=2 = cols)
                                    G = block_g
                                    blk_p = lp_c_p.double().reshape(B // G, G, G, p_rep)
                                    eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :, None]
                                    prior_row_p = (
                                        torch.logsumexp(blk_p.masked_fill(eye, -float("inf")), dim=2, keepdim=True)
                                        - math.log(G - 1)
                                    )
                                    pmi_p_all = (blk_p - prior_row_p).reshape(B, C, p_rep).to(lp_c_p.dtype)
                                else:
                                    assert dec_b0 is not None
                                    c0_p = dec_b0[b_ar, p_idx]
                                    if use_let_t2i:
                                        assert self.media_gen.let_head is not None
                                        lp_0_p = self.media_gen.let_head.log_prob(None, c0_p, target_kernel=tk_p)
                                    else:
                                        assert self.media_gen.jem_head is not None
                                        lp_0_p = self.media_gen.jem_head.expected_log_prob(p_tgt, c0_p)
                                    pmi_p_all = lp_c_p - lp_0_p[:, None, :]
                                pmi_t2i = pmi_p_all.mean(dim=-1) * scale_m[:, None]  # (B, C)
                            else:
                                assert dec_b0 is not None
                                c0_p = dec_b0[b_ar, p_idx]  # (B, P_rep, D_dec)
                                t_mc = sample_logit_normal_t(
                                    (B * p_rep, cfg.mar_n_mc), mu=cfg.mar_t_mu, sigma=cfg.mar_t_sigma, device=device
                                )
                                eps_mc = torch.randn((B * p_rep, cfg.mar_n_mc, tgt_dim), device=device, dtype=m_tgt.dtype)
                                pmi_cols = []
                                for c_idx in range(C):
                                    pmi_p = self.media_gen.estimate_pmi(
                                        p_tgt, c1_p[:, c_idx], c0_p, n_mc=cfg.mar_n_mc, shared_t_eps=(t_mc, eps_mc)
                                    )  # (B, P_rep)
                                    pmi_cols.append(pmi_p.mean(dim=-1) * scale_m)
                                pmi_t2i = torch.stack(pmi_cols, dim=1)  # (B, C)
                    # Align T->I PMI std to I->T PMI std when requested so SymKL(tau_kl) & anchor MSE never spike!
                    if cfg.t2i_pmi_scale_mode == "match_i2t" and pmi_i2t_ref is not None:
                        std_i2t = pmi_i2t_ref.float().std().clamp(min=0.1)
                        std_t2i = pmi_t2i.float().std().clamp(min=1e-4)
                        pmi_t2i = (pmi_t2i.float() * (std_i2t / std_t2i).clamp(0.05, 20.0)).to(pmi_t2i.dtype)
                gamma = self.log_t2i_scale.exp().clamp(0.01, 100.0)
                loss_t2i = self._cm_repr_loss(gamma * pred_cm, pmi_t2i, block_g)
                if block_g >= 2:
                    diag_t = torch.diagonal(pmi_t2i.reshape(B // block_g, block_g, block_g), dim1=1, dim2=2)
                    losses["pmi_t2i_pos"] = diag_t.mean().detach()
                    losses["pmi_t2i_neg"] = pmi_t2i.mean().detach()
                else:
                    losses["pmi_t2i_pos"] = pmi_t2i[:, 0].mean().detach()
                    if C > 1:
                        losses["pmi_t2i_neg"] = pmi_t2i[:, 1:].mean().detach()
            losses["repr_t2i"] = loss_t2i

        # 4c. I <-> I Unimodal RePR incremental PMI regression (reusing dec_ab, dec_b0, and enc_b_vis!)
        loss_i2i = patches.new_zeros(())
        if cfg.w_i2i > 0:
            with torch.no_grad():
                if dec_ab is not None:
                    dec_ab_d = dec_ab.detach()
                else:
                    enc_ab_vis_d, _ = self._encode_media_tokens(patches, keep=keep_ab)
                    enc_ab_full_d = self._scatter_visible(enc_ab_vis_d, keep_ab, N)
                    dec_ab_d = self.media_gen.decode_slots(enc_ab_full_d, keep_ab, text_mem=None)
                if dec_b0_ord is not None:
                    if row_perm is not None:
                        inv_perm = torch.empty_like(row_perm)
                        inv_perm[row_perm] = torch.arange(B, device=device)
                        dec_b_d = dec_b0_ord[inv_perm]
                    else:
                        dec_b_d = dec_b0_ord
                else:
                    dec_b_d = self.media_gen.decode_slots(enc_b_full.detach(), keep_b, text_mem=None)
                b_ar = torch.arange(B, device=device)
                pmi_i2i = self.media_gen.estimate_pmi(
                    m_tgt[b_ar, target_p],
                    dec_ab_d[b_ar, target_p],
                    dec_b_d[b_ar, target_p],
                    n_mc=cfg.mar_n_mc,
                )  # (B,)
            keep_bp = keep_b.clone()
            keep_bp[torch.arange(B, device=device), target_p] = True
            tok_a, val_a = self._encode_media_tokens(patches, keep=keep_a)
            tok_b = enc_b_vis
            tok_bp, val_bp = self._encode_media_tokens(patches, keep=keep_bp, inc_idx=target_p)
            if cfg.detach_enc_for_repr:
                tok_a, tok_b, tok_bp = tok_a.detach(), tok_b.detach(), tok_bp.detach()
            ra = self.repr_media_uni_a(masked_mean_pool(tok_a, val_a))
            rb = self.repr_media_uni_b(masked_mean_pool(tok_b, val_b))
            rbp = self.repr_media_uni_b(masked_mean_pool(tok_bp, val_bp))
            pred_i2i = (ra * (rbp - rb)).sum(dim=-1)
            loss_i2i = F.mse_loss(pred_i2i, pmi_i2i)
            losses["pmi_i2i_mean"] = pmi_i2i.mean().detach()
        losses["repr_i2i"] = loss_i2i

        loss_eqm = patches.new_zeros(())
        if self.energy_head is not None and cfg.w_eqm > 0:
            use_pmi_mw = (
                cfg.eqm_pmi_multiwell
                and pmi_i2t_ref is not None
                and block_g >= 2
                and row_perm is not None
                and repr_weight_scale >= cfg.eqm_pmi_min_ramp
            )
            if use_pmi_mw:
                G = block_g
                n_blk = B // G
                d_r = r_i.size(-1)
                n_draws_mw = 2
                blocks = row_perm.reshape(n_blk, G)
                pmi_blk = pmi_i2t_ref.detach().float().reshape(n_blk, G, G)
                r_i_blk = r_i[blocks]  # (n_blk, G, d)
                r_t_blk = r_t[blocks]  # (n_blk, G, d)
                diag_ref = torch.arange(G, device=device)[None, :, None].expand(n_blk, G, n_draws_mw)

                # T->I multi-well: sample target images from Bayes PMI posterior P(I | T_j) ~ softmax_i(PMI[i, j] / tau)
                probs_i = F.softmax(pmi_blk.transpose(1, 2) / cfg.eqm_pmi_temp, dim=-1)  # (n_blk, G_t, G_i)
                idx_i = torch.multinomial(probs_i.reshape(B, G), num_samples=n_draws_mw, replacement=True).reshape(
                    n_blk, G, n_draws_mw
                )
                offdiag_t2i = (idx_i != diag_ref).float().mean().detach()
                flat_idx_i = idx_i.reshape(n_blk, G * n_draws_mw).unsqueeze(-1).expand(-1, -1, d_r)
                zx_t2i = torch.gather(r_i_blk, 1, flat_idx_i).reshape(B * n_draws_mw, d_r)
                zq_t2i = r_t_blk.unsqueeze(2).expand(n_blk, G, n_draws_mw, d_r).reshape(B * n_draws_mw, d_r)
                lx = self.energy_head.eqm_loss(
                    zx_t2i, zq_t2i, n_draws=1, detach_target=True, detach_cond=cfg.eqm_detach_cond
                )

                if cfg.eqm_symmetric:
                    # I->T multi-well: sample target texts from Bayes PMI posterior P(T | I_i) ~ softmax_j(PMI[i, j] / tau)
                    probs_t = F.softmax(pmi_blk / cfg.eqm_pmi_temp, dim=-1)  # (n_blk, G_i, G_t)
                    idx_j = torch.multinomial(probs_t.reshape(B, G), num_samples=n_draws_mw, replacement=True).reshape(
                        n_blk, G, n_draws_mw
                    )
                    offdiag_i2t = (idx_j != diag_ref).float().mean().detach()
                    flat_idx_j = idx_j.reshape(n_blk, G * n_draws_mw).unsqueeze(-1).expand(-1, -1, d_r)
                    zq_i2t = torch.gather(r_t_blk, 1, flat_idx_j).reshape(B * n_draws_mw, d_r)
                    zx_i2t = r_i_blk.unsqueeze(2).expand(n_blk, G, n_draws_mw, d_r).reshape(B * n_draws_mw, d_r)
                    lq = self.energy_head.eqm_loss_q(
                        zx_i2t, zq_i2t, n_draws=1, detach_target=True, detach_cond=cfg.eqm_detach_cond
                    )
                    loss_eqm = 0.5 * (lx + lq)
                    losses["eqm_pmi_offdiag_mass"] = 0.5 * (offdiag_t2i + offdiag_i2t)
                else:
                    loss_eqm = lx
                    losses["eqm_pmi_offdiag_mass"] = offdiag_t2i
            elif cfg.eqm_symmetric:
                loss_eqm = self.energy_head.eqm_loss_bidir(
                    r_i, r_t, n_draws=2, detach_target=True, detach_cond=cfg.eqm_detach_cond
                )
            else:
                loss_eqm = self.energy_head.eqm_loss(
                    r_i, r_t, n_draws=2, detach_target=True, detach_cond=cfg.eqm_detach_cond
                )
        losses["eqm"] = loss_eqm

        total = (
            cfg.w_gen_text * loss_gen_text
            + cfg.w_gen_media * loss_gen_media
            + cfg.w_pixel_recon * loss_pixel_recon
            + loss_aux_reg
            + cfg.w_infonce * loss_infonce
            + repr_weight_scale
            * (
                cfg.w_i2t * loss_i2t
                + cfg.w_t2i * loss_t2i
                + cfg.w_i2i * loss_i2i
                + cfg.w_eqm * loss_eqm
                + (cfg.w_vocab_pmi * loss_vocab_pmi if cfg.repr_loss_type != "vocab_pmi" else 0.0)
                + cfg.w_inc_i2t * loss_inc_i2t
            )
        )
        losses["total"] = total
        return losses

    @torch.no_grad()
    def fast_similarity(
        self, patches: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor, cosine: bool | None = None
    ) -> torch.Tensor:
        """O(P + Q) dual-encoder retrieval matrix (N_m, N_t)."""
        use_cos = self.cfg.repr_cosine if cosine is None else cosine
        r_i = self.encode_media(patches)
        r_t = self.encode_text(text_ids, text_mask)
        if use_cos:
            r_i = F.normalize(r_i, dim=-1)
            r_t = F.normalize(r_t, dim=-1)
            return self.log_repr_scale.exp().clamp(0.5, 50.0) * (r_i @ r_t.T)
        return r_i @ r_t.T

    @torch.no_grad()
    def slow_pmi_i2t(
        self, patches: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor, chunk: int = 32
    ) -> torch.Tensor:
        """Exact generative PMI matrix (N_m, N_t) from text generator G_T."""
        N_m = patches.size(0)
        N_t = text_ids.size(0)
        device = patches.device
        mem_all, val_all = self._encode_media_tokens(patches, keep=None)
        all_t_idx = torch.arange(N_t, device=device)
        rows = []
        for i in range(0, N_m, chunk):
            mem = mem_all[i : i + chunk]
            val = val_all[i : i + chunk]
            b = mem.size(0)
            pair_idx = all_t_idx[None, :].expand(b, N_t)
            rows.append(self._estimate_i2t_pmi_pairs(mem, val, text_ids, text_mask, pair_idx))
        return torch.cat(rows, dim=0)

    @torch.no_grad()
    def slow_pmi_t2i(
        self,
        patches: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        n_mc: int = 32,
        mask_ratio: float = 1.0,
        chunk: int = 16,
    ) -> torch.Tensor:
        """Generative MAR PMI matrix (N_m, N_t) from media generator G_I (averaged over masked patches)."""
        N_m, N, P = patches.shape
        N_t = text_ids.size(0)
        device = patches.device
        txt_all = self._encode_text_tokens(text_ids, text_mask)

        # At mask_ratio=1.0, B_I is empty so dec_b0 is identical for all media items and dec_bt depends only on text!
        if mask_ratio >= 1.0:
            zero_vis = torch.zeros((1, N, self.cfg.enc_dim), device=device, dtype=patches.dtype)
            empty_mask = torch.zeros((1, N), dtype=torch.bool, device=device)
            dec_0 = self.media_gen.decode_slots(zero_vis, empty_mask, text_mem=None)  # (1, N, D_dec)
            dec_t = self.media_gen.decode_slots(
                zero_vis.expand(N_t, -1, -1), empty_mask.expand(N_t, -1), text_mem=txt_all, text_valid=text_mask
            )  # (N_t, N, D_dec)
            out = torch.empty((N_m, N_t), device=device)
            for i in range(0, N_m, chunk):
                p_sub = patches[i : i + chunk]  # (b, N, P)
                b = p_sub.size(0)
                # Shared (t, eps) across all N_t captions for clean ranking
                t_mc = sample_logit_normal_t(
                    (b * N, n_mc), mu=self.cfg.mar_t_mu, sigma=self.cfg.mar_t_sigma, device=device
                )
                eps_mc = torch.randn((b * N, n_mc, P), device=device, dtype=p_sub.dtype)
                for j in range(N_t):
                    pmi_patch = self.media_gen.estimate_pmi(
                        p_sub,
                        dec_t[j : j + 1].expand(b, N, -1),
                        dec_0.expand(b, N, -1),
                        n_mc=n_mc,
                        shared_t_eps=(t_mc, eps_mc),
                    )  # (b, N)
                    out[i : i + chunk, j] = pmi_patch.mean(dim=-1)
            return out

        # Partial context B_I: keep (1 - mask_ratio) patches visible
        keep = keep_mask(torch.ones((N_m, N), dtype=torch.bool, device=device), mask_ratio)
        enc_vis, _ = self._encode_media_tokens(patches, keep=keep)
        enc_full = self._scatter_visible(enc_vis, keep, N)
        dec_0_all = self.media_gen.decode_slots(enc_full, keep, text_mem=None)
        out = torch.empty((N_m, N_t), device=device)
        for i in range(N_m):
            masked_pos = ~keep[i]
            p_m = patches[i, masked_pos]  # (M, P)
            c0_m = dec_0_all[i, masked_pos]  # (M, D_dec)
            dec_t_i = self.media_gen.decode_slots(
                enc_full[i : i + 1].expand(N_t, -1, -1),
                keep[i : i + 1].expand(N_t, -1),
                text_mem=txt_all,
                text_valid=text_mask,
            )[:, masked_pos]  # (N_t, M, D_dec)
            t_mc = sample_logit_normal_t((p_m.size(0), n_mc), mu=self.cfg.mar_t_mu, sigma=self.cfg.mar_t_sigma, device=device)
            eps_mc = torch.randn((p_m.size(0), n_mc, P), device=device, dtype=p_m.dtype)
            for j in range(N_t):
                out[i, j] = self.media_gen.estimate_pmi(
                    p_m, dec_t_i[j], c0_m, n_mc=n_mc, shared_t_eps=(t_mc, eps_mc)
                ).mean()
        return out
