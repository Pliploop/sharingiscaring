"""PyTorch Lightning module for Stage 1 MONET shootout: matched ViT-S/16 CLIP vs. Multimodal RePR.

Provides one shared interface for fast retrieval, slow generative PMI (G_T and G_I MAR),
content-word PMI, compositional swap scoring, and representation/generative diagnostics.
"""
from __future__ import annotations

import contextlib
import math
import os
from typing import Any

os.environ.setdefault("HF_HOME", "/gpfs/scratch/acw749/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.models.eqm_energy import EqMEnergyHead
from src.models.iter2_teacher import FrozenIter1Teacher
from src.models.mrepr import MRePRConfig, MultimodalRePR, patchify_images
from src.models.unified_let import UnifiedLeTWithStudent
from src.networks.rope_vit import RoPEViT
from src.pmi import content_token_mask
from src.utils.masking import masked_mean_pool


class MatchedCLIP(nn.Module):
    """Exact backbone-matched InfoNCE CLIP baseline (identical patchify + RoPEViT encoders as MultimodalRePR)."""

    def __init__(self, cfg: MRePRConfig):
        super().__init__()
        self.cfg = cfg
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
        self.repr_media_cm = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.repr_text_cm = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.energy_head: EqMEnergyHead | None = (
            EqMEnergyHead(
                repr_dim=cfg.repr_dim,
                hidden_dim=cfg.eqm_hidden_dim,
                num_blocks=3,
                eqm_cutoff=0.6,
                eqm_grad_scale=1.0,
                init_score_scale=10.0,
                symmetric=cfg.eqm_symmetric,
            )
            if cfg.use_eqm_energy
            else None
        )

    def encode_media(self, patches: torch.Tensor) -> torch.Tensor:
        B, N, _ = patches.shape
        pos = torch.arange(1, N + 1, device=patches.device).expand(B, N)
        h = self.media_encoder(self.patch_proj(patches), positions=pos)
        return self.repr_media_cm(h.mean(dim=1))

    def encode_text(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        B, L = text_ids.shape
        pos = torch.arange(1, L + 1, device=text_ids.device).expand(B, L)
        h = self.text_encoder(self.text_emb(text_ids), attention_mask=text_mask, positions=pos)
        return self.repr_text_cm(masked_mean_pool(h, text_mask))

    def forward(
        self,
        patches: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        repr_weight_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        zm_raw = self.encode_media(patches)
        zt_raw = self.encode_text(text_ids, text_mask)
        zm = F.normalize(zm_raw, dim=-1)
        zt = F.normalize(zt_raw, dim=-1)
        labels = torch.arange(patches.size(0), device=patches.device)
        if self.energy_head is not None:
            with torch.autocast(device_type=patches.device.type, enabled=False):
                logits = self.energy_head.score_matrix(zm.float(), zt.float())
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            if self.cfg.w_eqm > 0:
                if self.cfg.eqm_symmetric:
                    loss_eqm = self.energy_head.eqm_loss_bidir(
                        zm_raw, zt_raw, n_draws=2, detach_target=True, detach_cond=self.cfg.eqm_detach_cond
                    )
                else:
                    loss_eqm = self.energy_head.eqm_loss(
                        zm_raw, zt_raw, n_draws=2, detach_target=True, detach_cond=self.cfg.eqm_detach_cond
                    )
            else:
                loss_eqm = patches.new_zeros(())
            scale = self.energy_head.log_score_scale.exp().clamp(0.5, 100.0)
            return {
                "total": loss_nce + repr_weight_scale * self.cfg.w_eqm * loss_eqm,
                "infonce": loss_nce.detach(),
                "eqm": loss_eqm.detach(),
                "logit_scale": scale.detach(),
            }
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (zm.float() @ zt.float().T)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        return {"total": loss, "logit_scale": scale.detach()}


MODEL_SIZE_PRESETS: dict[str, dict[str, int]] = {
    "tiny": dict(
        enc_dim=192, enc_depth=12, enc_heads=3, repr_dim=192,
        mar_dec_dim=192, mar_dec_depth=4, mar_dec_heads=3, flow_width=256, flow_depth=3,
        text_dec_depth=4, text_dec_heads=3, pmi_eval_chunk=512,
    ),
    "small": dict(
        enc_dim=384, enc_depth=12, enc_heads=6, repr_dim=384,
        mar_dec_dim=384, mar_dec_depth=6, mar_dec_heads=6, flow_width=512, flow_depth=3,
        text_dec_depth=6, text_dec_heads=6, pmi_eval_chunk=512,
    ),
    "base": dict(
        enc_dim=768, enc_depth=12, enc_heads=12, repr_dim=512,
        mar_dec_dim=768, mar_dec_depth=6, mar_dec_heads=12, flow_width=768, flow_depth=3,
        text_dec_depth=6, text_dec_heads=12, pmi_eval_chunk=256,
    ),
    "large": dict(
        enc_dim=1024, enc_depth=24, enc_heads=16, repr_dim=768,
        mar_dec_dim=1024, mar_dec_depth=8, mar_dec_heads=16, flow_width=1024, flow_depth=3,
        text_dec_depth=8, text_dec_heads=16, pmi_eval_chunk=128,
    ),
}


def make_stage1_recipe(
    recipe: str,
    vocab_size: int,
    bos_id: int,
    mask_id: int,
    pad_id: int,
    max_text_len: int = 64,
    model_size: str = "small",
    grad_checkpointing: bool = False,
    teacher_dim: int | None = None,
) -> tuple[str, MRePRConfig]:
    """Return (model_kind, MRePRConfig) for Stage 1 shootout & T/S/B/L scaling recipes."""
    if model_size not in MODEL_SIZE_PRESETS:
        raise ValueError(f"Unknown model_size={model_size}; expected one of {list(MODEL_SIZE_PRESETS)}")
    sz = MODEL_SIZE_PRESETS[model_size]
    shared = dict(
        patch_dim=768,
        num_patches=196,
        grid=(14, 14),
        vocab_size=vocab_size,
        max_text_len=max_text_len,
        bos_token_id=bos_id,
        mask_token_id=mask_id,
        pad_token_id=pad_id,
        **sz,
        mar_n_mc=16,
        mar_t_mu=1.2,
        mar_t_sigma=1.2,
        text_mode="ar",
        cond_drop=0.2,
        text_label_smoothing=0.03,
        # Static 25% FLIP token drop (exact 147 patches/img) + static MAR view counts -> zero torch.compile recompiles!
        media_mask_ratio_cm=(0.25, 0.25),
        mar_mask_b_min=0.85,
        static_mar_masks=True,
        grad_checkpointing=grad_checkpointing,
    )
    if recipe == "clip":
        return "clip", MRePRConfig(**shared, w_gen_text=0.0, w_gen_media=0.0, w_i2t=0.0, w_t2i=0.0, w_i2i=0.0)
    if recipe == "mrepr_ar_symkl_k15":
        return "mrepr", MRePRConfig(
            **shared,
            k_neg=15,
            pmi_norm="sum",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=1.0,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=0.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "mrepr_bidir_ar_mar_k15":
        return "mrepr", MRePRConfig(
            **shared,
            k_neg=15,
            pmi_norm="sum",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=1.0,
            repr_cosine=True,
            mar_p_repeat=8,
            repr_every_n_steps=1,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.2,
            w_i2i=0.05,
        )
    if recipe == "mrepr_ar_clipped_k7":
        return "mrepr", MRePRConfig(
            **shared,
            k_neg=7,
            pmi_norm="mean",
            repr_loss_type="clipped_mse",
            pmi_floor=-1.5,
            repr_cosine=False,
            w_gen_text=1.0,
            w_gen_media=0.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    # Stage 1b recipes (RDR-005): full 196-patch visibility, sharper kl_temp=0.35, cond_drop=0.1,
    # lower smoothing (0.01), fixed full-image MAR T->I sum scale, paired with gen-warmup + lazy RePR!
    shared_s1b = {
        **shared,
        "media_mask_ratio_cm": (0.0, 0.0),
        "cond_drop": 0.1,
        "text_label_smoothing": 0.01,
    }
    if recipe == "mrepr_ar_s1b":
        return "mrepr", MRePRConfig(
            **shared_s1b,
            k_neg=15,
            pmi_norm="sum",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=0.0,
            w_i2t=2.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "mrepr_bidir_s1b":
        return "mrepr", MRePRConfig(
            **shared_s1b,
            k_neg=15,
            pmi_norm="sum",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=8,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=2.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Stage 1c recipe (RDR-006): zero-extra-FLOP leave-one-out in-batch bank_prior_pmi (batch_lme),
    # cond_drop=0.05 (95% conditioned G_T while keeping eval uncond_pmi valid), and repr_every=1 (no amortization lag!).
    shared_s1c = {
        **shared_s1b,
        "cond_drop": 0.05,
    }
    if recipe == "mrepr_bidir_s1c":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=8,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Frozen Iter-2 recipes (RDR-007): predict per-channel standardized frozen Base Iter-1 teacher latents
    # using LeT directional vMF mixture heads (exact 1-pass nats, fixed kappa=16, K=4096) or FlowHead control.
    t_dim = sz["enc_dim"] if teacher_dim is None else int(teacher_dim)
    if recipe == "iter2_let_img_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="let",
            text_head_type="discrete",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    if recipe == "iter2_let_bidir":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="let",
            text_head_type="let",
            text_target_dim=t_dim,
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    if recipe == "iter2_flow_img_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="flow",
            text_head_type="discrete",
            t2i_pmi_scale_mode="n_masked",
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=8,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Frozen Iter-3 (same Hybrid LeT-Image + Discrete AR recipe, bootstrapped from Arm 1 Iter-2 teacher)
    if recipe == "iter3_let_img_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="let",
            text_head_type="discrete",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Frozen Iter-2 Hybrid + 100% Masked Text->Image (eliminates 85% visible-patch global-context shortcut)
    if recipe == "iter2_let_img_t2i100_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="let",
            text_head_type="discrete",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            t2i_full_mask=True,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=32,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Frozen Iter-2 Hybrid + In-Batch MI Token Weighting (silences stopwords/SEO boilerplate in I->T PMI)
    if recipe == "iter2_let_img_miw_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=t_dim,
            media_head_type="let",
            text_head_type="discrete",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            pmi_mi_token_weight=True,
            pmi_mi_weight_floor=0.15,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Single-stage Online EMA + LeT from scratch (collapses Iter-1 & Iter-2 into one 25k run!)
    if recipe == "online_ema_let_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Single-stage Online JEM Categorical Patch Heads from scratch (arXiv:2610.10013 InfoMax + spatial struct reg)
    if recipe == "online_jem_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=4096,
            media_head_type="jem",
            text_head_type="discrete",
            online_ema_mode="jem",
            let_num_codes=4096,
            jem_tau=0.1,
            jem_early_layer=2,
            t2i_pmi_scale_mode="sqrt_n_masked",
            w_jem_global=0.5,
            w_jem_struct=1.0,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=16,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # From-Scratch Unified LeT Generator + Decoupled Fast Dual-Encoder PMI Student
    if recipe == "unified_let_decoupled":
        return "unified_let", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="sqrt_n_masked",
            t2i_full_mask=True,
            pmi_mi_token_weight=True,
            pmi_mi_weight_floor=0.15,
            w_pixel_recon=0.25,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=32,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.0,
        )
    # Flagship Single-Stage Synthesis (RDR-009): Online EMA + LeT + scale-matched 100%-masked T->I!
    if recipe == "online_ema_let_t2i100_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=32,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Pure-Generative Single-Stage Synthesis (RDR-009): Online JEM (zero pixel anchor) + scale-matched 100%-masked T->I!
    if recipe == "online_jem_t2i100_ar_txt":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=4096,
            media_head_type="jem",
            text_head_type="discrete",
            online_ema_mode="jem",
            let_num_codes=4096,
            jem_tau=0.1,
            jem_early_layer=2,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_jem_global=0.5,
            w_jem_struct=1.0,
            k_neg=15,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl_ppmi",
            pmi_floor=-2.5,
            kl_temp=0.35,
            repr_cosine=True,
            mar_p_repeat=32,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.5,
            w_i2i=0.1,
        )
    # Matched CoCa + EMA-LeT Discriminative Control (RDR-009): identical encoders + Online EMA+LeT + G_T captioner,
    # swapping ONLY our explicit bidirectional PMI factorization for InfoNCE contrastive loss!
    if recipe == "coca_ema_let_control":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=0.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=1.0,
        )
    # T2 Component Ablations dissecting CoCa + EMA-LeT (CLIP+AR, CLIP+EMA-LeT, CLIP+Unimodal EMA-LeT)
    if recipe == "coca_ar_only":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            text_head_type="discrete",
            w_pixel_recon=0.0,
            w_var_reg=0.0,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=0.0,
            w_i2t=0.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=1.0,
        )
    if recipe == "clip_ema_let_only":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            repr_cosine=True,
            w_gen_text=0.0,
            w_gen_media=1.0,
            w_i2t=0.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=1.0,
        )
    if recipe == "clip_unimodal_ema_let":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_full_mask=True,
            media_unimodal_only=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            repr_cosine=True,
            w_gen_text=0.0,
            w_gen_media=1.0,
            w_i2t=0.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=1.0,
        )
    # T3 Online Pure-PMI with Cosine-Agreement Fix (ZERO InfoNCE):
    # Decoupled 96-image rolling queue marginal + 15 student-mined hard queue alternatives + 16 random batch coverage!
    if recipe == "ema_let85_sparse_cosfix_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            pmi_sparse_cosine_fix=True,
            pmi_queue_size=2048,
            pmi_prior_bank_k=96,
            pmi_sparse_hard_k=15,
            pmi_sparse_rand_k=16,
            block_mining_min_ramp=0.5,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=0.0,
        )
    # Stage 2d Pure-PMI Recipes (RDR-010, ZERO InfoNCE, ZERO stopword lists):
    # Best of non-InfoNCE CoCa+EMA-LeT (Online EMA+LeT + 100%-masked T->I gen loss + w_t2i=0 + w_i2i=0),
    # fixing the SymKL-vs-MSE scale conflict (pure sym_kl, kl_temp=0.25) + label-free hybrid hard+random blocks!
    if recipe == "ema_let_ar_hardblk_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.25,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "ema_let_ar_klmi_hardblk_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn",
            pmi_kl_mi_weight=True,
            pmi_mi_weight_floor=0.10,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.25,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "ema_let_mdlm3_hardblk_symkl":
        shared_mdlm = {**shared_s1c, "text_mode": "mdlm"}
        return "mrepr", MRePRConfig(
            **shared_mdlm,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=15,
            block_mining="hybrid_nn",
            mdlm_partition_pmi=True,
            mdlm_n_masks_eval=3,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.25,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    # Stage 2e Pure-PMI Recipes (RDR-011, ZERO InfoNCE, ZERO stopword lists):
    # Clean unconfounded follow-up to Stage 2d diagnosis (hybrid_nn poisoned batch_lme marginal prior):
    # 1. Clean pure SymKL(T=0.35) + unbiased random G=32 on Online EMA+LeT 85%
    # 2. Unbiased random G=64 (half batch) + 100% T->I generative loss + pure SymKL(T=0.35)
    # 3. Fixed Pool-H/Pool-R unbiased-prior hybrid hard+random G=32 (post-warmup) + pure SymKL(T=0.35)
    if recipe == "ema_let85_rand32_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="random",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "ema_let100_rand64_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=True,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=63,
            block_mining="random",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "ema_let85_unbiased_hardblk32_symkl":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn_unbiased",
            block_mining_min_ramp=1.0,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    # Stage 2f Explicit EqM-E Multi-Mode Energy Field Recipes (RDR-012, exact repr_dim=512 on Base):
    # Real-image 2x2 matrix completing Base CLIP & S2e Arm1 with EqM-MRePR (zero InfoNCE) and EqM-CLIP!
    if recipe == "eqm_mrepr_ema_let85_rand32":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="random",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "eqm_clip":
        return "clip", MRePRConfig(
            **shared,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            w_eqm=0.25,
        )
    if recipe == "eqm_clip_sym":
        return "clip", MRePRConfig(
            **shared,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            w_eqm=0.25,
        )
    if recipe == "eqm_clip_sym_det":
        return "clip", MRePRConfig(
            **shared,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            eqm_detach_cond=True,
            w_eqm=0.25,
        )
    if recipe == "eqm_mrepr_sym_det_ema_let85_rand32":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="random",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            eqm_detach_cond=True,
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    # PMI-Weighted Multi-Well EqM-MRePR (RDR-013): Unbiased Pool-H/Pool-R G=32 + exact Bayes tau=1.0 PMI-sampled EqM!
    if recipe == "eqm_mrepr_pmimw_uh32_det":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn_unbiased",
            block_mining_min_ramp=1.0,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            eqm_detach_cond=True,
            eqm_pmi_multiwell=True,
            eqm_pmi_temp=1.0,
            eqm_pmi_min_ramp=1.0,
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "eqm_mrepr_pmimw_t05_uh32_det":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn_unbiased",
            block_mining_min_ramp=1.0,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            eqm_detach_cond=True,
            eqm_pmi_multiwell=True,
            eqm_pmi_temp=0.5,
            eqm_pmi_min_ramp=1.0,
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "eqm_mrepr_pmimw_uh32_nodet":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="hybrid_nn_unbiased",
            block_mining_min_ramp=1.0,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            eqm_detach_cond=False,
            eqm_pmi_multiwell=True,
            eqm_pmi_temp=1.0,
            eqm_pmi_min_ramp=1.0,
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    if recipe == "eqm_mrepr_sym_ema_let85_rand32":
        return "mrepr", MRePRConfig(
            **shared_s1c,
            media_target_dim=sz["enc_dim"],
            media_head_type="let",
            text_head_type="discrete",
            online_ema_mode="let",
            let_num_codes=4096,
            let_kappa=16.0,
            t2i_pmi_scale_mode="match_i2t",
            t2i_full_mask=False,
            w_pixel_recon=0.5,
            w_var_reg=0.1,
            k_neg=31,
            block_mining="random",
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            use_eqm_energy=True,
            eqm_hidden_dim=sz["repr_dim"],
            eqm_symmetric=True,
            w_eqm=0.25,
            w_gen_text=1.0,
            w_gen_media=1.0,
            w_i2t=1.0,
            w_t2i=0.0,
            w_i2i=0.0,
        )
    raise ValueError(f"Unknown Stage 1 recipe: {recipe}")


class Stage1LitModule(pl.LightningModule):
    """PyTorch Lightning wrapper for Stage 1 MONET training & unified fast/slow evaluation."""

    def __init__(
        self,
        recipe: str = "mrepr_ar_symkl_k15",
        model_size: str = "small",
        grad_checkpointing: bool = False,
        max_steps: int = 25000,
        warmup_steps: int = 2500,
        lr: float = 3e-4,
        min_lr: float = 1e-6,
        weight_decay: float = 0.04,
        max_text_len: int = 64,
        tokenizer_name: str = "bert-base-uncased",
        mar_t2i_every_n_steps: int = 4,
        gen_warmup_steps: int = 0,
        repr_every_n_steps: int = 1,
        compile_model: bool = True,
        teacher_bundle: str | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        # Load optional frozen Iter-1 teacher outside nn.Module tree (zero checkpoint bloat, never optimized!)
        teacher: FrozenIter1Teacher | None = None
        if teacher_bundle is not None:
            teacher = FrozenIter1Teacher.from_bundle(teacher_bundle, map_location="cpu")
        object.__setattr__(self, "_teacher", teacher)

        self.model_kind, self.mcfg = make_stage1_recipe(
            recipe=recipe,
            vocab_size=len(self.tokenizer),
            bos_id=self.tokenizer.cls_token_id,
            mask_id=self.tokenizer.mask_token_id,
            pad_id=self.tokenizer.pad_token_id,
            max_text_len=max_text_len,
            model_size=model_size,
            grad_checkpointing=grad_checkpointing,
            teacher_dim=None if teacher is None else teacher.enc_dim,
        )
        if self.model_kind == "clip":
            self.net: nn.Module = MatchedCLIP(self.mcfg)
        elif self.model_kind == "unified_let":
            self.net = UnifiedLeTWithStudent(self.mcfg)
        else:
            self.net = MultimodalRePR(self.mcfg)

        # Initialize LeT directional codebooks on the frozen teacher manifold via precomputed spherical k-means
        if teacher is not None and isinstance(self.net, MultimodalRePR):
            if self.net.media_gen.let_head is not None and teacher.media_codes_init is not None:
                if teacher.media_codes_init.shape == self.net.media_gen.let_head.codebook.shape:
                    self.net.media_gen.let_head.init_codebook(teacher.media_codes_init)
            if self.net.text_gen.let_head is not None and teacher.text_codes_init is not None:
                if teacher.text_codes_init.shape == self.net.text_gen.let_head.codebook.shape:
                    self.net.text_gen.let_head.init_codebook(teacher.text_codes_init)

        self.mar_t2i_every_n_steps = mar_t2i_every_n_steps
        self._base_w_t2i = self.mcfg.w_t2i
        self._base_w_i2i = self.mcfg.w_i2i
        # Compile heavy Transformer/Flow submodules in-place on Ampere+ GPUs (SM >= 8.0) -> clean state_dict keys!
        # Static compile (dynamic=False) avoids PyTorch 2.5's dynamic SDPA backward stride bug & gives max Triton speed.
        self._compiled = False
        self._compiled_modules: list[nn.Module] = []
        if compile_model and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch._dynamo.config.cache_size_limit = 32
            mods: list[nn.Module] = [self.net.media_encoder, self.net.text_encoder]
            if isinstance(self.net, MultimodalRePR):
                mods.extend([self.net.text_gen, self.net.media_gen.decoder])
                if self.net.media_gen.flow_head is not None:
                    mods.append(self.net.media_gen.flow_head)
            for mod in mods:
                mod.compile()
            self._compiled_modules = mods
            self._compiled = True
        # Precompute content-word boolean lookup table over full BERT vocab (borrowed from llm-retrieval!)
        vocab_tokens = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        cmask = content_token_mask(vocab_tokens)
        for sp_id in self.tokenizer.all_special_ids:
            if 0 <= sp_id < len(cmask):
                cmask[sp_id] = False
        self.register_buffer("content_vocab_mask", torch.tensor(cmask, dtype=torch.bool), persistent=False)

    def _get_teacher(self) -> FrozenIter1Teacher | None:
        teacher: FrozenIter1Teacher | None = getattr(self, "_teacher", None)
        if teacher is not None and teacher.media_mean.device != self.device:
            teacher.to(self.device)
        return teacher

    @torch.no_grad()
    def extract_media_targets(self, patches: torch.Tensor) -> torch.Tensor | None:
        teacher = self._get_teacher()
        if teacher is None:
            return None
        return teacher.encode_media_targets(patches)

    @torch.no_grad()
    def extract_text_targets(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor | None:
        teacher = self._get_teacher()
        if teacher is None:
            return None
        return teacher.encode_text_targets(text_ids, text_mask)

    @contextlib.contextmanager
    def eager_eval(self):
        """Temporarily bypass compiled call_impl during variable-shape evaluation (zero recompiles, zero re-warmup)."""
        saved = [(m, getattr(m, "_compiled_call_impl", None)) for m in self._compiled_modules]
        for m, _ in saved:
            m._compiled_call_impl = None
        try:
            yield
        finally:
            for m, fn in saved:
                m._compiled_call_impl = fn

    def tokenize(
        self, texts: list[str], device: torch.device | None = None, fixed_length: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            texts,
            padding="max_length" if fixed_length else True,
            truncation=True,
            max_length=self.hparams.max_text_len,
            return_tensors="pt",
        )
        dev = self.device if device is None else device
        return enc["input_ids"].to(dev, non_blocking=True), enc["attention_mask"].bool().to(dev, non_blocking=True)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        imgs = batch["images"].to(self.device, non_blocking=True)
        if imgs.dtype == torch.uint8:
            # Fast GPU uint8 HWC/CHW -> float32 NCHW [-1, 1] (4x smaller PCIe transfer, 0 CPU float math)
            if imgs.ndim == 4 and imgs.shape[-1] == 3:
                imgs = imgs.permute(0, 3, 1, 2)
            imgs = imgs.float().mul_(1.0 / 127.5).sub_(1.0)
        patches = patchify_images(imgs, patch_size=16)
        if "input_ids" in batch and "attention_mask" in batch:
            text_ids = batch["input_ids"].to(self.device, non_blocking=True)
            text_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        else:
            text_ids, text_mask = self.tokenize(batch["texts"], fixed_length=self._compiled)

        if self.model_kind == "clip":
            ramp = min(1.0, float(self.global_step + 1) / max(1, self.hparams.warmup_steps))
            out = self.net(patches, text_ids, text_mask, repr_weight_scale=ramp)
        else:
            gen_warm = max(0, int(self.hparams.gen_warmup_steps))
            repr_every = max(1, int(self.hparams.repr_every_n_steps))
            if self.global_step < gen_warm:
                ramp = 0.0
            else:
                j_step = self.global_step - gen_warm
                if (j_step % repr_every) != 0:
                    ramp = 0.0
                else:
                    ramp = min(1.0, float(j_step + 1) / max(1, self.hparams.warmup_steps))
            # RePR §5.5 lazy MAR PMI cadence: fire T->I / I<->I on active repr steps matching mar_t2i_every_n_steps
            run_mar_pmi = (ramp > 0.0) and (
                ((self.global_step - gen_warm) // repr_every) % max(1, self.mar_t2i_every_n_steps) == 0
            )
            self.mcfg.w_t2i = self._base_w_t2i if run_mar_pmi else 0.0
            self.mcfg.w_i2i = self._base_w_i2i if run_mar_pmi else 0.0
            media_targets = self.extract_media_targets(patches) if self.mcfg.w_gen_media > 0 else None
            text_targets = (
                self.extract_text_targets(text_ids, text_mask)
                if (self.mcfg.text_head_type == "let" and self.mcfg.w_gen_text > 0)
                else None
            )
            try:
                out = self.net(
                    patches,
                    text_ids,
                    text_mask,
                    repr_weight_scale=ramp,
                    media_targets=media_targets,
                    text_targets=text_targets,
                )
            finally:
                self.mcfg.w_t2i = self._base_w_t2i
                self.mcfg.w_i2i = self._base_w_i2i

        loss = out["total"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {self.global_step}: {out}")
        for k, v in out.items():
            self.log(f"train/{k}", v.detach().float(), prog_bar=(k == "total"), on_step=True, on_epoch=False)
        opt = self.optimizers()
        if opt is not None and len(opt.param_groups) > 0:
            self.log("train/lr", opt.param_groups[0]["lr"], on_step=True, on_epoch=False)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if isinstance(self.net, MultimodalRePR) and self.mcfg.online_ema_mode in ("let", "jem"):
            prog = min(1.0, float(self.global_step) / max(1, int(self.hparams.max_steps)))
            m = 0.996 + (0.999 - 0.996) * 0.5 * (1.0 - math.cos(math.pi * prog))
            self.net.update_ema(momentum=m)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
            weight_decay=self.hparams.weight_decay,
            foreach=torch.cuda.is_available(),
        )
        max_s = max(1, int(self.hparams.max_steps))
        warm_s = max(1, int(self.hparams.warmup_steps))
        min_ratio = self.hparams.min_lr / max(self.hparams.lr, 1e-12)

        def lr_lambda(step: int) -> float:
            if step < warm_s:
                return float(step + 1) / warm_s
            prog = min(1.0, float(step - warm_s) / max(1, max_s - warm_s))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    # ------------------------------------------------------------ Unified Evaluation API
    @torch.inference_mode()
    def encode_images_list(self, imgs_u8: list[torch.Tensor], batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(imgs_u8), batch_size):
            x = torch.stack(imgs_u8[i : i + batch_size]).to(self.device)
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            p = patchify_images(x, patch_size=16)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out.append(self.net.encode_media(p).float().cpu())
        return torch.cat(out, dim=0)

    @torch.inference_mode()
    def encode_texts_list(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            tids, tmask = self.tokenize(texts[i : i + batch_size])
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out.append(self.net.encode_text(tids, tmask).float().cpu())
        return torch.cat(out, dim=0)

    def fast_similarity_from_embeds(
        self,
        z_img: torch.Tensor,
        z_txt: torch.Tensor,
        mode: str = "native",
        ref_img_mean: torch.Tensor | None = None,
        ref_txt_mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode == "dot":
            return z_img.float() @ z_txt.float().T
        if mode == "cosine":
            return F.normalize(z_img.float(), dim=-1) @ F.normalize(z_txt.float(), dim=-1).T
        if mode == "centered_cosine":
            zi = z_img.float() - (0.0 if ref_img_mean is None else ref_img_mean.float())
            zt = z_txt.float() - (0.0 if ref_txt_mean is None else ref_txt_mean.float())
            return F.normalize(zi, dim=-1) @ F.normalize(zt, dim=-1).T
        if mode == "native":
            eh = getattr(self.net, "energy_head", None)
            if eh is not None:
                orig_dev = z_img.device
                zi_n = F.normalize(z_img.to(self.device, dtype=torch.float32), dim=-1)
                zt_n = F.normalize(z_txt.to(self.device, dtype=torch.float32), dim=-1)
                with torch.inference_mode(), torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
                ):
                    S = eh.score_matrix(zi_n, zt_n, chunk_q=128, chunk_x=512).float()
                return S.to(orig_dev)
            if self.model_kind == "clip" or self.mcfg.repr_cosine:
                return F.normalize(z_img.float(), dim=-1) @ F.normalize(z_txt.float(), dim=-1).T
            return z_img.float() @ z_txt.float().T
        raise ValueError(f"Unknown similarity mode: {mode}")

    @torch.inference_mode()
    def slow_i2t_token_logps(
        self,
        imgs_u8: list[torch.Tensor],
        texts: list[str],
        cand_idx: torch.Tensor | None = None,
        chunk: int = 128,
    ) -> dict[str, torch.Tensor]:
        """Compute G_T AR slow scores: raw_ll, trained_uncond_pmi, and content_pmi (stopword-filtered).

        If `cand_idx` is None, scores the full (N_img, N_txt) matrix.
        If `cand_idx` is (N_img, K) long, scores ONLY those K candidate texts per image -> returns (N_img, K)!
        """
        assert isinstance(self.net, (MultimodalRePR, UnifiedLeTWithStudent)) and self.mcfg.w_gen_text > 0
        is_unified = isinstance(self.net, UnifiedLeTWithStudent)
        # 1. Encode all images once
        mems, vals = [], []
        for i in range(0, len(imgs_u8), 64):
            x = torch.stack(imgs_u8[i : i + 64]).to(self.device)
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            p = patchify_images(x, patch_size=16)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                if is_unified:
                    m = self.net.embed_gen_patches(p)
                    v = torch.ones((m.size(0), m.size(1)), dtype=torch.bool, device=self.device)
                else:
                    m, v = self.net._encode_media_tokens(p, keep=None)
            mems.append(m.cpu())
            vals.append(v.cpu())
        mem_all = torch.cat(mems, dim=0)
        val_all = torch.cat(vals, dim=0)

        # 2. Tokenize all texts + compute unconditional per-token log p(t_k | t_<k, empty) ONCE
        tids_all, tmask_all = self.tokenize(texts, device=torch.device("cpu"))
        cmask_all = self.content_vocab_mask.cpu()[tids_all] & tmask_all
        # Fallback to tmask if a caption has zero non-stopwords
        empty_c = ~cmask_all.any(dim=1)
        cmask_all[empty_c] = tmask_all[empty_c]

        use_let_txt = (not is_unified) and self.mcfg.text_head_type == "let"
        zt_all = None
        if use_let_txt:
            zt_chunks = []
            for j in range(0, len(texts), 128):
                ti = tids_all[j : j + 128].to(self.device)
                tm = tmask_all[j : j + 128].to(self.device)
                zt = self.extract_text_targets(ti, tm)
                assert zt is not None, "text_head_type='let' requires a frozen teacher bundle"
                zt_chunks.append(zt.cpu())
            zt_all = torch.cat(zt_chunks, dim=0)

        use_mdlm = (not is_unified) and self.mcfg.text_mode == "mdlm"
        n_mdlm_parts = max(2, self.mcfg.mdlm_n_masks_eval)
        lp_u_toks = []
        for j in range(0, len(texts), 128):
            ti = tids_all[j : j + 128].to(self.device)
            tm = tmask_all[j : j + 128].to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                if is_unified:
                    lp_u_toks.append(self.net.ar_log_probs_from_img_z(None, ti, tm).float().cpu())
                elif use_mdlm:
                    lp_u_toks.append(
                        self.net.text_gen.mdlm_partition_log_probs(ti, tm, media_mem=None, n_parts=n_mdlm_parts)
                        .float()
                        .cpu()
                    )
                elif use_let_txt:
                    assert zt_all is not None
                    lp_u_toks.append(
                        self.net.text_gen.ar_let_log_probs(ti, tm, zt_all[j : j + 128].to(self.device), media_mem=None)
                        .float()
                        .cpu()
                    )
                else:
                    lp_u_toks.append(self.net.text_gen.ar_log_probs(ti, tm, media_mem=None).float().cpu())
        lp_u_tok = torch.cat(lp_u_toks, dim=0)  # (N_txt, L)

        N_m, N_t = len(imgs_u8), len(texts)
        if cand_idx is None:
            cand_idx = torch.arange(N_t)[None, :].expand(N_m, N_t)
        K = cand_idx.size(1)

        flat_m = torch.arange(N_m).repeat_interleave(K)
        flat_t = cand_idx.reshape(-1).cpu()
        raw_out, pmi_out, cpmi_out = [], [], []
        for s in range(0, flat_m.numel(), chunk):
            mi = flat_m[s : s + chunk]
            ti = flat_t[s : s + chunk]
            m_dev = mem_all[mi].to(self.device)
            v_dev = val_all[mi].to(self.device)
            t_dev = tids_all[ti].to(self.device)
            tm_dev = tmask_all[ti].to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                if is_unified:
                    lp_c = self.net.ar_log_probs_from_img_z(m_dev, t_dev, tm_dev).float().cpu()
                elif use_mdlm:
                    lp_c = (
                        self.net.text_gen.mdlm_partition_log_probs(
                            t_dev, tm_dev, media_mem=m_dev, media_valid=v_dev, n_parts=n_mdlm_parts
                        )
                        .float()
                        .cpu()
                    )
                elif use_let_txt:
                    assert zt_all is not None
                    lp_c = (
                        self.net.text_gen.ar_let_log_probs(
                            t_dev, tm_dev, zt_all[ti].to(self.device), media_mem=m_dev, media_valid=v_dev
                        )
                        .float()
                        .cpu()
                    )
                else:
                    lp_c = self.net.text_gen.ar_log_probs(t_dev, tm_dev, media_mem=m_dev, media_valid=v_dev).float().cpu()
            lp_u = lp_u_tok[ti]
            diff = lp_c - lp_u
            raw_out.append(lp_c.sum(dim=1))
            pmi_out.append(diff.sum(dim=1))
            cpmi_out.append((diff * cmask_all[ti].float()).sum(dim=1))
        return {
            "raw_ll": torch.cat(raw_out).reshape(N_m, K),
            "uncond_pmi": torch.cat(pmi_out).reshape(N_m, K),
            "content_pmi": torch.cat(cpmi_out).reshape(N_m, K),
        }

    @torch.inference_mode()
    def slow_i2t_pairwise(self, imgs_u8: list[torch.Tensor], texts: list[str], chunk: int = 128) -> dict[str, torch.Tensor]:
        """Score aligned pairs (imgs[i], texts[i]) -> 1D vectors (N,) of raw_ll, uncond_pmi, content_pmi."""
        idx = torch.arange(len(imgs_u8))[:, None]
        res = self.slow_i2t_token_logps(imgs_u8, texts, cand_idx=idx, chunk=chunk)
        return {k: v.squeeze(1) for k, v in res.items()}

    @torch.inference_mode()
    def slow_mar_t2i_matrix(
        self,
        imgs_u8: list[torch.Tensor],
        texts: list[str],
        cand_idx: torch.Tensor | None = None,
        n_mc: int = 16,
        mask_ratio: float = 0.85,
        p_repeat: int = 16,
        chunk: int = 64,
    ) -> torch.Tensor:
        """Estimate Text->Image generative PMI (FlowHead, LeT mixture, JEM categorical, or Unified LeT)."""
        assert isinstance(self.net, (MultimodalRePR, UnifiedLeTWithStudent)) and self.mcfg.w_gen_media > 0
        N_m, N_t = len(imgs_u8), len(texts)
        if cand_idx is None:
            cand_idx = torch.arange(N_t)[None, :].expand(N_m, N_t)
        K = cand_idx.size(1)
        tids_all, tmask_all = self.tokenize(texts, device=torch.device("cpu"))

        # Fast 100%-masked pure-text path for UnifiedLeTWithStudent
        if isinstance(self.net, UnifiedLeTWithStudent):
            N = self.mcfg.num_patches
            scale_m = math.sqrt(float(N)) if self.mcfg.t2i_pmi_scale_mode == "sqrt_n_masked" else float(N)
            h_t_chunks = []
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                mask_1 = self.net.gen_img_mask_tok.expand(1, N, -1)
                h_0 = self.net.forward_order_t2i(
                    mask_1, torch.ones((1,), device=self.device), text_ids=None, text_mask=None
                ).squeeze(0).float()  # (N, D)
                for j in range(0, N_t, 64):
                    ti, tm = tids_all[j : j + 64].to(self.device), tmask_all[j : j + 64].to(self.device)
                    b = ti.size(0)
                    h_t = self.net.forward_order_t2i(
                        self.net.gen_img_mask_tok.expand(b, N, -1), torch.ones((b,), device=self.device),
                        text_ids=ti, text_mask=tm,
                    )
                    h_t_chunks.append(h_t.float().cpu())
            h_t_all = torch.cat(h_t_chunks, dim=0)  # (N_t, N, D)
            g = torch.Generator().manual_seed(0)
            p_idx = torch.randperm(N, generator=g)[: min(p_repeat, N)].to(self.device)
            h_0_p = h_0[p_idx]  # (P_rep, D)
            out = torch.empty((N_m, K), dtype=torch.float32)
            for i in range(N_m):
                x = imgs_u8[i].unsqueeze(0).to(self.device)
                if x.dtype == torch.uint8:
                    x = x.float().div_(127.5).sub_(1.0)
                patches = patchify_images(x, patch_size=16)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    z_tgt = self.net.embed_gen_patches(patches).squeeze(0)[p_idx].float()
                tk_i = self.net.gen_let_head.precompute_target_kernel(z_tgt)
                lp0 = self.net.gen_let_head.log_prob(None, h_0_p, target_kernel=tk_i)
                c_ids = cand_idx[i].cpu()
                h_c = h_t_all[c_ids][:, p_idx.cpu()].to(self.device)  # (K, P_rep, D)
                lpc = self.net.gen_let_head.log_prob(None, h_c, target_kernel=tk_i[None, :, :])
                out[i] = ((lpc - lp0[None, :]).mean(dim=-1) * scale_m).cpu()
            return out

        # Encode all texts once for MultimodalRePR
        txt_mems = []
        for j in range(0, N_t, 128):
            ti, tm = tids_all[j : j + 128].to(self.device), tmask_all[j : j + 128].to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                txt_mems.append(self.net._encode_text_tokens(ti, tm).cpu())
        txt_all = torch.cat(txt_mems, dim=0)

        use_let_m = self.mcfg.media_head_type == "let"
        use_jem_m = self.mcfg.media_head_type == "jem"
        use_full_mask = mask_ratio >= 1.0 or self.mcfg.t2i_full_mask

        # Precompute text-only decoder states once if 100%-masked!
        if use_full_mask and (use_let_m or use_jem_m):
            # Vectorized batched fast path for 100%-masked exact-nat LeT / JEM (scores 2048x20 in <4s!)
            N = self.mcfg.num_patches
            zero_1 = torch.zeros((1, N, self.mcfg.enc_dim), device=self.device)
            empty_1 = torch.zeros((1, N), dtype=torch.bool, device=self.device)
            g = torch.Generator().manual_seed(0)
            p_idx = torch.randperm(N, generator=g)[: min(p_repeat, N)].to(self.device)
            scale_m = (
                1.0
                if self.mcfg.t2i_pmi_scale_mode == "match_i2t"
                else (math.sqrt(float(N)) if self.mcfg.t2i_pmi_scale_mode == "sqrt_n_masked" else float(N))
            )
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                dec_0_p = self.net.media_gen.decode_slots(zero_1, empty_1, text_mem=None)[0, p_idx].float()  # (P_rep, D)
                d_chunks = []
                for j in range(0, N_t, 64):
                    b = min(64, N_t - j)
                    d_chunks.append(
                        self.net.media_gen.decode_slots(
                            zero_1.expand(b, -1, -1), empty_1.expand(b, -1),
                            text_mem=txt_all[j : j + b].to(self.device),
                            text_valid=tmask_all[j : j + b].to(self.device),
                        )[:, p_idx].float().cpu()
                    )
            dec_t_p = torch.cat(d_chunks, dim=0)  # (N_t, P_rep, D)

            out = torch.empty((N_m, K), dtype=torch.float32)
            for i0 in range(0, N_m, 64):
                i1 = min(N_m, i0 + 64)
                x = torch.stack(imgs_u8[i0:i1]).to(self.device)
                if x.dtype == torch.uint8:
                    x = x.float().div_(127.5).sub_(1.0)
                patches = patchify_images(x, patch_size=16)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    if self.mcfg.online_ema_mode in ("let", "jem"):
                        m_tgt, _ = self.net.extract_online_media_targets(patches, update_stats=False)
                    else:
                        m_tgt = self.extract_media_targets(patches)
                        m_tgt = patches if m_tgt is None else m_tgt
                p_tgt = m_tgt[:, p_idx].float()  # (b, P_rep, D_tgt or K)
                b_cur = i1 - i0
                if use_let_m:
                    assert self.net.media_gen.let_head is not None
                    tk_b = self.net.media_gen.let_head.precompute_target_kernel(p_tgt)  # (b, P_rep, K_code)
                    lp0_b = self.net.media_gen.let_head.log_prob(
                        None, dec_0_p[None, :, :].expand(b_cur, -1, -1), target_kernel=tk_b
                    )  # (b, P_rep)
                else:
                    assert self.net.media_gen.jem_head is not None
                    tk_b = None
                    lp0_b = self.net.media_gen.jem_head.expected_log_prob(
                        p_tgt, dec_0_p[None, :, :].expand(b_cur, -1, -1)
                    )  # (b, P_rep)

                c_block = cand_idx[i0:i1].cpu()  # (b, K)
                # Score K candidates in sub-chunks over K to keep VRAM tiny
                k_step = max(1, min(K, chunk))
                for ks in range(0, K, k_step):
                    ke = min(K, ks + k_step)
                    kc = ke - ks
                    c_sub = c_block[:, ks:ke]  # (b, kc)
                    dt_sub = dec_t_p[c_sub.reshape(-1)].to(self.device).reshape(b_cur, kc, p_idx.numel(), -1)
                    if use_let_m:
                        assert self.net.media_gen.let_head is not None and tk_b is not None
                        lpc = self.net.media_gen.let_head.log_prob(
                            None, dt_sub, target_kernel=tk_b[:, None, :, :].expand(-1, kc, -1, -1)
                        )  # (b, kc, P_rep)
                    else:
                        assert self.net.media_gen.jem_head is not None
                        lpc = self.net.media_gen.jem_head.expected_log_prob(
                            p_tgt[:, None, :, :].expand(-1, kc, -1, -1), dt_sub
                        )  # (b, kc, P_rep)
                    out[i0:i1, ks:ke] = ((lpc - lp0_b[:, None, :]).mean(dim=-1) * scale_m).float().cpu()
            return out

        dec_0_full = dec_t_full = None
        if use_full_mask:
            N = self.mcfg.num_patches
            zero_1 = torch.zeros((1, N, self.mcfg.enc_dim), device=self.device)
            empty_1 = torch.zeros((1, N), dtype=torch.bool, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                dec_0_full = self.net.media_gen.decode_slots(zero_1, empty_1, text_mem=None).squeeze(0).float()
                d_chunks = []
                for j in range(0, N_t, 64):
                    b = min(64, N_t - j)
                    d_chunks.append(
                        self.net.media_gen.decode_slots(
                            zero_1.expand(b, -1, -1), empty_1.expand(b, -1),
                            text_mem=txt_all[j : j + b].to(self.device),
                            text_valid=tmask_all[j : j + b].to(self.device),
                        ).float().cpu()
                    )
            dec_t_full = torch.cat(d_chunks, dim=0)

        g = torch.Generator().manual_seed(0)
        out = torch.empty((N_m, K), dtype=torch.float32)
        for i in range(N_m):
            x = imgs_u8[i].unsqueeze(0).to(self.device)
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            patches = patchify_images(x, patch_size=16)  # (1, N, P)
            N = patches.size(1)
            perm = torch.randperm(N, generator=g)
            n_vis = 0 if use_full_mask else max(1, int(round((1.0 - mask_ratio) * N)))
            keep = torch.zeros((1, N), dtype=torch.bool)
            if n_vis > 0:
                keep[0, perm[:n_vis]] = True
            p_idx = perm[n_vis : n_vis + min(p_repeat, N - n_vis)].to(self.device)  # (P_rep,)
            keep_dev = keep.to(self.device)

            if self.mcfg.online_ema_mode in ("let", "jem"):
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    m_tgt, _ = self.net.extract_online_media_targets(patches, update_stats=False)
            else:
                m_tgt = self.extract_media_targets(patches)
                m_tgt = patches if m_tgt is None else m_tgt
            p_tgt = m_tgt[:, p_idx].float()  # (1, P_rep, D_tgt or K)
            scale_m = math.sqrt(float(N - n_vis)) if self.mcfg.t2i_pmi_scale_mode == "sqrt_n_masked" else float(N - n_vis)

            if use_full_mask:
                assert dec_0_full is not None and dec_t_full is not None
                dec_0 = dec_0_full[p_idx].unsqueeze(0)
            else:
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    enc_vis, _ = self.net._encode_media_tokens(patches, keep=keep_dev)
                    enc_full = self.net._scatter_visible(enc_vis, keep_dev, N)
                    dec_0 = self.net.media_gen.decode_slots(enc_full, keep_dev, text_mem=None)[:, p_idx]

            if use_let_m:
                assert self.net.media_gen.let_head is not None
                tk_i = self.net.media_gen.let_head.precompute_target_kernel(p_tgt.squeeze(0))
                t_mc = eps_mc = None
            elif use_jem_m:
                tk_i = t_mc = eps_mc = None
            else:
                from src.models.mrepr import sample_logit_normal_t
                tk_i = None
                t_mc = sample_logit_normal_t(
                    (p_idx.numel(), n_mc), mu=self.mcfg.mar_t_mu, sigma=self.mcfg.mar_t_sigma, device=self.device
                )
                eps_mc = torch.randn(
                    (p_idx.numel(), n_mc, self.net.media_gen.target_dim), device=self.device, dtype=torch.float32
                )

            c_ids = cand_idx[i].cpu()
            scores_i = []
            for s in range(0, K, chunk):
                sub = c_ids[s : s + chunk]
                k_sub = sub.numel()
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    if use_full_mask:
                        assert dec_t_full is not None
                        dec_t = dec_t_full[sub][:, p_idx.cpu()].to(self.device)
                    else:
                        dec_t = self.net.media_gen.decode_slots(
                            enc_full.expand(k_sub, -1, -1),
                            keep_dev.expand(k_sub, -1),
                            text_mem=txt_all[sub].to(self.device),
                            text_valid=tmask_all[sub].to(self.device),
                        )[:, p_idx]
                    if use_let_m:
                        assert self.net.media_gen.let_head is not None
                        lp0 = self.net.media_gen.let_head.log_prob(None, dec_0.squeeze(0).float(), target_kernel=tk_i)
                        lpc = self.net.media_gen.let_head.log_prob(None, dec_t.float(), target_kernel=tk_i[None, :, :])
                        sc = (lpc - lp0[None, :]).mean(dim=-1) * scale_m
                        scores_i.extend(sc.float().cpu().tolist())
                    elif use_jem_m:
                        assert self.net.media_gen.jem_head is not None
                        lp0 = self.net.media_gen.jem_head.expected_log_prob(p_tgt.squeeze(0), dec_0.squeeze(0).float())
                        lpc = self.net.media_gen.jem_head.expected_log_prob(p_tgt.expand(k_sub, -1, -1), dec_t.float())
                        sc = (lpc - lp0[None, :]).mean(dim=-1) * scale_m
                        scores_i.extend(sc.float().cpu().tolist())
                    else:
                        for c_j in range(k_sub):
                            pmi_p = self.net.media_gen.estimate_pmi(
                                p_tgt.squeeze(0),
                                dec_t[c_j].float(),
                                dec_0.squeeze(0).float(),
                                n_mc=n_mc,
                                shared_t_eps=(t_mc, eps_mc),
                            )
                            scores_i.append(float(pmi_p.mean().item()) * scale_m)
            out[i] = torch.tensor(scores_i)
        return out
