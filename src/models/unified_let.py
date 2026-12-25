"""From-Scratch Unified LeT Generator + Decoupled Fast Dual-Encoder PMI Student.

Architecture:
  1. Unified Generative Backbone (one 12L RoPEViT Transformer trained completely from scratch):
     - Image inputs/targets: NEPA-style learned linear patch embedder + LayerNorm, with strict
       stop-gradient on targets `sg(z_img)` and LeT directional vMF mixture likelihood (fixed kappa).
     - Text inputs/targets: standard token embedding table + discrete AR LM head (exact nats).
     - Order A `[clean_img -> text]`: block-causal (bidirectional image, causal text attending to image)
       producing exact `log P(T | I)` and `log P(T)` (via modality dropout).
     - Order B `[text -> noisy_img]`: block-causal (bidirectional text, bidirectional noisy/masked image
       attending to text) producing exact `log P(sg(z_img) | T)` via LeT directional mixture (zero MC).
  2. Decoupled Fast Dual-Encoder Student (exact parameter-matched CLIP architecture):
     - Separate `media_encoder` and `text_encoder` distilling the unified LeT's detached `16x16`
       leave-one-out `batch_lme` PMI matrices (with MI token weighting on I->T, and 16x-fast pure-mask T->I).
     - Zero gradients from fast student back into the unified generator -> zero collapse conflict and
       zero multitasking interference between generation and pooled retrieval.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mrepr import LeTMixtureHead, MRePRConfig
from src.networks.rope_vit import RoPEViT
from src.utils.masking import masked_mean_pool


class UnifiedLeTWithStudent(nn.Module):
    """Unified from-scratch LeT bidirectional generator paired with a decoupled fast PMI dual-encoder."""

    def __init__(self, cfg: MRePRConfig):
        super().__init__()
        self.cfg = cfg

        # ---------------- 1. Unified Generative LeT Backbone (decoupled from fast student!)
        self.gen_patch_proj = nn.Linear(cfg.patch_dim, cfg.enc_dim)
        self.gen_patch_norm = nn.LayerNorm(cfg.enc_dim)
        self.gen_tok_emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.gen_img_mask_tok = nn.Parameter(torch.randn(1, 1, cfg.enc_dim) * 0.02)
        self.gen_mod_img = nn.Parameter(torch.randn(1, 1, cfg.enc_dim) * 0.02)
        self.gen_mod_txt = nn.Parameter(torch.randn(1, 1, cfg.enc_dim) * 0.02)
        self.gen_time_mlp = nn.Sequential(nn.Linear(1, cfg.enc_dim), nn.SiLU(), nn.Linear(cfg.enc_dim, cfg.enc_dim))

        self.gen_backbone = RoPEViT(
            embed_dim=cfg.enc_dim,
            depth=cfg.enc_depth,
            num_heads=cfg.enc_heads,
            grid=list(cfg.grid) if cfg.grid is not None else None,
            max_len=cfg.max_text_len + 16,
            init_values=1e-4,
            grad_checkpointing=cfg.grad_checkpointing,
        )
        self.gen_lm_head = nn.Linear(cfg.enc_dim, cfg.vocab_size, bias=False)
        self.gen_let_head = LeTMixtureHead(
            target_dim=cfg.enc_dim, cond_dim=cfg.enc_dim, num_codes=cfg.let_num_codes, kappa=cfg.let_kappa
        )
        self.gen_pixel_recon = nn.Sequential(nn.LayerNorm(cfg.enc_dim), nn.Linear(cfg.enc_dim, cfg.patch_dim))
        self.register_buffer("gen_codebook_ready", torch.tensor(False))

        # ---------------- 2. Decoupled Fast Dual-Encoder Student (matched CLIP backbone!)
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
        self.log_repr_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.log_t2i_scale = nn.Parameter(torch.zeros(()))

    # -------------------------------------------------------- Fast Student Encoders
    def encode_media(self, patches: torch.Tensor) -> torch.Tensor:
        B, N, _ = patches.shape
        pos = torch.arange(1, N + 1, device=patches.device).expand(B, N)
        h = self.media_encoder(self.patch_proj(patches), attention_mask=None, positions=pos)
        return self.repr_media_cm(h.mean(dim=1))

    def encode_text(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        B, L = text_ids.shape
        pos = torch.arange(1, L + 1, device=text_ids.device).expand(B, L)
        h = self.text_encoder(self.text_emb(text_ids), attention_mask=text_mask, positions=pos)
        return self.repr_text_cm(masked_mean_pool(h, text_mask))

    # -------------------------------------------------------- Unified LeT Generator Passes
    def embed_gen_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.gen_patch_norm(self.gen_patch_proj(patches))

    def forward_order_i2t(
        self,
        z_img: torch.Tensor | None,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        img_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Order A: `[clean_img (N) -> shifted_text (L)]` -> token logits (B, L, V)."""
        B, L = text_ids.shape
        device = text_ids.device
        bos = torch.full((B, 1), self.cfg.bos_token_id, dtype=torch.long, device=device)
        dec_in = torch.cat([bos, text_ids[:, :-1]], dim=1)
        x_txt = self.gen_tok_emb(dec_in) + self.gen_mod_txt
        pos_txt = (self.gen_backbone.text_offset + torch.arange(L, device=device)).expand(B, L)

        if z_img is None:
            # Pure unconditional text sequence (causal mask only)
            tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device))[None, None, :, :]
            h = self.gen_backbone(x_txt, attention_mask=tril, positions=pos_txt)
            return self.gen_lm_head(h)

        N = z_img.size(1)
        x_img = z_img + self.gen_mod_img
        pos_img = torch.arange(1, N + 1, device=device).expand(B, N)
        seq = torch.cat([x_img, x_txt], dim=1)  # (B, N + L, D)
        pos = torch.cat([pos_img, pos_txt], dim=1)

        # Block-causal mask (B, 1, N+L, N+L):
        #   - Image queries (0..N-1) attend bidirectionally to image keys (0..N-1)
        #   - Text queries (N..N+L-1) attend to image keys (if img_present[b]) + causal text keys
        S = N + L
        base = torch.zeros((S, S), dtype=torch.bool, device=device)
        base[:N, :N] = True
        base[N:, :N] = True
        base[N:, N:] = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device))
        if img_present is None:
            attn = base[None, None, :, :]
        else:
            attn = base[None, None, :, :].expand(B, 1, S, S).clone()
            drop = ~img_present
            if drop.any():
                attn[drop, :, N:, :N] = False

        h = self.gen_backbone(seq, attention_mask=attn, positions=pos)
        return self.gen_lm_head(h[:, N:])

    def forward_order_t2i(
        self,
        z_img_noisy: torch.Tensor,
        t_noise: torch.Tensor,
        text_ids: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        txt_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Order B: `[text (L) -> noisy_img (N)]` -> hidden states (B, N, D) predicting `sg(z_img)`."""
        B, N, _ = z_img_noisy.shape
        device = z_img_noisy.device
        t_emb = self.gen_time_mlp(t_noise.float()[:, None, None]).to(z_img_noisy.dtype)
        x_img = z_img_noisy + t_emb + self.gen_mod_img
        pos_img = torch.arange(1, N + 1, device=device).expand(B, N)

        if text_ids is None or text_mask is None:
            return self.gen_backbone(x_img, attention_mask=None, positions=pos_img)

        L = text_ids.size(1)
        x_txt = self.gen_tok_emb(text_ids) + self.gen_mod_txt
        pos_txt = (self.gen_backbone.text_offset + torch.arange(L, device=device)).expand(B, L)
        seq = torch.cat([x_txt, x_img], dim=1)  # (B, L + N, D)
        pos = torch.cat([pos_txt, pos_img], dim=1)

        # Block-causal mask (B, 1, L+N, L+N):
        #   - Text queries (0..L-1) attend bidirectionally to valid text keys (+ self for pad safety)
        #   - Noisy image queries (L..L+N-1) attend to valid text keys (if txt_present) + all noisy image keys
        S = L + N
        attn = torch.zeros((B, 1, S, S), dtype=torch.bool, device=device)
        txt_k = text_mask[:, None, None, :]  # (B, 1, 1, L)
        eye_l = torch.eye(L, dtype=torch.bool, device=device)[None, None, :, :]
        attn[:, :, :L, :L] = txt_k | eye_l
        attn[:, :, L:, L:] = True
        if txt_present is None:
            attn[:, :, L:, :L] = txt_k.expand(B, 1, N, L)
        else:
            valid_t_for_img = (text_mask & txt_present[:, None])[:, None, None, :]
            attn[:, :, L:, :L] = valid_t_for_img.expand(B, 1, N, L)

        h = self.gen_backbone(seq, attention_mask=attn, positions=pos)
        return h[:, L:]

    @torch.no_grad()
    def ar_log_probs_from_img_z(
        self,
        z_img: torch.Tensor | None,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-token exact log P(t_k | t_<k, img) of shape (B, L), zeroed on pad slots."""
        B, L = text_ids.shape
        logits = self.forward_order_i2t(z_img, text_ids, text_mask, img_present=None)
        tok_lp = -F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), text_ids.reshape(-1), reduction="none")
        return tok_lp.float().reshape(B, L) * text_mask.float()

    def _sym_kl_ppmi(self, pred: torch.Tensor, target: torch.Tensor, G: int) -> torch.Tensor:
        B = pred.size(0)
        S = pred.reshape(B // G, G, G)
        T = target.reshape(B // G, G, G) / self.cfg.kl_temp
        q_row = F.softmax(T, dim=-1)
        q_col = F.softmax(T, dim=-2)
        kl_row = (q_row * (F.log_softmax(T, dim=-1) - F.log_softmax(S, dim=-1))).sum(dim=-1).mean()
        kl_col = (q_col * (F.log_softmax(T, dim=-2) - F.log_softmax(S, dim=-2))).sum(dim=-2).mean()
        kl = 0.5 * (kl_row + kl_col)
        ppmi = F.mse_loss(pred, target.clamp(min=self.cfg.pmi_floor))
        return kl + 0.1 * ppmi

    def forward(
        self,
        patches: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        repr_weight_scale: float = 1.0,
        media_targets: torch.Tensor | None = None,
        text_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        B, N, _ = patches.shape
        L = text_ids.size(1)
        device = patches.device
        losses: dict[str, torch.Tensor] = {}

        # ---------------- 1. Unified LeT Generative Step (Order A: I->T + Order B: T->I)
        z_img = self.embed_gen_patches(patches)  # (B, N, D) — input gradients flow here!
        z_img_tgt = z_img.detach()               # strict stop-gradient on targets (NEPA/LeT!)

        if self.training and not bool(self.gen_codebook_ready.item()):
            with torch.no_grad():
                from src.models.iter2_teacher import spherical_kmeans_init
                codes = spherical_kmeans_init(
                    z_img_tgt.float().reshape(-1, cfg.enc_dim), num_codes=cfg.let_num_codes, n_iters=6, seed=17
                )
                self.gen_let_head.init_codebook(codes)
                self.gen_codebook_ready.fill_(True)

        # Order A: [clean_img -> text] (discrete AR with 5% image dropout)
        img_keep = torch.rand((B,), device=device) >= cfg.cond_drop
        logits_t = self.forward_order_i2t(z_img, text_ids, text_mask, img_present=img_keep)
        ce = F.cross_entropy(
            logits_t.reshape(-1, cfg.vocab_size),
            text_ids.reshape(-1),
            reduction="none",
            label_smoothing=cfg.text_label_smoothing,
        ).reshape(B, L) * text_mask.float()
        loss_gen_text = ce.sum() / text_mask.float().sum().clamp(min=1.0)
        losses["gen_text"] = loss_gen_text

        # Order B: [text -> noisy_img] (50% partial embedding denoising t~U(0.4, 0.95), 50% pure mask t=1.0!)
        txt_keep = torch.rand((B,), device=device) >= cfg.cond_drop
        is_full_mask = torch.rand((B,), device=device) < 0.5
        t_cont = torch.empty((B,), device=device).uniform_(0.4, 0.95)
        t_noise = torch.where(is_full_mask, torch.ones_like(t_cont), t_cont)
        eps = torch.randn_like(z_img)
        z_noisy_cont = (1.0 - t_noise[:, None, None].to(z_img.dtype)) * z_img + t_noise[:, None, None].to(z_img.dtype) * eps
        mask_img = self.gen_img_mask_tok.expand(B, N, -1).to(z_img.dtype)
        z_noisy = torch.where(is_full_mask[:, None, None], mask_img, z_noisy_cont)

        h_img = self.forward_order_t2i(z_noisy, t_noise, text_ids=text_ids, text_mask=text_mask, txt_present=txt_keep)
        loss_gen_media = self.gen_let_head.nll(z_img_tgt, h_img).mean()
        losses["gen_media"] = loss_gen_media

        # Light pixel reconstruction anchor on partial-noise rows so linear patch embedder stays visually grounded
        loss_pix = F.mse_loss(self.gen_pixel_recon(h_img).float(), patches.float())
        losses["pixel_recon"] = loss_pix

        if repr_weight_scale <= 0.0:
            zero = patches.new_zeros(())
            losses["repr_i2t"] = zero
            losses["repr_t2i"] = zero
            losses["total"] = cfg.w_gen_text * loss_gen_text + cfg.w_gen_media * loss_gen_media + cfg.w_pixel_recon * loss_pix
            return losses

        # ---------------- 2. Decoupled Fast Dual-Encoder Student Distilling Unified LeT PMI
        G = min(cfg.k_neg + 1, B)
        while G > 1 and (B % G != 0):
            G -= 1
        row_perm = torch.randperm(B, device=device)
        blocks = row_perm.reshape(B // G, G)
        pair_idx = blocks.repeat_interleave(G, dim=0)  # (B, G)

        r_i = self.encode_media(patches)
        r_t = self.encode_text(text_ids, text_mask)
        scale = self.log_repr_scale.exp().clamp(0.5, 50.0).sqrt()
        r_i_sc = F.normalize(r_i, dim=-1) * scale
        r_t_sc = F.normalize(r_t, dim=-1) * scale
        pred_cm = torch.einsum("bd,bcd->bc", r_i_sc[row_perm], r_t_sc[pair_idx])  # (B, G)

        # 2a. Detached I->T PMI from Unified LeT (Order A, leave-one-out batch_lme + MI token weighting!)
        loss_i2t = patches.new_zeros(())
        if cfg.w_i2t > 0:
            with torch.no_grad():
                z_img_ord = z_img_tgt[row_perm]
                flat_m = torch.arange(B, device=device).repeat_interleave(G)
                flat_t = pair_idx.reshape(-1)
                chunk = max(1, cfg.pmi_eval_chunk)
                lp_chunks = []
                for s in range(0, flat_t.numel(), chunk):
                    mi, ti = flat_m[s : s + chunk], flat_t[s : s + chunk]
                    lp_chunks.append(self.ar_log_probs_from_img_z(z_img_ord[mi], text_ids[ti], text_mask[ti]))
                lp_tok = torch.cat(lp_chunks, dim=0).double().reshape(B // G, G, G, L)
                eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :, None]
                prior_tok = torch.logsumexp(lp_tok.masked_fill(eye, -float("inf")), dim=1, keepdim=True) - math.log(G - 1)
                pmi_tok = lp_tok - prior_tok
                if cfg.pmi_mi_token_weight:
                    valid_tok = text_mask[blocks].double()  # (B//G, G, L)
                    tok_std = lp_tok.std(dim=1, unbiased=False) * valid_tok
                    mean_std = (tok_std.sum(dim=-1, keepdim=True) / valid_tok.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(1e-4)
                    raw_w = (tok_std + cfg.pmi_mi_weight_floor * mean_std) * valid_tok
                    w_mean = (raw_w.sum(dim=-1, keepdim=True) / valid_tok.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(1e-6)
                    w_tok = raw_w / w_mean
                    pmi_i2t = (pmi_tok * w_tok[:, None, :, :]).sum(dim=-1).reshape(B, G).float()
                else:
                    pmi_i2t = pmi_tok.sum(dim=-1).reshape(B, G).float()
            loss_i2t = self._sym_kl_ppmi(pred_cm, pmi_i2t, G)
            diag_i = torch.diagonal(pmi_i2t.reshape(B // G, G, G), dim1=1, dim2=2)
            losses["pmi_i2t_pos"] = diag_i.mean().detach()
            losses["pmi_i2t_neg"] = pmi_i2t.mean().detach()
        losses["repr_i2t"] = loss_i2t

        # 2b. Detached T->I PMI from Unified LeT (Order B at t=1.0 pure mask -> 16x FAST text-only pass!)
        loss_t2i = patches.new_zeros(())
        if cfg.w_t2i > 0:
            with torch.no_grad():
                t_one = torch.ones((B,), device=device)
                h_t_all = self.forward_order_t2i(
                    self.gen_img_mask_tok.expand(B, N, -1).to(z_img_tgt.dtype),
                    t_one,
                    text_ids=text_ids,
                    text_mask=text_mask,
                    txt_present=None,
                )  # (B, N, D) — ONLY B passes instead of B*G!
                p_rep = max(1, min(cfg.mar_p_repeat, N))
                p_idx = torch.rand((B, N), device=device).argsort(dim=1)[:, :p_rep]
                b_ar = torch.arange(B, device=device)[:, None]
                p_tgt = z_img_tgt[row_perm][b_ar, p_idx]  # (B, P_rep, D)
                tk_p = self.gen_let_head.precompute_target_kernel(p_tgt)
                lp_cols = [
                    self.gen_let_head.log_prob(None, h_t_all[pair_idx[:, c_idx]][b_ar, p_idx], target_kernel=tk_p)
                    for c_idx in range(G)
                ]
                lp_c_p = torch.stack(lp_cols, dim=1)  # (B, G, P_rep)
                blk_p = lp_c_p.double().reshape(B // G, G, G, p_rep)
                eye = torch.eye(G, dtype=torch.bool, device=device)[None, :, :, None]
                prior_row_p = (
                    torch.logsumexp(blk_p.masked_fill(eye, -float("inf")), dim=2, keepdim=True) - math.log(G - 1)
                )
                pmi_p_all = (blk_p - prior_row_p).reshape(B, G, p_rep).to(lp_c_p.dtype)
                scale_m = math.sqrt(float(N)) if cfg.t2i_pmi_scale_mode == "sqrt_n_masked" else float(N)
                pmi_t2i = pmi_p_all.mean(dim=-1) * scale_m  # (B, G)
            gamma = self.log_t2i_scale.exp().clamp(0.01, 100.0)
            loss_t2i = self._sym_kl_ppmi(gamma * pred_cm, pmi_t2i, G)
            diag_t = torch.diagonal(pmi_t2i.reshape(B // G, G, G), dim1=1, dim2=2)
            losses["pmi_t2i_pos"] = diag_t.mean().detach()
            losses["pmi_t2i_neg"] = pmi_t2i.mean().detach()
        losses["repr_t2i"] = loss_t2i

        losses["total"] = (
            cfg.w_gen_text * loss_gen_text
            + cfg.w_gen_media * loss_gen_media
            + cfg.w_pixel_recon * loss_pix
            + repr_weight_scale * (cfg.w_i2t * loss_i2t + cfg.w_t2i * loss_t2i)
        )
        return losses
