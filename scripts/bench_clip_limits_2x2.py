"""2x2 + Ablations Synthetic Stress-Test Benchmark for CLIP Limitations & EqM-E Energy Fields.

Compares 6 matched models (identical RoPEViT encoders, repr_dim=16, B=128, 2500 steps):
  1. CLIP       (InfoNCE + Bilinear Cosine)
  2. MLP-CLIP   (InfoNCE + Nonlinear Neural Energy E_theta, NO EqM-E)
  3. EqM-CLIP   (InfoNCE + Explicit EqM-E Neural Energy)
  4. MRePR      (Pure Generative PMI: Online EMA+LeT + AR G_T + SymKL, Bilinear Cosine)
  5. MLP-MRePR  (Pure Generative PMI + Nonlinear Neural Energy E_theta, NO EqM-E)
  6. EqM-MRePR  (Pure Generative PMI + Explicit EqM-E Neural Energy)

Evaluates all 7 axes:
  1. 1-to-1 Specific Retrieval (R@1, mR; + Stage 2 G_T rerank for MRePR variants)
  2. Natural Multi-Mode Retrieval (4 disjoint visual modes per broad query: Prec@10, ModeCov@10, Particle-ANN)
  3. Zero-Shot Disjunction ("A OR B": Prec@10, ModeCov@10 — Cosine sum vs Cosine max-oracle vs EqM LSE)
  4. Zero-Shot Conjunction ("A AND B": Prec@5, Recall@10)
  5. Zero-Shot Negation ("A NOT B": Prec@5, Violation@5 — GD on A + Gradient Ascent on B)
  6. Attribute-Binding Swap ("red dog + blue car" vs "blue dog + red car")
  7. Warm-Start Local Editing (edit style_old -> style_new while preserving objects)
  8. Feature Suppression Linear Probe (uncaptioned 8-class hidden_factor) & RankMe
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.synthetic_clip_limits import (
    BOS_ID,
    MASK_ID,
    MAX_TEXT_LEN,
    PAD_ID,
    VOCAB_SIZE,
    SyntheticMultimodalWorld,
    WorldSpec,
)
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.mrepr import MRePRConfig, MultimodalRePR
from src.pmi.metrics import retrieval_metrics


def _rankme(z: torch.Tensor) -> float:
    """Effective rank exp(H(sigma)) of centered embeddings."""
    zf = z.detach().float()
    zf = zf - zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zf)
    p = s / s.sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum()
    return float(h.exp().item())


def _linear_probe_acc(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int = 8,
    reg: float = 1e-2,
) -> float:
    """Closed-form L2-regularized linear probe (exact, deterministic, fast)."""
    Xtr = F.normalize(z_train.detach().float(), dim=-1)
    Xte = F.normalize(z_test.detach().float(), dim=-1)
    # Add bias column
    Xtr = torch.cat([Xtr, torch.ones((Xtr.size(0), 1), device=Xtr.device)], dim=1)
    Xte = torch.cat([Xte, torch.ones((Xte.size(0), 1), device=Xte.device)], dim=1)
    Ytr = F.one_hot(y_train.to(Xtr.device), num_classes=num_classes).float()
    D = Xtr.size(1)
    W = torch.linalg.solve(Xtr.T @ Xtr + reg * torch.eye(D, device=Xtr.device), Xtr.T @ Ytr)
    pred = (Xte @ W).argmax(dim=-1)
    return float((pred == y_test.to(Xtr.device)).float().mean().item())


class UnifiedBenchModel(nn.Module):
    """Wraps our real MultimodalRePR encoders + optional EqMEnergyHead for clean 2x2 comparison."""

    def __init__(
        self,
        variant: str,
        repr_dim: int = 16,
        enc_dim: int = 96,
        enc_depth: int = 2,
        enc_heads: int = 4,
        w_eqm: float = 1.0,
    ):
        super().__init__()
        self.variant = variant
        self.use_gen = variant.startswith(("MRePR", "MLP-MRePR", "EqM-MRePR"))
        self.use_energy = variant.startswith(("MLP-", "EqM-"))
        self.use_eqm = variant.startswith("EqM-")
        self.eqm_sym = ("Sym" in variant) or ("PMIMW" in variant)
        self.eqm_detach_cond = ("Det" in variant) or ("PMIMW" in variant)
        self.eqm_pmi_mw = "PMIMW" in variant
        if "t035" in variant:
            self.eqm_pmi_temp = 0.35
        elif "t05" in variant:
            self.eqm_pmi_temp = 0.5
        else:
            self.eqm_pmi_temp = 1.0
        if variant == "EqM-CLIP-w02":
            self.w_eqm = 0.2
        elif self.eqm_sym:
            self.w_eqm = 0.25
        else:
            self.w_eqm = float(w_eqm)

        # Identical RoPEViT visual & text encoders across ALL 6 variants!
        cfg = MRePRConfig(
            patch_dim=32,
            num_patches=8,
            grid=(2, 4),
            vocab_size=VOCAB_SIZE,
            max_text_len=MAX_TEXT_LEN,
            bos_token_id=BOS_ID,
            mask_token_id=MASK_ID,
            pad_token_id=PAD_ID,
            enc_dim=enc_dim,
            enc_depth=enc_depth,
            enc_heads=enc_heads,
            repr_dim=repr_dim,
            mar_dec_dim=enc_dim,
            mar_dec_depth=2,
            mar_dec_heads=enc_heads,
            text_mode="ar",
            text_head_type="discrete",
            text_dec_depth=2,
            text_dec_heads=enc_heads,
            media_target_dim=enc_dim if self.use_gen else None,
            media_head_type="let" if self.use_gen else "flow",
            online_ema_mode="let" if self.use_gen else "none",
            let_num_codes=128,
            let_kappa=16.0,
            w_pixel_recon=0.5 if self.use_gen else 0.0,
            w_var_reg=0.1 if self.use_gen else 0.0,
            cond_drop=0.05,
            k_neg=31,
            pmi_norm="sum",
            pmi_prior_mode="batch_lme",
            repr_loss_type="sym_kl",
            kl_temp=0.35,
            repr_cosine=True,
            w_gen_text=1.0 if self.use_gen else 0.0,
            w_gen_media=1.0 if self.use_gen else 0.0,
            w_i2t=1.0 if self.use_gen else 0.0,
            w_t2i=0.0,
            w_i2i=0.0,
            w_infonce=0.0 if self.use_gen else 1.0,
            media_mask_ratio_cm=(0.0, 0.25),
            mar_mask_b_min=0.625,
        )
        self.backbone = MultimodalRePR(cfg)
        self.energy_head = (
            EqMEnergyHead(
                repr_dim=repr_dim,
                hidden_dim=192,
                num_blocks=3,
                eqm_cutoff=0.6,
                eqm_grad_scale=1.0,
                symmetric=self.eqm_sym,
            )
            if self.use_energy
            else None
        )

    def encode_media_norm(self, patches: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone.encode_media(patches).float(), dim=-1)

    def encode_media_backbone(self, patches: torch.Tensor) -> torch.Tensor:
        """Pooled shared visual encoder backbone E_I(x) (before the cross-modal projection head)."""
        toks, valid = self.backbone._encode_media_tokens(patches, keep=None)
        from src.utils.masking import masked_mean_pool
        return masked_mean_pool(toks, valid).float()

    def encode_text_norm(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone.encode_text(text_ids, text_mask).float(), dim=-1)

    def training_losses(
        self, patches: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor, ramp: float = 1.0
    ) -> dict[str, torch.Tensor]:
        B = patches.size(0)
        device = patches.device
        losses: dict[str, torch.Tensor] = {}

        if not self.use_gen:
            # Discriminative family: CLIP / MLP-CLIP / EqM-CLIP
            zm = self.encode_media_norm(patches)
            zt = self.encode_text_norm(text_ids, text_mask)
            if self.energy_head is None:
                sc = self.backbone.log_repr_scale.exp().clamp(0.5, 100.0)
                logits = sc * (zm @ zt.T)
            else:
                logits = self.energy_head.score_matrix(zm, zt)
            labels = torch.arange(B, device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            if self.use_eqm and self.energy_head is not None:
                if self.eqm_sym:
                    loss_eqm = self.energy_head.eqm_loss_bidir(
                        zm, zt, n_draws=2, detach_target=True, detach_cond=self.eqm_detach_cond
                    )
                else:
                    loss_eqm = self.energy_head.eqm_loss(
                        zm, zt, n_draws=2, detach_target=True, detach_cond=self.eqm_detach_cond
                    )
            else:
                loss_eqm = patches.new_zeros(())
            losses["nce"] = loss_nce
            losses["eqm"] = loss_eqm
            losses["total"] = loss_nce + self.w_eqm * loss_eqm
            return losses

        # Generative PMI family: MRePR / MLP-MRePR / EqM-MRePR (ZERO InfoNCE!)
        # 1. Run Online EMA+LeT + AR G_T generative forward cleanly; if using cosine MRePR, backbone computes all losses!
        if self.energy_head is None:
            out = self.backbone(patches, text_ids, text_mask, repr_weight_scale=ramp)
            out["eqm"] = patches.new_zeros(())
            return out

        # For MLP-MRePR / EqM-MRePR: run generative losses only inside backbone, then distill exact batch_lme PMI into E_theta!
        gen_out = self.backbone(patches, text_ids, text_mask, repr_weight_scale=0.0)
        # Fresh clean media/text encodings for representation + PMI
        m_toks, m_val = self.backbone._encode_media_tokens(patches, keep=None)
        t_toks = self.backbone._encode_text_tokens(text_ids, text_mask)
        from src.utils.masking import masked_mean_pool

        zm = F.normalize(self.backbone.repr_media_cm(masked_mean_pool(m_toks, m_val)).float(), dim=-1)
        zt = F.normalize(self.backbone.repr_text_cm(masked_mean_pool(t_toks, text_mask)).float(), dim=-1)

        # Unbiased random GxG blocks (G=32, K=31) for exact batch_lme I->T PMI
        pair_idx, block_g = self.backbone._build_pair_indices(B, device)
        G = block_g
        row_perm = torch.randperm(B, device=device)
        blocks = row_perm.reshape(B // G, G)
        pair_idx = blocks.repeat_interleave(G, dim=0)
        m_ord = m_toks.detach()[row_perm]
        v_ord = m_val[row_perm]
        pmi_i2t = self.backbone._estimate_i2t_pmi_pairs(
            m_ord, v_ord, text_ids, text_mask, pair_idx, block_g=G
        )  # (B, G)

        # Score every (row, col) pair in the GxG blocks via our explicit neural energy -alpha * E_theta(z_x, z_q)!
        zm_ord = zm[row_perm]  # (B, d)
        zm_rep = zm_ord[:, None, :].expand(B, G, -1).reshape(B * G, -1)
        zt_rep = zt[pair_idx].reshape(B * G, -1)
        pred_cm = self.energy_head.score_pairs(zm_rep, zt_rep).reshape(B, G)
        loss_i2t = self.backbone._cm_repr_loss(pred_cm, pmi_i2t, G)

        if self.use_eqm:
            if self.eqm_pmi_mw and ramp >= 1.0:
                n_blk = B // G
                d_r = zm.size(-1)
                n_draws_mw = 2
                pmi_blk = pmi_i2t.detach().float().reshape(n_blk, G, G)
                zm_blk = zm[blocks]  # (n_blk, G, d)
                zt_blk = zt[blocks]  # (n_blk, G, d)
                diag_ref = torch.arange(G, device=device)[None, :, None].expand(n_blk, G, n_draws_mw)

                probs_i = F.softmax(pmi_blk.transpose(1, 2) / self.eqm_pmi_temp, dim=-1)
                idx_i = torch.multinomial(probs_i.reshape(B, G), num_samples=n_draws_mw, replacement=True).reshape(n_blk, G, n_draws_mw)
                off_t2i = (idx_i != diag_ref).float().mean().detach()
                zx_t2i = torch.gather(zm_blk, 1, idx_i.reshape(n_blk, G * n_draws_mw).unsqueeze(-1).expand(-1, -1, d_r)).reshape(B * n_draws_mw, d_r)
                zq_t2i = zt_blk.unsqueeze(2).expand(n_blk, G, n_draws_mw, d_r).reshape(B * n_draws_mw, d_r)
                lx = self.energy_head.eqm_loss(zx_t2i, zq_t2i, n_draws=1, detach_target=True, detach_cond=self.eqm_detach_cond)

                probs_t = F.softmax(pmi_blk / self.eqm_pmi_temp, dim=-1)
                idx_j = torch.multinomial(probs_t.reshape(B, G), num_samples=n_draws_mw, replacement=True).reshape(n_blk, G, n_draws_mw)
                off_i2t = (idx_j != diag_ref).float().mean().detach()
                zq_i2t = torch.gather(zt_blk, 1, idx_j.reshape(n_blk, G * n_draws_mw).unsqueeze(-1).expand(-1, -1, d_r)).reshape(B * n_draws_mw, d_r)
                zx_i2t = zm_blk.unsqueeze(2).expand(n_blk, G, n_draws_mw, d_r).reshape(B * n_draws_mw, d_r)
                lq = self.energy_head.eqm_loss_q(zx_i2t, zq_i2t, n_draws=1, detach_target=True, detach_cond=self.eqm_detach_cond)
                loss_eqm = 0.5 * (lx + lq)
                losses["offdiag"] = 0.5 * (off_t2i + off_i2t)
            elif self.eqm_sym:
                loss_eqm = self.energy_head.eqm_loss_bidir(
                    zm, zt, n_draws=2, detach_target=True, detach_cond=self.eqm_detach_cond
                )
            else:
                loss_eqm = self.energy_head.eqm_loss(
                    zm, zt, n_draws=2, detach_target=True, detach_cond=self.eqm_detach_cond
                )
        else:
            loss_eqm = patches.new_zeros(())
        losses["gen_text"] = gen_out["gen_text"]
        losses["gen_media"] = gen_out["gen_media"]
        losses["repr_i2t"] = loss_i2t
        losses["eqm"] = loss_eqm
        losses["total"] = gen_out["total"] + ramp * (loss_i2t + self.w_eqm * loss_eqm)
        return losses

    def update_ema(self, step: int, max_steps: int) -> None:
        if self.use_gen:
            prog = min(1.0, float(step) / max(1, max_steps))
            m = 0.996 + (0.999 - 0.996) * 0.5 * (1.0 - math.cos(math.pi * prog))
            self.backbone.update_ema(momentum=m)


def _eval_mode_discovery(
    top_idx: torch.Tensor, valid_mask: torch.Tensor, mode_ids: torch.Tensor, n_modes: int = 4, k: int = 10
) -> tuple[float, float]:
    """Return (Precision@k, ModeCoverage@k) where ModeCoverage@k is fraction of the n_modes distinct modes hit in top-k."""
    Q = top_idx.size(0)
    precs, covs = [], []
    for q in range(Q):
        idxs = top_idx[q, :k]
        v = valid_mask[q, idxs]
        precs.append(float(v.float().mean().item()))
        hit_modes = mode_ids[q, idxs]
        hit_modes = hit_modes[hit_modes >= 0]
        uniq = int(torch.unique(hit_modes).numel())
        covs.append(float(uniq) / float(n_modes))
    return float(sum(precs) / Q), float(sum(covs) / Q)


def _eval_or_disjunction(top_idx: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, k: int = 10) -> tuple[float, float]:
    """Return (Precision@k for m1|m2, BothModesHit@k = fraction of queries hitting BOTH mode A and mode B in top-k)."""
    Q = top_idx.size(0)
    precs, both = [], []
    for q in range(Q):
        idxs = top_idx[q, :k]
        h1 = m1[q, idxs]
        h2 = m2[q, idxs]
        precs.append(float((h1 | h2).float().mean().item()))
        both.append(1.0 if (bool(h1.any()) and bool(h2.any())) else 0.0)
    return float(sum(precs) / Q), float(sum(both) / Q)


def _diverse_particle_top_k(
    z_particles: torch.Tensor,
    z_cat: torch.Tensor,
    exact_energy_fn,
    k: int = 10,
) -> tuple[torch.Tensor, float]:
    """Mode-preserving particle retrieval: pick best unique catalogue item per particle basin, then fill by union energy."""
    Q, S, _ = z_particles.shape
    zn_p = F.normalize(z_particles.float(), dim=-1)
    zn_c = F.normalize(z_cat.float(), dim=-1)
    sim = torch.einsum("qsd,nd->qsn", zn_p, zn_c)  # (Q, S, N)
    nn_idx = sim.topk(4, dim=-1).indices  # (Q, S, 4)

    out = torch.zeros((Q, k), dtype=torch.long, device=z_particles.device)
    uniq_counts = []
    for q in range(Q):
        # Compute exact energy on the tiny union of ANN candidates (< 6% of catalogue)
        uniq = torch.unique(nn_idx[q].reshape(-1))
        uniq_counts.append(int(uniq.numel()))
        with torch.no_grad():
            e_all = exact_energy_fn(q, zn_c[uniq])  # (U,)
        e_map = {int(u): float(e) for u, e in zip(uniq.tolist(), e_all.tolist())}

        # Sort particles by the best energy in their local neighborhood, then round-robin 1 item per distinct basin!
        p_best = []
        for s in range(S):
            cands = nn_idx[q, s].tolist()
            best_c = min(cands, key=lambda idx: e_map[idx])
            p_best.append((e_map[best_c], best_c, cands))
        p_best.sort(key=lambda x: x[0])

        chosen: list[int] = []
        seen: set[int] = set()
        for _, best_c, _ in p_best:
            if best_c not in seen:
                chosen.append(best_c)
                seen.add(best_c)
                if len(chosen) >= k:
                    break
        if len(chosen) < k:
            for u in sorted(uniq.tolist(), key=lambda idx: e_map[idx]):
                if u not in seen:
                    chosen.append(u)
                    seen.add(u)
                    if len(chosen) >= k:
                        break
        if len(chosen) < k:
            rest = torch.argsort(sim[q].max(dim=0).values, descending=True).tolist()
            for u in rest:
                if u not in seen:
                    chosen.append(u)
                    seen.add(u)
                    if len(chosen) >= k:
                        break
        out[q] = torch.tensor(chosen[:k], dtype=torch.long, device=z_particles.device)
    return out, float(sum(uniq_counts) / max(1, len(uniq_counts)))


@torch.no_grad()
def evaluate_model(
    model: UnifiedBenchModel,
    suite: dict[str, object],
    device: torch.device,
    n_particles: int = 24,
    gd_steps: int = 35,
) -> dict[str, float]:
    model.eval()
    cat = suite["catalogue"]
    cat_patches = cat["patches"].to(device)
    z_cat = model.encode_media_norm(cat_patches)  # (N_cat, d)
    N_cat = z_cat.size(0)
    eh = model.energy_head

    res: dict[str, float] = {}
    res["rankme_img"] = _rankme(z_cat)

    def _score_all(zq: torch.Tensor) -> torch.Tensor:
        """Return (N_cat, Q) compatibility score matrix (higher = better)."""
        if eh is None:
            return z_cat @ zq.T
        return eh.score_matrix(z_cat, zq)

    # ---------------- 1. 1-to-1 Specific Retrieval ----------------
    spec = suite["specific"]
    zq_spec = model.encode_text_norm(spec["ids"].to(device), spec["mask"].to(device))
    res["rankme_txt"] = _rankme(zq_spec)
    S_spec = _score_all(zq_spec)  # (N_cat, 256)
    owner_spec = spec["owner"].to(device)
    # T->I R@1 / R@5 / mRR over full 1024 catalogue
    col = torch.arange(zq_spec.size(0), device=device)
    own_s = S_spec[owner_spec, col]
    ranks = (S_spec > own_s[None, :]).sum(dim=0) + 1
    res["spec_t2i_R1"] = float((ranks <= 1).float().mean().item())
    res["spec_t2i_R5"] = float((ranks <= 5).float().mean().item())
    res["spec_t2i_mrr"] = float((1.0 / ranks.float()).mean().item())
    # Square 256x256 bidirectional mR
    m_sq = retrieval_metrics(S_spec[: zq_spec.size(0)], prefix_m="i", compute_auroc=False)
    res["spec_mR"] = m_sq["mR"]

    # Sub-linear Particle-ANN retrieval on 1-to-1 specific queries (for energy models)
    if eh is not None:
        Q_sp = zq_spec.size(0)
        z_p = eh.descend_particles(
            lambda z: eh.energy_pairs(z, zq_spec[:, None, :].expand_as(z)),
            n_queries=Q_sp,
            n_particles=12,
            steps=gd_steps,
            seed=1,
        )
        top_p, avg_u = particle_ann_retrieve(
            z_p,
            z_cat,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_spec[q : q + 1].expand_as(cand)),
            k_per_particle=4,
            top_k=5,
        )
        res["spec_part_R1"] = float((top_p[:, 0] == owner_spec).float().mean().item())
        res["spec_part_R5"] = float((top_p == owner_spec[:, None]).any(dim=1).float().mean().item())
        res["spec_part_cand_frac"] = float(avg_u.item() / N_cat)

    # Built-in Stage 2 generative rerank (G_T exact PMI) on top-32 for generative models!
    if model.use_gen:
        top32 = S_spec.topk(32, dim=0).indices.T  # (Q, 32)
        spec_ids_d = spec["ids"].to(device)
        spec_mask_d = spec["mask"].to(device)
        # Compute G_T conditional logp for top-32 candidates per query
        m_toks_all, m_val_all = model.backbone._encode_media_tokens(cat_patches, keep=None)
        lp_u = model.backbone.text_gen.ar_log_probs(spec_ids_d, spec_mask_d, media_mem=None).sum(dim=1)  # (Q,)
        rr_hits1, rr_hits5 = [], []
        for q in range(zq_spec.size(0)):
            c_idx = top32[q]
            t_rep = spec_ids_d[q : q + 1].expand(32, -1)
            tm_rep = spec_mask_d[q : q + 1].expand(32, -1)
            lp_c = model.backbone.text_gen.ar_log_probs(t_rep, tm_rep, media_mem=m_toks_all[c_idx], media_valid=None).sum(dim=1)
            pmi_c = lp_c - lp_u[q]
            order = c_idx[torch.argsort(pmi_c, descending=True)]
            tgt = int(owner_spec[q].item())
            rr_hits1.append(1.0 if int(order[0]) == tgt else 0.0)
            rr_hits5.append(1.0 if tgt in order[:5].tolist() else 0.0)
        res["spec_stage2_R1"] = float(sum(rr_hits1) / len(rr_hits1))
        res["spec_stage2_R5"] = float(sum(rr_hits5) / len(rr_hits5))

    # ---------------- 2. Natural Multi-Mode Retrieval (4 disjoint modes/query) ----------------
    mm = suite["multimode"]
    zq_mm = model.encode_text_norm(mm["ids"].to(device), mm["mask"].to(device))  # (16, d)
    S_mm = _score_all(zq_mm)  # (N_cat, 16)
    top_mm = S_mm.topk(10, dim=0).indices.T  # (16, 10)
    p_mm, cov_mm = _eval_mode_discovery(top_mm, mm["valid"].to(device), mm["mode_ids"].to(device), n_modes=4, k=10)
    res["mm_full_prec10"] = p_mm
    res["mm_full_cov10"] = cov_mm

    if eh is not None:
        Q_mm = zq_mm.size(0)
        z_p_mm = eh.descend_particles(
            lambda z: eh.energy_pairs(z, zq_mm[:, None, :].expand_as(z)),
            n_queries=Q_mm,
            n_particles=n_particles,
            steps=gd_steps,
            langevin_noise=0.25,
            seed=2,
        )
        top_p_mm, avg_u_mm = _diverse_particle_top_k(
            z_p_mm,
            z_cat,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_mm[q : q + 1].expand_as(cand)),
            k=10,
        )
        p_pm, cov_pm = _eval_mode_discovery(top_p_mm, mm["valid"].to(device), mm["mode_ids"].to(device), n_modes=4, k=10)
        res["mm_part_prec10"] = p_pm
        res["mm_part_cov10"] = cov_pm
        res["mm_part_cand_frac"] = avg_u_mm / N_cat
        # Measure distinct landing basins on natural 4-mode queries (cos < 0.85)
        sim_mm = torch.einsum("qsd,qtd->qst", z_p_mm, z_p_mm).cpu()
        basins_q = []
        for q in range(Q_mm):
            reps: list[int] = []
            for s in range(z_p_mm.size(1)):
                if not any(sim_mm[q, s, r].item() >= 0.85 for r in reps):
                    reps.append(s)
            basins_q.append(len(reps))
        res["mm_part_basins"] = float(sum(basins_q) / Q_mm)

    # ---------------- 3. Zero-Shot Disjunction ("A OR B") ----------------
    od = suite["or_disj"]
    zq1_or = model.encode_text_norm(od["q1_ids"].to(device), od["q1_mask"].to(device))
    zq2_or = model.encode_text_norm(od["q2_ids"].to(device), od["q2_mask"].to(device))
    m1_or, m2_or = od["m1"].to(device), od["m2"].to(device)
    if eh is None:
        # Standard single-vector query combination (centroid) + honest 2-query max oracle
        zq_sum = F.normalize(zq1_or + zq2_or, dim=-1)
        top_or = (z_cat @ zq_sum.T).topk(10, dim=0).indices.T
        p_or, b_or = _eval_or_disjunction(top_or, m1_or, m2_or, k=10)
        res["or_full_prec10"] = p_or
        res["or_full_both10"] = b_or
        # Two-query max oracle for fairness
        s_max = torch.maximum(z_cat @ zq1_or.T, z_cat @ zq2_or.T)
        top_or_m = s_max.topk(10, dim=0).indices.T
        p_om, b_om = _eval_or_disjunction(top_or_m, m1_or, m2_or, k=10)
        res["or_oracle_prec10"] = p_om
        res["or_oracle_both10"] = b_om
    else:
        beta = float(eh.log_score_scale.exp().clamp(1.0, 20.0).item())
        e1 = eh.energy_matrix(z_cat, zq1_or)  # (N_cat, Q)
        e2 = eh.energy_matrix(z_cat, zq2_or)
        # Smooth LogSumExp disjunction energy: E_OR = -(1/beta) * log(exp(-beta E1) + exp(-beta E2))
        e_or = -torch.logaddexp(-beta * e1, -beta * e2) / beta
        top_or = (-e_or).topk(10, dim=0).indices.T
        p_or, b_or = _eval_or_disjunction(top_or, m1_or, m2_or, k=10)
        res["or_full_prec10"] = p_or
        res["or_full_both10"] = b_or

        # Particle-ANN on smooth disjunction energy landscape!
        Q_or = zq1_or.size(0)
        z_p_or = eh.descend_particles(
            lambda z: -torch.logaddexp(
                -beta * eh.energy_pairs(z, zq1_or[:, None, :].expand_as(z)),
                -beta * eh.energy_pairs(z, zq2_or[:, None, :].expand_as(z)),
            ) / beta,
            n_queries=Q_or,
            n_particles=n_particles,
            steps=gd_steps,
            langevin_noise=0.25,
            seed=3,
        )
        top_p_or, _ = _diverse_particle_top_k(
            z_p_or,
            z_cat,
            exact_energy_fn=lambda q, cand: -torch.logaddexp(
                -beta * eh.energy_pairs(cand, zq1_or[q : q + 1].expand_as(cand)),
                -beta * eh.energy_pairs(cand, zq2_or[q : q + 1].expand_as(cand)),
            ) / beta,
            k=10,
        )
        p_po, b_po = _eval_or_disjunction(top_p_or, m1_or, m2_or, k=10)
        res["or_part_prec10"] = p_po
        res["or_part_both10"] = b_po

    # ---------------- 4. Zero-Shot Conjunction ("A AND B") ----------------
    ac = suite["and_conj"]
    zq1_and = model.encode_text_norm(ac["q1_ids"].to(device), ac["q1_mask"].to(device))
    zq2_and = model.encode_text_norm(ac["q2_ids"].to(device), ac["q2_mask"].to(device))
    v_and = ac["valid"].to(device)
    if eh is None:
        zq_and = F.normalize(zq1_and + zq2_and, dim=-1)
        top_and = (z_cat @ zq_and.T).topk(5, dim=0).indices.T
    else:
        e_and = eh.energy_matrix(z_cat, zq1_and) + eh.energy_matrix(z_cat, zq2_and)
        top_and = (-e_and).topk(5, dim=0).indices.T
        z_p_and = eh.descend_particles(
            lambda z: eh.energy_pairs(z, zq1_and[:, None, :].expand_as(z))
            + eh.energy_pairs(z, zq2_and[:, None, :].expand_as(z)),
            n_queries=zq1_and.size(0),
            n_particles=12,
            steps=gd_steps,
            seed=4,
        )
        top_p_and, _ = particle_ann_retrieve(
            z_p_and,
            z_cat,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq1_and[q : q + 1].expand_as(cand))
            + eh.energy_pairs(cand, zq2_and[q : q + 1].expand_as(cand)),
            k_per_particle=4,
            top_k=5,
        )
        res["and_part_prec5"] = float(
            sum(float(v_and[q, top_p_and[q]].float().mean().item()) for q in range(zq1_and.size(0))) / zq1_and.size(0)
        )
    res["and_full_prec5"] = float(
        sum(float(v_and[q, top_and[q]].float().mean().item()) for q in range(zq1_and.size(0))) / zq1_and.size(0)
    )

    # ---------------- 5. Zero-Shot Negation ("A NOT B") ----------------
    nn_d = suite["not_neg"]
    zq1_not = model.encode_text_norm(nn_d["q1_ids"].to(device), nn_d["q1_mask"].to(device))
    zq2_not = model.encode_text_norm(nn_d["q2_ids"].to(device), nn_d["q2_mask"].to(device))
    v_not = nn_d["valid"].to(device)
    viol_not = nn_d["violation"].to(device)
    gamma_not = 0.85
    if eh is None:
        zq_not = F.normalize(zq1_not - gamma_not * zq2_not, dim=-1)
        top_not = (z_cat @ zq_not.T).topk(5, dim=0).indices.T
    else:
        e_not = eh.energy_matrix(z_cat, zq1_not) - gamma_not * eh.energy_matrix(z_cat, zq2_not)
        top_not = (-e_not).topk(5, dim=0).indices.T
        z_p_not = eh.descend_particles(
            lambda z: eh.energy_pairs(z, zq1_not[:, None, :].expand_as(z))
            - gamma_not * eh.energy_pairs(z, zq2_not[:, None, :].expand_as(z)),
            n_queries=zq1_not.size(0),
            n_particles=12,
            steps=gd_steps,
            seed=5,
        )
        top_p_not, _ = particle_ann_retrieve(
            z_p_not,
            z_cat,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq1_not[q : q + 1].expand_as(cand))
            - gamma_not * eh.energy_pairs(cand, zq2_not[q : q + 1].expand_as(cand)),
            k_per_particle=4,
            top_k=5,
        )
        res["not_part_prec5"] = float(
            sum(float(v_not[q, top_p_not[q]].float().mean().item()) for q in range(zq1_not.size(0))) / zq1_not.size(0)
        )
        res["not_part_viol5"] = float(
            sum(float(viol_not[q, top_p_not[q]].float().mean().item()) for q in range(zq1_not.size(0))) / zq1_not.size(0)
        )
    res["not_full_prec5"] = float(
        sum(float(v_not[q, top_not[q]].float().mean().item()) for q in range(zq1_not.size(0))) / zq1_not.size(0)
    )
    res["not_full_viol5"] = float(
        sum(float(viol_not[q, top_not[q]].float().mean().item()) for q in range(zq1_not.size(0))) / zq1_not.size(0)
    )

    # ---------------- 6. Attribute-Binding Swap (SwapAttr) ----------------
    sw = suite["swap_attr"]
    zm_sw = model.encode_media_norm(sw["patches"].to(device))
    zp_sw = model.encode_text_norm(sw["pos_ids"].to(device), sw["pos_mask"].to(device))
    zn_sw = model.encode_text_norm(sw["neg_ids"].to(device), sw["neg_mask"].to(device))
    if eh is None:
        s_pos = (zm_sw * zp_sw).sum(dim=-1)
        s_neg = (zm_sw * zn_sw).sum(dim=-1)
    else:
        s_pos = eh.score_pairs(zm_sw, zp_sw)
        s_neg = eh.score_pairs(zm_sw, zn_sw)
    res["swap_attr_fast"] = float((s_pos > s_neg).float().mean().item())
    if model.use_gen:
        m_sw, _ = model.backbone._encode_media_tokens(sw["patches"].to(device), keep=None)
        lp_pos = model.backbone.text_gen.ar_log_probs(sw["pos_ids"].to(device), sw["pos_mask"].to(device), media_mem=m_sw).sum(dim=1)
        lp_neg = model.backbone.text_gen.ar_log_probs(sw["neg_ids"].to(device), sw["neg_mask"].to(device), media_mem=m_sw).sum(dim=1)
        lp_up = model.backbone.text_gen.ar_log_probs(sw["pos_ids"].to(device), sw["pos_mask"].to(device), media_mem=None).sum(dim=1)
        lp_un = model.backbone.text_gen.ar_log_probs(sw["neg_ids"].to(device), sw["neg_mask"].to(device), media_mem=None).sum(dim=1)
        res["swap_attr_stage2"] = float(((lp_pos - lp_up) > (lp_neg - lp_un)).float().mean().item())

    # ---------------- 7. Warm-Start Local Editing ----------------
    ed = suite["edit"]
    src_idx = ed["src_idx"].to(device)
    z_src = z_cat[src_idx]  # (Q_ed, d)
    zq_old = model.encode_text_norm(ed["old_ids"].to(device), ed["old_mask"].to(device))
    zq_new = model.encode_text_norm(ed["new_ids"].to(device), ed["new_mask"].to(device))
    ed_tgt = ed["target"].to(device)
    ed_pre = ed["preserve"].to(device)
    Q_ed = src_idx.size(0)
    if eh is None:
        z_ed = F.normalize(z_src + 0.8 * (zq_new - zq_old), dim=-1)
        sim_ed = z_cat @ z_ed.T  # (N_cat, Q_ed)
        # Exclude exact source item
        sim_ed[src_idx, torch.arange(Q_ed, device=device)] = -1e9
        top_ed = sim_ed.topk(5, dim=0).indices.T
        res["edit_succ5"] = float(sum(float(ed_tgt[q, top_ed[q]].float().mean().item()) for q in range(Q_ed)) / Q_ed)
        res["edit_pres5"] = float(sum(float(ed_pre[q, top_ed[q]].float().mean().item()) for q in range(Q_ed)) / Q_ed)
    else:
        lam_prox = 0.5
        z_p_ed = eh.descend_particles(
            lambda z: eh.energy_pairs(z, zq_new[:, None, :].expand_as(z))
            - eh.energy_pairs(z, zq_old[:, None, :].expand_as(z))
            + lam_prox * (z - z_src[:, None, :]).pow(2).sum(dim=-1),
            n_queries=Q_ed,
            n_particles=8,
            steps=25,
            step_size=0.20,
            init_z=z_src,
            init_noise=0.15,
            seed=6,
        )
        # Retrieve excluding source item
        def _edit_e(q: int, cand: torch.Tensor) -> torch.Tensor:
            e_val = (
                eh.energy_pairs(cand, zq_new[q : q + 1].expand_as(cand))
                - eh.energy_pairs(cand, zq_old[q : q + 1].expand_as(cand))
                + lam_prox * (cand - z_src[q : q + 1]).pow(2).sum(dim=-1)
            )
            return e_val

        top_p_ed, _ = particle_ann_retrieve(z_p_ed, z_cat, exact_energy_fn=_edit_e, k_per_particle=4, top_k=6)
        succs, press = [], []
        for q in range(Q_ed):
            cands = [int(i) for i in top_p_ed[q].tolist() if int(i) != int(src_idx[q])][:5]
            c_t = torch.tensor(cands, dtype=torch.long, device=device)
            succs.append(float(ed_tgt[q, c_t].float().mean().item()))
            press.append(float(ed_pre[q, c_t].float().mean().item()))
        res["edit_succ5"] = float(sum(succs) / Q_ed)
        res["edit_pres5"] = float(sum(press) / Q_ed)

    # ---------------- 8. Feature Suppression Linear Probe (Uncaptioned Hidden Factor: Head vs Backbone!) ----------------
    pt_tr, pt_te = suite["probe_train"], suite["probe_test"]
    z_tr = model.encode_media_norm(pt_tr["patches"].to(device))
    z_te = model.encode_media_norm(pt_te["patches"].to(device))
    res["hidden_probe_acc"] = _linear_probe_acc(z_tr, pt_tr["hidden"], z_te, pt_te["hidden"], num_classes=8)
    bb_tr = model.encode_media_backbone(pt_tr["patches"].to(device))
    bb_te = model.encode_media_backbone(pt_te["patches"].to(device))
    res["backbone_hidden_probe"] = _linear_probe_acc(bb_tr, pt_tr["hidden"], bb_te, pt_te["hidden"], num_classes=8)
    res["backbone_rankme"] = _rankme(model.encode_media_backbone(cat_patches))

    return res


def run_variant(
    variant: str,
    world: SyntheticMultimodalWorld,
    suite: dict[str, object],
    steps: int,
    batch_size: int,
    repr_dim: int,
    lr: float,
    w_eqm: float,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    model = UnifiedBenchModel(variant=variant, repr_dim=repr_dim, w_eqm=w_eqm).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.02)
    warm = max(1, steps // 10)

    t0 = time.perf_counter()
    for step in range(steps):
        if step < warm:
            lr_now = lr * float(step + 1) / warm
        else:
            prog = float(step - warm) / max(1, steps - warm)
            lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = world.sample_training_batch(batch_size, gen=gen)
        patches = batch["patches"].to(device)
        tids = batch["text_ids"].to(device)
        tmask = batch["text_mask"].to(device)

        ramp = min(1.0, float(step + 1) / warm)
        opt.zero_grad(set_to_none=True)
        out = model.training_losses(patches, tids, tmask, ramp=ramp)
        loss = out["total"]
        assert torch.isfinite(loss), f"Non-finite loss at step {step} for {variant}: {out}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema(step, steps)

        if (step + 1) % max(1, steps // 5) == 0 or step == steps - 1:
            parts = " ".join(f"{k}={float(v.item()):.3f}" for k, v in out.items() if k in ("total", "nce", "gen_text", "gen_media", "repr_i2t", "eqm", "offdiag"))
            print(f"[{variant:20s}] step {step+1:4d}/{steps} ({time.perf_counter()-t0:5.1f}s) | {parts}", flush=True)

    metrics = evaluate_model(model, suite, device=device)
    metrics["train_sec"] = float(time.perf_counter() - t0)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--repr-dim", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w-eqm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--variants", type=str, nargs="+", default=["CLIP", "MLP-CLIP", "EqM-CLIP", "MRePR", "MLP-MRePR", "EqM-MRePR"])
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/bench_clip_limits_2x2.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CLIP-Limitations 2x2 Benchmark | device={device} | steps={args.steps} | d={args.repr_dim} | B={args.batch_size} ===", flush=True)
    world = SyntheticMultimodalWorld(WorldSpec(seed=42))
    suite = world.build_eval_suite(n_catalogue=1024, seed=999)

    all_res: dict[str, dict[str, float]] = {}
    for v in args.variants:
        print(f"\n--- Running {v} ---", flush=True)
        all_res[v] = run_variant(
            variant=v,
            world=world,
            suite=suite,
            steps=args.steps,
            batch_size=args.batch_size,
            repr_dim=args.repr_dim,
            lr=args.lr,
            w_eqm=args.w_eqm,
            seed=args.seed,
            device=device,
        )
        print(f"[DONE {v}] " + " | ".join(f"{k}={val:.3f}" for k, val in sorted(all_res[v].items())), flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"args": vars(args), "results": all_res}, indent=2))
    print(f"\nSaved full results to {out_p}", flush=True)

    # Print crisp summary table
    cols = [
        ("SpecR1", "spec_t2i_R1"),
        ("PartR1", "spec_part_R1"),
        ("Stg2R1", "spec_stage2_R1"),
        ("MM_Cov", "mm_full_cov10"),
        ("MM_PCov", "mm_part_cov10"),
        ("MM_Bas", "mm_part_basins"),
        ("OR_Both", "or_full_both10"),
        ("OR_PBoth", "or_part_both10"),
        ("AND_P5", "and_full_prec5"),
        ("NOT_P5", "not_full_prec5"),
        ("SwapF", "swap_attr_fast"),
        ("EditS5", "edit_succ5"),
        ("RankMe", "rankme_img"),
    ]
    hdr = f"{'Variant':22s} | " + " | ".join(f"{n:>8s}" for n, _ in cols)
    print("\n" + hdr)
    print("-" * len(hdr))
    for v in args.variants:
        r = all_res[v]
        vals = [f"{r[k]:8.3f}" if k in r else f"{'—':>8s}" for _, k in cols]
        print(f"{v:22s} | " + " | ".join(vals))


if __name__ == "__main__":
    main()
