"""Comprehensive PyTorch Lightning evaluation callbacks for Stage 1 MONET shootout.

Covers all decision readouts on CLIP and Multimodal RePR:
  1. Full-pool fast retrieval on 4 galleries (monet_heldout, monet_florence, flickr30k, coco)
     across 3 readouts: native, cosine, and bank-centred cosine.
  2. Representation & generative diagnostics: RankMe, modality gap, norms, G_T cond/uncond PPL, MAR gap.
  3. Slow standalone generative retrieval & prior calibration (raw_ll, trained uncond_pmi,
     100-img bank_prior_pmi, content_pmi, plus MAR T->I AUROC & corr(T->I, I->T) for Bidir).
  4. Zero-leakage full-pool Top-20 bank_z generative reranking (both i2t and t2i) on Flickr30K & MONET heldout.
  5. Compositional minimal-pair binding (attribute/color-relation swaps + word-order swaps on Flickr30K & COCO)
     evaluating BOTH fast dual-encoder and slow generative PMI!
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
import torch.nn.functional as F

from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import MultimodalRePR
from src.models.unified_let import UnifiedLeTWithStudent
from src.pmi import STOPWORDS, bank_prior_pmi, pmi_calibration_metrics, retrieval_metrics, untie

_ATTR_WORDS = {
    "red", "blue", "green", "yellow", "white", "black", "brown", "orange", "pink", "purple", "gray", "grey",
    "silver", "gold", "golden", "dark", "light", "bright", "tall", "short", "big", "large", "small", "little",
    "young", "old", "wooden", "metal", "glass", "plastic", "leather", "striped", "plaid", "blonde", "blond",
}
_REL_PATTERNS = [
    re.compile(r"^(.*?\b(?:a|an|the)\s+[a-z]+(?:\s+[a-z]+)?)\s+(holding|wearing|chasing|riding|carrying|pushing|pulling|beside|behind|near|next to|in front of|on top of)\s+((?:a|an|the)\s+[a-z]+(?:\s+[a-z]+)?)(.*)$", re.IGNORECASE),
]


def _swap_two_attrs(caption: str) -> str | None:
    """Swap two distinct attribute/color words in `caption` (exact same bag of words!)."""
    words = re.findall(r"[A-Za-z]+|[^A-Za-z]+", caption)
    found: list[tuple[int, str]] = []
    seen = set()
    for idx, tok in enumerate(words):
        low = tok.lower()
        if low in _ATTR_WORDS and low not in seen:
            found.append((idx, tok))
            seen.add(low)
            if len(found) == 2:
                break
    if len(found) < 2:
        return None
    (i1, t1), (i2, t2) = found
    swapped = list(words)
    # Preserve initial capitalization cleanly
    def _match_case(src: str, dst: str) -> str:
        return dst.capitalize() if src[:1].isupper() else dst.lower()
    swapped[i1] = _match_case(t1, t2)
    swapped[i2] = _match_case(t2, t1)
    out = "".join(swapped)
    return out if out.lower() != caption.lower() else None


def _swap_relation_nps(caption: str) -> str | None:
    """Swap two distinct noun phrases around an asymmetric action/spatial relation."""
    for pat in _REL_PATTERNS:
        m = pat.match(caption.strip())
        if m:
            prefix_np1, rel, np2, tail = m.groups()
            # Extract trailing NP1 (starts at last determiner)
            m_np1 = re.search(r"((?:a|an|the)\s+[a-z]+(?:\s+[a-z]+)?)$", prefix_np1, re.IGNORECASE)
            if not m_np1:
                continue
            np1 = m_np1.group(1)
            head = prefix_np1[: m_np1.start()]
            if np1.lower() == np2.lower():
                continue
            out = f"{head}{np2} {rel} {np1}{tail}"
            if out.lower() != caption.lower():
                return out
    return None


def _shuffle_content_words(caption: str, rng: random.Random) -> str | None:
    """Derange non-stopword content words while keeping stopwords and punctuation fixed (same BoW!)."""
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", caption)
    idxs = [i for i, p in enumerate(parts) if p.isalpha() and p.lower() not in STOPWORDS and len(p) > 2]
    if len(idxs) < 4:
        return None
    orig = [parts[i] for i in idxs]
    shuf = list(orig)
    for _ in range(8):
        rng.shuffle(shuf)
        if sum(a.lower() != b.lower() for a, b in zip(orig, shuf)) >= 3:
            break
    if shuf == orig:
        return None
    out = list(parts)
    for i, new_w in zip(idxs, shuf):
        old_w = parts[i]
        out[i] = new_w.capitalize() if old_w[:1].isupper() else new_w.lower()
    res = "".join(out)
    return res if res.lower() != caption.lower() else None


def build_compositional_swaps(
    rows: list[tuple[torch.Tensor, list[str], str]],
    max_pairs: int = 400,
    seed: int = 17,
) -> dict[str, tuple[list[torch.Tensor], list[str], list[str]]]:
    """Deterministically build attribute/relation-swap and word-order-shuffle minimal pairs from cached rows."""
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)

    attr_imgs, attr_pos, attr_neg = [], [], []
    ord_imgs, ord_pos, ord_neg = [], [], []

    for idx in order:
        img, caps, _ = rows[idx]
        if len(attr_imgs) < max_pairs:
            for cap in caps:
                neg = _swap_two_attrs(cap) or _swap_relation_nps(cap)
                if neg is not None:
                    attr_imgs.append(img)
                    attr_pos.append(cap)
                    attr_neg.append(neg)
                    break
        if len(ord_imgs) < max_pairs:
            for cap in caps:
                neg = _shuffle_content_words(cap, rng)
                if neg is not None:
                    ord_imgs.append(img)
                    ord_pos.append(cap)
                    ord_neg.append(neg)
                    break
        if len(attr_imgs) >= max_pairs and len(ord_imgs) >= max_pairs:
            break

    return {
        "swap_attr": (attr_imgs, attr_pos, attr_neg),
        "swap_order": (ord_imgs, ord_pos, ord_neg),
    }


def _rankme(Z: torch.Tensor) -> float:
    """RankMe effective rank (Garrido et al.): exp(entropy of normalized singular values)."""
    X = Z.float() - Z.float().mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    p = s / s.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def _rerank_topk_directional(
    S_fast: torch.Tensor,
    top_idx: torch.Tensor,
    slow_scores: torch.Tensor,
    bank_fast: torch.Tensor,
    bank_slow: torch.Tensor,
    alpha: float = 0.4,
) -> torch.Tensor:
    """Apply zero-leakage bank_z top-K reranking along dim 1 given precomputed slow scores on top_idx (N_q, K)."""
    mu_b, sd_b = bank_fast.double().mean(), bank_fast.double().std().clamp_min(1e-9)
    mu_l, sd_l = bank_slow.double().mean(), bank_slow.double().std().clamp_min(1e-9)
    B_top = S_fast.double().gather(1, top_idx)
    zB = (B_top - mu_b) / sd_b
    zL = (slow_scores.double() - mu_l) / sd_l
    fused_raw = (1.0 - alpha) * zB + alpha * zL
    margin = float(S_fast.double().max().item() - fused_raw.min().item()) + 50.0
    fused = fused_raw + margin
    out = S_fast.double().clone()
    out.scatter_(1, top_idx, fused)
    return out


def _rerank_topk_bidir(
    S_fast: torch.Tensor,
    top_idx: torch.Tensor,
    slow_i2t: torch.Tensor,
    slow_t2i: torch.Tensor,
    bank_fast: torch.Tensor,
    bank_i2t: torch.Tensor,
    bank_t2i: torch.Tensor,
    w_i2t: float = 0.30,
    w_t2i: float = 0.20,
) -> torch.Tensor:
    """Zero-leakage bank_z bidirectional top-K reranking fusing fast + I->T PMI + T->I PMI."""
    mu_b, sd_b = bank_fast.double().mean(), bank_fast.double().std().clamp_min(1e-9)
    mu_1, sd_1 = bank_i2t.double().mean(), bank_i2t.double().std().clamp_min(1e-9)
    mu_2, sd_2 = bank_t2i.double().mean(), bank_t2i.double().std().clamp_min(1e-9)
    zB = (S_fast.double().gather(1, top_idx) - mu_b) / sd_b
    z1 = (slow_i2t.double() - mu_1) / sd_1
    z2 = (slow_t2i.double() - mu_2) / sd_2
    fused_raw = (1.0 - w_i2t - w_t2i) * zB + w_i2t * z1 + w_t2i * z2
    margin = float(S_fast.double().max().item() - fused_raw.min().item()) + 50.0
    fused = fused_raw + margin
    out = S_fast.double().clone()
    out.scatter_(1, top_idx, fused)
    return out


class Stage1EvalCallback(pl.Callback):
    """Unified Stage 1 Lightning callback executing fast, slow, reranking, compositional, and diagnostic readouts."""

    def __init__(
        self,
        out_dir: str | Path,
        eval_every: int = 2500,
        slow_pool_n: int = 160,
        mar_pool_n: int = 48,
        rerank_k: int = 20,
        rerank_alpha: float = 0.4,
        comp_max_pairs: int = 300,
        smoke: bool = False,
    ):
        super().__init__()
        self.out_dir = Path(out_dir)
        self.eval_every = eval_every
        self.slow_pool_n = 16 if smoke else slow_pool_n
        self.mar_pool_n = 8 if smoke else mar_pool_n
        self.rerank_k = min(8, rerank_k) if smoke else rerank_k
        self.rerank_alpha = rerank_alpha
        self.comp_max_pairs = 24 if smoke else comp_max_pairs
        self.smoke = smoke
        self._comp_sets: dict[str, dict[str, tuple[list[torch.Tensor], list[str], list[str]]]] | None = None
        self._last_eval_step: int = -1

    def _ensure_comp_sets(self, galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]]):
        if self._comp_sets is not None:
            return
        self._comp_sets = {}
        for pool in ("flickr30k", "coco"):
            if pool in galleries:
                self._comp_sets[pool] = build_compositional_swaps(
                    galleries[pool], max_pairs=self.comp_max_pairs, seed=17
                )

    def _maybe_eval(self, trainer: pl.Trainer, pl_module: Stage1LitModule, force: bool = False):
        step = int(trainer.global_step)
        if not force:
            if step == self._last_eval_step:
                return
            if step > 0 and (step % self.eval_every != 0):
                return
        if step == self._last_eval_step:
            return
        self._last_eval_step = step
        self.run_full_eval(trainer, pl_module, step)

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        assert isinstance(pl_module, Stage1LitModule)
        step = int(trainer.global_step)
        if step > 0 and (self.out_dir / f"eval-step-{step:06d}.json").exists():
            self._last_eval_step = step
            return
        self._maybe_eval(trainer, pl_module, force=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        assert isinstance(pl_module, Stage1LitModule)
        if trainer.global_step > 0 and trainer.global_step % self.eval_every == 0:
            self._maybe_eval(trainer, pl_module, force=False)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        assert isinstance(pl_module, Stage1LitModule)
        self._maybe_eval(trainer, pl_module, force=True)

    @torch.no_grad()
    def run_full_eval(self, trainer: pl.Trainer, pl_module: Stage1LitModule, step: int):
        with pl_module.eager_eval():
            self._run_full_eval_impl(trainer, pl_module, step)

    @torch.no_grad()
    def _run_full_eval_impl(self, trainer: pl.Trainer, pl_module: Stage1LitModule, step: int):
        t0 = time.time()
        dm = trainer.datamodule
        galleries = dm.eval_galleries
        self._ensure_comp_sets(galleries)
        was_training = pl_module.training
        pl_module.eval()

        metrics: dict[str, float] = {}

        # ---------------- 0. Reference bank embeddings (zero-leakage centering & bank_z calibration)
        ref_rows = galleries["ref_bank"]
        ref_imgs = [r[0] for r in ref_rows]
        ref_caps = [r[1][0] for r in ref_rows]
        z_ref_i = pl_module.encode_images_list(ref_imgs)
        z_ref_t = pl_module.encode_texts_list(ref_caps)
        ref_i_mean = z_ref_i.mean(0, keepdim=True)
        ref_t_mean = z_ref_t.mean(0, keepdim=True)

        # ---------------- 1. Representation & Generative Diagnostics
        metrics["diag/rankme_img"] = _rankme(z_ref_i)
        metrics["diag/rankme_txt"] = _rankme(z_ref_t)
        zi_n = F.normalize(z_ref_i, dim=-1)
        zt_n = F.normalize(z_ref_t, dim=-1)
        metrics["diag/modality_gap"] = float((zi_n.mean(0) - zt_n.mean(0)).norm().item())
        metrics["diag/norm_img"] = float(z_ref_i.norm(dim=-1).mean().item())
        metrics["diag/norm_txt"] = float(z_ref_t.norm(dim=-1).mean().item())

        has_gt = isinstance(pl_module.net, (MultimodalRePR, UnifiedLeTWithStudent)) and pl_module.mcfg.w_gen_text > 0
        has_mar = isinstance(pl_module.net, (MultimodalRePR, UnifiedLeTWithStudent)) and pl_module.mcfg.w_gen_media > 0

        if has_gt:
            # G_T conditional vs unconditional perplexity on ref_bank
            pw = pl_module.slow_i2t_pairwise(ref_imgs, ref_caps)
            _, rmask = pl_module.tokenize(ref_caps, device=torch.device("cpu"))
            ntok = rmask.float().sum(dim=1).clamp_min(1.0)
            ll_c_tok = (pw["raw_ll"] / ntok).mean().item()
            ll_u_tok = ((pw["raw_ll"] - pw["uncond_pmi"]) / ntok).mean().item()
            metrics["diag/gt_ppl_cond"] = float(math.exp(min(20.0, -ll_c_tok)))
            metrics["diag/gt_ppl_uncond"] = float(math.exp(min(20.0, -ll_u_tok)))
            metrics["diag/gt_nats_gain_per_tok"] = float(ll_c_tok - ll_u_tok)

        # ---------------- 2. Fast Retrieval across ALL 4 Galleries (3 readouts each!)
        cached_embeds: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[str]]] = {}
        for pool_name in ("monet_heldout", "monet_florence", "flickr30k", "coco"):
            if pool_name not in galleries:
                continue
            rows = galleries[pool_name]
            imgs = [r[0] for r in rows]
            texts = [c for r in rows for c in r[1]]
            owner = torch.tensor([i for i, r in enumerate(rows) for _ in r[1]], dtype=torch.long)
            zi = pl_module.encode_images_list(imgs)
            zt = pl_module.encode_texts_list(texts)
            cached_embeds[pool_name] = (zi, zt, owner, imgs, texts)

            for readout in ("native", "cosine", "centered_cosine"):
                S = pl_module.fast_similarity_from_embeds(
                    zi.to(pl_module.device),
                    zt.to(pl_module.device),
                    mode=readout,
                    ref_img_mean=ref_i_mean.to(pl_module.device),
                    ref_txt_mean=ref_t_mean.to(pl_module.device),
                )
                rm = retrieval_metrics(S, owner=owner, prefix_m="i")
                del S
                for k_m, v_m in rm.items():
                    if k_m in ("i2t_R1", "i2t_R5", "i2t_R10", "t2i_R1", "t2i_R5", "t2i_R10", "mR", "auroc"):
                        metrics[f"fast_{readout}/{pool_name}/{k_m}"] = v_m

            # 2b. Sub-linear EqM-E Particle-ANN retrieval check on monet_heldout & flickr30k
            eh = getattr(pl_module.net, "energy_head", None)
            if eh is not None and pool_name in ("monet_heldout", "flickr30k"):
                from src.models.eqm_energy import particle_ann_retrieve

                n_q_part = min(200 if not self.smoke else 8, len(texts))
                first_cap_idx = [int((owner == i).nonzero()[0].item()) for i in range(min(n_q_part, len(imgs)))]
                zq_p = F.normalize(zt[first_cap_idx].to(pl_module.device, dtype=torch.float32), dim=-1)
                zi_p = F.normalize(zi.to(pl_module.device, dtype=torch.float32), dim=-1)
                with torch.inference_mode(False), torch.autocast(pl_module.device.type, enabled=False):
                    zq_p_g = zq_p.clone()
                    zi_p_g = zi_p.clone()
                    zt_p_g = F.normalize(zt.to(pl_module.device, dtype=torch.float32), dim=-1).clone()
                    k_part = 32 if not self.smoke else 4
                    # T->I particle dropping
                    z_parts = eh.descend_particles(
                        lambda z: eh.energy_pairs(z, zq_p_g[:, None, :].expand_as(z)),
                        n_queries=zq_p_g.size(0),
                        n_particles=12 if not self.smoke else 4,
                        steps=25 if not self.smoke else 6,
                        langevin_noise=0.15,
                        seed=17,
                    )
                    top_p, avg_u = particle_ann_retrieve(
                        z_parts,
                        zi_p_g,
                        exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_p_g[q : q + 1].expand_as(cand)),
                        k_per_particle=k_part,
                        top_k=10,
                    )
                    # I->T particle dropping
                    zx_q = zi_p_g[: zq_p_g.size(0)].clone()
                    extra_q_prior = 0.0 if eh.symmetric else 0.5
                    z_parts_i2t = eh.descend_particles(
                        lambda zq: eh.energy_pairs(zx_q[:, None, :].expand_as(zq), zq)
                        + (extra_q_prior * zq.pow(2).sum(dim=-1) if extra_q_prior > 0 else 0.0),
                        n_queries=zx_q.size(0),
                        n_particles=12 if not self.smoke else 4,
                        steps=25 if not self.smoke else 6,
                        langevin_noise=0.15,
                        seed=17,
                    )
                    top_p_i2t, avg_u_i2t = particle_ann_retrieve(
                        z_parts_i2t,
                        zt_p_g,
                        exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_q[q : q + 1].expand_as(cand), cand),
                        k_per_particle=k_part,
                        top_k=10,
                    )
                tgt_p = torch.arange(zq_p.size(0), device=pl_module.device)
                metrics[f"eqm_part/{pool_name}/t2i_R1"] = float((top_p[:, 0] == tgt_p).float().mean().item())
                metrics[f"eqm_part/{pool_name}/t2i_R5"] = float((top_p[:, :5] == tgt_p[:, None]).any(dim=1).float().mean().item())
                metrics[f"eqm_part/{pool_name}/t2i_R10"] = float((top_p[:, :10] == tgt_p[:, None]).any(dim=1).float().mean().item())
                metrics[f"eqm_part/{pool_name}/cand_frac"] = float(avg_u.item() / max(1, zi_p.size(0)))
                own_dev = owner.to(pl_module.device)
                hits_i2t = own_dev[top_p_i2t] == tgt_p[:, None]
                metrics[f"eqm_part/{pool_name}/i2t_R1"] = float(hits_i2t[:, 0].float().mean().item())
                metrics[f"eqm_part/{pool_name}/i2t_R5"] = float(hits_i2t[:, :5].any(dim=1).float().mean().item())
                metrics[f"eqm_part/{pool_name}/i2t_R10"] = float(hits_i2t[:, :10].any(dim=1).float().mean().item())
                metrics[f"eqm_part/{pool_name}/i2t_cand_frac"] = float(avg_u_i2t.item() / max(1, zt_p_g.size(0)))

        # ---------------- 3. Slow Standalone Generative Retrieval & Calibration + Full-Pool Top-20 Reranking
        if has_gt:
            # Bank calibration block (ref_bank imgs x ref_bank caps) for zero-leakage bank_z
            n_bk = min(len(ref_imgs), 64 if not self.smoke else 16)
            bank_fast = pl_module.fast_similarity_from_embeds(z_ref_i[:n_bk], z_ref_t[:n_bk], mode="native")
            bank_slow = pl_module.slow_i2t_token_logps(ref_imgs[:n_bk], ref_caps[:n_bk])
            use_bidir_rr = (
                has_mar
                and isinstance(pl_module.net, MultimodalRePR)
                and pl_module.mcfg.t2i_full_mask
                and pl_module.mcfg.media_head_type in ("let", "jem")
            )
            bank_mar = (
                pl_module.slow_mar_t2i_matrix(ref_imgs[:n_bk], ref_caps[:n_bk], mask_ratio=1.0, p_repeat=32)
                if use_bidir_rr
                else None
            )

            for pool_name in ("flickr30k", "monet_heldout"):
                if pool_name not in cached_embeds:
                    continue
                zi, zt, owner, imgs, texts = cached_embeds[pool_name]
                # 3a. Standalone slow matrix on fixed N=slow_pool_n 1-to-1 subset (includes bank_prior_pmi check!)
                n_sub = min(self.slow_pool_n, len(imgs))
                sub_imgs = imgs[:n_sub]
                # Take 1st caption per image for clean 1-to-1 slow matrix
                first_cap_idx = [int((owner == i).nonzero()[0].item()) for i in range(n_sub)]
                sub_caps = [texts[j] for j in first_cap_idx]

                S_fast_sub = pl_module.fast_similarity_from_embeds(zi[:n_sub], zt[first_cap_idx], mode="native")
                slow_sub = pl_module.slow_i2t_token_logps(sub_imgs, sub_caps)
                # Reference-bank prior PMI (llm-retrieval RDR-001 calibration comparison vs trained uncond_pmi!)
                bank_on_sub = pl_module.slow_i2t_token_logps(ref_imgs[:n_bk], sub_caps)["raw_ll"]
                slow_sub["bank_pmi"] = bank_prior_pmi(slow_sub["raw_ll"], bank_on_sub)

                for s_name, S_mat in (
                    ("fast_sub", S_fast_sub),
                    ("slow_raw_ll", slow_sub["raw_ll"]),
                    ("slow_uncond_pmi", slow_sub["uncond_pmi"]),
                    ("slow_bank_pmi", slow_sub["bank_pmi"]),
                    ("slow_content_pmi", slow_sub["content_pmi"]),
                ):
                    rm = retrieval_metrics(S_mat, prefix_m="i")
                    for k_m in ("i2t_R1", "t2i_R1", "mR", "auroc"):
                        metrics[f"{s_name}/{pool_name}_{n_sub}/{k_m}"] = rm[k_m]

                # 3b. Full-pool Top-K (K=20) bank_z Reranking in BOTH directions (i2t and t2i)!
                S_fast_full = pl_module.fast_similarity_from_embeds(zi, zt, mode="native")
                K = min(self.rerank_k, S_fast_full.size(1), S_fast_full.size(0))

                # i2t top-K captions per image
                top_i2t = S_fast_full.topk(K, dim=1).indices  # (N_img, K)
                slow_i2t = pl_module.slow_i2t_token_logps(imgs, texts, cand_idx=top_i2t, chunk=512)

                # t2i top-K images per caption -> build reverse cand_idx by transposing work
                top_t2i = S_fast_full.T.topk(K, dim=1).indices  # (N_txt, K)
                slow_t2i = self._score_t2i_pairs(pl_module, imgs, texts, top_t2i, chunk=512)

                for key_s in ("uncond_pmi", "content_pmi"):
                    S_rr_i2t = _rerank_topk_directional(
                        S_fast_full, top_i2t, slow_i2t[key_s], bank_fast, bank_slow[key_s], alpha=self.rerank_alpha
                    )
                    S_rr_t2i = _rerank_topk_directional(
                        S_fast_full.T, top_t2i, slow_t2i[key_s], bank_fast.T, bank_slow[key_s].T, alpha=self.rerank_alpha
                    ).T
                    rm_i2t = retrieval_metrics(S_rr_i2t, owner=owner, prefix_m="i", compute_auroc=False)
                    rm_t2i = retrieval_metrics(S_rr_t2i, owner=owner, prefix_m="i", compute_auroc=False)
                    for k_m in ("i2t_R1", "i2t_R5", "i2t_R10"):
                        metrics[f"rerank_{key_s}/{pool_name}/{k_m}"] = rm_i2t[k_m]
                    for k_m in ("t2i_R1", "t2i_R5", "t2i_R10"):
                        metrics[f"rerank_{key_s}/{pool_name}/{k_m}"] = rm_t2i[k_m]
                    metrics[f"rerank_{key_s}/{pool_name}/mR"] = float(
                        sum(
                            [rm_i2t["i2t_R1"], rm_i2t["i2t_R5"], rm_i2t["i2t_R10"],
                             rm_t2i["t2i_R1"], rm_t2i["t2i_R5"], rm_t2i["t2i_R10"]]
                        ) / 6.0
                    )

                if use_bidir_rr and bank_mar is not None:
                    mar_i2t = pl_module.slow_mar_t2i_matrix(
                        imgs, texts, cand_idx=top_i2t, mask_ratio=1.0, p_repeat=32, chunk=64
                    )
                    mar_t2i = self._score_t2i_mar_pairs(pl_module, imgs, texts, top_t2i, p_repeat=32)
                    # Bidirectional rerank (fast + content I->T + exact 100%-masked T->I) & T->I-only rerank
                    for rr_name, s_rr_i2t, s_rr_t2i in (
                        (
                            "rerank_bidir_pmi",
                            _rerank_topk_bidir(
                                S_fast_full, top_i2t, slow_i2t["content_pmi"], mar_i2t,
                                bank_fast, bank_slow["content_pmi"], bank_mar, w_i2t=0.30, w_t2i=0.20,
                            ),
                            _rerank_topk_bidir(
                                S_fast_full.T, top_t2i, slow_t2i["content_pmi"], mar_t2i,
                                bank_fast.T, bank_slow["content_pmi"].T, bank_mar.T, w_i2t=0.30, w_t2i=0.20,
                            ).T,
                        ),
                        (
                            "rerank_t2i_pmi",
                            _rerank_topk_directional(
                                S_fast_full, top_i2t, mar_i2t, bank_fast, bank_mar, alpha=0.40
                            ),
                            _rerank_topk_directional(
                                S_fast_full.T, top_t2i, mar_t2i, bank_fast.T, bank_mar.T, alpha=0.40
                            ).T,
                        ),
                    ):
                        rm_bi = retrieval_metrics(s_rr_i2t, owner=owner, prefix_m="i", compute_auroc=False)
                        rm_bt = retrieval_metrics(s_rr_t2i, owner=owner, prefix_m="i", compute_auroc=False)
                        for k_m in ("i2t_R1", "i2t_R5", "i2t_R10"):
                            metrics[f"{rr_name}/{pool_name}/{k_m}"] = rm_bi[k_m]
                        for k_m in ("t2i_R1", "t2i_R5", "t2i_R10"):
                            metrics[f"{rr_name}/{pool_name}/{k_m}"] = rm_bt[k_m]
                        metrics[f"{rr_name}/{pool_name}/mR"] = float(
                            sum(
                                [rm_bi["i2t_R1"], rm_bi["i2t_R5"], rm_bi["i2t_R10"],
                                 rm_bt["t2i_R1"], rm_bt["t2i_R5"], rm_bt["t2i_R10"]]
                            ) / 6.0
                        )

                # 3c. MAR T->I standalone diagnostic + cross-directional correlation corr(T->I, I->T)!
                if has_mar:
                    n_m = min(self.mar_pool_n, n_sub)
                    t2i_mr = 1.0 if pl_module.mcfg.t2i_full_mask else 0.85
                    S_mar = pl_module.slow_mar_t2i_matrix(
                        sub_imgs[:n_m], sub_caps[:n_m], n_mc=16, mask_ratio=t2i_mr, p_repeat=16
                    )
                    rm_mar = retrieval_metrics(S_mar, prefix_m="i")
                    for k_m in ("i2t_R1", "t2i_R1", "mR", "auroc"):
                        metrics[f"slow_mar_t2i/{pool_name}_{n_m}/{k_m}"] = rm_mar[k_m]
                    cal_cross = pmi_calibration_metrics(S_mar, slow_sub["uncond_pmi"][:n_m, :n_m])
                    metrics[f"diag/corr_mar_vs_ar/{pool_name}"] = cal_cross["spearman"]
                    metrics[f"diag/mar_pos_mean/{pool_name}"] = float(S_mar.diag().mean().item())
                    off_m = ~torch.eye(n_m, dtype=torch.bool)
                    metrics[f"diag/mar_neg_mean/{pool_name}"] = float(S_mar[off_m].mean().item())

        # ---------------- 4. Compositional Binding Minimal-Pair Evaluation (Flickr30K & COCO)
        for pool_name, comp_dict in (self._comp_sets or {}).items():
            for task_name, (c_imgs, c_pos, c_neg) in comp_dict.items():
                if not c_imgs:
                    continue
                zi_c = pl_module.encode_images_list(c_imgs)
                zp_c = pl_module.encode_texts_list(c_pos)
                zn_c = pl_module.encode_texts_list(c_neg)
                for readout in ("native", "centered_cosine"):
                    sp = pl_module.fast_similarity_from_embeds(
                        zi_c, zp_c, mode=readout, ref_img_mean=ref_i_mean, ref_txt_mean=ref_t_mean
                    ).diag()
                    sn = pl_module.fast_similarity_from_embeds(
                        zi_c, zn_c, mode=readout, ref_img_mean=ref_i_mean, ref_txt_mean=ref_t_mean
                    ).diag()
                    metrics[f"comp_{readout}/{pool_name}_{task_name}"] = float((sp > sn).float().mean().item())

                if has_gt:
                    gp = pl_module.slow_i2t_pairwise(c_imgs, c_pos)
                    gn = pl_module.slow_i2t_pairwise(c_imgs, c_neg)
                    for key_s in ("raw_ll", "uncond_pmi", "content_pmi"):
                        metrics[f"comp_slow_{key_s}/{pool_name}_{task_name}"] = float(
                            (gp[key_s] > gn[key_s]).float().mean().item()
                        )

                if has_mar and pool_name == "flickr30k":
                    n_mc_b = min(64 if not self.smoke else 8, len(c_imgs))
                    # Score true vs swapped caption for each image (K=2 per image!)
                    all_pair_txt = c_pos[:n_mc_b] + c_neg[:n_mc_b]
                    cand_pair = torch.stack(
                        [torch.arange(n_mc_b), torch.arange(n_mc_b) + n_mc_b], dim=1
                    )  # (n_mc_b, 2)
                    t2i_mr = 1.0 if pl_module.mcfg.t2i_full_mask else 0.85
                    S_mp = pl_module.slow_mar_t2i_matrix(
                        c_imgs[:n_mc_b], all_pair_txt, cand_idx=cand_pair, n_mc=16, mask_ratio=t2i_mr, p_repeat=16
                    )
                    metrics[f"comp_slow_mar/{pool_name}_{task_name}"] = float(
                        (S_mp[:, 0] > S_mp[:, 1]).float().mean().item()
                    )

        metrics["eval/elapsed_sec"] = round(time.time() - t0, 2)
        metrics["eval/step"] = float(step)

        # Log to W&B / Lightning logger + persist clean JSON snapshot
        if trainer.logger is not None:
            trainer.logger.log_metrics(metrics, step=step)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = self.out_dir / f"eval-step-{step:06d}.json"
        out_json.write_text(json.dumps(metrics, indent=2, sort_keys=True))

        # Crisp console summary
        f_fl = metrics.get("fast_native/flickr30k/mR", float("nan"))
        f_mh = metrics.get("fast_native/monet_heldout/mR", float("nan"))
        rr_fl = metrics.get("rerank_content_pmi/flickr30k/mR", float("nan"))
        b_f = metrics.get("comp_native/flickr30k_swap_attr", float("nan"))
        b_s = metrics.get("comp_slow_content_pmi/flickr30k_swap_attr", float("nan"))
        print(
            f"[Eval step={step}] ({metrics['eval/elapsed_sec']:.1f}s) "
            f"Flickr mR fast={f_fl:.4f} rerank={rr_fl:.4f} | MONET mR fast={f_mh:.4f} | "
            f"SwapAttr fast={b_f:.4f} slow={b_s:.4f}",
            flush=True,
        )

        if was_training:
            pl_module.train()

    @staticmethod
    @torch.inference_mode()
    def _score_t2i_pairs(
        pl_module: Stage1LitModule,
        imgs_u8: list[torch.Tensor],
        texts: list[str],
        top_t2i: torch.Tensor,
        chunk: int = 128,
    ) -> dict[str, torch.Tensor]:
        """Score (N_txt, K) candidate image indices `top_t2i` for each caption using G_T."""
        assert isinstance(pl_module.net, (MultimodalRePR, UnifiedLeTWithStudent))
        is_unified = isinstance(pl_module.net, UnifiedLeTWithStudent)
        from src.models.mrepr import patchify_images

        # Encode all images once
        mems, vals = [], []
        for i in range(0, len(imgs_u8), 64):
            x = torch.stack(imgs_u8[i : i + 64]).to(pl_module.device)
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            p = patchify_images(x, patch_size=16)
            with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
                if is_unified:
                    m = pl_module.net.embed_gen_patches(p)
                    v = torch.ones((m.size(0), m.size(1)), dtype=torch.bool, device=pl_module.device)
                else:
                    m, v = pl_module.net._encode_media_tokens(p, keep=None)
            mems.append(m.cpu())
            vals.append(v.cpu())
        mem_all = torch.cat(mems, dim=0)
        val_all = torch.cat(vals, dim=0)

        tids_all, tmask_all = pl_module.tokenize(texts, device=torch.device("cpu"))
        cmask_all = pl_module.content_vocab_mask.cpu()[tids_all] & tmask_all
        empty_c = ~cmask_all.any(dim=1)
        cmask_all[empty_c] = tmask_all[empty_c]

        use_let_txt = (not is_unified) and pl_module.mcfg.text_head_type == "let"
        zt_all = None
        if use_let_txt:
            zt_chunks = []
            for j in range(0, len(texts), 128):
                ti, tm = tids_all[j : j + 128].to(pl_module.device), tmask_all[j : j + 128].to(pl_module.device)
                zt = pl_module.extract_text_targets(ti, tm)
                assert zt is not None
                zt_chunks.append(zt.cpu())
            zt_all = torch.cat(zt_chunks, dim=0)

        use_mdlm = (not is_unified) and pl_module.mcfg.text_mode == "mdlm"
        n_mdlm_parts = max(2, pl_module.mcfg.mdlm_n_masks_eval)
        lp_u_toks = []
        for j in range(0, len(texts), 128):
            ti, tm = tids_all[j : j + 128].to(pl_module.device), tmask_all[j : j + 128].to(pl_module.device)
            with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
                if is_unified:
                    lp_u_toks.append(pl_module.net.ar_log_probs_from_img_z(None, ti, tm).float().cpu())
                elif use_mdlm:
                    lp_u_toks.append(
                        pl_module.net.text_gen.mdlm_partition_log_probs(ti, tm, media_mem=None, n_parts=n_mdlm_parts)
                        .float()
                        .cpu()
                    )
                elif use_let_txt:
                    assert zt_all is not None
                    lp_u_toks.append(
                        pl_module.net.text_gen.ar_let_log_probs(
                            ti, tm, zt_all[j : j + 128].to(pl_module.device), media_mem=None
                        )
                        .float()
                        .cpu()
                    )
                else:
                    lp_u_toks.append(pl_module.net.text_gen.ar_log_probs(ti, tm, media_mem=None).float().cpu())
        lp_u_tok = torch.cat(lp_u_toks, dim=0)

        N_t, K = top_t2i.shape
        flat_t = torch.arange(N_t).repeat_interleave(K)
        flat_m = top_t2i.reshape(-1).cpu()
        raw_out, pmi_out, cpmi_out = [], [], []
        for s in range(0, flat_t.numel(), chunk):
            mi, ti = flat_m[s : s + chunk], flat_t[s : s + chunk]
            with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
                if is_unified:
                    lp_c = pl_module.net.ar_log_probs_from_img_z(
                        mem_all[mi].to(pl_module.device),
                        tids_all[ti].to(pl_module.device),
                        tmask_all[ti].to(pl_module.device),
                    ).float().cpu()
                elif use_mdlm:
                    lp_c = (
                        pl_module.net.text_gen.mdlm_partition_log_probs(
                            tids_all[ti].to(pl_module.device),
                            tmask_all[ti].to(pl_module.device),
                            media_mem=mem_all[mi].to(pl_module.device),
                            media_valid=val_all[mi].to(pl_module.device),
                            n_parts=n_mdlm_parts,
                        )
                        .float()
                        .cpu()
                    )
                elif use_let_txt:
                    assert zt_all is not None
                    lp_c = (
                        pl_module.net.text_gen.ar_let_log_probs(
                            tids_all[ti].to(pl_module.device),
                            tmask_all[ti].to(pl_module.device),
                            zt_all[ti].to(pl_module.device),
                            media_mem=mem_all[mi].to(pl_module.device),
                            media_valid=val_all[mi].to(pl_module.device),
                        )
                        .float()
                        .cpu()
                    )
                else:
                    lp_c = pl_module.net.text_gen.ar_log_probs(
                        tids_all[ti].to(pl_module.device),
                        tmask_all[ti].to(pl_module.device),
                        media_mem=mem_all[mi].to(pl_module.device),
                        media_valid=val_all[mi].to(pl_module.device),
                    ).float().cpu()
            diff = lp_c - lp_u_tok[ti]
            raw_out.append(lp_c.sum(dim=1))
            pmi_out.append(diff.sum(dim=1))
            cpmi_out.append((diff * cmask_all[ti].float()).sum(dim=1))
        return {
            "raw_ll": torch.cat(raw_out).reshape(N_t, K),
            "uncond_pmi": torch.cat(pmi_out).reshape(N_t, K),
            "content_pmi": torch.cat(cpmi_out).reshape(N_t, K),
        }

    @staticmethod
    @torch.inference_mode()
    def _score_t2i_mar_pairs(
        pl_module: Stage1LitModule,
        imgs_u8: list[torch.Tensor],
        texts: list[str],
        top_t2i: torch.Tensor,
        p_repeat: int = 32,
    ) -> torch.Tensor:
        """Fast vectorized 100%-masked T->I MAR scoring for (N_txt, K) candidate image indices `top_t2i`."""
        from src.models.mrepr import patchify_images

        assert isinstance(pl_module.net, MultimodalRePR)
        use_let = pl_module.mcfg.media_head_type == "let"
        use_jem = pl_module.mcfg.media_head_type == "jem"
        assert use_let or use_jem
        N = pl_module.mcfg.num_patches
        g = torch.Generator().manual_seed(0)
        p_idx = torch.randperm(N, generator=g)[: min(p_repeat, N)].to(pl_module.device)
        scale_m = (
            1.0
            if pl_module.mcfg.t2i_pmi_scale_mode == "match_i2t"
            else (math.sqrt(float(N)) if pl_module.mcfg.t2i_pmi_scale_mode == "sqrt_n_masked" else float(N))
        )

        # 1. Precompute image patch targets p_tgt (N_img, P_rep, D_tgt or K) & unconditional lp0 (N_img, P_rep)
        zero_1 = torch.zeros((1, N, pl_module.mcfg.enc_dim), device=pl_module.device)
        empty_1 = torch.zeros((1, N), dtype=torch.bool, device=pl_module.device)
        with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
            dec_0_p = pl_module.net.media_gen.decode_slots(zero_1, empty_1, text_mem=None)[0, p_idx].float()

        tgts_list, lp0_list = [], []
        for i0 in range(0, len(imgs_u8), 64):
            x = torch.stack(imgs_u8[i0 : i0 + 64]).to(pl_module.device)
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            patches = patchify_images(x, patch_size=16)
            with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
                if pl_module.mcfg.online_ema_mode in ("let", "jem"):
                    m_tgt, _ = pl_module.net.extract_online_media_targets(patches, update_stats=False)
                else:
                    m_tgt = pl_module.extract_media_targets(patches)
                    m_tgt = patches if m_tgt is None else m_tgt
            pt = m_tgt[:, p_idx].float()
            if use_let:
                assert pl_module.net.media_gen.let_head is not None
                lp0 = pl_module.net.media_gen.let_head.log_prob(pt, dec_0_p[None].expand(pt.size(0), -1, -1))
            else:
                assert pl_module.net.media_gen.jem_head is not None
                lp0 = pl_module.net.media_gen.jem_head.expected_log_prob(pt, dec_0_p[None].expand(pt.size(0), -1, -1))
            tgts_list.append(pt.cpu())
            lp0_list.append(lp0.cpu())
        pt_all = torch.cat(tgts_list, dim=0)  # (N_img, P_rep, D_tgt or K)
        lp0_all = torch.cat(lp0_list, dim=0)  # (N_img, P_rep)

        # 2. Precompute text-only decoder states dec_t_p (N_txt, P_rep, D_dec)
        tids_all, tmask_all = pl_module.tokenize(texts, device=torch.device("cpu"))
        dec_t_list = []
        for j0 in range(0, len(texts), 64):
            ti = tids_all[j0 : j0 + 64].to(pl_module.device)
            tm = tmask_all[j0 : j0 + 64].to(pl_module.device)
            b = ti.size(0)
            with torch.autocast(pl_module.device.type, dtype=torch.bfloat16, enabled=(pl_module.device.type == "cuda")):
                tm_tok = pl_module.net._encode_text_tokens(ti, tm)
                dt = pl_module.net.media_gen.decode_slots(
                    zero_1.expand(b, -1, -1), empty_1.expand(b, -1), text_mem=tm_tok, text_valid=tm
                )[:, p_idx].float().cpu()
            dec_t_list.append(dt)
        dec_t_all = torch.cat(dec_t_list, dim=0)  # (N_txt, P_rep, D_dec)

        # 3. Score (N_txt, K) candidate images per text in batches of 32 texts
        N_t, K = top_t2i.shape
        out = torch.empty((N_t, K), dtype=torch.float32)
        for j0 in range(0, N_t, 32):
            j1 = min(N_t, j0 + 32)
            b_t = j1 - j0
            dt_b = dec_t_all[j0:j1].to(pl_module.device)  # (b_t, P_rep, D_dec)
            c_idx = top_t2i[j0:j1].cpu()  # (b_t, K)
            pt_c = pt_all[c_idx.reshape(-1)].to(pl_module.device).reshape(b_t, K, p_idx.numel(), -1)
            lp0_c = lp0_all[c_idx.reshape(-1)].to(pl_module.device).reshape(b_t, K, p_idx.numel())
            dt_exp = dt_b[:, None, :, :].expand(-1, K, -1, -1)
            if use_let:
                assert pl_module.net.media_gen.let_head is not None
                lpc = pl_module.net.media_gen.let_head.log_prob(pt_c, dt_exp)
            else:
                assert pl_module.net.media_gen.jem_head is not None
                lpc = pl_module.net.media_gen.jem_head.expected_log_prob(pt_c, dt_exp)
            out[j0:j1] = ((lpc - lp0_c).mean(dim=-1) * scale_m).float().cpu()
        return out
