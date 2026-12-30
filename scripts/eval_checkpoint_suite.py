"""Standardized Modular Checkpoint Evaluation Suite for SharingIsCaring.

Runs any combination of evaluation suites on one or more saved Lightning checkpoints
(CLIP, EqM-CLIP, MRePR, EqM-MRePR, CoCa + EMA-LeT, Unified LeT) and writes a single
structured JSON + readable comparison scoreboard.

Suites (select via --suites all or comma-separated list):
  - retrieval      : Plain T->I & I->T R@1/R@5/R@10/mR/MRR on selected galleries
                     (fast_native, fast_cosine, fast_bank_centered — float64 exact)
  - eqm_particles  : EqM-only bidirectional (T->I & I->T) O(N) vs NAG vs NAG+Repulsion
                     particle retrieval (R@1/5/10/mR, % scanned, ms/query, basins)
  - eqm_sweeps     : EqM-only inference sweeps over particle count S, optimizer (GD/NAG/Adam/
                     Adam-Sph/NAG+Rep), descent steps T, repulsion strength, and shortlist k
  - slow_pmi       : Generative-only standalone PMI (raw_ll, uncond_pmi, bank_pmi, content_pmi)
                     + exact float64 Top-20 bank_z reranking (zero ref-bank overlap)
  - compositional  : SwapAttr & SwapOrder attribute/order binding on Flickr30K & COCO
  - multimode_or   : Category "A OR B" (strict disjoint A-only/B-only) + Caption "A OR B"
                     (Both@10, Any@10, Prec@10, MinMode@10) with single-vec CLIP, 2-query CLIP
                     control, EqM Full, EqM Particles, and EqM Particles+Repulsion
  - negation       : Concept "A NOT B" (Prec@5, Viol@5, ContrastAcc) with A-only control!
  - editing        : Real Latent Image Editing (Edit@5, Edit@10, Non-A Retention)
  - diagnostics    : Head/Backbone RankMe, modality gap, 32-concept linear probe AUROC, well spread
  - synthetic      : Dispatches scripts/bench_clip_limits_2x2.py (opt-in via --suites ...,synthetic)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from scripts.eval_eqm_clip_25k_vs_clip import build_category_or_pairs, build_real_edit_queries
from scripts.eval_eqm_optimizers_bidir import _rank_metrics_from_top, descend_with_optimizer
from scripts.eval_eqm_repulsion import count_distinct_basins, descend_with_repulsion
from scripts.eval_real_clip_limits import (
    _extract_img_concepts,
    _multilabel_linear_probe,
    _rankme,
    build_real_not_pairs,
    encode_backbone_list,
)
from src.callbacks.stage1_eval import (
    _rerank_topk_directional,
    build_compositional_swaps,
)
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule
from src.pmi.metrics import bank_prior_pmi, retrieval_metrics

DEFAULT_SUITES = (
    "retrieval",
    "eqm_particles",
    "eqm_sweeps",
    "slow_pmi",
    "compositional",
    "multimode_or",
    "negation",
    "editing",
    "diagnostics",
)
ALL_POOLS = ("monet_heldout", "monet_florence", "flickr30k", "coco")


def _disjoint_ref_bank(
    pool_name: str, galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]]
) -> list[tuple[torch.Tensor, list[str], str]]:
    """Return a 100-image reference bank guaranteed disjoint from `pool_name` (fixes Florence overlap!)."""
    if pool_name == "monet_florence":
        return galleries["monet_heldout"][:100]
    if pool_name == "monet_heldout":
        return galleries["monet_florence"][:100]
    return galleries["ref_bank"][:100]


def _encode_pool(
    lit: Stage1LitModule,
    rows: list[tuple[torch.Tensor, list[str], str]],
    device: torch.device,
) -> dict[str, Any]:
    imgs = [r[0] for r in rows]
    caps = [c for r in rows for c in r[1]]
    owner_list = [i for i, r in enumerate(rows) for _ in r[1]]
    owner = torch.tensor(owner_list, dtype=torch.long)
    with torch.no_grad():
        zi = lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32)
        zt = lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32)
    return {
        "imgs": imgs,
        "caps": caps,
        "owner_list": owner_list,
        "owner": owner,
        "zi": zi,
        "zt": zt,
        "zi_n": F.normalize(zi, dim=-1),
        "zt_n": F.normalize(zt, dim=-1),
    }


def _pack_retrieval(m: dict[str, float]) -> dict[str, float]:
    return {
        "mR": round(m["mR"], 5),
        "t2i_R1": round(m["t2i_R1"], 5),
        "t2i_R5": round(m["t2i_R5"], 5),
        "t2i_R10": round(m["t2i_R10"], 5),
        "t2i_mrr": round(m["t2i_mrr"], 5),
        "i2t_R1": round(m["i2t_R1"], 5),
        "i2t_R5": round(m["i2t_R5"], 5),
        "i2t_R10": round(m["i2t_R10"], 5),
        "i2t_mrr": round(m["i2t_mrr"], 5),
    }


# ---------------------------------------------------------------------------
# Unit Suite 1: Plain Retrieval (T->I & I->T R@1/R@5/R@10/mR across readouts)
# ---------------------------------------------------------------------------
def run_suite_retrieval(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pool, enc in encoded.items():
        zi, zt, owner = enc["zi"], enc["zt"], enc["owner"]
        # Strictly disjoint reference bank for bank-centered cosine
        ref_rows = _disjoint_ref_bank(pool, galleries)
        with torch.no_grad():
            zri = lit.encode_images_list([r[0] for r in ref_rows], batch_size=64).to(device, dtype=torch.float32)
            zrt = lit.encode_texts_list([r[1][0] for r in ref_rows], batch_size=64).to(device, dtype=torch.float32)
            S_nat = lit.fast_similarity_from_embeds(zi, zt, mode="native").cpu()
            S_cos = (enc["zi_n"] @ enc["zt_n"].T).cpu()
            zi_c = F.normalize(enc["zi_n"] - F.normalize(zri, dim=-1).mean(0, keepdim=True), dim=-1)
            zt_c = F.normalize(enc["zt_n"] - F.normalize(zrt, dim=-1).mean(0, keepdim=True), dim=-1)
            S_bkc = (zi_c @ zt_c.T).cpu()

        out[pool] = {
            "fast_native": _pack_retrieval(retrieval_metrics(S_nat, owner=owner, prefix_m="i", compute_auroc=False)),
            "fast_cosine": _pack_retrieval(retrieval_metrics(S_cos, owner=owner, prefix_m="i", compute_auroc=False)),
            "fast_bank_centered": _pack_retrieval(retrieval_metrics(S_bkc, owner=owner, prefix_m="i", compute_auroc=False)),
        }
    return out


# ---------------------------------------------------------------------------
# Unit Suite 2: EqM Particle Retrieval (T->I & I->T: Full O(N), NAG, NAG+Rep)
# ---------------------------------------------------------------------------
def run_suite_eqm_particles(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    device: torch.device,
    q_limit: int = 250,
    n_particles: int = 16,
    steps: int = 30,
    k_per_particle: int = 32,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    if eh is None:
        return {"skipped": "model has no EqM energy_head"}

    dim = eh.repr_dim
    out: dict[str, Any] = {}
    for pool, enc in encoded.items():
        zi_n, zt_n, owner, owner_list = enc["zi_n"], enc["zt_n"], enc["owner"], enc["owner_list"]
        N_img, N_txt = zi_n.size(0), zt_n.size(0)
        Q = min(q_limit, N_img)
        first_cap = [owner_list.index(i) for i in range(Q)]
        tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
        tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
        tgt_i2t = owner.to(device)[None, :] == torch.arange(Q, device=device)[:, None]

        with torch.no_grad():
            S_full = -eh.energy_matrix(zi_n, zt_n).cpu()
        m_full_t2i = _rank_metrics_from_top(S_full[:, first_cap].T.to(device).topk(10, dim=1).indices, tgt_t2i)
        m_full_i2t = _rank_metrics_from_top(S_full[:Q].to(device).topk(10, dim=1).indices, tgt_i2t)

        with torch.inference_mode(False):
            zi_g = zi_n.detach().clone()
            zt_g = zt_n.detach().clone()
            zq_t2i = zt_g[first_cap].clone()
            zx_i2t = zi_g[:Q].clone()

        def _pack_dir(m: dict[str, float], cf: float | None = None, ms_q: float | None = None, basins: float | None = None):
            d = {
                "R1": round(m["R1"], 5),
                "R5": round(m["R5"], 5),
                "R10": round(m["R10"], 5),
                "mR": round((m["R1"] + m["R5"] + m["R10"]) / 3.0, 5),
            }
            if cf is not None:
                d["cand_frac"] = round(cf, 5)
            if ms_q is not None:
                d["ms_per_q"] = round(ms_q, 3)
            if basins is not None:
                d["basins"] = round(basins, 2)
            return d

        # NAG T->I
        t0 = time.perf_counter()
        zp_t2i = descend_with_optimizer(
            lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
            n_queries=Q, dim=dim, device=device, opt_name="nag",
            n_particles=n_particles, steps=steps, lr=0.25, momentum=0.75, seed=seed,
        )
        top_t2i, u_t2i = particle_ann_retrieve(
            zp_t2i, zi_g,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
            k_per_particle=k_per_particle, top_k=10,
        )
        ms_t2i = (time.perf_counter() - t0) * 1000.0 / Q
        m_nag_t2i = _rank_metrics_from_top(top_t2i, tgt_t2i)
        b_nag_t2i = float(count_distinct_basins(zp_t2i).float().mean().item())

        # NAG+Repulsion T->I
        t0 = time.perf_counter()
        zp_t2i_r = descend_with_repulsion(
            lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
            n_queries=Q, dim=dim, device=device,
            n_particles=n_particles, steps=steps, lr=0.25, langevin_noise=0.35, rep_weight=0.50, seed=seed,
        )
        top_t2i_r, u_t2i_r = particle_ann_retrieve(
            zp_t2i_r, zi_g,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
            k_per_particle=k_per_particle, top_k=10,
        )
        ms_t2i_r = (time.perf_counter() - t0) * 1000.0 / Q
        m_rep_t2i = _rank_metrics_from_top(top_t2i_r, tgt_t2i)
        b_rep_t2i = float(count_distinct_basins(zp_t2i_r).float().mean().item())

        # I->T (NAG when symmetric, Adam-Spherical when asymmetric)
        extra_q = 0.0 if eh.symmetric else 0.5
        t0 = time.perf_counter()
        zp_i2t = descend_with_optimizer(
            lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq)
            + (extra_q * zq.pow(2).sum(dim=-1) if extra_q > 0 else 0.0),
            n_queries=Q, dim=dim, device=device,
            opt_name="nag" if eh.symmetric else "adam",
            n_particles=n_particles, steps=steps,
            lr=0.25 if eh.symmetric else 0.08,
            momentum=0.75, beta2=0.90, project_every_step=(not eh.symmetric), seed=seed,
        )
        top_i2t, u_i2t = particle_ann_retrieve(
            zp_i2t, zt_g,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(cand), cand),
            k_per_particle=k_per_particle, top_k=10,
        )
        ms_i2t = (time.perf_counter() - t0) * 1000.0 / Q
        m_nag_i2t = _rank_metrics_from_top(top_i2t, tgt_i2t)
        b_nag_i2t = float(count_distinct_basins(zp_i2t).float().mean().item())

        out[pool] = {
            "q_count": Q,
            "full_O_N": {"t2i": _pack_dir(m_full_t2i), "i2t": _pack_dir(m_full_i2t)},
            "part_nag": {
                "t2i": _pack_dir(m_nag_t2i, float(u_t2i.item() / N_img), ms_t2i, b_nag_t2i),
                "i2t": _pack_dir(m_nag_i2t, float(u_i2t.item() / N_txt), ms_i2t, b_nag_i2t),
            },
            "part_nag_rep05": {
                "t2i": _pack_dir(m_rep_t2i, float(u_t2i_r.item() / N_img), ms_t2i_r, b_rep_t2i),
            },
        }
    return out


# ---------------------------------------------------------------------------
# Unit Suite 2b: EqM Inference Sweeps (Particles S, Optimizers, Steps T, Repulsion, k)
# ---------------------------------------------------------------------------
def run_suite_eqm_sweeps(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    q_limit: int = 200,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    if eh is None:
        return {"skipped": "model has no EqM energy_head"}

    dim = eh.repr_dim
    # Run sweeps on Flickr30K (primary OOD benchmark with 1k imgs / 5k caps + Category OR!)
    pool = "flickr30k" if "flickr30k" in encoded else next(iter(encoded))
    enc = encoded[pool]
    rows = galleries[pool]
    zi_n, zt_n, owner, owner_list = enc["zi_n"], enc["zt_n"], enc["owner"], enc["owner_list"]
    N_img, N_txt = zi_n.size(0), zt_n.size(0)
    Q = min(q_limit, N_img)
    first_cap = [owner_list.index(i) for i in range(Q)]
    tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
    tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
    tgt_i2t = owner.to(device)[None, :] == torch.arange(Q, device=device)[:, None]

    with torch.inference_mode(False):
        zi_g = zi_n.detach().clone()
        zt_g = zt_n.detach().clone()
        zq_t2i = zt_g[first_cap].clone()
        zx_i2t = zi_g[:Q].clone()

    def _eval_t2i(zp: torch.Tensor, k_pp: int, t0: float) -> dict[str, float]:
        top, u = particle_ann_retrieve(
            zp, zi_g,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
            k_per_particle=k_pp, top_k=10,
        )
        ms = (time.perf_counter() - t0) * 1000.0 / Q
        m = _rank_metrics_from_top(top, tgt_t2i)
        return {
            "R1": round(m["R1"], 5),
            "R5": round(m["R5"], 5),
            "R10": round(m["R10"], 5),
            "mR": round((m["R1"] + m["R5"] + m["R10"]) / 3.0, 5),
            "cand_frac": round(float(u.item() / N_img), 5),
            "ms_per_q": round(ms, 3),
            "basins": round(float(count_distinct_basins(zp).float().mean().item()), 2),
        }

    # 1. Particle count sweep S in {1, 4, 16, 32, 64}
    sweep_S: dict[str, Any] = {}
    for S in (1, 4, 16, 32, 64):
        t0 = time.perf_counter()
        zp = descend_with_optimizer(
            lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
            n_queries=Q, dim=dim, device=device, opt_name="nag",
            n_particles=S, steps=30, lr=0.25, momentum=0.75, seed=seed,
        )
        sweep_S[f"S={S}"] = _eval_t2i(zp, k_pp=32, t0=t0)

    # 2. Optimizer sweep (T->I and I->T): gd, nag, adam, adam_sph, nag_rep
    sweep_opt: dict[str, Any] = {}
    opt_grid = [
        ("gd", dict(opt_name="gd", lr=0.40, momentum=0.0, project_every_step=False)),
        ("nag", dict(opt_name="nag", lr=0.25, momentum=0.75, project_every_step=False)),
        ("adam", dict(opt_name="adam", lr=0.08, momentum=0.0, beta2=0.90, project_every_step=False)),
        ("adam_sph", dict(opt_name="adam", lr=0.08, momentum=0.0, beta2=0.90, project_every_step=True)),
    ]
    extra_q = 0.0 if eh.symmetric else 0.5
    for oname, okw in opt_grid:
        t0 = time.perf_counter()
        zp_t = descend_with_optimizer(
            lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
            n_queries=Q, dim=dim, device=device, n_particles=16, steps=30, seed=seed, **okw,
        )
        res_t = _eval_t2i(zp_t, k_pp=32, t0=t0)

        t1 = time.perf_counter()
        zp_i = descend_with_optimizer(
            lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq)
            + (extra_q * zq.pow(2).sum(dim=-1) if extra_q > 0 else 0.0),
            n_queries=Q, dim=dim, device=device, n_particles=16, steps=30, seed=seed, **okw,
        )
        top_i, u_i = particle_ann_retrieve(
            zp_i, zt_g,
            exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(cand), cand),
            k_per_particle=32, top_k=10,
        )
        ms_i = (time.perf_counter() - t1) * 1000.0 / Q
        mi = _rank_metrics_from_top(top_i, tgt_i2t)
        sweep_opt[oname] = {
            "t2i": res_t,
            "i2t": {
                "R1": round(mi["R1"], 5),
                "R5": round(mi["R5"], 5),
                "R10": round(mi["R10"], 5),
                "mR": round((mi["R1"] + mi["R5"] + mi["R10"]) / 3.0, 5),
                "cand_frac": round(float(u_i.item() / N_txt), 5),
                "ms_per_q": round(ms_i, 3),
            },
        }

    # 3. Descent steps sweep T in {5, 10, 20, 30, 50}
    sweep_T: dict[str, Any] = {}
    for T in (5, 10, 20, 30, 50):
        t0 = time.perf_counter()
        zp = descend_with_optimizer(
            lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
            n_queries=Q, dim=dim, device=device, opt_name="nag",
            n_particles=16, steps=T, lr=0.25, momentum=0.75, seed=seed,
        )
        sweep_T[f"T={T}"] = _eval_t2i(zp, k_pp=32, t0=t0)

    # 4. Shortlist k_per_particle sweep k in {4, 8, 16, 32, 64} (reuses T=30 NAG particles!)
    zp_base = descend_with_optimizer(
        lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
        n_queries=Q, dim=dim, device=device, opt_name="nag",
        n_particles=16, steps=30, lr=0.25, momentum=0.75, seed=seed,
    )
    sweep_k: dict[str, Any] = {}
    for k_pp in (4, 8, 16, 32, 64):
        sweep_k[f"k={k_pp}"] = _eval_t2i(zp_base, k_pp=k_pp, t0=time.perf_counter())

    # 5. Repulsion strength sweep on Category "A OR B" (rep in {0.0, 0.25, 0.5, 1.0, 1.5})
    vocab, Y_con = _extract_img_concepts(rows, top_k=32)
    w2i = {w: idx for idx, w in enumerate(vocab)}
    prompts = [f"a photo of {w}" for w in vocab]
    with torch.no_grad():
        z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
    cat_or = build_category_or_pairs(vocab, Y_con, max_queries=80, seed=seed)
    Q_cor = len(cat_or)
    beta_or = 6.0
    with torch.inference_mode(False):
        z_pr_g = z_pr.detach().clone()
    zq_a = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
    zq_b = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)

    def _e_cat(z: torch.Tensor) -> torch.Tensor:
        ea = eh.energy_pairs(z, zq_a[:, None, :].expand_as(z))
        eb = eh.energy_pairs(z, zq_b[:, None, :].expand_as(z))
        return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

    def _ex_cat(q: int, cand: torch.Tensor) -> torch.Tensor:
        ea = eh.energy_pairs(cand, zq_a[q : q + 1].expand_as(cand))
        eb = eh.energy_pairs(cand, zq_b[q : q + 1].expand_as(cand))
        return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

    sweep_rep: dict[str, Any] = {}
    for rep_w in (0.0, 0.25, 0.5, 1.0, 1.5):
        zp_r = descend_with_repulsion(
            _e_cat, n_queries=Q_cor, dim=dim, device=device,
            n_particles=16, steps=30, lr=0.25, langevin_noise=0.50, rep_weight=rep_w, seed=seed,
        )
        top_r, u_r = particle_ann_retrieve(zp_r, zi_g, exact_energy_fn=_ex_cat, k_per_particle=32, top_k=10)
        p10, b10, minm = [], [], []
        for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
            t10 = top_r[qi].cpu()
            ha = int(only_a[t10].sum().item())
            hb = int(only_b[t10].sum().item())
            hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
            p10.append(hab / 10.0)
            b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
            minm.append(min(ha, hb) / 5.0)
        sweep_rep[f"rep={rep_w:.2f}"] = {
            "prec10": round(sum(p10) / Q_cor, 5),
            "both10": round(sum(b10) / Q_cor, 5),
            "minmode10": round(sum(minm) / Q_cor, 5),
            "cand_frac": round(float(u_r.item() / N_img), 5),
            "basins": round(float(count_distinct_basins(zp_r).float().mean().item()), 2),
        }

    return {
        "pool": pool,
        "q_count": Q,
        "particles_S": sweep_S,
        "optimizers": sweep_opt,
        "steps_T": sweep_T,
        "shortlist_k": sweep_k,
        "repulsion_cat_or": sweep_rep,
    }


# ---------------------------------------------------------------------------
# Unit Suite 3: Slow Generative PMI & Exact Float64 Top-20 Reranking
# ---------------------------------------------------------------------------
def _score_t2i_pairs(
    lit: Stage1LitModule, imgs: list[torch.Tensor], texts: list[str], top_t2i: torch.Tensor, chunk: int = 512
) -> dict[str, torch.Tensor]:
    """Score (N_txt, K) candidate images per text using lit.slow_i2t_token_logps."""
    n_txt, K = top_t2i.shape
    img_ids = top_t2i.reshape(-1).tolist()
    txt_ids = [t for t in range(n_txt) for _ in range(K)]
    out_raw, out_unc, out_con = [], [], []
    with torch.no_grad():
        for s in range(0, len(img_ids), chunk):
            e = min(len(img_ids), s + chunk)
            sub_imgs = [imgs[i] for i in img_ids[s:e]]
            sub_txts = [texts[j] for j in txt_ids[s:e]]
            # Diagonal pairing (1-to-1 per item in chunk)
            res = lit.slow_i2t_token_logps(sub_imgs, sub_txts, diag_only=True) if "diag_only" in lit.slow_i2t_token_logps.__code__.co_varnames else None
            if res is None:
                # Fallback via 1-element cand_idx per row
                c_idx = torch.arange(e - s, dtype=torch.long).unsqueeze(1)
                res = lit.slow_i2t_token_logps(sub_imgs, sub_txts, cand_idx=c_idx, chunk=chunk)
                out_raw.append(res["raw_ll"].squeeze(1).cpu())
                out_unc.append(res["uncond_pmi"].squeeze(1).cpu())
                out_con.append(res["content_pmi"].squeeze(1).cpu())
            else:
                out_raw.append(res["raw_ll"].cpu())
                out_unc.append(res["uncond_pmi"].cpu())
                out_con.append(res["content_pmi"].cpu())
    return {
        "raw_ll": torch.cat(out_raw).reshape(n_txt, K),
        "uncond_pmi": torch.cat(out_unc).reshape(n_txt, K),
        "content_pmi": torch.cat(out_con).reshape(n_txt, K),
    }


def run_suite_slow_pmi(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    slow_pool_n: int = 160,
    rerank_k: int = 20,
    rerank_alpha: float = 0.4,
) -> dict[str, Any]:
    if not getattr(lit, "is_generative", False) and not hasattr(lit.net, "text_gen"):
        return {"skipped": "model is non-generative (no slow text likelihood head)"}

    out: dict[str, Any] = {}
    for pool in ("monet_heldout", "flickr30k"):
        if pool not in encoded:
            continue
        enc = encoded[pool]
        zi, zt, owner, imgs, texts = enc["zi"], enc["zt"], enc["owner"], enc["imgs"], enc["caps"]

        # Strictly disjoint reference bank
        ref_rows = _disjoint_ref_bank(pool, galleries)[:64]
        ref_imgs = [r[0] for r in ref_rows]
        ref_caps = [r[1][0] for r in ref_rows]
        with torch.no_grad():
            zri = lit.encode_images_list(ref_imgs, batch_size=64).to(device, dtype=torch.float32)
            zrt = lit.encode_texts_list(ref_caps, batch_size=64).to(device, dtype=torch.float32)
            bank_fast = lit.fast_similarity_from_embeds(zri, zrt, mode="native").cpu()
            bank_slow = lit.slow_i2t_token_logps(ref_imgs, ref_caps)

        # 1. Standalone 160x160 slow matrix
        n_sub = min(slow_pool_n, len(imgs))
        sub_imgs = imgs[:n_sub]
        first_cap = [int((owner == i).nonzero()[0].item()) for i in range(n_sub)]
        sub_caps = [texts[j] for j in first_cap]
        with torch.no_grad():
            S_fast_sub = lit.fast_similarity_from_embeds(zi[:n_sub], zt[first_cap], mode="native").cpu()
            slow_sub = lit.slow_i2t_token_logps(sub_imgs, sub_caps)
            bank_on_sub = lit.slow_i2t_token_logps(ref_imgs, sub_caps)["raw_ll"]
            slow_sub["bank_pmi"] = bank_prior_pmi(slow_sub["raw_ll"], bank_on_sub)

        pool_res: dict[str, Any] = {"sub_160": {}}
        for s_name, S_mat in (
            ("fast_sub", S_fast_sub),
            ("raw_ll", slow_sub["raw_ll"]),
            ("uncond_pmi", slow_sub["uncond_pmi"]),
            ("bank_pmi", slow_sub["bank_pmi"]),
            ("content_pmi", slow_sub["content_pmi"]),
        ):
            pool_res["sub_160"][s_name] = _pack_retrieval(retrieval_metrics(S_mat, prefix_m="i", compute_auroc=False))

        # 2. Exact float64 Top-K bank_z reranking (zero fp32 tie bug!)
        with torch.no_grad():
            S_fast_full = lit.fast_similarity_from_embeds(zi, zt, mode="native").cpu()
            K = min(rerank_k, S_fast_full.size(1), S_fast_full.size(0))
            top_i2t = S_fast_full.topk(K, dim=1).indices
            slow_i2t = lit.slow_i2t_token_logps(imgs, texts, cand_idx=top_i2t, chunk=512)
            top_t2i = S_fast_full.T.topk(K, dim=1).indices
            slow_t2i = _score_t2i_pairs(lit, imgs, texts, top_t2i, chunk=512)

        pool_res["rerank_top20_fp64"] = {}
        for key_s in ("uncond_pmi", "content_pmi"):
            S_rr_i2t = _rerank_topk_directional(S_fast_full, top_i2t, slow_i2t[key_s].cpu(), bank_fast, bank_slow[key_s].cpu(), alpha=rerank_alpha)
            S_rr_t2i = _rerank_topk_directional(S_fast_full.T, top_t2i, slow_t2i[key_s].cpu(), bank_fast.T, bank_slow[key_s].cpu().T, alpha=rerank_alpha).T
            rm_i2t = retrieval_metrics(S_rr_i2t, owner=owner, prefix_m="i", compute_auroc=False)
            rm_t2i = retrieval_metrics(S_rr_t2i, owner=owner, prefix_m="i", compute_auroc=False)
            mR = (rm_i2t["i2t_R1"] + rm_i2t["i2t_R5"] + rm_i2t["i2t_R10"] + rm_t2i["t2i_R1"] + rm_t2i["t2i_R5"] + rm_t2i["t2i_R10"]) / 6.0
            pool_res["rerank_top20_fp64"][key_s] = {
                "mR": round(mR, 5),
                "i2t_R1": round(rm_i2t["i2t_R1"], 5),
                "i2t_R5": round(rm_i2t["i2t_R5"], 5),
                "i2t_R10": round(rm_i2t["i2t_R10"], 5),
                "t2i_R1": round(rm_t2i["t2i_R1"], 5),
                "t2i_R5": round(rm_t2i["t2i_R5"], 5),
                "t2i_R10": round(rm_t2i["t2i_R10"], 5),
            }
        out[pool] = pool_res
    return out


# ---------------------------------------------------------------------------
# Unit Suite 4: Compositional Attribute & Order Binding (SwapAttr / SwapOrder)
# ---------------------------------------------------------------------------
def run_suite_compositional(
    lit: Stage1LitModule,
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    max_pairs: int = 300,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pool in ("flickr30k", "coco"):
        if pool not in galleries:
            continue
        pairs = build_compositional_swaps(galleries[pool], max_pairs=max_pairs)
        pool_out: dict[str, Any] = {}
        for kind in ("swap_attr", "swap_order"):
            p_imgs, p_pos, p_neg = pairs[kind]
            if not p_imgs:
                continue
            with torch.no_grad():
                zi = lit.encode_images_list(p_imgs, batch_size=64).to(device, dtype=torch.float32)
                zp = lit.encode_texts_list(p_pos, batch_size=128).to(device, dtype=torch.float32)
                zn = lit.encode_texts_list(p_neg, batch_size=128).to(device, dtype=torch.float32)
                # Fast native (EqM -E_theta if EqM else dot)
                sn_p = lit.fast_similarity_from_embeds(zi, zp, mode="native").diag()
                sn_n = lit.fast_similarity_from_embeds(zi, zn, mode="native").diag()
                acc_nat = float((sn_p > sn_n).float().mean().item())
                # Pure cosine
                sc_p = (F.normalize(zi, dim=-1) * F.normalize(zp, dim=-1)).sum(-1)
                sc_n = (F.normalize(zi, dim=-1) * F.normalize(zn, dim=-1)).sum(-1)
                acc_cos = float((sc_p > sc_n).float().mean().item())
            rec: dict[str, Any] = {"n": len(p_imgs), "fast_native": round(acc_nat, 5), "fast_cosine": round(acc_cos, 5)}
            if getattr(lit, "is_generative", False) or hasattr(lit.net, "text_gen"):
                with torch.no_grad():
                    c_idx = torch.arange(len(p_imgs), dtype=torch.long).unsqueeze(1)
                    sp = lit.slow_i2t_token_logps(p_imgs, p_pos, cand_idx=c_idx, chunk=256)["content_pmi"].squeeze(1)
                    sn = lit.slow_i2t_token_logps(p_imgs, p_neg, cand_idx=c_idx, chunk=256)["content_pmi"].squeeze(1)
                    rec["slow_content_pmi"] = round(float((sp > sn).float().mean().item()), 5)
            pool_out[kind] = rec
        out[pool] = pool_out
    return out


# ---------------------------------------------------------------------------
# Unit Suite 5: Multi-Mode "A OR B" (Category OR + Caption OR + 2-Query Control)
# ---------------------------------------------------------------------------
def run_suite_multimode_or(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    is_eqm = eh is not None
    beta_or = 6.0
    out: dict[str, Any] = {}

    for pool in ("flickr30k", "coco"):
        if pool not in encoded:
            continue
        rows = galleries[pool]
        enc = encoded[pool]
        zi_n, zt_n, owner_list = enc["zi_n"], enc["zt_n"], enc["owner_list"]
        N_img = zi_n.size(0)

        vocab, Y_con = _extract_img_concepts(rows, top_k=32)
        w2i = {w: idx for idx, w in enumerate(vocab)}
        prompts = [f"a photo of {w}" for w in vocab]
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

        cat_or = build_category_or_pairs(vocab, Y_con, max_queries=80, seed=seed)
        Q_cor = len(cat_or)

        def _score_cat_or(top10_list: list[torch.Tensor]) -> dict[str, float]:
            p10, b10, minm = [], [], []
            for (wa, wb, only_a, only_b), t10 in zip(cat_or, top10_list):
                ha = int(only_a[t10].sum().item())
                hb = int(only_b[t10].sum().item())
                hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                p10.append(hab / 10.0)
                b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                minm.append(min(ha, hb) / 5.0)
            return {
                "prec10": round(sum(p10) / Q_cor, 5),
                "both10": round(sum(b10) / Q_cor, 5),
                "minmode10": round(sum(minm) / Q_cor, 5),
            }

        # 1. Single-vector cosine (A+B)/2 & Fair 2-Query Cosine control (max(s_A, s_B) & 5+5 balanced merge!)
        t10_single, t10_max2q, t10_bal2q = [], [], []
        for wa, wb, _, _ in cat_or:
            sa = (zi_n @ z_pr[w2i[wa]]).cpu()
            sb = (zi_n @ z_pr[w2i[wb]]).cpu()
            q_avg = F.normalize(z_pr[w2i[wa]] + z_pr[w2i[wb]], dim=-1)
            t10_single.append((zi_n @ q_avg).cpu().topk(10).indices)
            t10_max2q.append(torch.maximum(sa, sb).topk(10).indices)
            # Strict 5+5 balanced round-robin merge of two independent searches
            ta = sa.topk(10).indices.tolist()
            tb = sb.topk(10).indices.tolist()
            merged: list[int] = []
            for a_i, b_i in zip(ta, tb):
                if a_i not in merged:
                    merged.append(a_i)
                if len(merged) >= 10:
                    break
                if b_i not in merged:
                    merged.append(b_i)
                if len(merged) >= 10:
                    break
            t10_bal2q.append(torch.tensor(merged[:10], dtype=torch.long))

        cat_res: dict[str, Any] = {
            "cosine_single_vec": _score_cat_or(t10_single),
            "cosine_2q_max": _score_cat_or(t10_max2q),
            "cosine_2q_balanced55": _score_cat_or(t10_bal2q),
        }

        # Caption-level "A OR B" (100 real disjoint caption pairs)
        rng = random.Random(seed + 77)
        cap_pairs = [(rng.randrange(N_img), rng.randrange(N_img)) for _ in range(120)]
        cap_pairs = [(a, b) for a, b in cap_pairs if a != b][:100]
        first_caps = [owner_list.index(i) for i in range(N_img)]

        def _score_cap_or(top10_list: list[torch.Tensor]) -> dict[str, float]:
            both, any10, wmrr = [], [], []
            for (ia, ib), t10 in zip(cap_pairs, top10_list):
                lst = t10.tolist()
                ha = ia in lst
                hb = ib in lst
                both.append(1.0 if (ha and hb) else 0.0)
                any10.append(1.0 if (ha or hb) else 0.0)
                ra = (lst.index(ia) + 1) if ha else 999
                rb = (lst.index(ib) + 1) if hb else 999
                wmrr.append(1.0 / max(ra, rb) if (ha and hb) else 0.0)
            return {
                "both10": round(sum(both) / len(cap_pairs), 5),
                "any10": round(sum(any10) / len(cap_pairs), 5),
                "worst_mrr": round(sum(wmrr) / len(cap_pairs), 5),
            }

        c10_single, c10_max2q, c10_bal2q = [], [], []
        for ia, ib in cap_pairs:
            qa = zt_n[first_caps[ia]]
            qb = zt_n[first_caps[ib]]
            sa = (zi_n @ qa).cpu()
            sb = (zi_n @ qb).cpu()
            c10_single.append((zi_n @ F.normalize(qa + qb, dim=-1)).cpu().topk(10).indices)
            c10_max2q.append(torch.maximum(sa, sb).topk(10).indices)
            ta, tb = sa.topk(10).indices.tolist(), sb.topk(10).indices.tolist()
            m: list[int] = []
            for a_i, b_i in zip(ta, tb):
                if a_i not in m:
                    m.append(a_i)
                if len(m) >= 10:
                    break
                if b_i not in m:
                    m.append(b_i)
                if len(m) >= 10:
                    break
            c10_bal2q.append(torch.tensor(m[:10], dtype=torch.long))

        cap_res: dict[str, Any] = {
            "cosine_single_vec": _score_cap_or(c10_single),
            "cosine_2q_max": _score_cap_or(c10_max2q),
            "cosine_2q_balanced55": _score_cap_or(c10_bal2q),
        }

        if is_eqm:
            assert eh is not None
            dim = eh.repr_dim
            with torch.inference_mode(False):
                zi_g = zi_n.detach().clone()
                z_pr_g = z_pr.detach().clone()
                zt_g = zt_n.detach().clone()

            # Category OR: EqM Full, EqM NAG, EqM NAG+Repulsion
            zq_a = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
            zq_b = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)
            t10_full = []
            for qi in range(Q_cor):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, zq_a[qi : qi + 1].expand_as(zi_g))
                    eb = eh.energy_pairs(zi_g, zq_b[qi : qi + 1].expand_as(zi_g))
                    s_or = (torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or).cpu()
                t10_full.append(s_or.topk(10).indices)
            cat_res["eqm_full"] = _score_cat_or(t10_full)

            def _e_cat(z: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(z, zq_a[:, None, :].expand_as(z))
                eb = eh.energy_pairs(z, zq_b[:, None, :].expand_as(z))
                return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

            def _ex_cat(q: int, cand: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(cand, zq_a[q : q + 1].expand_as(cand))
                eb = eh.energy_pairs(cand, zq_b[q : q + 1].expand_as(cand))
                return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

            zp_nag = descend_with_optimizer(_e_cat, n_queries=Q_cor, dim=dim, device=device, opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed)
            top_nag, u_nag = particle_ann_retrieve(zp_nag, zi_g, exact_energy_fn=_ex_cat, k_per_particle=32, top_k=10)
            cat_res["eqm_part_nag"] = {
                **_score_cat_or([top_nag[i].cpu() for i in range(Q_cor)]),
                "cand_frac": round(float(u_nag.item() / N_img), 5),
                "basins": round(float(count_distinct_basins(zp_nag).float().mean().item()), 2),
            }

            zp_rep = descend_with_repulsion(_e_cat, n_queries=Q_cor, dim=dim, device=device, n_particles=16, steps=30, lr=0.25, langevin_noise=0.50, rep_weight=0.75, seed=seed)
            top_rep, u_rep = particle_ann_retrieve(zp_rep, zi_g, exact_energy_fn=_ex_cat, k_per_particle=32, top_k=10)
            cat_res["eqm_part_rep075"] = {
                **_score_cat_or([top_rep[i].cpu() for i in range(Q_cor)]),
                "cand_frac": round(float(u_rep.item() / N_img), 5),
                "basins": round(float(count_distinct_basins(zp_rep).float().mean().item()), 2),
            }

            # Caption OR: EqM Full & EqM NAG+Repulsion
            cz_a = torch.stack([zt_g[first_caps[ia]] for ia, _ in cap_pairs], dim=0)
            cz_b = torch.stack([zt_g[first_caps[ib]] for _, ib in cap_pairs], dim=0)
            c10_full = []
            for qi in range(len(cap_pairs)):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, cz_a[qi : qi + 1].expand_as(zi_g))
                    eb = eh.energy_pairs(zi_g, cz_b[qi : qi + 1].expand_as(zi_g))
                    c10_full.append((torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or).cpu().topk(10).indices)
            cap_res["eqm_full"] = _score_cap_or(c10_full)

            def _e_cap(z: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(z, cz_a[:, None, :].expand_as(z))
                eb = eh.energy_pairs(z, cz_b[:, None, :].expand_as(z))
                return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

            def _ex_cap(q: int, cand: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(cand, cz_a[q : q + 1].expand_as(cand))
                eb = eh.energy_pairs(cand, cz_b[q : q + 1].expand_as(cand))
                return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

            czp = descend_with_repulsion(_e_cap, n_queries=len(cap_pairs), dim=dim, device=device, n_particles=16, steps=30, lr=0.25, langevin_noise=0.50, rep_weight=0.75, seed=seed)
            ctop, cu = particle_ann_retrieve(czp, zi_g, exact_energy_fn=_ex_cap, k_per_particle=32, top_k=10)
            cap_res["eqm_part_rep075"] = {
                **_score_cap_or([ctop[i].cpu() for i in range(len(cap_pairs))]),
                "cand_frac": round(float(cu.item() / N_img), 5),
                "basins": round(float(count_distinct_basins(czp).float().mean().item()), 2),
            }

        out[pool] = {"category_or": cat_res, "caption_or": cap_res}
    return out


# ---------------------------------------------------------------------------
# Unit Suite 6: Negation "A NOT B" (with A-Only Control!)
# ---------------------------------------------------------------------------
def run_suite_negation(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    is_eqm = eh is not None
    gam = 0.75
    out: dict[str, Any] = {}

    for pool in ("flickr30k", "coco"):
        if pool not in encoded:
            continue
        rows = galleries[pool]
        zi_n = encoded[pool]["zi_n"]
        N_img = zi_n.size(0)
        vocab, Y_con = _extract_img_concepts(rows, top_k=32)
        w2i = {w: idx for idx, w in enumerate(vocab)}
        prompts = [f"a photo of {w}" for w in vocab]
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

        not_pairs = build_real_not_pairs(vocab, Y_con, max_queries=80, seed=seed)
        Q_not = len(not_pairs)

        def _eval_not_scores(scores_list: list[torch.Tensor]) -> dict[str, float]:
            p5, v5, cacc = [], [], []
            for (_, _, valid_m, dist_m), s in zip(not_pairs, scores_list):
                t5 = s.topk(5).indices
                p5.append(float(valid_m[t5].float().mean().item()))
                v5.append(float(dist_m[t5].float().mean().item()))
                cacc.append(float((s[valid_m][:, None] > s[dist_m][None, :]).float().mean().item()))
            return {
                "prec5": round(sum(p5) / Q_not, 5),
                "viol5": round(sum(v5) / Q_not, 5),
                "contrast_acc": round(sum(cacc) / Q_not, 5),
            }

        s_a_only, s_cos_not = [], []
        for wa, wb, _, _ in not_pairs:
            s_a_only.append((zi_n @ z_pr[w2i[wa]]).cpu())
            q_not = F.normalize(z_pr[w2i[wa]] - gam * z_pr[w2i[wb]], dim=-1)
            s_cos_not.append((zi_n @ q_not).cpu())

        pool_out: dict[str, Any] = {
            "cosine_a_only_control": _eval_not_scores(s_a_only),
            "cosine_a_not_b": _eval_not_scores(s_cos_not),
        }

        if is_eqm:
            assert eh is not None
            dim = eh.repr_dim
            with torch.inference_mode(False):
                zi_g = zi_n.detach().clone()
                z_pr_g = z_pr.detach().clone()
            za_n = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in not_pairs], dim=0)
            zb_n = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in not_pairs], dim=0)

            s_eqm_a, s_eqm_not = [], []
            for qi in range(Q_not):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, za_n[qi : qi + 1].expand_as(zi_g))
                    eb = eh.energy_pairs(zi_g, zb_n[qi : qi + 1].expand_as(zi_g))
                    s_eqm_a.append((-ea).cpu())
                    s_eqm_not.append((-(ea - gam * eb)).cpu())
            pool_out["eqm_full_a_only_control"] = _eval_not_scores(s_eqm_a)
            pool_out["eqm_full_a_not_b"] = _eval_not_scores(s_eqm_not)

            def _e_not(z: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(z, za_n[:, None, :].expand_as(z))
                eb = eh.energy_pairs(z, zb_n[:, None, :].expand_as(z))
                return ea - gam * eb + 0.35 * z.pow(2).sum(dim=-1)

            zp_not = descend_with_optimizer(_e_not, n_queries=Q_not, dim=dim, device=device, opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.25, seed=seed)
            top_not, u_not = particle_ann_retrieve(
                zp_not, zi_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, za_n[q : q + 1].expand_as(cand)) - gam * eh.energy_pairs(cand, zb_n[q : q + 1].expand_as(cand)),
                k_per_particle=32, top_k=5,
            )
            p5_p, v5_p = [], []
            for qi, (_, _, valid_m, dist_m) in enumerate(not_pairs):
                t5 = top_not[qi].cpu()
                p5_p.append(float(valid_m[t5].float().mean().item()))
                v5_p.append(float(dist_m[t5].float().mean().item()))
            pool_out["eqm_part_a_not_b"] = {
                "prec5": round(sum(p5_p) / Q_not, 5),
                "viol5": round(sum(v5_p) / Q_not, 5),
                "cand_frac": round(float(u_not.item() / N_img), 5),
            }
        out[pool] = pool_out
    return out


# ---------------------------------------------------------------------------
# Unit Suite 7: Real Latent Image Editing
# ---------------------------------------------------------------------------
def run_suite_editing(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    is_eqm = eh is not None
    out: dict[str, Any] = {}

    for pool in ("flickr30k", "coco"):
        if pool not in encoded:
            continue
        rows = galleries[pool]
        zi_n = encoded[pool]["zi_n"]
        N_img = zi_n.size(0)
        vocab, Y_con = _extract_img_concepts(rows, top_k=32)
        w2i = {w: idx for idx, w in enumerate(vocab)}
        prompts = [f"a photo of {w}" for w in vocab]
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

        ed_q = build_real_edit_queries(vocab, Y_con, max_queries=120, seed=seed)
        Q_ed = len(ed_q)

        # Cosine vector arithmetic baseline
        e5, e10, nret = [], [], []
        for anc, wa, wb, only_a, only_b in ed_q:
            q_ed = F.normalize(zi_n[anc] + 0.75 * z_pr[w2i[wb]] - 0.75 * z_pr[w2i[wa]], dim=-1)
            s = (zi_n @ q_ed).cpu()
            s[anc] = -1e9
            t10 = s.topk(10).indices
            e5.append(float(only_b[t10[:5]].float().mean().item()))
            e10.append(float(only_b[t10].float().mean().item()))
            nret.append(float((~only_a[t10[:5]]).float().mean().item()))
        pool_out: dict[str, Any] = {
            "cosine_arith": {
                "edit5": round(sum(e5) / Q_ed, 5),
                "edit10": round(sum(e10) / Q_ed, 5),
                "non_a_ret5": round(sum(nret) / Q_ed, 5),
            }
        }

        if is_eqm:
            assert eh is not None
            dim = eh.repr_dim
            with torch.inference_mode(False):
                zi_g = zi_n.detach().clone()
                z_pr_g = z_pr.detach().clone()
            z_anc = torch.stack([zi_g[anc] for anc, _, _, _, _ in ed_q], dim=0)
            za_e = torch.stack([z_pr_g[w2i[wa]] for _, wa, _, _, _ in ed_q], dim=0)
            zb_e = torch.stack([z_pr_g[w2i[wb]] for _, _, wb, _, _ in ed_q], dim=0)

            def _e_edit(z: torch.Tensor) -> torch.Tensor:
                return (
                    eh.energy_pairs(z, zb_e[:, None, :].expand_as(z))
                    - 0.75 * eh.energy_pairs(z, za_e[:, None, :].expand_as(z))
                    + 0.35 * (z - z_anc[:, None, :]).pow(2).sum(dim=-1)
                )

            zp_ed = descend_with_optimizer(_e_edit, n_queries=Q_ed, dim=dim, device=device, opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.15, init_z=z_anc, seed=seed)
            top_ed, u_ed = particle_ann_retrieve(
                zp_ed, zi_g,
                exact_energy_fn=lambda q, cand: (
                    eh.energy_pairs(cand, zb_e[q : q + 1].expand_as(cand))
                    - 0.75 * eh.energy_pairs(cand, za_e[q : q + 1].expand_as(cand))
                    + 0.35 * (cand - z_anc[q : q + 1]).pow(2).sum(dim=-1)
                ),
                k_per_particle=32, top_k=11,
            )
            pe5, pe10, pnret = [], [], []
            for qi, (anc, _, _, only_a, only_b) in enumerate(ed_q):
                t = [int(x) for x in top_ed[qi].cpu().tolist() if int(x) != anc][:10]
                t_ten = torch.tensor(t, dtype=torch.long)
                pe5.append(float(only_b[t_ten[:5]].float().mean().item()))
                pe10.append(float(only_b[t_ten].float().mean().item()))
                pnret.append(float((~only_a[t_ten[:5]]).float().mean().item()))
            pool_out["eqm_part_edit"] = {
                "edit5": round(sum(pe5) / Q_ed, 5),
                "edit10": round(sum(pe10) / Q_ed, 5),
                "non_a_ret5": round(sum(pnret) / Q_ed, 5),
                "cand_frac": round(float(u_ed.item() / N_img), 5),
            }
        out[pool] = pool_out
    return out


# ---------------------------------------------------------------------------
# Unit Suite 8: Diagnostics (RankMe, Modality Gap, Linear Probe, Well Spread)
# ---------------------------------------------------------------------------
def run_suite_diagnostics(
    lit: Stage1LitModule,
    encoded: dict[str, dict[str, Any]],
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    out: dict[str, Any] = {}
    for pool, enc in encoded.items():
        zi_n, zt_n = enc["zi_n"], enc["zt_n"]
        gap = float((zi_n.mean(0) - zt_n.mean(0)).norm().item())
        p_out: dict[str, Any] = {
            "head_rankme_i": round(_rankme(zi_n.cpu()), 2),
            "head_rankme_t": round(_rankme(zt_n.cpu()), 2),
            "modality_gap_l2": round(gap, 4),
            "img_norm_mean": round(float(enc["zi"].norm(dim=-1).mean().item()), 4),
            "txt_norm_mean": round(float(enc["zt"].norm(dim=-1).mean().item()), 4),
        }
        if pool in ("flickr30k", "coco"):
            rows = galleries[pool]
            with torch.no_grad():
                z_bb = encode_backbone_list(lit, enc["imgs"], batch_size=64)
            vocab, Y_con = _extract_img_concepts(rows, top_k=32)
            p_out["backbone_rankme_i"] = round(_rankme(z_bb), 2)
            p_out["head_concept_auroc"] = round(_multilabel_linear_probe(zi_n.cpu(), Y_con, seed=seed), 5)
            p_out["backbone_concept_auroc"] = round(_multilabel_linear_probe(z_bb, Y_con, seed=seed), 5)
            if eh is not None:
                prompts = [f"a photo of {w}" for w in vocab]
                with torch.no_grad():
                    z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
                    E_pr = eh.energy_matrix(zi_n, z_pr)  # (N, 32)
                    floors = E_pr.min(dim=0).values
                p_out["eqm_well_floor_std"] = round(float(floors.std().item()), 4)
                p_out["eqm_well_floor_span"] = round(float((floors.max() - floors.min()).item()), 4)
        out[pool] = p_out
    return out


# ---------------------------------------------------------------------------
# Unit Suite 9: Synthetic Benchmark Dispatch (opt-in)
# ---------------------------------------------------------------------------
def run_suite_synthetic(out_dir: Path, seed: int = 17) -> dict[str, Any]:
    syn_json = out_dir / f"synthetic_d16_s{seed}.json"
    cmd = [
        sys.executable,
        "-u",
        "scripts/bench_clip_limits_2x2.py",
        "--dim", "16",
        "--seed", str(seed),
        "--steps", "2500",
        "--out-json", str(syn_json),
    ]
    print(f"\n[synthetic] Dispatching: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode == 0 and syn_json.exists():
        return json.loads(syn_json.read_text())
    return {"error": f"synthetic benchmark exited with code {res.returncode}"}


def parse_ckpts(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for raw in items:
        if "=" in raw:
            label, path = raw.split("=", 1)
        else:
            p = Path(raw)
            label = p.parent.parent.name if p.parent.name == "checkpoints" else p.stem
            path = raw
        out.append((label, Path(path)))
    return out


def print_summary(all_results: dict[str, Any]) -> None:
    print("\n" + "=" * 84)
    print("STANDARDIZED CHECKPOINT EVALUATION SUITE — SUMMARY")
    print("=" * 84)
    for label, res in all_results.items():
        if label == "_synthetic" or label == "_meta":
            continue
        meta = res.get("meta", {})
        print(f"\n>>> {label}  (recipe={meta.get('recipe')}, step={meta.get('global_step')}, eqm={meta.get('is_eqm')}, gen={meta.get('is_generative')})")
        if "retrieval" in res:
            print("  [Retrieval mR | T->I R@1/5/10 | I->T R@1/5/10]")
            for pool, pr in res["retrieval"].items():
                fn = pr["fast_native"]
                fc = pr["fast_cosine"]
                print(
                    f"    {pool:15s}: native mR={fn['mR']*100:5.2f}% "
                    f"(T->I {fn['t2i_R1']*100:4.1f}/{fn['t2i_R5']*100:4.1f}/{fn['t2i_R10']*100:4.1f} | "
                    f"I->T {fn['i2t_R1']*100:4.1f}/{fn['i2t_R5']*100:4.1f}/{fn['i2t_R10']*100:4.1f}) "
                    f"[cos mR={fc['mR']*100:5.2f}%]"
                )
        if "eqm_particles" in res and "skipped" not in res["eqm_particles"]:
            print("  [EqM Particle Retrieval (Q=250, k=32)]")
            for pool, pe in res["eqm_particles"].items():
                ft = pe["full_O_N"]["t2i"]["mR"] * 100
                nt = pe["part_nag"]["t2i"]
                rt = pe["part_nag_rep05"]["t2i"]
                fi = pe["full_O_N"]["i2t"]["mR"] * 100
                ni = pe["part_nag"]["i2t"]
                print(
                    f"    {pool:15s}: T->I Full={ft:5.2f}% NAG={nt['mR']*100:5.2f}% ({nt['cand_frac']*100:4.2f}%, {nt['ms_per_q']:.1f}ms) "
                    f"Rep={rt['mR']*100:5.2f}% ({rt['basins']:.1f}b) | I->T Full={fi:5.2f}% NAG={ni['mR']*100:5.2f}%"
                )
        if "eqm_sweeps" in res and "skipped" not in res["eqm_sweeps"]:
            sw = res["eqm_sweeps"]
            print(f"  [EqM Sweeps on {sw['pool']} (Q={sw['q_count']})]")
            print("    Particles S: " + " | ".join(f"{k}:{v['mR']*100:.1f}%({v['cand_frac']*100:.1f}%)" for k, v in sw["particles_S"].items()))
            print("    Optimizers : " + " | ".join(f"{k}:T2I={v['t2i']['mR']*100:.1f}%/I2T={v['i2t']['mR']*100:.1f}%" for k, v in sw["optimizers"].items()))
            print("    Steps T    : " + " | ".join(f"{k}:{v['mR']*100:.1f}%({v['ms_per_q']:.1f}ms)" for k, v in sw["steps_T"].items()))
            print("    Shortlist k: " + " | ".join(f"{k}:{v['mR']*100:.1f}%({v['cand_frac']*100:.1f}%)" for k, v in sw["shortlist_k"].items()))
            print("    Rep CatOR  : " + " | ".join(f"{k}:Both={v['both10']*100:.1f}%({v['basins']:.1f}b)" for k, v in sw["repulsion_cat_or"].items()))
        if "compositional" in res:
            parts = []
            for pool, cp in res["compositional"].items():
                sa = cp.get("swap_attr", {}).get("fast_native", 0) * 100
                so = cp.get("swap_order", {}).get("fast_native", 0) * 100
                parts.append(f"{pool}: SwapAttr={sa:4.1f}% SwapOrd={so:4.1f}%")
            print("  [Compositional]  " + " | ".join(parts))
        if "multimode_or" in res:
            print("  [Multi-Mode A OR B (Both@10 / Prec@10)]")
            for pool, mo in res["multimode_or"].items():
                c = mo["category_or"]
                s = f"    {pool:15s}: Cos1={c['cosine_single_vec']['both10']*100:4.1f}/{c['cosine_single_vec']['prec10']*100:4.1f}%  Cos2Q={c['cosine_2q_max']['both10']*100:4.1f}/{c['cosine_2q_max']['prec10']*100:4.1f}%"
                if "eqm_full" in c:
                    s += f"  EqMFull={c['eqm_full']['both10']*100:4.1f}/{c['eqm_full']['prec10']*100:4.1f}%  EqMRep={c['eqm_part_rep075']['both10']*100:4.1f}/{c['eqm_part_rep075']['prec10']*100:4.1f}%({c['eqm_part_rep075']['basins']:.1f}b)"
                print(s)
        if "negation" in res:
            print("  [Negation A NOT B (Prec@5 / Viol@5)]")
            for pool, ng in res["negation"].items():
                s = f"    {pool:15s}: A-only={ng['cosine_a_only_control']['prec5']*100:4.1f}/{ng['cosine_a_only_control']['viol5']*100:3.1f}%  CosNOT={ng['cosine_a_not_b']['prec5']*100:4.1f}/{ng['cosine_a_not_b']['viol5']*100:3.1f}%"
                if "eqm_part_a_not_b" in ng:
                    s += f"  EqMFull={ng['eqm_full_a_not_b']['prec5']*100:4.1f}/{ng['eqm_full_a_not_b']['viol5']*100:3.1f}%  EqMPart={ng['eqm_part_a_not_b']['prec5']*100:4.1f}/{ng['eqm_part_a_not_b']['viol5']*100:3.1f}%"
                print(s)
        if "editing" in res:
            print("  [Real Latent Editing (Edit@5 / Edit@10)]")
            for pool, ed in res["editing"].items():
                s = f"    {pool:15s}: CosArith={ed['cosine_arith']['edit5']*100:4.1f}/{ed['cosine_arith']['edit10']*100:4.1f}%"
                if "eqm_part_edit" in ed:
                    s += f"  EqMPart={ed['eqm_part_edit']['edit5']*100:4.1f}/{ed['eqm_part_edit']['edit10']*100:4.1f}% ({ed['eqm_part_edit']['cand_frac']*100:4.2f}%)"
                print(s)
        if "diagnostics" in res:
            parts = []
            for pool, dg in res["diagnostics"].items():
                if pool in ("monet_heldout", "flickr30k", "coco"):
                    p_str = f"{pool}: RkI={dg['head_rankme_i']:.1f}"
                    if "head_concept_auroc" in dg:
                        p_str += f" AUROC={dg['head_concept_auroc']*100:.1f}%"
                    parts.append(p_str)
            print("  [Diagnostics]    " + " | ".join(parts))


def main():
    p = argparse.ArgumentParser(description="Standardized Modular Checkpoint Evaluation Suite")
    p.add_argument("--ckpt", nargs="+", default=[], help="One or more checkpoints: [label=]/path/to/ckpt.ckpt")
    p.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites: all,retrieval,eqm_particles,slow_pmi,compositional,multimode_or,negation,editing,diagnostics,synthetic",
    )
    p.add_argument("--pools", type=str, default="monet_heldout,monet_florence,flickr30k,coco")
    p.add_argument("--q-limit", type=int, default=250, help="Query count for EqM particle sweep per pool")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--smoke", action="store_true", help="Fast smoke mode on 64-image galleries")
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()

    raw_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    suites: list[str] = []
    for s in raw_suites:
        if s == "all":
            for ds in DEFAULT_SUITES:
                if ds not in suites:
                    suites.append(ds)
        elif s not in suites:
            suites.append(s)

    pools = [x.strip() for x in args.pools.split(",") if x.strip()]
    ckpts = parse_ckpts(args.ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {
        "_meta": {
            "suites": suites,
            "pools": pools,
            "seed": args.seed,
            "smoke": args.smoke,
            "device": str(device),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    if ckpts:
        galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=args.smoke, caption_policy="original")
        selected_pools = [pl for pl in pools if pl in galleries]
        print(f"Loaded galleries { {k: len(galleries[k]) for k in selected_pools} } on {device}", flush=True)

        for label, ckpt_path in ckpts:
            t_start = time.perf_counter()
            print(f"\n=== Evaluating {label} ({ckpt_path}) | suites={suites} ===", flush=True)
            raw_ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            gstep = int(raw_ck.get("global_step", -1))
            del raw_ck

            lit = Stage1LitModule.load_from_checkpoint(str(ckpt_path), map_location="cpu", compile_model=False).to(device).eval()
            eh = getattr(lit.net, "energy_head", None)
            is_gen = bool(getattr(lit, "is_generative", False) or hasattr(lit.net, "text_gen"))

            encoded = {pl: _encode_pool(lit, galleries[pl], device) for pl in selected_pools}
            res: dict[str, Any] = {
                "meta": {
                    "ckpt": str(ckpt_path),
                    "recipe": getattr(lit, "recipe", "unknown"),
                    "global_step": gstep,
                    "is_eqm": eh is not None,
                    "is_generative": is_gen,
                }
            }

            if "retrieval" in suites:
                print("  -> [retrieval]", flush=True)
                res["retrieval"] = run_suite_retrieval(lit, encoded, galleries, device)
            if "eqm_particles" in suites:
                print("  -> [eqm_particles]", flush=True)
                res["eqm_particles"] = run_suite_eqm_particles(lit, encoded, device, q_limit=args.q_limit, seed=args.seed)
            if "eqm_sweeps" in suites:
                print("  -> [eqm_sweeps]", flush=True)
                res["eqm_sweeps"] = run_suite_eqm_sweeps(lit, encoded, galleries, device, q_limit=min(200, args.q_limit), seed=args.seed)
            if "slow_pmi" in suites:
                print("  -> [slow_pmi]", flush=True)
                res["slow_pmi"] = run_suite_slow_pmi(lit, encoded, galleries, device)
            if "compositional" in suites:
                print("  -> [compositional]", flush=True)
                res["compositional"] = run_suite_compositional(lit, galleries, device)
            if "multimode_or" in suites:
                print("  -> [multimode_or]", flush=True)
                res["multimode_or"] = run_suite_multimode_or(lit, encoded, galleries, device, seed=args.seed)
            if "negation" in suites:
                print("  -> [negation]", flush=True)
                res["negation"] = run_suite_negation(lit, encoded, galleries, device, seed=args.seed)
            if "editing" in suites:
                print("  -> [editing]", flush=True)
                res["editing"] = run_suite_editing(lit, encoded, galleries, device, seed=args.seed)
            if "diagnostics" in suites:
                print("  -> [diagnostics]", flush=True)
                res["diagnostics"] = run_suite_diagnostics(lit, encoded, galleries, device, seed=args.seed)

            res["meta"]["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
            all_results[label] = res
            del lit, encoded
            torch.cuda.empty_cache()

    if "synthetic" in suites:
        all_results["_synthetic"] = run_suite_synthetic(out_p.parent, seed=args.seed)

    out_p.write_text(json.dumps(all_results, indent=2))
    print_summary(all_results)
    print(f"\nSaved standardized suite output to {out_p}", flush=True)


if __name__ == "__main__":
    main()
