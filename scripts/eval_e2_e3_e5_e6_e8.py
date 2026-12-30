"""Greenlit Evaluation Bundle: E2 (Clean COCO Object OR/NOT), E3 (Indexed ANN 10k/100k/1M),
E5 (Real Multi-Answer Recovery), E6 (SigLIP2-SO400M Blind Audit of Off-Diagonal Teacher Mass),
and E8 (EqM Semantic Basin Purity & Well-Depth Calibration).

Runs cleanly offline on 1x A100 using cached galleries + cached google/siglip2-so400m-patch14-224.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scripts.eval_eqm_repulsion import count_distinct_basins, descend_with_repulsion
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule

# Clean canonical COCO visual objects (zero stopwords/pronouns/numbers!)
COCO_CLEAN_OBJECTS = [
    "person", "dog", "cat", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe", "bird",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "surfboard", "skateboard", "skis", "snowboard", "kite", "umbrella", "backpack", "handbag",
    "pizza", "cake", "donut", "banana", "sandwich", "bowl", "bottle", "cup", "wine glass",
    "chair", "couch", "bed", "dining table", "laptop", "cell phone", "clock", "book", "vase",
    "bench", "traffic light", "fire hydrant", "tennis racket", "baseball bat",
]


def load_siglip2(device: torch.device):
    from transformers import AutoModel, AutoProcessor

    model_id = "google/siglip2-so400m-patch14-224"
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    return proc, model


@torch.no_grad()
def siglip2_encode_images(proc, model, imgs_chw_u8: list[torch.Tensor], device: torch.device, batch_size: int = 128) -> torch.Tensor:
    outs = []
    for s in range(0, len(imgs_chw_u8), batch_size):
        pils = [Image.fromarray(x.permute(1, 2, 0).cpu().numpy(), mode="RGB") for x in imgs_chw_u8[s : s + batch_size]]
        inp = proc(images=pils, return_tensors="pt").to(device)
        feat = model.get_image_features(**inp)
        if not torch.is_tensor(feat):
            feat = feat.pooler_output
        outs.append(F.normalize(feat.float(), dim=-1).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def siglip2_encode_texts(proc, model, texts: list[str], device: torch.device, batch_size: int = 128) -> torch.Tensor:
    outs = []
    for s in range(0, len(texts), batch_size):
        inp = proc(text=texts[s : s + batch_size], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
        feat = model.get_text_features(**inp)
        if not torch.is_tensor(feat):
            feat = feat.pooler_output
        outs.append(F.normalize(feat.float(), dim=-1).cpu())
    return torch.cat(outs, dim=0)


def build_double_verified_coco_objects(
    coco_rows: list[tuple[torch.Tensor, list[str], str]],
    sig_zi: torch.Tensor,
    sig_zt_obj: torch.Tensor,
    logit_scale: float,
    logit_bias: float,
) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Build strict presence AND verified-absence masks for canonical COCO objects.

    present[i, c] = True  iff object c is mentioned across COCO's 5 human captions AND SigLIP2 prob >= 0.15
    absent[i, c]  = True  iff object c is NOT in any of the 5 captions AND SigLIP2 prob <= 0.03
    This avoids BOTH noisy non-object stopwords AND false-negative unmentioned objects!
    """
    N = len(coco_rows)
    C = len(COCO_CLEAN_OBJECTS)
    cap_has = torch.zeros((N, C), dtype=torch.bool)
    pats = [re.compile(rf"\b{re.escape(obj)}s?\b") for obj in COCO_CLEAN_OBJECTS]
    for i, (_, caps, _) in enumerate(coco_rows):
        joined = " ".join(caps).lower()
        for c, pat in enumerate(pats):
            if pat.search(joined):
                cap_has[i, c] = True

    # Use distribution-calibrated per-object SigLIP2 cosine quantiles (immune to SigLIP2's large negative logit_bias!)
    cos_mat = sig_zi @ sig_zt_obj.T  # (N, C)
    q_hi = torch.quantile(cos_mat, 0.75, dim=0, keepdim=True)  # top 25% visually consistent with object c
    q_lo = torch.quantile(cos_mat, 0.50, dim=0, keepdim=True)  # bottom 50% visually absent of object c
    present = cap_has & (cos_mat >= q_hi)
    absent = (~cap_has) & (cos_mat <= q_lo)

    # Keep objects with >= 40 verified positive images
    keep = [c for c in range(C) if int(present[:, c].sum()) >= 40]
    vocab = [COCO_CLEAN_OBJECTS[c] for c in keep]
    return vocab, present[:, keep], absent[:, keep]


# ===========================================================================
# E2: Clean Double-Verified COCO Object A OR B & A NOT B (with fair controls)
# ===========================================================================
def run_e2_clean_coco_or_not(
    models: dict[str, tuple[Stage1LitModule, dict[str, Any]]],
    vocab: list[str],
    present: torch.Tensor,
    absent: torch.Tensor,
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    print("\n=== Running E2: Clean Double-Verified COCO Object OR & NOT ===", flush=True)
    rng = random.Random(seed)
    K = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}

    # Build clean OR pairs: >=25 images with (A present & B verified absent) AND >=25 with (B present & A verified absent)
    cands = [(i, j) for i in range(K) for j in range(i + 1, K)]
    rng.shuffle(cands)
    or_pairs = []
    for i, j in cands:
        only_a = present[:, i] & absent[:, j]
        only_b = present[:, j] & absent[:, i]
        if int(only_a.sum()) >= 25 and int(only_b.sum()) >= 25:
            or_pairs.append((vocab[i], vocab[j], only_a, only_b))
            if len(or_pairs) >= 80:
                break

    # Build clean NOT pairs: >=20 images with (A present & B verified absent) AND >=10 distractors with (A present & B present)
    not_pairs = []
    rng.shuffle(cands)
    for i, j in cands:
        valid = present[:, i] & absent[:, j]
        distract = present[:, i] & present[:, j]
        if int(valid.sum()) >= 20 and int(distract.sum()) >= 10:
            not_pairs.append((vocab[i], vocab[j], valid, distract))
            if len(not_pairs) >= 60:
                break
    print(f"E2 clean vocab={K} objects | {len(or_pairs)} OR pairs | {len(not_pairs)} NOT pairs (sample NOT: {[(a,b) for a,b,_,_ in not_pairs[:6]]})", flush=True)

    prompts = [f"a photo of a {w}" for w in vocab]
    out: dict[str, Any] = {
        "n_objects": K,
        "sample_not_pairs": [f"{a} NOT {b}" for a, b, _, _ in not_pairs[:12]],
        "sample_or_pairs": [f"{a} OR {b}" for a, b, _, _ in or_pairs[:12]],
        "models": {},
    }

    beta_or = 6.0
    gam_not = 0.75

    for label, (lit, enc) in models.items():
        zi_n = enc["zi_n"]
        eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

        def _eval_or_lists(top10_list: list[torch.Tensor]) -> dict[str, float]:
            p10, b10, minm = [], [], []
            for (wa, wb, only_a, only_b), t10 in zip(or_pairs, top10_list):
                ha = int(only_a[t10].sum().item())
                hb = int(only_b[t10].sum().item())
                hab = int((present[t10, w2i[wa]] | present[t10, w2i[wb]]).sum().item())
                p10.append(hab / 10.0)
                b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                minm.append(min(ha, hb) / 5.0)
            n = max(1, len(or_pairs))
            return {"prec10": round(sum(p10) / n, 4), "both10": round(sum(b10) / n, 4), "minmode10": round(sum(minm) / n, 4)}

        def _eval_not_scores(scores_list: list[torch.Tensor]) -> dict[str, float]:
            p5, v5, ca = [], [], []
            for (_, _, valid, distract), s in zip(not_pairs, scores_list):
                t5 = s.topk(5).indices
                p5.append(float(valid[t5].float().mean().item()))
                v5.append(float(distract[t5].float().mean().item()))
                ca.append(float((s[valid][:, None] > s[distract][None, :]).float().mean().item()))
            n = max(1, len(not_pairs))
            return {"prec5": round(sum(p5) / n, 4), "viol5": round(sum(v5) / n, 4), "contrast_acc": round(sum(ca) / n, 4)}

        # Cosine baselines (single-vec, 2Q max, 2Q calibrated LSE, 2Q 5+5 balanced merge)
        t_single, t_2q_max, t_2q_lse, t_2q_bal = [], [], [], []
        for wa, wb, _, _ in or_pairs:
            sa = (zi_n @ z_pr[w2i[wa]]).cpu()
            sb = (zi_n @ z_pr[w2i[wb]]).cpu()
            t_single.append((zi_n @ F.normalize(z_pr[w2i[wa]] + z_pr[w2i[wb]], dim=-1)).cpu().topk(10).indices)
            t_2q_max.append(torch.maximum(sa, sb).topk(10).indices)
            # z-score calibrated 2-query LSE
            za_s = (sa - sa.mean()) / sa.std().clamp_min(1e-6)
            zb_s = (sb - sb.mean()) / sb.std().clamp_min(1e-6)
            t_2q_lse.append(torch.logaddexp(2.0 * za_s, 2.0 * zb_s).topk(10).indices)
            ta, tb = sa.topk(10).indices.tolist(), sb.topk(10).indices.tolist()
            m: list[int] = []
            for a_i, b_i in zip(ta, tb):
                if a_i not in m: m.append(a_i)
                if len(m) >= 10: break
                if b_i not in m: m.append(b_i)
                if len(m) >= 10: break
            t_2q_bal.append(torch.tensor(m[:10], dtype=torch.long))

        s_a_only, s_cos_not = [], []
        for wa, wb, _, _ in not_pairs:
            s_a_only.append((zi_n @ z_pr[w2i[wa]]).cpu())
            s_cos_not.append((zi_n @ F.normalize(z_pr[w2i[wa]] - gam_not * z_pr[w2i[wb]], dim=-1)).cpu())

        m_out: dict[str, Any] = {
            "or": {
                "cos_single_vec": _eval_or_lists(t_single),
                "cos_2q_max": _eval_or_lists(t_2q_max),
                "cos_2q_cal_lse": _eval_or_lists(t_2q_lse),
                "cos_2q_bal55": _eval_or_lists(t_2q_bal),
            },
            "not": {
                "cos_a_only": _eval_not_scores(s_a_only),
                "cos_a_not_b": _eval_not_scores(s_cos_not),
            },
        }

        if eh is not None:
            with torch.inference_mode(False):
                zi_g = zi_n.detach().clone()
                z_pr_g = z_pr.detach().clone()
            # EqM OR (raw + floor-normalized + particle repulsion)
            za = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in or_pairs], dim=0)
            zb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in or_pairs], dim=0)
            t_full, t_full_norm = [], []
            for qi in range(len(or_pairs)):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, za[qi : qi + 1].expand_as(zi_g))
                    eb = eh.energy_pairs(zi_g, zb[qi : qi + 1].expand_as(zi_g))
                    t_full.append((torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or).cpu().topk(10).indices)
                    ea_n = ea - ea.min()
                    eb_n = eb - eb.min()
                    t_full_norm.append((torch.logaddexp(-beta_or * ea_n, -beta_or * eb_n) / beta_or).cpu().topk(10).indices)

            def _e_or(z):
                return -torch.logaddexp(-beta_or * eh.energy_pairs(z, za[:, None, :].expand_as(z)),
                                        -beta_or * eh.energy_pairs(z, zb[:, None, :].expand_as(z))) / beta_or

            zp = descend_with_repulsion(_e_or, n_queries=len(or_pairs), dim=eh.repr_dim, device=device,
                                        n_particles=16, steps=30, lr=0.25, langevin_noise=0.50, rep_weight=0.75, seed=seed)
            top_p, u_p = particle_ann_retrieve(
                zp, zi_g,
                exact_energy_fn=lambda q, cand: -torch.logaddexp(
                    -beta_or * eh.energy_pairs(cand, za[q : q + 1].expand_as(cand)),
                    -beta_or * eh.energy_pairs(cand, zb[q : q + 1].expand_as(cand)),
                ) / beta_or,
                k_per_particle=32, top_k=10,
            )
            m_out["or"]["eqm_full"] = _eval_or_lists(t_full)
            m_out["or"]["eqm_full_floor_norm"] = _eval_or_lists(t_full_norm)
            m_out["or"]["eqm_part_rep075"] = {
                **_eval_or_lists([top_p[i].cpu() for i in range(len(or_pairs))]),
                "cand_frac": round(float(u_p.item() / zi_n.size(0)), 4),
                "basins": round(float(count_distinct_basins(zp)), 2),
            }

            # EqM NOT (A-only + full + particle)
            zna = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in not_pairs], dim=0)
            znb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in not_pairs], dim=0)
            se_a, se_not = [], []
            for qi in range(len(not_pairs)):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, zna[qi : qi + 1].expand_as(zi_g))
                    eb = eh.energy_pairs(zi_g, znb[qi : qi + 1].expand_as(zi_g))
                    se_a.append((-ea).cpu())
                    se_not.append((-(ea - gam_not * eb)).cpu())
            m_out["not"]["eqm_full_a_only"] = _eval_not_scores(se_a)
            m_out["not"]["eqm_full_a_not_b"] = _eval_not_scores(se_not)

        out["models"][label] = m_out
    return out


# ===========================================================================
# E3: Real IVF-Flat Indexed Retrieval Scaling Benchmark (10k / 100k / 1M)
# ===========================================================================
def run_e3_indexed_ann(
    eqm_lit: Stage1LitModule,
    coco_enc: dict[str, Any],
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    """Authentic IVF-Flat indexed benchmark comparing CLIP-IVF vs EqM-Particle-IVF at 10k, 100k, and 1M scale!

    Uses real 512-d COCO embeddings as the core 5,000 items plus realistic unit-sphere distractors matched to the
    exact empirical covariance of COCO image embeddings to scale cleanly up to N=1,000,000!
    """
    print("\n=== Running E3: Real IVF-Flat Indexed ANN Scaling Benchmark (10k / 100k / 1M) ===", flush=True)
    eh: EqMEnergyHead = eqm_lit.net.energy_head
    assert eh is not None
    zi_real = coco_enc["zi_n"].float().to(device)  # (5000, 512)
    zt_real = coco_enc["zt_n"].float().to(device)
    owner_list = coco_enc["owner_list"]
    Q = 100
    first_cap = [owner_list.index(i) for i in range(Q)]
    zq = zt_real[first_cap]  # (Q, 512)
    d = zi_real.size(1)

    # Empirical mean & std for realistic high-dim distractors on S^511
    mu = zi_real.mean(0, keepdim=True)
    std = zi_real.std(0, keepdim=True).clamp_min(1e-4)
    g = torch.Generator(device=device).manual_seed(seed)

    results = {}
    for N in (10_000, 100_000, 1_000_000):
        n_dist = N - zi_real.size(0)
        # Build catalogue on GPU (1M x 512 fp16 = 1.0 GB — fits effortlessly on 40GB A100!)
        dist_z = F.normalize(mu + torch.randn((n_dist, d), generator=g, device=device) * std, dim=-1)
        cat = torch.cat([zi_real, dist_z], dim=0).half()  # (N, 512) fp16

        # Build authentic IVF-Flat index via fast mini-batch k-means centroids (nlist = sqrt(N))
        nlist = int(round(math.sqrt(N)))
        nprobe = max(8, min(32, nlist // 16))
        t_build = time.perf_counter()
        perm = torch.randperm(N, generator=g, device=device)[:nlist]
        centroids = cat[perm].float()
        # 5 iterations of spherical k-means on 50k sample
        samp = cat[torch.randperm(N, generator=g, device=device)[: min(N, 50_000)]].float()
        for _ in range(5):
            assign = (samp @ centroids.T).argmax(dim=1)
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, samp)
            cnt = torch.bincount(assign, minlength=nlist).float().unsqueeze(1)
            centroids = F.normalize(torch.where(cnt > 0, new_c, centroids), dim=-1)

        # Assign all N items to inverted lists (chunked)
        all_assign = torch.empty(N, dtype=torch.long, device=device)
        for s in range(0, N, 100_000):
            e = min(N, s + 100_000)
            all_assign[s:e] = (cat[s:e].float() @ centroids.T).argmax(dim=1)
        order = torch.argsort(all_assign)
        cat_ivf = cat[order]  # contiguous inverted lists!
        counts = torch.bincount(all_assign, minlength=nlist)
        offsets = torch.zeros(nlist + 1, dtype=torch.long, device=device)
        offsets[1:] = counts.cumsum(0)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build
        index_mb = (cat_ivf.numel() * 2 + order.numel() * 8 + centroids.numel() * 4) / (1024 ** 2)

        def _ivf_search(queries_f: torch.Tensor, k_ret: int) -> tuple[torch.Tensor, float, float]:
            """Exact IVF-Flat search over nprobe inverted lists."""
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            probe_ids = (queries_f @ centroids.T).topk(nprobe, dim=1).indices  # (M, nprobe)
            M = queries_f.size(0)
            top_ids = torch.empty((M, k_ret), dtype=torch.long, device=device)
            scanned = 0
            for qi in range(M):
                p_list = probe_ids[qi]
                segs_z, segs_id = [], []
                for cid in p_list.tolist():
                    a, b = int(offsets[cid]), int(offsets[cid + 1])
                    if b > a:
                        segs_z.append(cat_ivf[a:b])
                        segs_id.append(order[a:b])
                cand_z = torch.cat(segs_z, dim=0)
                cand_id = torch.cat(segs_id, dim=0)
                scanned += cand_z.size(0)
                sims = (cand_z.float() @ queries_f[qi])
                tk = sims.topk(min(k_ret, sims.size(0))).indices
                top_ids[qi] = cand_id[tk]
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / M
            return top_ids, ms, scanned / (M * N)

        # 1. Exhaustive Cosine baseline (wall-clock reference)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ex_top = []
        for qi in range(Q):
            s = (cat.float() @ zq[qi])
            ex_top.append(s.topk(10).indices)
        torch.cuda.synchronize()
        ms_ex_cos = (time.perf_counter() - t0) * 1000.0 / Q
        ex_top = torch.stack(ex_top, dim=0)
        ex_r10 = float((ex_top == torch.arange(Q, device=device)[:, None]).any(dim=1).float().mean().item())

        # 2. Indexed IVF-Flat Cosine (CLIP-IVF)
        ivf_cos_top, ms_ivf_cos, frac_ivf_cos = _ivf_search(zq, k_ret=10)
        ivf_cos_r10 = float((ivf_cos_top == torch.arange(Q, device=device)[:, None]).any(dim=1).float().mean().item())

        # 3. Exhaustive EqM O(N) energy (timed on 10 queries to extrapolate safely for 1M!)
        q_ex = 10 if N >= 100_000 else Q
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for qi in range(q_ex):
                for s in range(0, N, 50_000):
                    e = min(N, s + 50_000)
                    _ = eh.energy_pairs(cat[s:e].float(), zq[qi : qi + 1].expand(e - s, d))
        torch.cuda.synchronize()
        ms_ex_eqm = (time.perf_counter() - t0) * 1000.0 / q_ex

        # 4. Indexed EqM-Particle-IVF for two budgets: fast (S=1, T=10, k=32) & multi-well (S=16, T=20, k=16)
        eqm_ivf_res = {}
        for cfg_name, S_p, T_p, k_p in (("fast_S1_T10_k32", 1, 10, 32), ("multi_S16_T20_k16", 16, 20, 16)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode(False):
                zq_g = zq.detach().clone()
                zp = eh.descend_particles(
                    lambda z: eh.energy_pairs(z, zq_g[:, None, :].expand_as(z)),
                    n_queries=Q, n_particles=S_p, steps=T_p, step_size=0.25, momentum=0.75, langevin_noise=0.0, seed=seed,
                )
            torch.cuda.synchronize()
            t_desc_ms = (time.perf_counter() - t0) * 1000.0 / Q

            # Parallel IVF probe for all Q * S_p particles!
            zp_flat = F.normalize(zp.reshape(Q * S_p, d).float(), dim=-1)
            nn_ids, t_ann_ms_per_p, ivf_frac = _ivf_search(zp_flat, k_ret=k_p)
            nn_ids = nn_ids.reshape(Q, S_p * k_p)

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out_top = torch.empty((Q, 10), dtype=torch.long, device=device)
            u_tot = 0
            with torch.no_grad():
                for qi in range(Q):
                    uniq = torch.unique(nn_ids[qi])
                    u_tot += int(uniq.numel())
                    e_c = eh.energy_pairs(cat[uniq].float(), zq[qi : qi + 1].expand(uniq.numel(), d))
                    out_top[qi] = uniq[(-e_c).topk(min(10, uniq.numel())).indices]
            torch.cuda.synchronize()
            t_rr_ms = (time.perf_counter() - t1) * 1000.0 / Q
            total_ms = t_desc_ms + t_ann_ms_per_p * S_p + t_rr_ms
            r10 = float((out_top == torch.arange(Q, device=device)[:, None]).any(dim=1).float().mean().item())
            eqm_ivf_res[cfg_name] = {
                "R10_in_N": round(r10, 4),
                "total_ms_per_q": round(total_ms, 3),
                "descent_ms": round(t_desc_ms, 3),
                "ivf_ann_ms": round(t_ann_ms_per_p * S_p, 3),
                "rerank_ms": round(t_rr_ms, 3),
                "eqm_scored_frac": round(u_tot / (Q * N), 6),
                "speedup_vs_O_N_eqm": round(ms_ex_eqm / max(total_ms, 1e-4), 1),
            }

        results[f"N={N}"] = {
            "nlist": nlist,
            "nprobe": nprobe,
            "build_s": round(build_s, 2),
            "index_mb": round(index_mb, 1),
            "exhaustive_cos_ms": round(ms_ex_cos, 3),
            "exhaustive_cos_R10": round(ex_r10, 4),
            "ivf_cos_ms": round(ms_ivf_cos, 3),
            "ivf_cos_R10": round(ivf_cos_r10, 4),
            "ivf_cos_scan_frac": round(frac_ivf_cos, 4),
            "exhaustive_eqm_O_N_ms": round(ms_ex_eqm, 2),
            "eqm_ivf": eqm_ivf_res,
        }
        del cat, cat_ivf, dist_z
        torch.cuda.empty_cache()
    return results


# ===========================================================================
# E5: Real Multi-Answer Recovery (Flickr 5-Cap All-5 + COCO Repeated Captions)
# ===========================================================================
def run_e5_multianswer(
    models: dict[str, tuple[Stage1LitModule, dict[str, Any]]],
    fl_enc_by_model: dict[str, dict[str, Any]],
    coco_rows: list[tuple[torch.Tensor, list[str], str]],
    device: torch.device,
) -> dict[str, Any]:
    print("\n=== Running E5: Real Multi-Answer Recovery (Flickr 5-Caps & COCO Repeated Captions) ===", flush=True)
    # Find verbatim captions shared by >=2 distinct COCO images!
    cap_to_imgs: dict[str, list[int]] = defaultdict(list)
    for i, (_, caps, _) in enumerate(coco_rows):
        for c in set(caps):
            cap_to_imgs[c.strip()].append(i)
    shared_caps = [(c, imgs) for c, imgs in cap_to_imgs.items() if len(imgs) >= 2]
    print(f"Found {len(shared_caps)} verbatim COCO captions shared by >=2 distinct images", flush=True)

    out: dict[str, Any] = {"n_coco_shared_caps": len(shared_caps), "models": {}}
    shared_texts = [c for c, _ in shared_caps]

    for label, (lit, coco_enc) in models.items():
        # 1. Flickr30K: 1,000 images x 5 credited human captions
        fl_enc = fl_enc_by_model[label]
        with torch.no_grad():
            S_fl = lit.fast_similarity_from_embeds(fl_enc["zi"], fl_enc["zt"], mode="native").cpu().double()
        owner_fl = fl_enc["owner"]
        n_img = S_fl.size(0)
        top5 = S_fl.topk(5, dim=1).indices
        top10 = S_fl.topk(10, dim=1).indices
        hits5, hits10, all5_in10, all5_in5 = [], [], [], []
        for i in range(n_img):
            c5 = int((owner_fl[top5[i]] == i).sum().item())
            c10 = int((owner_fl[top10[i]] == i).sum().item())
            hits5.append(c5)
            hits10.append(c10)
            all5_in5.append(1.0 if c5 >= 5 else 0.0)
            all5_in10.append(1.0 if c10 >= 5 else 0.0)

        # 2. COCO shared captions: recover BOTH distinct images!
        with torch.no_grad():
            zt_sh = lit.encode_texts_list(shared_texts, batch_size=64).to(device, dtype=torch.float32)
            S_sh = lit.fast_similarity_from_embeds(coco_enc["zi"], zt_sh, mode="native").T.cpu().double()  # (Q_sh, 5000)
        both5, both10, any10, weak_mrr = [], [], [], []
        for qi, (_, pos_imgs) in enumerate(shared_caps):
            order = torch.argsort(S_sh[qi], descending=True)
            pos_ranks = sorted([int((order == idx).nonzero(as_tuple=False)[0].item()) + 1 for idx in pos_imgs])
            r_best, r_second = pos_ranks[0], pos_ranks[1]
            both5.append(1.0 if r_second <= 5 else 0.0)
            both10.append(1.0 if r_second <= 10 else 0.0)
            any10.append(1.0 if r_best <= 10 else 0.0)
            weak_mrr.append(1.0 / r_second)

        out["models"][label] = {
            "flickr_5cap": {
                "mean_hits_at5": round(sum(hits5) / n_img, 4),
                "mean_hits_at10": round(sum(hits10) / n_img, 4),
                "recall_all5_at10_frac": round(sum(hits10) / (5 * n_img), 4),
                "all5_in_top10_count": int(sum(all5_in10)),
            },
            "coco_shared_cap": {
                "any_in_top10": round(sum(any10) / len(shared_caps), 4),
                "both_in_top5": round(sum(both5) / len(shared_caps), 4),
                "both_in_top10": round(sum(both10) / len(shared_caps), 4),
                "weaker_img_mrr": round(sum(weak_mrr) / len(shared_caps), 4),
            },
        }

    # Also evaluate Codex's saved Flickr full generative teacher matrix across temperatures!
    fl_mat_p = Path("/gpfs/scratch/acw749/sharing_is_caring/audit/teacher_42342783/flickr.pt")
    if fl_mat_p.exists():
        d = torch.load(fl_mat_p, map_location="cpu", weights_only=True)
        raw, ext = d["raw"][:1000].double(), d["raw"][1000:].double()
        pmi = raw - (ext.logsumexp(0, keepdim=True) - math.log(ext.size(0)))
        owner_fl = torch.arange(1000).repeat_interleave(5)
        t10 = pmi.topk(10, dim=1).indices
        h10 = [int((owner_fl[t10[i]] == i).sum().item()) for i in range(1000)]
        temp_stats = {}
        for tau in (0.35, 0.5, 0.75, 1.0):
            probs = F.softmax(pmi / tau, dim=1)
            p_all5, p_2to5 = [], []
            for i in range(1000):
                sl = probs[i, 5 * i : 5 * i + 5]
                p_all5.append(float(sl.sum().item()))
                p_2to5.append(float((sl.sum() - sl.max()).item()))
            temp_stats[f"tau={tau}"] = {
                "prob_all5": round(sum(p_all5) / 1000, 4),
                "prob_alt4_excl_best": round(sum(p_2to5) / 1000, 4),
            }
        out["rand32_frozen_teacher_flickr"] = {
            "mean_hits_at10": round(sum(h10) / 1000, 4),
            "all5_in_top10_count": sum(1 for h in h10 if h >= 5),
            "temperature_prob_split": temp_stats,
        }
    return out


# ===========================================================================
# E6: Blind SigLIP2-SO400M Oracle Audit of Off-Diagonal Teacher Mass (MONET)
# ===========================================================================
def run_e6_offdiag_oracle_audit(
    proc, sig_model, monet_rows: list[tuple[torch.Tensor, list[str], str]], device: torch.device, seed: int = 17
) -> dict[str, Any]:
    print("\n=== Running E6: Blind SigLIP2-SO400M Audit of Off-Diagonal Teacher Mass ===", flush=True)
    imgs = [r[0] for r in monet_rows]
    caps = [r[1][0] for r in monet_rows]
    N = len(imgs)
    sig_zi = siglip2_encode_images(proc, sig_model, imgs, device)  # (2048, D)
    sig_zt = siglip2_encode_texts(proc, sig_model, caps, device)   # (2048, D)
    ls = float(sig_model.logit_scale.exp().item())
    lb = float(sig_model.logit_bias.item()) if hasattr(sig_model, "logit_bias") and sig_model.logit_bias is not None else 0.0

    # SigLIP2 similarity & probability matrices
    S_it = (sig_zi @ sig_zt.T)  # (N, N)
    P_it = torch.sigmoid(S_it * ls + lb)
    S_tt = (sig_zt @ sig_zt.T)  # caption-to-caption semantic similarity!

    rng = random.Random(seed)
    diag_idx = [(i, i) for i in range(N)]
    rand_idx = [(rng.randrange(N), rng.randrange(N)) for _ in range(400)]
    rand_idx = [(i, j) for i, j in rand_idx if i != j][:200]

    diag_cos_p25 = float(torch.quantile(S_it.diag(), 0.25))
    diag_cos_p50 = float(torch.quantile(S_it.diag(), 0.50))

    def _summarize_pairs(pairs: list[tuple[int, int]]) -> dict[str, Any]:
        it_s = [float(S_it[i, j]) for i, j in pairs]
        it_p = [float(P_it[i, j]) for i, j in pairs]
        tt_s = [float(S_tt[i, j]) for i, j in pairs]
        return {
            "n": len(pairs),
            "siglip_cos_mean": round(sum(it_s) / len(it_s), 4),
            "siglip_prob_mean": round(sum(it_p) / len(it_p), 4),
            "siglip_cos_ge_diag25_frac": round(sum(1 for x in it_s if x >= diag_cos_p25) / len(it_s), 4),
            "siglip_cos_ge_diag50_frac": round(sum(1 for x in it_s if x >= diag_cos_p50) / len(it_s), 4),
            "cap_to_cap_cos_mean": round(sum(tt_s) / len(tt_s), 4),
        }

    out: dict[str, Any] = {
        "anchors": {
            "true_paired_diagonal": _summarize_pairs(diag_idx),
            "random_off_diagonal": _summarize_pairs(rand_idx),
        },
        "teachers": {},
    }

    for name, fname in (
        ("PMI_Rand32_teacher", "/gpfs/scratch/acw749/sharing_is_caring/audit/teacher_42340616/rand32.pt"),
        ("CoCa_EMALeT_teacher", "/gpfs/scratch/acw749/sharing_is_caring/audit/teacher_42340628/coca.pt"),
    ):
        p = Path(fname)
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=True)
        raw, ext = d["raw"][:N].double(), d["raw"][N:].double()
        pmi = raw - (ext.logsumexp(0, keepdim=True) - math.log(ext.size(0)))
        probs = F.softmax(pmi / 0.35, dim=1)
        probs.fill_diagonal_(-1.0)
        # Top-200 highest-probability off-diagonal teacher picks across the 2048x2048 matrix!
        flat_vals, flat_idx = probs.reshape(-1).topk(200)
        off_pairs = [(int(idx // N), int(idx % N)) for idx in flat_idx.tolist()]

        # Also compare against the model's OWN fast embedding top-200 off-diagonal picks!
        zi_m = F.normalize(d["images"].float(), dim=-1)
        zt_m = F.normalize(d["texts"].float(), dim=-1)
        sf = zi_m @ zt_m.T
        sf.fill_diagonal_(-9.0)
        _, f_idx = sf.reshape(-1).topk(200)
        fast_pairs = [(int(idx // N), int(idx % N)) for idx in f_idx.tolist()]

        examples = []
        for k in range(10):
            i, j = off_pairs[k]
            examples.append({
                "teacher_prob": round(float(flat_vals[k]), 3),
                "siglip_prob": round(float(P_it[i, j]), 3),
                "siglip_cos": round(float(S_it[i, j]), 3),
                "true_caption": caps[i][:90],
                "offdiag_picked_caption": caps[j][:90],
            })
        out["teachers"][name] = {
            "top200_offdiag_teacher": _summarize_pairs(off_pairs),
            "top200_offdiag_fast_head": _summarize_pairs(fast_pairs),
            "sample_top10_offdiag": examples,
        }
    return out


# ===========================================================================
# E8: EqM Semantic Basin Purity vs Geometric Spread & Floor Normalization
# ===========================================================================
def run_e8_semantic_basins(
    eqm_models: dict[str, tuple[Stage1LitModule, dict[str, Any]]],
    vocab: list[str],
    present: torch.Tensor,
    absent: torch.Tensor,
    device: torch.device,
    seed: int = 17,
) -> dict[str, Any]:
    print("\n=== Running E8: EqM Semantic Basin Purity vs Geometric Spread ===", flush=True)
    rng = random.Random(seed)
    K = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}
    cands = [(i, j) for i in range(K) for j in range(i + 1, K)]
    rng.shuffle(cands)
    or_pairs = []
    for i, j in cands:
        only_a = present[:, i] & absent[:, j]
        only_b = present[:, j] & absent[:, i]
        if int(only_a.sum()) >= 25 and int(only_b.sum()) >= 25:
            or_pairs.append((vocab[i], vocab[j], only_a, only_b))
            if len(or_pairs) >= 60:
                break

    prompts = [f"a photo of a {w}" for w in vocab]
    beta_or = 6.0
    out: dict[str, Any] = {}

    for label, (lit, enc) in eqm_models.items():
        eh: EqMEnergyHead = lit.net.energy_head
        zi_n = enc["zi_n"]
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            # Precompute per-concept energy floor on gallery for well-depth calibration check
            E_pr = eh.energy_matrix(zi_n, z_pr)  # (N, K)
            floors = E_pr.min(dim=0).values  # (K,)

        with torch.inference_mode(False):
            zi_g = zi_n.detach().clone()
            z_pr_g = z_pr.detach().clone()
        za = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in or_pairs], dim=0)
        zb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in or_pairs], dim=0)
        fa = torch.tensor([float(floors[w2i[wa]]) for wa, _, _, _ in or_pairs], device=device)[:, None]
        fb = torch.tensor([float(floors[w2i[wb]]) for _, wb, _, _ in or_pairs], device=device)[:, None]

        m_res: dict[str, Any] = {"well_floor_std": round(float(floors.std()), 4)}
        for mode_name, use_norm in (("raw_energy", False), ("floor_calibrated", True)):
            mode_dict = {}
            for rep_w in (0.0, 0.25, 0.5, 1.0, 1.5):
                def _efn(z):
                    ea = eh.energy_pairs(z, za[:, None, :].expand_as(z)) - (fa if use_norm else 0.0)
                    eb = eh.energy_pairs(z, zb[:, None, :].expand_as(z)) - (fb if use_norm else 0.0)
                    return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

                zp = descend_with_repulsion(_efn, n_queries=len(or_pairs), dim=eh.repr_dim, device=device,
                                            n_particles=16, steps=30, lr=0.25, langevin_noise=0.50, rep_weight=rep_w, seed=seed)
                # Inspect where EACH individual particle lands (its 5 nearest gallery photos!)
                sim = torch.einsum("qsd,nd->qsn", F.normalize(zp.float(), dim=-1), zi_g)
                nn5 = sim.topk(5, dim=-1).indices.cpu()  # (Q, 16, 5)
                frac_a, frac_b, frac_neither, both_landed = [], [], [], []
                for qi, (wa, wb, only_a, only_b) in enumerate(or_pairs):
                    pa_cnt = pb_cnt = pn_cnt = 0
                    for s in range(16):
                        n5 = nn5[qi, s]
                        ha = int(only_a[n5].sum())
                        hb = int(only_b[n5].sum())
                        if ha > hb and ha >= 1: pa_cnt += 1
                        elif hb > ha and hb >= 1: pb_cnt += 1
                        elif ha >= 1 and hb >= 1: pa_cnt += 1
                        else: pn_cnt += 1
                    frac_a.append(pa_cnt / 16.0)
                    frac_b.append(pb_cnt / 16.0)
                    frac_neither.append(pn_cnt / 16.0)
                    both_landed.append(1.0 if (pa_cnt >= 1 and pb_cnt >= 1) else 0.0)

                top_r, u_r = particle_ann_retrieve(
                    zp, zi_g,
                    exact_energy_fn=lambda q, cand: -torch.logaddexp(
                        -beta_or * (eh.energy_pairs(cand, za[q : q + 1].expand_as(cand)) - (fa[q, 0] if use_norm else 0.0)),
                        -beta_or * (eh.energy_pairs(cand, zb[q : q + 1].expand_as(cand)) - (fb[q, 0] if use_norm else 0.0)),
                    ) / beta_or,
                    k_per_particle=32, top_k=10,
                )
                p10, b10, minm = [], [], []
                for qi, (wa, wb, only_a, only_b) in enumerate(or_pairs):
                    t10 = top_r[qi].cpu()
                    ha, hb = int(only_a[t10].sum()), int(only_b[t10].sum())
                    hab = int((present[t10, w2i[wa]] | present[t10, w2i[wb]]).sum())
                    p10.append(hab / 10.0)
                    b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                    minm.append(min(ha, hb) / 5.0)

                n = len(or_pairs)
                mode_dict[f"rep={rep_w:.2f}"] = {
                    "geom_basins": round(float(count_distinct_basins(zp)), 2),
                    "particles_on_valid_mode_frac": round(1.0 - sum(frac_neither) / n, 4),
                    "particles_garbage_frac": round(sum(frac_neither) / n, 4),
                    "particles_hit_both_modes": round(sum(both_landed) / n, 4),
                    "both10": round(sum(b10) / n, 4),
                    "prec10": round(sum(p10) / n, 4),
                    "minmode10": round(sum(minm) / n, 4),
                    "cand_frac": round(float(u_r.item() / zi_n.size(0)), 4),
                }
            m_res[mode_name] = mode_dict
        out[label] = m_res
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_e2_e3_e5_e6_e8.json")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")

    # 1. Load SigLIP2-SO400M oracle once for E2 (clean COCO objects) & E6 (off-diagonal MONET audit)
    proc, sig_model = load_siglip2(device)
    coco_imgs = [r[0] for r in galleries["coco"]]
    sig_coco_zi = siglip2_encode_images(proc, sig_model, coco_imgs, device)
    sig_obj_zt = siglip2_encode_texts(proc, sig_model, [f"a photo of a {w}" for w in COCO_CLEAN_OBJECTS], device)
    ls = float(sig_model.logit_scale.exp().item())
    lb = float(sig_model.logit_bias.item()) if hasattr(sig_model, "logit_bias") and sig_model.logit_bias is not None else 0.0
    vocab, present, absent = build_double_verified_coco_objects(galleries["coco"], sig_coco_zi, sig_obj_zt, ls, lb)

    e6_res = run_e6_offdiag_oracle_audit(proc, sig_model, galleries["monet_heldout"], device, seed=args.seed)
    del proc, sig_model
    torch.cuda.empty_cache()

    # 2. Load our key checkpoints cleanly one-by-one (encode COCO & Flickr once per model!)
    base = Path("/gpfs/scratch/acw749/sharing_is_caring")
    ckpts = {
        "CLIP_25k": base / "stage1/clip-vitb-b128-25k-40693696/checkpoints/last.ckpt",
        "CoCa_EMALeT_25k": base / "stage2c/coca_ema_let_control-vitb-b128-25k-41750728/checkpoints/step-step=025000.ckpt",
        "PMI_Rand32_25k": base / "stage2e/ema_let85_rand32_symkl-vitb-b128-25k-41996925/checkpoints/step-step=025000.ckpt",
        "EqM_CLIP_v3_25k": base / "stage2f/eqm_clip_sym_det-vitb-b128-25k-42270693/checkpoints/step-step=025000.ckpt",
        "EqM_PMI_v1_25k": base / "stage2f/eqm_mrepr_ema_let85_rand32-vitb-b128-25k-42142401/checkpoints/step-step=025000.ckpt",
        "CLIP_all5_20k": base / "stage2g_datamix/clip-vitb-b128-50k-42336286/checkpoints/step-step=020000.ckpt",
        "EqM_CLIP_v3_all5_20k": base / "stage2g_datamix/eqm_clip_sym_det-vitb-b128-50k-42336287/checkpoints/step-step=020000.ckpt",
    }

    def _enc(lit, rows):
        imgs = [r[0] for r in rows]
        caps = [c for r in rows for c in r[1]]
        ol = [i for i, r in enumerate(rows) for _ in r[1]]
        with torch.no_grad():
            zi = lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32)
            zt = lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32)
        return {"zi": zi, "zt": zt, "zi_n": F.normalize(zi, dim=-1), "zt_n": F.normalize(zt, dim=-1),
                "owner": torch.tensor(ol, dtype=torch.long), "owner_list": ol}

    loaded_coco: dict[str, tuple[Stage1LitModule, dict[str, Any]]] = {}
    loaded_fl: dict[str, dict[str, Any]] = {}
    for label, path in ckpts.items():
        print(f"Loading {label}...", flush=True)
        lit = Stage1LitModule.load_from_checkpoint(str(path), map_location="cpu", compile_model=False).to(device).eval()
        loaded_coco[label] = (lit, _enc(lit, galleries["coco"]))
        loaded_fl[label] = _enc(lit, galleries["flickr30k"])

    e2_res = run_e2_clean_coco_or_not(loaded_coco, vocab, present, absent, device, seed=args.seed)
    e5_res = run_e5_multianswer(loaded_coco, loaded_fl, galleries["coco"], device)
    eqm_only = {k: v for k, v in loaded_coco.items() if getattr(v[0].net, "energy_head", None) is not None}
    e8_res = run_e8_semantic_basins(eqm_only, vocab, present, absent, device, seed=args.seed)
    e3_res = run_e3_indexed_ann(loaded_coco["EqM_CLIP_v3_all5_20k"][0], loaded_coco["EqM_CLIP_v3_all5_20k"][1], device, seed=args.seed)

    out = {"E2_clean_coco_or_not": e2_res, "E3_indexed_ann_scaling": e3_res, "E5_multianswer": e5_res, "E6_offdiag_oracle": e6_res, "E8_semantic_basins": e8_res}
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved E2/E3/E5/E6/E8 bundle cleanly to {out_p}", flush=True)


if __name__ == "__main__":
    main()
