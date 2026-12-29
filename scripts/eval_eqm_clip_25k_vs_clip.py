"""Comprehensive 25k Head-to-Head Evaluation: EqM-CLIP (Particle Dropping) vs Base CLIP (Cosine).

Evaluates finished 25k checkpoints on identical real queries (MONET, Flickr30K, COCO):
  1. Standard 1-to-1 Retrieval (T->I & I->T): Base CLIP vs EqM-CLIP (Particle Dropping k=32 & Full Energy)
  2. Real Category-Level "A OR B" Disjunction (80 pairs of real visual concepts where BOTH A&~B and B&~A
     have >=15 images): Prec@10, BothInTop10, MinModeHits@10, Particle Spread!
  3. Real Caption-Level "A OR B" Disjunction (100 caption pairs): Any@10, WorstMRR
  4. Real Concept "A NOT B" Negation (80 concept pairs): Prec@5, Viol@5, Contrast Acc
  5. Real Latent Image Editing (anchor image with A&~B -> edit toward B&~A): Edit Success@5 & Non-A Retention!
  6. Visual Richness: Backbone/Head RankMe + 32-concept Multi-Label Visual Linear Probe AUROC.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.eval_eqm_optimizers_bidir import _rank_metrics_from_top, descend_with_optimizer
from scripts.eval_real_clip_limits import (
    _extract_img_concepts,
    _multilabel_linear_probe,
    _rankme,
    build_real_not_pairs,
    encode_backbone_list,
)
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule
from src.pmi.metrics import retrieval_metrics


def build_category_or_pairs(
    vocab: list[str], Y: torch.Tensor, max_queries: int = 80, seed: int = 17
) -> list[tuple[str, str, torch.Tensor, torch.Tensor]]:
    """Build real concept pairs (A, B) where BOTH (A & ~B) and (B & ~A) have >= 15 real images."""
    rng = random.Random(seed)
    K = len(vocab)
    cands = [(i, j) for i in range(K) for j in range(i + 1, K)]
    rng.shuffle(cands)
    pairs = []
    for i, j in cands:
        only_a = Y[:, i] & (~Y[:, j])
        only_b = Y[:, j] & (~Y[:, i])
        if int(only_a.sum()) >= 15 and int(only_b.sum()) >= 15:
            pairs.append((vocab[i], vocab[j], only_a, only_b))
            if len(pairs) >= max_queries:
                break
    return pairs


def build_real_edit_queries(
    vocab: list[str], Y: torch.Tensor, max_queries: int = 120, seed: int = 17
) -> list[tuple[int, str, str, torch.Tensor, torch.Tensor]]:
    """Build real editing tasks: start at real image `idx` (has A, not B), edit 'add B, remove A' -> target (B & ~A)."""
    rng = random.Random(seed + 101)
    or_pairs = build_category_or_pairs(vocab, Y, max_queries=60, seed=seed)
    queries = []
    for wa, wb, only_a, only_b in or_pairs:
        a_idxs = torch.nonzero(only_a, as_tuple=False).squeeze(-1).tolist()
        rng.shuffle(a_idxs)
        for anchor in a_idxs[:2]:
            queries.append((anchor, wa, wb, only_a, only_b))
            if len(queries) >= max_queries:
                return queries
    return queries


def eval_model(
    name: str,
    ckpt_path: Path,
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    seed: int = 17,
) -> dict[str, dict[str, float]]:
    print(f"\n==================== {name} ({ckpt_path.name}) ====================", flush=True)
    lit = Stage1LitModule.load_from_checkpoint(str(ckpt_path), map_location="cpu", compile_model=False).to(device).eval()
    eh: EqMEnergyHead | None = getattr(lit.net, "energy_head", None)
    is_eqm = eh is not None

    results: dict[str, dict[str, float]] = {}

    # 1. Standard 1-to-1 on MONET + Flickr30K + COCO (Full + Particle Dropping k=32 on Q=250!)
    for pool in ("monet_heldout", "flickr30k", "coco"):
        rows = galleries[pool]
        imgs = [r[0] for r in rows]
        caps = [c for r in rows for c in r[1]]
        owner_list = [i for i, r in enumerate(rows) for _ in r[1]]
        owner = torch.tensor(owner_list, dtype=torch.long)

        with torch.no_grad():
            zi = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt = F.normalize(lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32), dim=-1)
            S_full = lit.fast_similarity_from_embeds(zi, zt, mode="native" if is_eqm else "cosine").cpu()

        m_full = retrieval_metrics(S_full, owner=owner, prefix_m="i", compute_auroc=False)
        pool_out: dict[str, float] = {
            "full_mR": m_full["mR"],
            "full_t2i_R1": m_full["t2i_R1"],
            "full_t2i_R5": m_full["t2i_R5"],
            "full_t2i_R10": m_full["t2i_R10"],
            "full_i2t_R1": m_full["i2t_R1"],
            "full_i2t_R5": m_full["i2t_R5"],
            "full_i2t_R10": m_full["i2t_R10"],
        }

        if is_eqm:
            assert eh is not None
            dim = eh.repr_dim
            N_img, N_txt = S_full.shape
            Q = min(250, N_img)
            first_cap = [owner_list.index(i) for i in range(Q)]
            tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
            tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
            tgt_i2t = owner.to(device)[None, :] == torch.arange(Q, device=device)[:, None]

            # Full-gallery metrics on same Q=250 subset for exact recovery ratio
            q_t2i_full = _rank_metrics_from_top(S_full[:, first_cap].T.to(device).topk(10, dim=1).indices, tgt_t2i)
            q_i2t_full = _rank_metrics_from_top(S_full[:Q].to(device).topk(10, dim=1).indices, tgt_i2t)

            with torch.inference_mode(False):
                zi_g = zi.detach().clone()
                zt_g = zt.detach().clone()
                zq_t2i = zt_g[first_cap].clone()
                zx_i2t = zi_g[:Q].clone()

            # T->I particle dropping (NAG, k=32)
            zp_t2i = descend_with_optimizer(
                lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
                n_queries=Q, dim=dim, device=device, opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, seed=seed,
            )
            top_t2i, u_t2i = particle_ann_retrieve(
                zp_t2i, zi_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
                k_per_particle=32, top_k=10,
            )
            m_pt2i = _rank_metrics_from_top(top_t2i, tgt_t2i)

            # I->T particle dropping (Adam-Spherical for v1 asym, NAG for v2 sym — avoid double prior when eh.symmetric!)
            extra_q = 0.0 if eh.symmetric else 0.5
            zp_i2t = descend_with_optimizer(
                lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq)
                + (extra_q * zq.pow(2).sum(dim=-1) if extra_q > 0 else 0.0),
                n_queries=Q,
                dim=dim,
                device=device,
                opt_name="nag" if eh.symmetric else "adam",
                n_particles=16,
                steps=30,
                lr=0.25 if eh.symmetric else 0.08,
                momentum=0.75,
                beta2=0.90,
                project_every_step=(not eh.symmetric),
                seed=seed,
            )
            top_i2t, u_i2t = particle_ann_retrieve(
                zp_i2t, zt_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(cand), cand),
                k_per_particle=32, top_k=10,
            )
            m_pi2t = _rank_metrics_from_top(top_i2t, tgt_i2t)

            pool_out.update({
                "q250_full_t2i_mR": (q_t2i_full["R1"] + q_t2i_full["R5"] + q_t2i_full["R10"]) / 3.0,
                "q250_part_t2i_mR": (m_pt2i["R1"] + m_pt2i["R5"] + m_pt2i["R10"]) / 3.0,
                "q250_part_t2i_cf": float(u_t2i.item() / N_img),
                "q250_full_i2t_mR": (q_i2t_full["R1"] + q_i2t_full["R5"] + q_i2t_full["R10"]) / 3.0,
                "q250_part_i2t_mR": (m_pi2t["R1"] + m_pi2t["R5"] + m_pi2t["R10"]) / 3.0,
                "q250_part_i2t_cf": float(u_i2t.item() / N_txt),
            })

        # 2. Multi-mode / Negation / Editing / Visual Probe on Flickr30K and COCO
        if pool in ("flickr30k", "coco"):
            with torch.no_grad():
                z_bb = encode_backbone_list(lit, imgs, batch_size=64)
            vocab, Y_con = _extract_img_concepts(rows, top_k=32)
            w2i = {w: idx for idx, w in enumerate(vocab)}
            prompts = [f"a photo of {w}" for w in vocab]
            with torch.no_grad():
                z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

            pool_out["head_rankme"] = _rankme(zi.cpu())
            pool_out["backbone_rankme"] = _rankme(z_bb)
            pool_out["head_concept_auroc"] = _multilabel_linear_probe(zi.cpu(), Y_con, seed=seed)
            pool_out["backbone_concept_auroc"] = _multilabel_linear_probe(z_bb, Y_con, seed=seed)

            # 2A. Category-level "A OR B" (80 pairs where BOTH A&~B and B&~A have >=15 real images!)
            cat_or = build_category_or_pairs(vocab, Y_con, max_queries=80, seed=seed)
            Q_cor = len(cat_or)
            beta_or = 6.0

            if not is_eqm:
                p10, b10, minm = [], [], []
                for wa, wb, only_a, only_b in cat_or:
                    q_c = F.normalize(z_pr[w2i[wa]] + z_pr[w2i[wb]], dim=-1)
                    t10 = (zi @ q_c).cpu().topk(10).indices
                    ha = int(only_a[t10].sum().item())
                    hb = int(only_b[t10].sum().item())
                    hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                    p10.append(hab / 10.0)
                    b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                    minm.append(min(ha, hb) / 5.0)
                pool_out["cat_or_prec10"] = sum(p10) / Q_cor
                pool_out["cat_or_both10"] = sum(b10) / Q_cor
                pool_out["cat_or_minmode10"] = sum(minm) / Q_cor
            else:
                assert eh is not None
                with torch.inference_mode(False):
                    zi_g = zi.detach().clone()
                    z_pr_g = z_pr.detach().clone()
                zq_a = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
                zq_b = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)

                # Full EqM energy OR
                fp10, fb10, fminm = [], [], []
                for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                    with torch.no_grad():
                        ea = eh.energy_pairs(zi_g, zq_a[qi : qi + 1].expand_as(zi_g))
                        eb = eh.energy_pairs(zi_g, zq_b[qi : qi + 1].expand_as(zi_g))
                        s_or = (torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or).cpu()
                    t10 = s_or.topk(10).indices
                    ha = int(only_a[t10].sum().item())
                    hb = int(only_b[t10].sum().item())
                    hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                    fp10.append(hab / 10.0)
                    fb10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                    fminm.append(min(ha, hb) / 5.0)

                # Particle-Dropping EqM OR (16 particles, NAG+Langevin n=0.50, k=32)
                def _e_cat_or(z: torch.Tensor) -> torch.Tensor:
                    ea = eh.energy_pairs(z, zq_a[:, None, :].expand_as(z))
                    eb = eh.energy_pairs(z, zq_b[:, None, :].expand_as(z))
                    return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

                zp_cor = descend_with_optimizer(
                    _e_cat_or, n_queries=Q_cor, dim=eh.repr_dim, device=device,
                    opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
                )
                top_cor, u_cor = particle_ann_retrieve(
                    zp_cor, zi_g,
                    exact_energy_fn=lambda q, cand: -torch.logaddexp(
                        -beta_or * eh.energy_pairs(cand, zq_a[q : q + 1].expand_as(cand)),
                        -beta_or * eh.energy_pairs(cand, zq_b[q : q + 1].expand_as(cand)),
                    ) / beta_or,
                    k_per_particle=32, top_k=10,
                )
                pp10, pb10, pminm = [], [], []
                for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                    t10 = top_cor[qi].cpu()
                    ha = int(only_a[t10].sum().item())
                    hb = int(only_b[t10].sum().item())
                    hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                    pp10.append(hab / 10.0)
                    pb10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                    pminm.append(min(ha, hb) / 5.0)

                p_sim = torch.einsum("qsd,qtd->qst", zp_cor, zp_cor)
                eye_s = torch.eye(zp_cor.size(1), dtype=torch.bool, device=device)[None]
                pool_out.update({
                    "cat_or_full_prec10": sum(fp10) / Q_cor,
                    "cat_or_full_both10": sum(fb10) / Q_cor,
                    "cat_or_full_minmode10": sum(fminm) / Q_cor,
                    "cat_or_part_prec10": sum(pp10) / Q_cor,
                    "cat_or_part_both10": sum(pb10) / Q_cor,
                    "cat_or_part_minmode10": sum(pminm) / Q_cor,
                    "cat_or_part_cf": float(u_cor.item() / len(imgs)),
                    "cat_or_part_spread": float((1.0 - p_sim.masked_select(~eye_s).mean()).item()),
                })

            # 2B. Caption-level "A OR B" (100 distinct caption pairs, identical seed=17)
            rng = random.Random(seed)
            N_img = len(imgs)
            first_cap_all = [owner_list.index(i) for i in range(N_img)]
            idxs = list(range(N_img))
            rng.shuffle(idxs)
            cap_or = [(idxs[k], idxs[k + 1]) for k in range(0, min(200, N_img - 1), 2)]
            Q_or = len(cap_or)
            if not is_eqm:
                a10 = []
                for i1, i2 in cap_or:
                    c1, c2 = first_cap_all[i1], first_cap_all[i2]
                    q_c = F.normalize(zt[c1] + zt[c2], dim=-1)
                    s_c = (zi @ q_c).cpu()
                    r1 = int((s_c > s_c[i1]).sum().item()) + 1
                    r2 = int((s_c > s_c[i2]).sum().item()) + 1
                    a10.append(1.0 if (r1 <= 10 or r2 <= 10) else 0.0)
                pool_out["cap_or_any10"] = sum(a10) / Q_or
            else:
                assert eh is not None
                with torch.inference_mode(False):
                    zi_g = zi.detach().clone()
                    zt_g = zt.detach().clone()
                za_c = torch.stack([zt_g[first_cap_all[i1]] for i1, _ in cap_or], dim=0)
                zb_c = torch.stack([zt_g[first_cap_all[i2]] for _, i2 in cap_or], dim=0)
                zp_or = descend_with_optimizer(
                    lambda z: -torch.logaddexp(
                        -beta_or * eh.energy_pairs(z, za_c[:, None, :].expand_as(z)),
                        -beta_or * eh.energy_pairs(z, zb_c[:, None, :].expand_as(z)),
                    ) / beta_or,
                    n_queries=Q_or, dim=eh.repr_dim, device=device,
                    opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
                )
                top_or, u_or = particle_ann_retrieve(
                    zp_or, zi_g,
                    exact_energy_fn=lambda q, cand: -torch.logaddexp(
                        -beta_or * eh.energy_pairs(cand, za_c[q : q + 1].expand_as(cand)),
                        -beta_or * eh.energy_pairs(cand, zb_c[q : q + 1].expand_as(cand)),
                    ) / beta_or,
                    k_per_particle=32, top_k=10,
                )
                pa10 = [1.0 if (i1 in top_or[qi].tolist() or i2 in top_or[qi].tolist()) else 0.0 for qi, (i1, i2) in enumerate(cap_or)]
                pool_out["cap_or_part_any10"] = sum(pa10) / Q_or
                pool_out["cap_or_part_cf"] = float(u_or.item() / N_img)

            # 2C. Concept "A NOT B" Negation (80 pairs)
            not_pairs = build_real_not_pairs(vocab, Y_con, max_queries=80, seed=seed)
            gamma_not = 0.75
            Q_not = len(not_pairs)
            if not is_eqm:
                p5, v5, ca = [], [], []
                for wa, wb, valid_m, distract_m in not_pairs:
                    q_n = F.normalize(z_pr[w2i[wa]] - gamma_not * z_pr[w2i[wb]], dim=-1)
                    s_c = (zi @ q_n).cpu()
                    t5 = s_c.topk(5).indices
                    p5.append(float(valid_m[t5].float().mean().item()))
                    v5.append(float(distract_m[t5].float().mean().item()))
                    ca.append(float((s_c[valid_m][:, None] > s_c[distract_m][None, :]).float().mean().item()))
                pool_out["not_prec5"] = sum(p5) / Q_not
                pool_out["not_viol5"] = sum(v5) / Q_not
                pool_out["not_contrast_acc"] = sum(ca) / Q_not
            else:
                assert eh is not None
                with torch.inference_mode(False):
                    zi_g = zi.detach().clone()
                    z_pr_g = z_pr.detach().clone()
                zq_na = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in not_pairs], dim=0)
                zq_nb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in not_pairs], dim=0)
                zp_not = descend_with_optimizer(
                    lambda z: eh.energy_pairs(z, zq_na[:, None, :].expand_as(z))
                    - gamma_not * eh.energy_pairs(z, zq_nb[:, None, :].expand_as(z)),
                    n_queries=Q_not, dim=eh.repr_dim, device=device,
                    opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.25, seed=seed,
                )
                top_not, u_not = particle_ann_retrieve(
                    zp_not, zi_g,
                    exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_na[q : q + 1].expand_as(cand))
                    - gamma_not * eh.energy_pairs(cand, zq_nb[q : q + 1].expand_as(cand)),
                    k_per_particle=32, top_k=5,
                )
                pp5, pv5 = [], []
                for qi, (_, _, valid_m, distract_m) in enumerate(not_pairs):
                    t5 = top_not[qi].cpu()
                    pp5.append(float(valid_m[t5].float().mean().item()))
                    pv5.append(float(distract_m[t5].float().mean().item()))
                pool_out["not_part_prec5"] = sum(pp5) / Q_not
                pool_out["not_part_viol5"] = sum(pv5) / Q_not
                pool_out["not_part_cf"] = float(u_not.item() / N_img)

            # 2D. Real Latent Image Editing: start at anchor image (has A, not B) -> "add B, remove A" -> target (B & ~A)
            # Also track context preservation: mean cosine similarity in frozen backbone space (or shared other concepts)!
            edit_qs = build_real_edit_queries(vocab, Y_con, max_queries=120, seed=seed)
            Q_ed = len(edit_qs)
            z_bb_n = F.normalize(z_bb.float(), dim=-1)
            if not is_eqm:
                ed_succ, ed_old_rem, ed_sim = [], [], []
                for anchor, wa, wb, only_a, only_b in edit_qs:
                    q_ed = F.normalize(zi[anchor] + 0.75 * z_pr[w2i[wb]] - 0.75 * z_pr[w2i[wa]], dim=-1)
                    s_ed = (zi @ q_ed).cpu()
                    s_ed[anchor] = -1e9  # exclude anchor itself
                    t5 = s_ed.topk(5).indices
                    ed_succ.append(float(only_b[t5].float().mean().item()))
                    ed_old_rem.append(float((~Y_con[t5, w2i[wa]]).float().mean().item()))
                    ed_sim.append(float((z_bb_n[t5] @ z_bb_n[anchor]).mean().item()))
                pool_out["edit_succ5"] = sum(ed_succ) / Q_ed
                pool_out["edit_removeA5"] = sum(ed_old_rem) / Q_ed
                pool_out["edit_bb_preserve"] = sum(ed_sim) / Q_ed
            else:
                assert eh is not None
                with torch.inference_mode(False):
                    zi_g = zi.detach().clone()
                    z_pr_g = z_pr.detach().clone()
                z_anc = torch.stack([zi_g[a] for a, _, _, _, _ in edit_qs], dim=0)
                zq_ea = torch.stack([z_pr_g[w2i[wa]] for _, wa, _, _, _ in edit_qs], dim=0)
                zq_eb = torch.stack([z_pr_g[w2i[wb]] for _, _, wb, _, _ in edit_qs], dim=0)
                # Warm-start particles at anchor image + mild proximity tether (0.35 * ||z - z_anc||^2) + E(z,B) - 0.75*E(z,A)
                zp_ed = eh.descend_particles(
                    lambda z: eh.energy_pairs(z, zq_eb[:, None, :].expand_as(z))
                    - 0.75 * eh.energy_pairs(z, zq_ea[:, None, :].expand_as(z))
                    + 0.35 * (z - z_anc[:, None, :]).pow(2).sum(dim=-1),
                    n_queries=Q_ed, n_particles=12, steps=25, step_size=0.20, momentum=0.70,
                    langevin_noise=0.15, init_z=z_anc, init_noise=0.15, seed=seed,
                )
                top_ed, u_ed = particle_ann_retrieve(
                    zp_ed, zi_g,
                    exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_eb[q : q + 1].expand_as(cand))
                    - 0.75 * eh.energy_pairs(cand, zq_ea[q : q + 1].expand_as(cand))
                    + 0.35 * (cand - z_anc[q : q + 1]).pow(2).sum(dim=-1),
                    k_per_particle=32, top_k=6,
                )
                ed_succ, ed_old_rem, ed_sim = [], [], []
                for qi, (anchor, wa, wb, only_a, only_b) in enumerate(edit_qs):
                    t_list = [idx for idx in top_ed[qi].tolist() if idx != anchor][:5]
                    t5 = torch.tensor(t_list, dtype=torch.long)
                    ed_succ.append(float(only_b[t5].float().mean().item()))
                    ed_old_rem.append(float((~Y_con[t5, w2i[wa]]).float().mean().item()))
                    ed_sim.append(float((z_bb_n[t5] @ z_bb_n[anchor]).mean().item()))
                pool_out["edit_part_succ5"] = sum(ed_succ) / Q_ed
                pool_out["edit_part_removeA5"] = sum(ed_old_rem) / Q_ed
                pool_out["edit_part_bb_preserve"] = sum(ed_sim) / Q_ed
                pool_out["edit_part_cf"] = float(u_ed.item() / N_img)

        results[pool] = pool_out
        print(f"  [{pool:13s}] " + " | ".join(f"{k}={v:.4f}" for k, v in sorted(pool_out.items())), flush=True)

    del lit
    torch.cuda.empty_cache()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_clip_25k_vs_clip.json")
    p.add_argument("--suite", type=str, default="clip", choices=["clip", "full2x2", "v3"])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    base = Path("/gpfs/scratch/acw749/sharing_is_caring")

    if args.suite == "clip":
        targets = [
            ("Base CLIP (25k)", base / "stage1/clip-vitb-b128-25k-40693696/checkpoints/last.ckpt"),
            ("EqM-CLIP (25k)", base / "stage2f/eqm_clip-vitb-b128-25k-42142402/checkpoints/step-step=025000.ckpt"),
        ]
    elif args.suite == "v3":
        targets = [
            ("EqM-CLIP v3 Sym+Det (25k)", base / "stage2f/eqm_clip_sym_det-vitb-b128-25k-42270693/checkpoints/step-step=025000.ckpt"),
        ]
    else:
        targets = [
            ("S2e Arm1 Cosine-PMI (25k)", base / "stage2e/ema_let85_rand32_symkl-vitb-b128-25k-41996925/checkpoints/last.ckpt"),
            ("EqM-MRePR PMI+EqM (25k)", base / "stage2f/eqm_mrepr_ema_let85_rand32-vitb-b128-25k-42142401/checkpoints/step-step=025000.ckpt"),
            ("EqM-CLIP v2 Sym (25k)", base / "stage2f/eqm_clip_sym-vitb-b128-25k-42175098/checkpoints/step-step=025000.ckpt"),
        ]
    out = {}
    for name, path in targets:
        if not path.exists():
            print(f"[SKIP] Missing {name}: {path}", flush=True)
            continue
        t0 = time.perf_counter()
        out[name] = eval_model(name, path, galleries, device=device, seed=17)
        print(f"Done {name} in {time.perf_counter() - t0:.1f}s", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved 25k head-to-head results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
