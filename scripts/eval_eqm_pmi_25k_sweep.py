"""Particle-Count Sweep (S in {1, 2, 4, 8, 16, 32, 64}) & 9-Optimizer Bidirectional Sweep on Finished 25k EqM-PMI.

Evaluates finished 25k EqM-MRePR (42142401, step-step=025000.ckpt) across:
  Part A: Number of particles S in {1, 2, 4, 8, 16, 32, 64} on:
      - Standard 1-to-1 Retrieval (MONET & Flickr30K, BOTH T->I and I->T, k=16 & k=32)
      - Real Multi-Mode "A OR B" Disjunction (Flickr30K & COCO: Caption Any@10 + Category Prec@10/Both@10/MinMode@10)
      tracking exact candidate fraction (cand_frac), particle spread, and latency (ms/query)!
  Part B: 9-Optimizer Bidirectional Sweep (GD, NAG, NAG+Lang, NAG-Sph, Adam variants) on 25k EqM-PMI
      (MONET & Flickr30K, BOTH T->I and I->T, k=8 & k=32) vs exact Full-Energy O(N) and Raw-Cosine.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.eval_eqm_clip_25k_vs_clip import build_category_or_pairs
from scripts.eval_eqm_optimizers_bidir import _rank_metrics_from_top, descend_with_optimizer
from scripts.eval_real_clip_limits import _extract_img_concepts
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt",
        type=str,
        default="/gpfs/scratch/acw749/sharing_is_caring/stage2f/eqm_mrepr_ema_let85_rand32-vitb-b128-25k-42142401/checkpoints/step-step=025000.ckpt",
    )
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_pmi_25k_sweep.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    lit = Stage1LitModule.load_from_checkpoint(args.ckpt, map_location="cpu", compile_model=False).to(device).eval()
    eh: EqMEnergyHead = lit.net.energy_head
    assert eh is not None
    dim = eh.repr_dim
    seed = 17

    results: dict[str, object] = {"part_a_n_particles": {}, "part_b_optimizers": {}}

    # Encode MONET & Flickr30K once
    encoded = {}
    for pool in ("monet_heldout", "flickr30k"):
        rows = galleries[pool]
        imgs = [r[0] for r in rows]
        caps = [c for r in rows for c in r[1]]
        owner_list = [i for i, r in enumerate(rows) for _ in r[1]]
        owner = torch.tensor(owner_list, dtype=torch.long, device=device)
        with torch.no_grad():
            zi = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt = F.normalize(lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32), dim=-1)
            S_nat = lit.fast_similarity_from_embeds(zi, zt, mode="native")
            S_cos = zi @ zt.T
        encoded[pool] = (rows, imgs, caps, owner_list, owner, zi, zt, S_nat, S_cos)

    # =========================================================================
    # PART A: Number-of-Particles Sweep S in {1, 2, 4, 8, 16, 32, 64}
    # =========================================================================
    particle_counts = [1, 2, 4, 8, 16, 32, 64]
    print("\n================ PART A: NUMBER OF PARTICLES SWEEP (25k EqM-PMI) ================", flush=True)

    for pool in ("monet_heldout", "flickr30k"):
        rows, imgs, caps, owner_list, owner, zi, zt, S_nat, S_cos = encoded[pool]
        N_img, N_txt = S_nat.shape
        Q = min(250, N_img)
        first_cap = [owner_list.index(i) for i in range(Q)]
        tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
        tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
        tgt_i2t = owner[None, :] == torch.arange(Q, device=device)[:, None]

        t2i_full = _rank_metrics_from_top(S_nat[:, first_cap].T.topk(10, dim=1).indices, tgt_t2i)
        i2t_full = _rank_metrics_from_top(S_nat[:Q].topk(10, dim=1).indices, tgt_i2t)
        t2i_cos = _rank_metrics_from_top(S_cos[:, first_cap].T.topk(10, dim=1).indices, tgt_t2i)
        i2t_cos = _rank_metrics_from_top(S_cos[:Q].topk(10, dim=1).indices, tgt_i2t)

        print(f"\n--- Particle Sweep | {pool} (N_img={N_img}, N_txt={N_txt}, Q={Q}) ---", flush=True)
        print(
            f"  [Full O(N)] T->I Nat={t2i_full['R1']:.3f}/{t2i_full['R5']:.3f}/{t2i_full['R10']:.3f} (Cos={t2i_cos['R1']:.3f}/{t2i_cos['R5']:.3f}/{t2i_cos['R10']:.3f}) | "
            f"I->T Nat={i2t_full['R1']:.3f}/{i2t_full['R5']:.3f}/{i2t_full['R10']:.3f} (Cos={i2t_cos['R1']:.3f}/{i2t_cos['R5']:.3f}/{i2t_cos['R10']:.3f})",
            flush=True,
        )

        with torch.inference_mode(False):
            zi_g = zi.detach().clone()
            zt_g = zt.detach().clone()
            zq_t2i = zt_g[first_cap].clone()
            zx_i2t = zi_g[:Q].clone()

        # Also prepare Flickr "A OR B" category & caption pairs to see multi-mode scaling with S!
        do_or = pool == "flickr30k"
        if do_or:
            vocab, Y_con = _extract_img_concepts(rows, top_k=32)
            w2i = {w: idx for idx, w in enumerate(vocab)}
            prompts = [f"a photo of {w}" for w in vocab]
            with torch.no_grad():
                z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            with torch.inference_mode(False):
                z_pr_g = z_pr.detach().clone()
            cat_or = build_category_or_pairs(vocab, Y_con, max_queries=80, seed=seed)
            zq_ca = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
            zq_cb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)
            rng = random.Random(seed)
            idxs = list(range(N_img))
            rng.shuffle(idxs)
            first_cap_all = [owner_list.index(i) for i in range(N_img)]
            cap_or = [(idxs[k], idxs[k + 1]) for k in range(0, min(200, N_img - 1), 2)]
            za_cap = torch.stack([zt_g[first_cap_all[i1]] for i1, _ in cap_or], dim=0)
            zb_cap = torch.stack([zt_g[first_cap_all[i2]] for _, i2 in cap_or], dim=0)

        pool_part_res = {"full_t2i": t2i_full, "full_i2t": i2t_full, "by_S": {}}

        for S in particle_counts:
            # T->I (NAG + mild Langevin n=0.15)
            t0 = time.perf_counter()
            zp_t2i = descend_with_optimizer(
                lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
                n_queries=Q, dim=dim, device=device, opt_name="nag", n_particles=S, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.15, seed=seed,
            )
            top_t2i_k16, u_t2i_k16 = particle_ann_retrieve(
                zp_t2i, zi_g, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_t2i[q : q + 1].expand_as(c)), k_per_particle=16, top_k=10,
            )
            ms_t2i = (time.perf_counter() - t0) * 1000.0 / Q
            top_t2i_k32, u_t2i_k32 = particle_ann_retrieve(
                zp_t2i, zi_g, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_t2i[q : q + 1].expand_as(c)), k_per_particle=32, top_k=10,
            )
            m_t16 = _rank_metrics_from_top(top_t2i_k16, tgt_t2i)
            m_t32 = _rank_metrics_from_top(top_t2i_k32, tgt_t2i)

            # I->T (Adam-Spherical)
            t0 = time.perf_counter()
            zp_i2t = descend_with_optimizer(
                lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq) + 0.5 * zq.pow(2).sum(dim=-1),
                n_queries=Q, dim=dim, device=device, opt_name="adam", n_particles=S, steps=30, lr=0.08, beta2=0.90, project_every_step=True, seed=seed,
            )
            top_i2t_k16, u_i2t_k16 = particle_ann_retrieve(
                zp_i2t, zt_g, exact_energy_fn=lambda q, c: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(c), c), k_per_particle=16, top_k=10,
            )
            ms_i2t = (time.perf_counter() - t0) * 1000.0 / Q
            top_i2t_k32, u_i2t_k32 = particle_ann_retrieve(
                zp_i2t, zt_g, exact_energy_fn=lambda q, c: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(c), c), k_per_particle=32, top_k=10,
            )
            m_i16 = _rank_metrics_from_top(top_i2t_k16, tgt_i2t)
            m_i32 = _rank_metrics_from_top(top_i2t_k32, tgt_i2t)

            entry = {
                "t2i_k16": {**m_t16, "cf": float(u_t2i_k16.item() / N_img), "ms_per_q": round(ms_t2i, 2)},
                "t2i_k32": {**m_t32, "cf": float(u_t2i_k32.item() / N_img)},
                "i2t_k16": {**m_i16, "cf": float(u_i2t_k16.item() / N_txt), "ms_per_q": round(ms_i2t, 2)},
                "i2t_k32": {**m_i32, "cf": float(u_i2t_k32.item() / N_txt)},
            }

            or_str = ""
            if do_or:
                beta = 6.0
                # Category OR with S particles
                zp_cor = descend_with_optimizer(
                    lambda z: -torch.logaddexp(
                        -beta * eh.energy_pairs(z, zq_ca[:, None, :].expand_as(z)),
                        -beta * eh.energy_pairs(z, zq_cb[:, None, :].expand_as(z)),
                    ) / beta,
                    n_queries=len(cat_or), dim=dim, device=device, opt_name="nag", n_particles=S, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
                )
                top_cor, u_cor = particle_ann_retrieve(
                    zp_cor, zi_g,
                    exact_energy_fn=lambda q, c: -torch.logaddexp(
                        -beta * eh.energy_pairs(c, zq_ca[q : q + 1].expand_as(c)),
                        -beta * eh.energy_pairs(c, zq_cb[q : q + 1].expand_as(c)),
                    ) / beta,
                    k_per_particle=32, top_k=10,
                )
                pp10, pb10, pmm = [], [], []
                for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                    t10 = top_cor[qi].cpu()
                    ha = int(only_a[t10].sum().item())
                    hb = int(only_b[t10].sum().item())
                    hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                    pp10.append(hab / 10.0)
                    pb10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                    pmm.append(min(ha, hb) / 5.0)

                # Caption OR with S particles
                zp_cap = descend_with_optimizer(
                    lambda z: -torch.logaddexp(
                        -beta * eh.energy_pairs(z, za_cap[:, None, :].expand_as(z)),
                        -beta * eh.energy_pairs(z, zb_cap[:, None, :].expand_as(z)),
                    ) / beta,
                    n_queries=len(cap_or), dim=dim, device=device, opt_name="nag", n_particles=S, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
                )
                top_cap, u_cap = particle_ann_retrieve(
                    zp_cap, zi_g,
                    exact_energy_fn=lambda q, c: -torch.logaddexp(
                        -beta * eh.energy_pairs(c, za_cap[q : q + 1].expand_as(c)),
                        -beta * eh.energy_pairs(c, zb_cap[q : q + 1].expand_as(c)),
                    ) / beta,
                    k_per_particle=32, top_k=10,
                )
                cap_a10 = sum(1.0 for qi, (i1, i2) in enumerate(cap_or) if (i1 in top_cap[qi].tolist() or i2 in top_cap[qi].tolist())) / len(cap_or)
                entry["flickr_cat_or"] = {
                    "prec10": sum(pp10) / len(cat_or),
                    "both10": sum(pb10) / len(cat_or),
                    "minmode10": sum(pmm) / len(cat_or),
                    "cf": float(u_cor.item() / N_img),
                }
                entry["flickr_cap_or"] = {"any10": cap_a10, "cf": float(u_cap.item() / N_img)}
                or_str = f" | CatOR P10={entry['flickr_cat_or']['prec10']:.3f} B10={entry['flickr_cat_or']['both10']:.3f} (cf={entry['flickr_cat_or']['cf']:.3f}) | CapOR A10={cap_a10:.3f}"

            pool_part_res["by_S"][str(S)] = entry
            print(
                f"  S={S:2d} | T->I k16={m_t16['R1']:.3f}/{m_t16['R5']:.3f}/{m_t16['R10']:.3f} k32={m_t32['R1']:.3f}/{m_t32['R5']:.3f}/{m_t32['R10']:.3f} (cf={entry['t2i_k16']['cf']:.3f}/{entry['t2i_k32']['cf']:.3f}, {ms_t2i:.2f}ms) | "
                f"I->T k16={m_i16['R1']:.3f}/{m_i16['R5']:.3f}/{m_i16['R10']:.3f} k32={m_i32['R1']:.3f}/{m_i32['R5']:.3f}/{m_i32['R10']:.3f} (cf={entry['i2t_k16']['cf']:.3f}/{entry['i2t_k32']['cf']:.3f}){or_str}",
                flush=True,
            )

        results["part_a_n_particles"][pool] = pool_part_res

    # =========================================================================
    # PART B: 9-Optimizer Bidirectional Sweep on Finished 25k EqM-PMI (S=16)
    # =========================================================================
    optimizers = [
        ("GD (lr=0.40)", dict(opt_name="gd", lr=0.40, langevin_noise=0.0)),
        ("NAG (lr=0.25, m=0.75)", dict(opt_name="nag", lr=0.25, momentum=0.75, langevin_noise=0.0)),
        ("NAG+Lang (n=0.35)", dict(opt_name="nag", lr=0.25, momentum=0.75, langevin_noise=0.35)),
        ("NAG-Spherical (lr=0.25)", dict(opt_name="nag", lr=0.25, momentum=0.75, project_every_step=True)),
        ("Adam b2=0.90 (lr=0.08)", dict(opt_name="adam", lr=0.08, beta2=0.90, langevin_noise=0.0)),
        ("Adam b2=0.95 (lr=0.08)", dict(opt_name="adam", lr=0.08, beta2=0.95, langevin_noise=0.0)),
        ("Adam b2=0.90 (lr=0.15)", dict(opt_name="adam", lr=0.15, beta2=0.90, langevin_noise=0.0)),
        ("Adam+Lang (lr=0.08, n=0.30)", dict(opt_name="adam", lr=0.08, beta2=0.90, langevin_noise=0.30)),
        ("Adam-Spherical (lr=0.08)", dict(opt_name="adam", lr=0.08, beta2=0.90, project_every_step=True)),
    ]

    print("\n================ PART B: 9-OPTIMIZER BIDIRECTIONAL SWEEP (25k EqM-PMI, S=16) ================", flush=True)
    for pool in ("monet_heldout", "flickr30k"):
        rows, imgs, caps, owner_list, owner, zi, zt, S_nat, S_cos = encoded[pool]
        N_img, N_txt = S_nat.shape
        Q = min(250, N_img)
        first_cap = [owner_list.index(i) for i in range(Q)]
        tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
        tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
        tgt_i2t = owner[None, :] == torch.arange(Q, device=device)[:, None]

        with torch.inference_mode(False):
            zi_g = zi.detach().clone()
            zt_g = zt.detach().clone()
            zq_t2i = zt_g[first_cap].clone()
            zx_i2t = zi_g[:Q].clone()

        print(f"\n--- Optimizer Sweep | {pool} (Q={Q}) ---", flush=True)
        pool_opt_res = {}
        eye_s = torch.eye(16, dtype=torch.bool, device=device)[None]

        for opt_label, opt_kw in optimizers:
            zp_t2i = descend_with_optimizer(
                lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
                n_queries=Q, dim=dim, device=device, n_particles=16, steps=30, seed=seed, **opt_kw,
            )
            top_t8, u_t8 = particle_ann_retrieve(zp_t2i, zi_g, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_t2i[q : q + 1].expand_as(c)), k_per_particle=8, top_k=10)
            top_t32, u_t32 = particle_ann_retrieve(zp_t2i, zi_g, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_t2i[q : q + 1].expand_as(c)), k_per_particle=32, top_k=10)
            mt8 = _rank_metrics_from_top(top_t8, tgt_t2i)
            mt32 = _rank_metrics_from_top(top_t32, tgt_t2i)
            spr_t = float((1.0 - torch.einsum("qsd,qtd->qst", zp_t2i, zp_t2i).masked_select(~eye_s).mean()).item())

            zp_i2t = descend_with_optimizer(
                lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq) + 0.5 * zq.pow(2).sum(dim=-1),
                n_queries=Q, dim=dim, device=device, n_particles=16, steps=30, seed=seed, **opt_kw,
            )
            top_i8, u_i8 = particle_ann_retrieve(zp_i2t, zt_g, exact_energy_fn=lambda q, c: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(c), c), k_per_particle=8, top_k=10)
            top_i32, u_i32 = particle_ann_retrieve(zp_i2t, zt_g, exact_energy_fn=lambda q, c: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(c), c), k_per_particle=32, top_k=10)
            mi8 = _rank_metrics_from_top(top_i8, tgt_i2t)
            mi32 = _rank_metrics_from_top(top_i32, tgt_i2t)
            spr_i = float((1.0 - torch.einsum("qsd,qtd->qst", zp_i2t, zp_i2t).masked_select(~eye_s).mean()).item())

            pool_opt_res[opt_label] = {
                "t2i_k8": mt8, "t2i_k32": mt32, "t2i_cf8": float(u_t8.item() / N_img), "t2i_cf32": float(u_t32.item() / N_img), "t2i_spr": spr_t,
                "i2t_k8": mi8, "i2t_k32": mi32, "i2t_cf8": float(u_i8.item() / N_txt), "i2t_cf32": float(u_i32.item() / N_txt), "i2t_spr": spr_i,
            }
            print(
                f"  {opt_label:28s} | T->I k8={mt8['R1']:.3f}/{mt8['R5']:.3f}/{mt8['R10']:.3f} k32={mt32['R1']:.3f}/{mt32['R5']:.3f}/{mt32['R10']:.3f} (spr={spr_t:.3f}) | "
                f"I->T k8={mi8['R1']:.3f}/{mi8['R5']:.3f}/{mi8['R10']:.3f} k32={mi32['R1']:.3f}/{mi32['R5']:.3f}/{mi32['R10']:.3f} (spr={spr_i:.3f})",
                flush=True,
            )

        results["part_b_optimizers"][pool] = pool_opt_res

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"\nSaved 25k EqM-PMI particle & optimizer sweep to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
