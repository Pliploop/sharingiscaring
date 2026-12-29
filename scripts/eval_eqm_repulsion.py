"""Test Inter-Particle Repulsion (SVGD-style RBF Repulsion on S^{d-1}) for Multi-Well Discovery in EqM-E.

Tests zero-retraining annealed RBF repulsion during particle descent on finished 25k checkpoints
(EqM-PMI 42142401 and EqM-CLIP v2 Sym 42175098) across:
  1. Flickr30K & COCO Category "A OR B": Prec@10, Both@10, MinMode@10, spread, n_basins (cos < 0.85), cand_frac
  2. Flickr30K & COCO Caption "A OR B": Any@10, WorstMRR, spread, n_basins, cand_frac
  3. Natural Multi-Mode 5-Caption I->T Recall (Flickr30K, 1 image -> 5 human captions): All5_Cov@10, R@10, spread
  4. Standard 1-to-1 Sanity Check (MONET T->I R@1/5/10): ensures repulsion does not hurt unimodal queries.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from scripts.eval_eqm_clip_25k_vs_clip import build_category_or_pairs
from scripts.eval_eqm_optimizers_bidir import _rank_metrics_from_top
from scripts.eval_real_clip_limits import _extract_img_concepts
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule


def count_distinct_basins(z_particles: torch.Tensor, cos_thresh: float = 0.85) -> float:
    """Greedy clustering count: average number of distinct particle landing basins (pairwise cos < cos_thresh)."""
    # z_particles: (Q, S, d) unit-normalized
    Q, S, _ = z_particles.shape
    sim = torch.einsum("qsd,qtd->qst", z_particles, z_particles).cpu()
    counts = []
    for q in range(Q):
        s_q = sim[q]
        reps: list[int] = []
        for i in range(S):
            if not any(s_q[i, r].item() >= cos_thresh for r in reps):
                reps.append(i)
        counts.append(len(reps))
    return float(sum(counts) / max(1, Q))


def descend_with_repulsion(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    n_queries: int,
    dim: int,
    device: torch.device,
    n_particles: int = 16,
    steps: int = 35,
    lr: float = 0.25,
    momentum: float = 0.75,
    langevin_noise: float = 0.25,
    rep_weight: float = 0.0,
    rep_sigma: float = 0.5,
    seed: int = 17,
) -> torch.Tensor:
    """NAG descent with annealed RBF inter-particle repulsion on S^{d-1} (decays to 0 over first 70% of steps)."""
    with torch.inference_mode(False), torch.enable_grad():
        g = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn((n_queries, n_particles, dim), generator=g, device=device) / math.sqrt(dim)
        vel = torch.zeros_like(z)
        anneal_end = max(1, int(0.70 * steps))
        eye = torch.eye(n_particles, dtype=torch.bool, device=device)[None]

        for t in range(steps):
            z_look = (z + momentum * vel).detach().clone().requires_grad_(True)
            e = energy_fn(z_look)  # (Q, S)

            if rep_weight > 0.0 and n_particles > 1 and t < anneal_end:
                # Smooth annealed RBF repulsion on unit sphere: pushes overlapping particles apart, ~0 across distinct wells
                w_t = rep_weight * (1.0 - float(t) / float(anneal_end))
                zn = F.normalize(z_look, dim=-1)
                sim = torch.einsum("qsd,qtd->qst", zn, zn)
                # exp((cos - 1) / sigma^2) = exp(-||zn_s - zn_t||^2 / (2*sigma^2))
                k_rep = torch.exp((sim - 1.0) / (rep_sigma ** 2)).masked_fill(eye, 0.0)
                e_rep = w_t * k_rep.sum(dim=-1) / float(n_particles - 1)  # (Q, S)
                total_e = (e + e_rep).sum()
            else:
                total_e = e.sum()

            grad = torch.autograd.grad(total_e, z_look, create_graph=False)[0]
            lr_t = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * t / max(steps, 1))))
            gnorm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            grad = grad * (gnorm.clamp_max(5.0) / gnorm)

            vel = momentum * vel - lr_t * grad
            z = z + vel

            if langevin_noise > 0.0 and t < anneal_end:
                sigma_t = langevin_noise * (1.0 - float(t) / float(anneal_end)) / math.sqrt(dim)
                z = z + torch.randn(z.shape, generator=g, device=device) * sigma_t

            if t == steps - 1 or z.norm(dim=-1).max().item() > 2.5:
                z = F.normalize(z, dim=-1)

        return F.normalize(z.detach(), dim=-1)


def eval_repulsion_for_ckpt(
    name: str, ckpt_path: Path, galleries: dict, device: torch.device, seed: int = 17
) -> dict:
    print(f"\n==================== {name} ({ckpt_path.name}) ====================", flush=True)
    lit = Stage1LitModule.load_from_checkpoint(str(ckpt_path), map_location="cpu", compile_model=False).to(device).eval()
    eh: EqMEnergyHead = lit.net.energy_head
    assert eh is not None
    dim = eh.repr_dim
    eye_s = torch.eye(16, dtype=torch.bool, device=device)[None]

    rep_weights = [0.0, 0.25, 0.5, 1.0, 2.0]
    out: dict[str, dict] = {}

    # 1. MONET 1-to-1 sanity check (Q=250)
    rows_m = galleries["monet_heldout"]
    imgs_m = [r[0] for r in rows_m]
    caps_m = [c for r in rows_m for c in r[1]]
    with torch.no_grad():
        zi_m = F.normalize(lit.encode_images_list(imgs_m, batch_size=64).to(device, dtype=torch.float32), dim=-1)
        zt_m = F.normalize(lit.encode_texts_list(caps_m, batch_size=128).to(device, dtype=torch.float32), dim=-1)
    with torch.inference_mode(False):
        zi_mg = zi_m.detach().clone()
        zq_mg = zt_m[:250].detach().clone()
    tgt_m = torch.zeros((250, zi_mg.size(0)), dtype=torch.bool, device=device)
    tgt_m[torch.arange(250, device=device), torch.arange(250, device=device)] = True

    print(f"\n--- {name} | MONET 1-to-1 Sanity (Q=250, S=16, k=32) ---", flush=True)
    out["monet_1to1"] = {}
    for rw in rep_weights:
        zp = descend_with_repulsion(
            lambda z: eh.energy_pairs(z, zq_mg[:, None, :].expand_as(z)),
            n_queries=250, dim=dim, device=device, n_particles=16, steps=35, langevin_noise=0.15, rep_weight=rw, seed=seed,
        )
        top, u = particle_ann_retrieve(zp, zi_mg, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_mg[q : q + 1].expand_as(c)), k_per_particle=32, top_k=10)
        m = _rank_metrics_from_top(top, tgt_m)
        spr = float((1.0 - torch.einsum("qsd,qtd->qst", zp, zp).masked_select(~eye_s).mean()).item())
        nb = count_distinct_basins(zp)
        cf = float(u.item() / zi_mg.size(0))
        out["monet_1to1"][str(rw)] = {**m, "cf": cf, "spr": spr, "basins": nb}
        print(f"  rep={rw:4.2f} | R1/5/10={m['R1']:.3f}/{m['R5']:.3f}/{m['R10']:.3f} | cf={cf:.4f} | spr={spr:.3f} | basins={nb:.2f}", flush=True)

    # 2. Flickr30K & COCO: Category OR + Caption OR + Flickr 5-caption I->T!
    for pool in ("flickr30k", "coco"):
        rows = galleries[pool]
        imgs = [r[0] for r in rows]
        caps = [c for r in rows for c in r[1]]
        owner_list = [i for i, r in enumerate(rows) for _ in r[1]]
        owner = torch.tensor(owner_list, dtype=torch.long, device=device)

        with torch.no_grad():
            zi = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt = F.normalize(lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32), dim=-1)
        vocab, Y_con = _extract_img_concepts(rows, top_k=32)
        w2i = {w: idx for idx, w in enumerate(vocab)}
        prompts = [f"a photo of {w}" for w in vocab]
        with torch.no_grad():
            z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)

        with torch.inference_mode(False):
            zi_g = zi.detach().clone()
            zt_g = zt.detach().clone()
            z_pr_g = z_pr.detach().clone()

        N_img = len(imgs)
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

        beta = 6.0
        print(f"\n--- {name} | {pool} Multi-Mode Repulsion Sweep (S=16, k=32) ---", flush=True)
        out[pool] = {}
        for rw in rep_weights:
            # Category OR
            zp_cor = descend_with_repulsion(
                lambda z: -torch.logaddexp(
                    -beta * eh.energy_pairs(z, zq_ca[:, None, :].expand_as(z)),
                    -beta * eh.energy_pairs(z, zq_cb[:, None, :].expand_as(z)),
                ) / beta,
                n_queries=len(cat_or), dim=dim, device=device, n_particles=16, steps=35, langevin_noise=0.40, rep_weight=rw, seed=seed,
            )
            top_cor, u_cor = particle_ann_retrieve(
                zp_cor, zi_g,
                exact_energy_fn=lambda q, c: -torch.logaddexp(
                    -beta * eh.energy_pairs(c, zq_ca[q : q + 1].expand_as(c)),
                    -beta * eh.energy_pairs(c, zq_cb[q : q + 1].expand_as(c)),
                ) / beta,
                k_per_particle=32, top_k=10,
            )
            p10, b10, mm = [], [], []
            for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                t10 = top_cor[qi].cpu()
                ha, hb = int(only_a[t10].sum().item()), int(only_b[t10].sum().item())
                p10.append(int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item()) / 10.0)
                b10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                mm.append(min(ha, hb) / 5.0)
            spr_cor = float((1.0 - torch.einsum("qsd,qtd->qst", zp_cor, zp_cor).masked_select(~eye_s).mean()).item())
            nb_cor = count_distinct_basins(zp_cor)

            # Caption OR
            zp_cap = descend_with_repulsion(
                lambda z: -torch.logaddexp(
                    -beta * eh.energy_pairs(z, za_cap[:, None, :].expand_as(z)),
                    -beta * eh.energy_pairs(z, zb_cap[:, None, :].expand_as(z)),
                ) / beta,
                n_queries=len(cap_or), dim=dim, device=device, n_particles=16, steps=35, langevin_noise=0.40, rep_weight=rw, seed=seed,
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
            cap_b10 = sum(1.0 for qi, (i1, i2) in enumerate(cap_or) if (i1 in top_cap[qi].tolist() and i2 in top_cap[qi].tolist())) / len(cap_or)
            spr_cap = float((1.0 - torch.einsum("qsd,qtd->qst", zp_cap, zp_cap).masked_select(~eye_s).mean()).item())
            nb_cap = count_distinct_basins(zp_cap)

            # Natural 5-Caption Multi-Mode I->T (on Flickr30K Q=250 images -> 5 captions each!)
            i2t_str = ""
            i2t_dict = {}
            if pool == "flickr30k":
                Q5 = 250
                zx_q = zi_g[:Q5].clone()
                extra_q = 0.0 if eh.symmetric else 0.5
                zp_i2t = descend_with_repulsion(
                    lambda zq: eh.energy_pairs(zx_q[:, None, :].expand_as(zq), zq)
                    + (extra_q * zq.pow(2).sum(dim=-1) if extra_q > 0 else 0.0),
                    n_queries=Q5, dim=dim, device=device, n_particles=16, steps=35, langevin_noise=0.25, rep_weight=rw, seed=seed,
                )
                top_i2t, u_i2t = particle_ann_retrieve(
                    zp_i2t, zt_g, exact_energy_fn=lambda q, c: eh.energy_pairs(zx_q[q : q + 1].expand_as(c), c), k_per_particle=32, top_k=10,
                )
                # All-5 caption coverage in Top-10 (avg fraction of the 5 human captions captured in Top-10!)
                cov10 = float((owner[top_i2t] == torch.arange(Q5, device=device)[:, None]).float().sum(dim=1).div(5.0).mean().item())
                any10 = float((owner[top_i2t] == torch.arange(Q5, device=device)[:, None]).any(dim=1).float().mean().item())
                nb_i2t = count_distinct_basins(zp_i2t)
                i2t_dict = {"all5_cov10": cov10, "i2t_R10": any10, "i2t_basins": nb_i2t, "i2t_cf": float(u_i2t.item() / zt_g.size(0))}
                i2t_str = f" | 5CapI2T cov10={cov10:.4f} R10={any10:.3f} b={nb_i2t:.1f}"

            out[pool][str(rw)] = {
                "cat_prec10": sum(p10) / len(cat_or), "cat_both10": sum(b10) / len(cat_or), "cat_minmode10": sum(mm) / len(cat_or),
                "cat_cf": float(u_cor.item() / N_img), "cat_spr": spr_cor, "cat_basins": nb_cor,
                "cap_any10": cap_a10, "cap_both10": cap_b10, "cap_cf": float(u_cap.item() / N_img), "cap_spr": spr_cap, "cap_basins": nb_cap,
                **i2t_dict,
            }
            print(
                f"  rep={rw:4.2f} | CatOR P10={sum(p10)/len(cat_or):.3f} B10={sum(b10)/len(cat_or):.3f} MM={sum(mm)/len(cat_or):.3f} (cf={u_cor.item()/N_img:.3f}, spr={spr_cor:.3f}, b={nb_cor:.1f}) | "
                f"CapOR A10={cap_a10:.3f} B10={cap_b10:.3f} (cf={u_cap.item()/N_img:.3f}, spr={spr_cap:.3f}, b={nb_cap:.1f}){i2t_str}",
                flush=True,
            )

    del lit
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_repulsion.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    base = Path("/gpfs/scratch/acw749/sharing_is_caring/stage2f")

    targets = [
        ("EqM-CLIP v2 Sym (25k)", base / "eqm_clip_sym-vitb-b128-25k-42175098/checkpoints/step-step=025000.ckpt"),
        ("EqM-PMI (25k)", base / "eqm_mrepr_ema_let85_rand32-vitb-b128-25k-42142401/checkpoints/step-step=025000.ckpt"),
    ]
    res = {}
    for name, ckpt in targets:
        res[name] = eval_repulsion_for_ckpt(name, ckpt, galleries, device=device, seed=17)

    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"\nSaved repulsion results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
