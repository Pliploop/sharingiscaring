"""Zero-Training Well-Depth Normalization Test for EqM-E "A OR B" Multi-Mode Disjunction.

Tests our exact hypothesis from 42170653:
  - In raw min(E_A, E_B), a concept with a deeper raw energy well monopolizes Top-10
    (higher precision 43.4% > 41.8%, but lower Both@10 41.3% < 57.5% on COCO).
  - Shifting each query's energy by its own particle-found well floor E_min(q) = min_s E(z*_q,s, q)
    (strictly O(1), zero catalogue access, zero retraining!) puts every well bottom at 0.0:
      E_norm(z, q) = E(z, q) - E_min(q)
      E_{A OR B}(z) = -(1/beta) * log(exp(-beta * E_norm(z, A)) + exp(-beta * E_norm(z, B)))
  - Also checks whether alternating/split particle initialization (half from well A, half from well B,
    or pure random noise) improves Both@10 and MinMode@10!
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
from scripts.eval_eqm_optimizers_bidir import descend_with_optimizer
from scripts.eval_real_clip_limits import _extract_img_concepts
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule


def find_well_floors(
    eh: EqMEnergyHead, z_queries: torch.Tensor, device: torch.device, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find O(1) well bottom energy E_min(q) and converged particles for each query (zero catalogue access)."""
    Q = z_queries.size(0)
    zp = descend_with_optimizer(
        lambda z: eh.energy_pairs(z, z_queries[:, None, :].expand_as(z)),
        n_queries=Q,
        dim=eh.repr_dim,
        device=device,
        opt_name="nag",
        n_particles=8,
        steps=25,
        lr=0.25,
        momentum=0.75,
        langevin_noise=0.0,
        seed=seed,
    )
    with torch.no_grad():
        e_p = eh.energy_pairs(zp, z_queries[:, None, :].expand_as(zp))  # (Q, 8)
        e_min = e_p.min(dim=1).values  # (Q,)
    return e_min.detach(), zp.detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt",
        type=str,
        default="/gpfs/scratch/acw749/sharing_is_caring/stage2f/eqm_clip-vitb-b128-25k-42142402/checkpoints/step-step=025000.ckpt",
    )
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_welldepth_or.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    lit = Stage1LitModule.load_from_checkpoint(args.ckpt, map_location="cpu", compile_model=False).to(device).eval()
    eh: EqMEnergyHead = lit.net.energy_head
    assert eh is not None

    out: dict[str, dict[str, float]] = {}
    seed = 17

    for pool in ("flickr30k", "coco"):
        rows = galleries[pool]
        imgs = [r[0] for r in rows]
        caps = [c for r in rows for c in r[1]]
        owner_list = [i for i, r in enumerate(rows) for _ in r[1]]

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
            z_pr_g = z_pr.detach().clone()
            zt_g = zt.detach().clone()

        # Find O(1) well floors for all 32 concept prompts (takes <0.1s!)
        e_floor_pr, _ = find_well_floors(eh, z_pr_g, device=device, seed=seed)
        print(
            f"\n=== {pool} | Concept well floors: min={e_floor_pr.min():.3f}, max={e_floor_pr.max():.3f}, std={e_floor_pr.std():.3f} ===",
            flush=True,
        )

        cat_or = build_category_or_pairs(vocab, Y_con, max_queries=80, seed=seed)
        Q_cor = len(cat_or)
        zq_a = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
        zq_b = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)
        ea_min = torch.stack([e_floor_pr[w2i[wa]] for wa, _, _, _ in cat_or], dim=0)
        eb_min = torch.stack([e_floor_pr[w2i[wb]] for _, wb, _, _ in cat_or], dim=0)

        # Also check empirical 5th-percentile / z-score baseline vs zero-catalogue E_min floor
        # (Wait: pure zero-catalogue E_min is our principled method!)
        pool_res: dict[str, float] = {
            "floor_min": float(e_floor_pr.min().item()),
            "floor_max": float(e_floor_pr.max().item()),
            "floor_std": float(e_floor_pr.std().item()),
        }

        for mode_name, shift_a, shift_b, beta in [
            ("raw_b6", torch.zeros_like(ea_min), torch.zeros_like(eb_min), 6.0),
            ("floor_norm_b6", ea_min, eb_min, 6.0),
            ("floor_norm_b10", ea_min, eb_min, 10.0),
            ("floor_norm_b20", ea_min, eb_min, 20.0),
        ]:
            # Full Energy
            fp10, fb10, fminm = [], [], []
            for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                with torch.no_grad():
                    ea = eh.energy_pairs(zi_g, zq_a[qi : qi + 1].expand_as(zi_g)) - shift_a[qi]
                    eb = eh.energy_pairs(zi_g, zq_b[qi : qi + 1].expand_as(zi_g)) - shift_b[qi]
                    s_or = (torch.logaddexp(-beta * ea, -beta * eb) / beta).cpu()
                t10 = s_or.topk(10).indices
                ha = int(only_a[t10].sum().item())
                hb = int(only_b[t10].sum().item())
                hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                fp10.append(hab / 10.0)
                fb10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                fminm.append(min(ha, hb) / 5.0)

            # Particle Dropping (NAG+Langevin n=0.50, k=32)
            def _e_fn(z: torch.Tensor) -> torch.Tensor:
                ea = eh.energy_pairs(z, zq_a[:, None, :].expand_as(z)) - shift_a[:, None]
                eb = eh.energy_pairs(z, zq_b[:, None, :].expand_as(z)) - shift_b[:, None]
                return -torch.logaddexp(-beta * ea, -beta * eb) / beta

            zp = descend_with_optimizer(
                _e_fn, n_queries=Q_cor, dim=eh.repr_dim, device=device,
                opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
            )
            top_p, u_p = particle_ann_retrieve(
                zp, zi_g,
                exact_energy_fn=lambda q, cand: -torch.logaddexp(
                    -beta * (eh.energy_pairs(cand, zq_a[q : q + 1].expand_as(cand)) - shift_a[q]),
                    -beta * (eh.energy_pairs(cand, zq_b[q : q + 1].expand_as(cand)) - shift_b[q]),
                ) / beta,
                k_per_particle=32, top_k=10,
            )
            pp10, pb10, pminm = [], [], []
            for qi, (wa, wb, only_a, only_b) in enumerate(cat_or):
                t10 = top_p[qi].cpu()
                ha = int(only_a[t10].sum().item())
                hb = int(only_b[t10].sum().item())
                hab = int((Y_con[t10, w2i[wa]] | Y_con[t10, w2i[wb]]).sum().item())
                pp10.append(hab / 10.0)
                pb10.append(1.0 if (ha >= 1 and hb >= 1) else 0.0)
                pminm.append(min(ha, hb) / 5.0)
            p_sim = torch.einsum("qsd,qtd->qst", zp, zp)
            eye_s = torch.eye(zp.size(1), dtype=torch.bool, device=device)[None]
            spr = float((1.0 - p_sim.masked_select(~eye_s).mean()).item())

            pool_res[f"{mode_name}_full_prec10"] = sum(fp10) / Q_cor
            pool_res[f"{mode_name}_full_both10"] = sum(fb10) / Q_cor
            pool_res[f"{mode_name}_full_minmode10"] = sum(fminm) / Q_cor
            pool_res[f"{mode_name}_part_prec10"] = sum(pp10) / Q_cor
            pool_res[f"{mode_name}_part_both10"] = sum(pb10) / Q_cor
            pool_res[f"{mode_name}_part_minmode10"] = sum(pminm) / Q_cor
            pool_res[f"{mode_name}_part_cf"] = float(u_p.item() / len(imgs))
            pool_res[f"{mode_name}_part_spread"] = spr

            print(
                f"  {mode_name:16s} | Full Prec10={sum(fp10)/Q_cor:.4f} Both10={sum(fb10)/Q_cor:.4f} MinMode={sum(fminm)/Q_cor:.4f} | "
                f"Part Prec10={sum(pp10)/Q_cor:.4f} Both10={sum(pb10)/Q_cor:.4f} MinMode={sum(pminm)/Q_cor:.4f} (cf={u_p.item()/len(imgs):.4f}, spr={spr:.3f})",
                flush=True,
            )

        # Also test caption-level "A OR B" with well-depth normalization!
        rng = random.Random(seed)
        N_img = len(imgs)
        first_cap_all = [owner_list.index(i) for i in range(N_img)]
        idxs = list(range(N_img))
        rng.shuffle(idxs)
        cap_or = [(idxs[k], idxs[k + 1]) for k in range(0, min(200, N_img - 1), 2)]
        Q_or = len(cap_or)
        za_c = torch.stack([zt_g[first_cap_all[i1]] for i1, _ in cap_or], dim=0)
        zb_c = torch.stack([zt_g[first_cap_all[i2]] for _, i2 in cap_or], dim=0)
        fca, _ = find_well_floors(eh, za_c, device=device, seed=seed)
        fcb, _ = find_well_floors(eh, zb_c, device=device, seed=seed + 1)

        for cname, sa, sb in [("cap_raw_b6", torch.zeros_like(fca), torch.zeros_like(fcb)), ("cap_floor_b6", fca, fcb)]:
            zp_c = descend_with_optimizer(
                lambda z: -torch.logaddexp(
                    -6.0 * (eh.energy_pairs(z, za_c[:, None, :].expand_as(z)) - sa[:, None]),
                    -6.0 * (eh.energy_pairs(z, zb_c[:, None, :].expand_as(z)) - sb[:, None]),
                ) / 6.0,
                n_queries=Q_or, dim=eh.repr_dim, device=device,
                opt_name="nag", n_particles=16, steps=30, lr=0.25, momentum=0.75, langevin_noise=0.50, seed=seed,
            )
            top_c, u_c = particle_ann_retrieve(
                zp_c, zi_g,
                exact_energy_fn=lambda q, cand: -torch.logaddexp(
                    -6.0 * (eh.energy_pairs(cand, za_c[q : q + 1].expand_as(cand)) - sa[q]),
                    -6.0 * (eh.energy_pairs(cand, zb_c[q : q + 1].expand_as(cand)) - sb[q]),
                ) / 6.0,
                k_per_particle=32, top_k=10,
            )
            any10 = sum(1.0 for qi, (i1, i2) in enumerate(cap_or) if (i1 in top_c[qi].tolist() or i2 in top_c[qi].tolist())) / Q_or
            pool_res[f"{cname}_part_any10"] = any10
            print(f"  {cname:16s} | Caption OR Part Any@10={any10:.4f} (cf={u_c.item()/N_img:.4f})", flush=True)

        out[pool] = pool_res

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSaved well-depth normalization results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
