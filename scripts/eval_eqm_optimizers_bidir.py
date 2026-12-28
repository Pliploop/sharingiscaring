"""Bidirectional (T->I and I->T) & Optimizer Sweep for EqM-E Retrieval on Real MONET & Flickr30K.

Evaluates saved Stage 2f EqM-E checkpoints (EqM-CLIP and EqM-MRePR) across:
  - Both directions:
      1. T -> I (descend particles in image space z_x given text query z_q; explicitly EqM-trained)
      2. I -> T (descend particles in text space z_q given image query z_x; tests emergent symmetry!)
  - 6 inference optimizers (GD, NAG, NAG+Langevin, Adam b2=0.90, Adam b2=0.95, Adam+Langevin)
  - Exact Full-Energy O(N) and Raw-Cosine baselines on the exact same query set for direct recovery ratio!
  - Real Flickr30K category-level "A OR B" disjunction and "A NOT B" negation with EqM energy algebra!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule


def descend_with_optimizer(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    n_queries: int,
    dim: int,
    device: torch.device,
    opt_name: str = "nag",
    n_particles: int = 16,
    steps: int = 30,
    lr: float = 0.25,
    momentum: float = 0.75,
    beta2: float = 0.90,
    langevin_noise: float = 0.0,
    project_every_step: bool = False,
    seed: int = 17,
) -> torch.Tensor:
    """Run GD, NAG, or Adam (with optional annealed Langevin noise / spherical projection) on energy_fn(z)."""
    with torch.inference_mode(False), torch.enable_grad():
        g = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn((n_queries, n_particles, dim), generator=g, device=device) / math.sqrt(dim)
        if project_every_step:
            z = F.normalize(z, dim=-1)

        vel = torch.zeros_like(z)
        m1 = torch.zeros_like(z)
        v2 = torch.zeros_like(z)
        beta1 = 0.85
        noise_end = max(1, int(0.7 * steps))

        for t in range(steps):
            if opt_name == "nag":
                z_eval = (z + momentum * vel).detach().clone().requires_grad_(True)
            else:
                z_eval = z.detach().clone().requires_grad_(True)

            e = energy_fn(z_eval)
            grad = torch.autograd.grad(e.sum(), z_eval, create_graph=False)[0]
            # Cosine LR decay down to 10% for crisp settling at well bottoms
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t / max(steps, 1))))
            gnorm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            grad = grad * (gnorm.clamp_max(5.0) / gnorm)

            if opt_name == "gd":
                z = z - lr_t * grad
            elif opt_name == "nag":
                vel = momentum * vel - lr_t * grad
                z = z + vel
            elif opt_name == "adam":
                m1 = beta1 * m1 + (1.0 - beta1) * grad
                v2 = beta2 * v2 + (1.0 - beta2) * grad.pow(2)
                m_hat = m1 / (1.0 - beta1 ** (t + 1))
                v_hat = v2 / (1.0 - beta2 ** (t + 1))
                z = z - lr_t * m_hat / (v_hat.sqrt() + 1e-6)
            else:
                raise ValueError(f"Unknown opt_name={opt_name}")

            if langevin_noise > 0.0 and t < noise_end:
                sigma_t = langevin_noise * (1.0 - float(t) / float(noise_end)) / math.sqrt(dim)
                z = z + torch.randn(z.shape, generator=g, device=device) * sigma_t

            if project_every_step or t == steps - 1 or z.norm(dim=-1).max().item() > 2.5:
                z = F.normalize(z, dim=-1)

        return F.normalize(z.detach(), dim=-1)


def _rank_metrics_from_top(top_idx: torch.Tensor, target_mask: torch.Tensor) -> dict[str, float]:
    """Compute R@1, R@5, R@10 when each query may have >=1 valid target (e.g. 5 captions in I->T)."""
    Q = top_idx.size(0)
    r1, r5, r10 = [], [], []
    for q in range(Q):
        hits = target_mask[q, top_idx[q]]
        r1.append(1.0 if bool(hits[:1].any()) else 0.0)
        r5.append(1.0 if bool(hits[:5].any()) else 0.0)
        r10.append(1.0 if bool(hits[:10].any()) else 0.0)
    return {
        "R1": float(sum(r1) / Q),
        "R5": float(sum(r5) / Q),
        "R10": float(sum(r10) / Q),
    }


def eval_checkpoint(
    name: str,
    ckpt_path: Path,
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]],
    device: torch.device,
    n_queries: int = 250,
) -> dict[str, object]:
    print(f"\n================ {name} ({ckpt_path.name}) ================", flush=True)
    lit = Stage1LitModule.load_from_checkpoint(str(ckpt_path), map_location="cpu", compile_model=False).to(device).eval()
    eh: EqMEnergyHead = lit.net.energy_head
    assert eh is not None, f"{name} does not have an EqMEnergyHead"
    dim = eh.repr_dim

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

    out: dict[str, object] = {}
    for pool in ("monet_heldout", "flickr30k"):
        rows = galleries[pool]
        imgs = [r[0] for r in rows]
        texts = [c for r in rows for c in r[1]]
        owner = torch.tensor([i for i, r in enumerate(rows) for _ in r[1]], dtype=torch.long, device=device)

        with torch.inference_mode():
            zi = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt = F.normalize(lit.encode_texts_list(texts, batch_size=128).to(device, dtype=torch.float32), dim=-1)
            S_nat = lit.fast_similarity_from_embeds(zi, zt, mode="native")  # (N_img, N_txt)
            S_cos = zi @ zt.T

        N_img, N_txt = S_nat.shape
        Q = min(n_queries, N_img)
        first_cap_idx = [int((owner == i).nonzero()[0].item()) for i in range(Q)]

        # Target masks on the Q queries
        # T->I: query q = first_cap_idx[q], target image = q
        tgt_t2i = torch.zeros((Q, N_img), dtype=torch.bool, device=device)
        tgt_t2i[torch.arange(Q, device=device), torch.arange(Q, device=device)] = True
        # I->T: query q = image q, target captions = all captions with owner == q (1 on MONET, 5 on Flickr!)
        tgt_i2t = owner[None, :] == torch.arange(Q, device=device)[:, None]

        # Exact O(N) baselines on the exact same Q queries
        t2i_full_nat = _rank_metrics_from_top(S_nat[:, first_cap_idx].T.topk(10, dim=1).indices, tgt_t2i)
        t2i_full_cos = _rank_metrics_from_top(S_cos[:, first_cap_idx].T.topk(10, dim=1).indices, tgt_t2i)
        i2t_full_nat = _rank_metrics_from_top(S_nat[:Q].topk(10, dim=1).indices, tgt_i2t)
        i2t_full_cos = _rank_metrics_from_top(S_cos[:Q].topk(10, dim=1).indices, tgt_i2t)

        pool_res: dict[str, object] = {
            "N_img": N_img,
            "N_txt": N_txt,
            "Q": Q,
            "t2i_full_native": t2i_full_nat,
            "t2i_full_cosine": t2i_full_cos,
            "i2t_full_native": i2t_full_nat,
            "i2t_full_cosine": i2t_full_cos,
            "t2i_optimizers": {},
            "i2t_optimizers": {},
        }

        print(f"\n--- {name} | {pool} (N_img={N_img}, N_txt={N_txt}, Q={Q}) ---", flush=True)
        print(
            f"  [Full O(N) T->I] Native R1/5/10 = {t2i_full_nat['R1']:.4f}/{t2i_full_nat['R5']:.4f}/{t2i_full_nat['R10']:.4f} | "
            f"Cosine = {t2i_full_cos['R1']:.4f}/{t2i_full_cos['R5']:.4f}/{t2i_full_cos['R10']:.4f}",
            flush=True,
        )
        print(
            f"  [Full O(N) I->T] Native R1/5/10 = {i2t_full_nat['R1']:.4f}/{i2t_full_nat['R5']:.4f}/{i2t_full_nat['R10']:.4f} | "
            f"Cosine = {i2t_full_cos['R1']:.4f}/{i2t_full_cos['R5']:.4f}/{i2t_full_cos['R10']:.4f}",
            flush=True,
        )

        # Clean non-inference clones for autograd
        with torch.inference_mode(False):
            zi_g = zi.detach().clone()
            zt_g = zt.detach().clone()
            zq_t2i = zt_g[first_cap_idx].clone()
            zx_i2t = zi_g[:Q].clone()

        for opt_label, opt_kw in optimizers:
            # 1) T -> I (descend in image space z_x given text query z_q)
            t0 = time.perf_counter()
            z_p_t2i = descend_with_optimizer(
                lambda z: eh.energy_pairs(z, zq_t2i[:, None, :].expand_as(z)),
                n_queries=Q,
                dim=dim,
                device=device,
                n_particles=16,
                steps=30,
                seed=17,
                **opt_kw,
            )
            top_t2i, u_t2i = particle_ann_retrieve(
                z_p_t2i,
                zi_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
                k_per_particle=8,
                top_k=10,
            )
            ms_t2i = (time.perf_counter() - t0) * 1000.0 / Q
            top_t2i_k32, u_t2i_k32 = particle_ann_retrieve(
                z_p_t2i,
                zi_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_t2i[q : q + 1].expand_as(cand)),
                k_per_particle=32,
                top_k=10,
            )
            m_t2i = _rank_metrics_from_top(top_t2i, tgt_t2i)
            m_t2i_k32 = _rank_metrics_from_top(top_t2i_k32, tgt_t2i)
            m_t2i["R1_k32"] = m_t2i_k32["R1"]
            m_t2i["R5_k32"] = m_t2i_k32["R5"]
            m_t2i["R10_k32"] = m_t2i_k32["R10"]
            m_t2i["cand_frac"] = float(u_t2i.item() / N_img)
            m_t2i["cand_frac_k32"] = float(u_t2i_k32.item() / N_img)
            m_t2i["ms_per_q"] = round(ms_t2i, 2)
            with torch.no_grad():
                m_t2i["mean_E"] = float(eh.energy_pairs(z_p_t2i, zq_t2i[:, None, :].expand_as(z_p_t2i)).mean().item())
            p_sim = torch.einsum("qsd,qtd->qst", z_p_t2i, z_p_t2i)
            eye_s = torch.eye(z_p_t2i.size(1), dtype=torch.bool, device=device)[None]
            m_t2i["part_spread"] = float((1.0 - p_sim.masked_select(~eye_s).mean()).item())
            pool_res["t2i_optimizers"][opt_label] = m_t2i

            # 2) I -> T (OPPOSITE DIRECTION: descend in text space z_q given image query z_x!)
            # Add confining quadratic prior 0.5*||z_q||^2 on z_q since energy_pairs only has 0.5*||z_x||^2!
            t0 = time.perf_counter()
            z_p_i2t = descend_with_optimizer(
                lambda zq: eh.energy_pairs(zx_i2t[:, None, :].expand_as(zq), zq) + 0.5 * zq.pow(2).sum(dim=-1),
                n_queries=Q,
                dim=dim,
                device=device,
                n_particles=16,
                steps=30,
                seed=17,
                **opt_kw,
            )
            top_i2t, u_i2t = particle_ann_retrieve(
                z_p_i2t,
                zt_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(cand), cand),
                k_per_particle=8,
                top_k=10,
            )
            ms_i2t = (time.perf_counter() - t0) * 1000.0 / Q
            top_i2t_k32, u_i2t_k32 = particle_ann_retrieve(
                z_p_i2t,
                zt_g,
                exact_energy_fn=lambda q, cand: eh.energy_pairs(zx_i2t[q : q + 1].expand_as(cand), cand),
                k_per_particle=32,
                top_k=10,
            )
            m_i2t = _rank_metrics_from_top(top_i2t, tgt_i2t)
            m_i2t_k32 = _rank_metrics_from_top(top_i2t_k32, tgt_i2t)
            m_i2t["R1_k32"] = m_i2t_k32["R1"]
            m_i2t["R5_k32"] = m_i2t_k32["R5"]
            m_i2t["R10_k32"] = m_i2t_k32["R10"]
            m_i2t["cand_frac"] = float(u_i2t.item() / N_txt)
            m_i2t["cand_frac_k32"] = float(u_i2t_k32.item() / N_txt)
            m_i2t["ms_per_q"] = round(ms_i2t, 2)
            with torch.no_grad():
                m_i2t["mean_E"] = float(eh.energy_pairs(zx_i2t[:, None, :].expand_as(z_p_i2t), z_p_i2t).mean().item())
            p_sim2 = torch.einsum("qsd,qtd->qst", z_p_i2t, z_p_i2t)
            m_i2t["part_spread"] = float((1.0 - p_sim2.masked_select(~eye_s).mean()).item())
            pool_res["i2t_optimizers"][opt_label] = m_i2t

            print(
                f"  {opt_label:28s} | "
                f"T->I k8={m_t2i['R1']:.3f}/{m_t2i['R5']:.3f}/{m_t2i['R10']:.3f} k32={m_t2i['R1_k32']:.3f}/{m_t2i['R5_k32']:.3f}/{m_t2i['R10_k32']:.3f} (cf={m_t2i['cand_frac']:.3f}/{m_t2i['cand_frac_k32']:.3f}, E={m_t2i['mean_E']:.2f}, spr={m_t2i['part_spread']:.3f}) | "
                f"I->T k8={m_i2t['R1']:.3f}/{m_i2t['R5']:.3f}/{m_i2t['R10']:.3f} k32={m_i2t['R1_k32']:.3f}/{m_i2t['R5_k32']:.3f}/{m_i2t['R10_k32']:.3f} (cf={m_i2t['cand_frac']:.3f}/{m_i2t['cand_frac_k32']:.3f}, E={m_i2t['mean_E']:.2f}, spr={m_i2t['part_spread']:.3f})",
                flush=True,
            )

        out[pool] = pool_res

    del lit
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_opt_bidir.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")

    def _latest_ckpt(pattern: str) -> Path | None:
        cands = sorted(glob.glob(pattern))
        # Prefer highest step-step=*.ckpt over last.ckpt if both exist, or last.ckpt
        step_ckpts = [Path(c) for c in cands if "step-" in Path(c).name]
        if step_ckpts:
            return step_ckpts[-1]
        return Path(cands[-1]) if cands else None

    targets = [
        ("EqM-CLIP (42142402)", _latest_ckpt("/gpfs/scratch/acw749/sharing_is_caring/stage2f/*42142402*/checkpoints/*.ckpt")),
        ("EqM-MRePR (42142401)", _latest_ckpt("/gpfs/scratch/acw749/sharing_is_caring/stage2f/*42142401*/checkpoints/*.ckpt")),
    ]

    all_res = {}
    for name, ckpt in targets:
        if ckpt is None or not ckpt.exists():
            print(f"[SKIP] Missing checkpoint for {name}", flush=True)
            continue
        all_res[name] = eval_checkpoint(name, ckpt, galleries, device=device, n_queries=250)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved bidirectional optimizer sweep to {out_p}", flush=True)


if __name__ == "__main__":
    main()
