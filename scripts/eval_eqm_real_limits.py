"""Real Flickr30K & COCO CLIP-Limitations Benchmark for EqM-E (Full Energy + Particle Dropping).

Evaluates Stage 2f EqM-E checkpoints (EqM-CLIP and EqM-MRePR) head-to-head against matched cosine baselines
(already evaluated in eval_real_clip_limits.py with identical seed=17 splits!) on:
  1. Real Zero-Shot "A OR B" Disjunction (100 caption pairs):
       - Cosine single-vector centroid vs Cosine 2-query max oracle
       - EqM Full-Energy LogSumExp disjunction
       - EqM Particle-Dropping (16 particles, NAG+Langevin, k=32) + particle spread!
  2. Real Zero-Shot "A NOT B" Negation (80 human-annotated concept pairs):
       - Cosine subtraction (z_A - 0.75 z_B)
       - EqM Full-Energy subtraction (E_A - 0.75 E_B)
       - EqM Particle-Dropping (16 particles, NAG, k=32)
       - Built-in Stage 2 Generative PMI (for EqM-MRePR)
  3. Real Multi-Mode 5-Caption Coverage (all 5 human captions per image):
       - Cosine vs EqM Full-Energy vs EqM Particle-Dropping I->T (Adam-Spherical, Q=250)
  4. Real Feature Suppression / Visual Richness:
       - Backbone E_I vs Head R_I RankMe + 32-concept visual multi-label linear probe AUROC.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.eval_eqm_optimizers_bidir import descend_with_optimizer
from scripts.eval_real_clip_limits import (
    _extract_img_concepts,
    _multilabel_linear_probe,
    _rankme,
    build_real_not_pairs,
    encode_backbone_list,
    eval_5caption_multimode,
)
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve
from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import MultimodalRePR
from src.pmi.metrics import retrieval_metrics


def _latest_ckpt(pattern: str) -> Path | None:
    cands = sorted(glob.glob(pattern))
    step_ckpts = [Path(c) for c in cands if "step-" in Path(c).name]
    if step_ckpts:
        return step_ckpts[-1]
    return Path(cands[-1]) if cands else None


def eval_eqm_on_gallery(
    lit: Stage1LitModule,
    name: str,
    rows: list[tuple[torch.Tensor, list[str], str]],
    gallery_name: str,
    device: torch.device,
    seed: int = 17,
) -> dict[str, float]:
    eh: EqMEnergyHead = lit.net.energy_head
    assert eh is not None, f"{name} missing EqMEnergyHead"
    dim = eh.repr_dim

    imgs = [r[0] for r in rows]
    caps: list[str] = []
    owner_list: list[int] = []
    for idx, (_, cs, _) in enumerate(rows):
        for c in cs:
            caps.append(c)
            owner_list.append(idx)
    owner = torch.tensor(owner_list, dtype=torch.long)

    with torch.no_grad():
        z_img = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
        z_txt = F.normalize(lit.encode_texts_list(caps, batch_size=128).to(device, dtype=torch.float32), dim=-1)
        z_bb = encode_backbone_list(lit, imgs, batch_size=64)

        S_nat = lit.fast_similarity_from_embeds(z_img, z_txt, mode="native").cpu()  # (N_img, N_cap)
        S_cos = (z_img @ z_txt.T).cpu()

    m_nat = retrieval_metrics(S_nat, owner=owner, prefix_m="i", compute_auroc=False)
    m_cos = retrieval_metrics(S_cos, owner=owner, prefix_m="i", compute_auroc=False)
    m_5nat = eval_5caption_multimode(S_nat, owner)
    m_5cos = eval_5caption_multimode(S_cos, owner)

    vocab, Y_con = _extract_img_concepts(rows, top_k=32)

    out: dict[str, float] = {
        "nat_mR": m_nat["mR"],
        "cos_mR": m_cos["mR"],
        "head_rankme": _rankme(z_img.cpu()),
        "backbone_rankme": _rankme(z_bb),
        "head_concept_auroc": _multilabel_linear_probe(z_img.cpu(), Y_con, seed=seed),
        "backbone_concept_auroc": _multilabel_linear_probe(z_bb, Y_con, seed=seed),
        "nat_all5_cov10": m_5nat["all5_cov10"],
        "nat_all5_cov20": m_5nat["all5_cov20"],
        "nat_worst5_medR": m_5nat["worst5_medR"],
        "cos_all5_cov10": m_5cos["all5_cov10"],
        "cos_worst5_medR": m_5cos["worst5_medR"],
    }

    # Clean non-inference tensors for particle descent
    with torch.inference_mode(False):
        zi_g = z_img.detach().clone()
        zt_g = z_txt.detach().clone()

    # =========================================================================
    # 1. Real Zero-Shot "A OR B" Disjunction (identical 100 pairs as baseline!)
    # =========================================================================
    rng = random.Random(seed)
    N_img = len(imgs)
    first_cap_idx = [owner_list.index(i) for i in range(N_img)]
    idxs = list(range(N_img))
    rng.shuffle(idxs)
    or_pairs = [(idxs[k], idxs[k + 1]) for k in range(0, min(200, N_img - 1), 2)]
    Q_or = len(or_pairs)

    zq_a = torch.stack([zt_g[first_cap_idx[i1]] for i1, _ in or_pairs], dim=0)  # (Q_or, d)
    zq_b = torch.stack([zt_g[first_cap_idx[i2]] for _, i2 in or_pairs], dim=0)  # (Q_or, d)
    beta_or = 6.0  # crisp soft-min over EqM energies (E ~ -0.8 pos vs 0.0 neg)

    # Full-energy OR + Cosine baselines
    both10_cent, any10_cent, wmrr_cent = [], [], []
    both10_max, wmrr_max = [], []
    both10_efull, any10_efull, wmrr_efull = [], [], []

    for qi, (i1, i2) in enumerate(or_pairs):
        c1, c2 = first_cap_idx[i1], first_cap_idx[i2]
        # Cosine centroid
        q_cent = F.normalize(z_txt[c1] + z_txt[c2], dim=-1)
        s_cent = (z_img @ q_cent).cpu()
        r1 = int((s_cent > s_cent[i1]).sum().item()) + 1
        r2 = int((s_cent > s_cent[i2]).sum().item()) + 1
        both10_cent.append(1.0 if (r1 <= 10 and r2 <= 10) else 0.0)
        any10_cent.append(1.0 if (r1 <= 10 or r2 <= 10) else 0.0)
        wmrr_cent.append(1.0 / max(r1, r2))

        # Cosine 2-query max
        s_max = torch.maximum(S_cos[:, c1], S_cos[:, c2])
        rm1 = int((s_max > s_max[i1]).sum().item()) + 1
        rm2 = int((s_max > s_max[i2]).sum().item()) + 1
        both10_max.append(1.0 if (rm1 <= 10 and rm2 <= 10) else 0.0)
        wmrr_max.append(1.0 / max(rm1, rm2))

        # EqM Full-Energy smooth disjunction: higher score = -E_or = (1/beta) logaddexp(-beta*E_a, -beta*E_b)
        with torch.no_grad():
            ea = eh.energy_pairs(zi_g, zq_a[qi : qi + 1].expand_as(zi_g))
            eb = eh.energy_pairs(zi_g, zq_b[qi : qi + 1].expand_as(zi_g))
            s_or = (torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or).cpu()
        re1 = int((s_or > s_or[i1]).sum().item()) + 1
        re2 = int((s_or > s_or[i2]).sum().item()) + 1
        both10_efull.append(1.0 if (re1 <= 10 and re2 <= 10) else 0.0)
        any10_efull.append(1.0 if (re1 <= 10 or re2 <= 10) else 0.0)
        wmrr_efull.append(1.0 / max(re1, re2))

    # EqM Particle-Dropping on E_{A OR B}(z) (16 particles, NAG+Langevin n=0.50 so particles split into both wells!)
    def _energy_or(z: torch.Tensor) -> torch.Tensor:
        ea = eh.energy_pairs(z, zq_a[:, None, :].expand_as(z))
        eb = eh.energy_pairs(z, zq_b[:, None, :].expand_as(z))
        return -torch.logaddexp(-beta_or * ea, -beta_or * eb) / beta_or

    z_p_or = descend_with_optimizer(
        _energy_or,
        n_queries=Q_or,
        dim=dim,
        device=device,
        opt_name="nag",
        n_particles=16,
        steps=30,
        lr=0.25,
        momentum=0.75,
        langevin_noise=0.50,
        seed=seed,
    )
    top_or, u_or = particle_ann_retrieve(
        z_p_or,
        zi_g,
        exact_energy_fn=lambda q, cand: -torch.logaddexp(
            -beta_or * eh.energy_pairs(cand, zq_a[q : q + 1].expand_as(cand)),
            -beta_or * eh.energy_pairs(cand, zq_b[q : q + 1].expand_as(cand)),
        ) / beta_or,
        k_per_particle=32,
        top_k=10,
    )
    both10_epart, any10_epart, wmrr_epart = [], [], []
    for qi, (i1, i2) in enumerate(or_pairs):
        t10 = top_or[qi].tolist()
        h1 = i1 in t10
        h2 = i2 in t10
        both10_epart.append(1.0 if (h1 and h2) else 0.0)
        any10_epart.append(1.0 if (h1 or h2) else 0.0)
        r1 = t10.index(i1) + 1 if h1 else 999
        r2 = t10.index(i2) + 1 if h2 else 999
        wmrr_epart.append(1.0 / max(r1, r2))

    # Measure particle spread on OR queries (are particles actually splitting across two wells?)
    p_sim_or = torch.einsum("qsd,qtd->qst", z_p_or, z_p_or)
    eye_s = torch.eye(z_p_or.size(1), dtype=torch.bool, device=device)[None]
    out["or_cent_both10"] = float(sum(both10_cent) / Q_or)
    out["or_cent_any10"] = float(sum(any10_cent) / Q_or)
    out["or_cent_worst_mrr"] = float(sum(wmrr_cent) / Q_or)
    out["or_cos_max_both10"] = float(sum(both10_max) / Q_or)
    out["or_eqm_full_both10"] = float(sum(both10_efull) / Q_or)
    out["or_eqm_full_any10"] = float(sum(any10_efull) / Q_or)
    out["or_eqm_full_worst_mrr"] = float(sum(wmrr_efull) / Q_or)
    out["or_eqm_part_both10"] = float(sum(both10_epart) / Q_or)
    out["or_eqm_part_any10"] = float(sum(any10_epart) / Q_or)
    out["or_eqm_part_cand_frac"] = float(u_or.item() / N_img)
    out["or_eqm_part_spread"] = float((1.0 - p_sim_or.masked_select(~eye_s).mean()).item())

    # =========================================================================
    # 2. Real Zero-Shot "A NOT B" Negation (identical 80 human concept pairs!)
    # =========================================================================
    not_pairs = build_real_not_pairs(vocab, Y_con, max_queries=80, seed=seed)
    prompts = [f"a photo of {w}" for w in vocab]
    with torch.no_grad():
        z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
    with torch.inference_mode(False):
        z_pr_g = z_pr.detach().clone()

    w2i = {w: idx for idx, w in enumerate(vocab)}
    gamma_not = 0.75
    Q_not = len(not_pairs)

    zq_na = torch.stack([z_pr_g[w2i[wa]] for wa, _, _, _ in not_pairs], dim=0)
    zq_nb = torch.stack([z_pr_g[w2i[wb]] for _, wb, _, _ in not_pairs], dim=0)

    cos_p5, cos_v5, cos_ca = [], [], []
    ef_p5, ef_v5, ef_ca = [], [], []

    for qi, (wa, wb, valid_m, distract_m) in enumerate(not_pairs):
        # Cosine subtraction
        q_not = F.normalize(z_pr[w2i[wa]] - gamma_not * z_pr[w2i[wb]], dim=-1)
        s_c = (z_img @ q_not).cpu()
        t5 = s_c.topk(5).indices
        cos_p5.append(float(valid_m[t5].float().mean().item()))
        cos_v5.append(float(distract_m[t5].float().mean().item()))
        cos_ca.append(float((s_c[valid_m][:, None] > s_c[distract_m][None, :]).float().mean().item()))

        # EqM Full-Energy subtraction: lower energy = E_A - gamma * E_B -> higher score = -(E_A - gamma * E_B)
        with torch.no_grad():
            ea = eh.energy_pairs(zi_g, zq_na[qi : qi + 1].expand_as(zi_g))
            eb = eh.energy_pairs(zi_g, zq_nb[qi : qi + 1].expand_as(zi_g))
            s_e = (-(ea - gamma_not * eb)).cpu()
        t5e = s_e.topk(5).indices
        ef_p5.append(float(valid_m[t5e].float().mean().item()))
        ef_v5.append(float(distract_m[t5e].float().mean().item()))
        ef_ca.append(float((s_e[valid_m][:, None] > s_e[distract_m][None, :]).float().mean().item()))

    # EqM Particle-Dropping on E_{A NOT B}(z) = E(z, A) - gamma * E(z, B)
    z_p_not = descend_with_optimizer(
        lambda z: eh.energy_pairs(z, zq_na[:, None, :].expand_as(z))
        - gamma_not * eh.energy_pairs(z, zq_nb[:, None, :].expand_as(z)),
        n_queries=Q_not,
        dim=dim,
        device=device,
        opt_name="nag",
        n_particles=16,
        steps=30,
        lr=0.25,
        momentum=0.75,
        langevin_noise=0.25,
        seed=seed,
    )
    top_not, u_not = particle_ann_retrieve(
        z_p_not,
        zi_g,
        exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_na[q : q + 1].expand_as(cand))
        - gamma_not * eh.energy_pairs(cand, zq_nb[q : q + 1].expand_as(cand)),
        k_per_particle=32,
        top_k=5,
    )
    ep_p5, ep_v5 = [], []
    for qi, (_, _, valid_m, distract_m) in enumerate(not_pairs):
        t5p = top_not[qi].cpu()
        ep_p5.append(float(valid_m[t5p].float().mean().item()))
        ep_v5.append(float(distract_m[t5p].float().mean().item()))

    out["not_cos_prec5"] = float(sum(cos_p5) / max(1, Q_not))
    out["not_cos_viol5"] = float(sum(cos_v5) / max(1, Q_not))
    out["not_cos_contrast_acc"] = float(sum(cos_ca) / max(1, Q_not))
    out["not_eqm_full_prec5"] = float(sum(ef_p5) / max(1, Q_not))
    out["not_eqm_full_viol5"] = float(sum(ef_v5) / max(1, Q_not))
    out["not_eqm_full_contrast_acc"] = float(sum(ef_ca) / max(1, Q_not))
    out["not_eqm_part_prec5"] = float(sum(ep_p5) / max(1, Q_not))
    out["not_eqm_part_viol5"] = float(sum(ep_v5) / max(1, Q_not))
    out["not_eqm_part_cand_frac"] = float(u_not.item() / N_img)

    # Built-in Stage 2 Generative PMI for EqM-MRePR on "A NOT B"
    if isinstance(lit.net, MultimodalRePR) and lit.mcfg.w_gen_text > 0:
        with torch.no_grad():
            s_gen_pr = lit.slow_i2t_token_logps(imgs, prompts, chunk=256)["content_pmi"].float()
        g_p5, g_v5, g_ca = [], [], []
        for wa, wb, valid_m, distract_m in not_pairs:
            s_g = s_gen_pr[:, w2i[wa]] - gamma_not * s_gen_pr[:, w2i[wb]]
            t5g = s_g.topk(5).indices
            g_p5.append(float(valid_m[t5g].float().mean().item()))
            g_v5.append(float(distract_m[t5g].float().mean().item()))
            g_ca.append(float((s_g[valid_m][:, None] > s_g[distract_m][None, :]).float().mean().item()))
        out["not_stg2_prec5"] = float(sum(g_p5) / max(1, Q_not))
        out["not_stg2_viol5"] = float(sum(g_v5) / max(1, Q_not))
        out["not_stg2_contrast_acc"] = float(sum(g_ca) / max(1, Q_not))

    print(f"\n[{name} | {gallery_name}]", flush=True)
    for k, v in sorted(out.items()):
        print(f"  {k:28s} = {v:.4f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_real_limits.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")

    targets = [
        ("EqM-CLIP (42142402)", _latest_ckpt("/gpfs/scratch/acw749/sharing_is_caring/stage2f/*42142402*/checkpoints/*.ckpt")),
        ("EqM-MRePR (42142401)", _latest_ckpt("/gpfs/scratch/acw749/sharing_is_caring/stage2f/*42142401*/checkpoints/*.ckpt")),
    ]

    results = {}
    for name, ckpt in targets:
        if ckpt is None or not ckpt.exists():
            print(f"[SKIP] Missing {name}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n================ {name} ({ckpt.name}) ================", flush=True)
        lit = Stage1LitModule.load_from_checkpoint(str(ckpt), map_location="cpu", compile_model=False).to(device).eval()
        results[name] = {}
        for gname in ("flickr30k", "coco"):
            results[name][gname] = eval_eqm_on_gallery(lit, name, galleries[gname], gname, device=device, seed=17)
        print(f"Finished {name} in {time.perf_counter() - t0:.1f}s", flush=True)
        del lit
        torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved EqM real CLIP-limitations results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
