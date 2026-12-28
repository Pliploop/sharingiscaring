"""Real-Image / Real-Caption CLIP-Limitations Benchmark on Saved Base 25k Checkpoints.

Evaluates already-trained MONET checkpoints (Base CLIP, CoCa+EMA-LeT, Online EMA+LeT, S2e Rand32,
S2e UnbiasedHard32, and future EqM-MRePR checkpoints) on real Flickr30K (1000x5) & COCO (1000x5) across:
  1. Standard 1-to-1 / Any-of-5 Retrieval (Fast Cosine & Stage 2 Generative PMI)
  2. Real Multi-Mode 5-Caption Coverage (all-5 captions per image: All5_Cov@10/20, Worst-of-5 MedR, All5_MRR)
  3. Real Zero-Shot Disjunction ("A OR B"): 100 real pairs of distinct captions -> BothInTop10 & WorstMRR
     (comparing single-vector centroid vs two-query max vs Stage 2 Generative PMI LogSumExp!)
  4. Real Zero-Shot Negation ("A NOT B"): real concept pairs (e.g. "dog NOT grass", "man NOT hat")
     built strictly from human annotations -> Prec@5, Viol@5, and Pairwise Contrast Accuracy (A&~B vs A&B)
  5. Real Feature Suppression & Visual Richness: Backbone vs Head RankMe + 32-class Multi-Label Visual Concept
     Linear Probe (macro-AP / macro-AUROC from frozen visual backbone E_I vs frozen cross-modal head R_I)!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import MultimodalRePR, patchify_images
from src.pmi.metrics import STOPWORDS, fast_auroc, retrieval_metrics
from src.utils.masking import masked_mean_pool


_WORD_RE = re.compile(r"[a-z]{3,}")


def _rankme(Z: torch.Tensor) -> float:
    X = Z.float() - Z.float().mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())


def _extract_img_concepts(rows: list[tuple[torch.Tensor, list[str], str]], top_k: int = 32) -> tuple[list[str], torch.Tensor]:
    """Build (N_img, K) binary visual concept matrix strictly from each image's 5 human captions."""
    doc_freq: Counter[str] = Counter()
    img_words: list[set[str]] = []
    for _, caps, _ in rows:
        ws = set()
        for c in caps:
            for w in _WORD_RE.findall(c.lower()):
                if w not in STOPWORDS:
                    ws.add(w)
        img_words.append(ws)
        for w in ws:
            doc_freq[w] += 1
    # Pick top_k balanced visual concepts (present in 5%..45% of images)
    N = len(rows)
    cands = [(w, cnt) for w, cnt in doc_freq.most_common(300) if 0.05 * N <= cnt <= 0.45 * N]
    vocab = [w for w, _ in cands[:top_k]]
    Y = torch.zeros((N, len(vocab)), dtype=torch.bool)
    for i, ws in enumerate(img_words):
        for j, w in enumerate(vocab):
            if w in ws:
                Y[i, j] = True
    return vocab, Y


def _multilabel_linear_probe(Z: torch.Tensor, Y: torch.Tensor, seed: int = 17) -> float:
    """80/20 split closed-form ridge linear probe -> mean macro-AUROC over all visual concepts."""
    N, D = Z.shape
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    n_tr = int(0.8 * N)
    tr, te = perm[:n_tr], perm[n_tr:]
    Xtr = F.normalize(Z[tr].float(), dim=-1)
    Xte = F.normalize(Z[te].float(), dim=-1)
    Xtr = torch.cat([Xtr, torch.ones((Xtr.size(0), 1))], dim=1)
    Xte = torch.cat([Xte, torch.ones((Xte.size(0), 1))], dim=1)
    Ytr = Y[tr].float()
    Yte = Y[te]
    W = torch.linalg.solve(Xtr.T @ Xtr + 1.0 * torch.eye(D + 1), Xtr.T @ Ytr)
    logits = Xte @ W
    aurocs = []
    for c in range(Y.size(1)):
        if int(Yte[:, c].sum()) >= 3 and int((~Yte[:, c]).sum()) >= 3:
            aurocs.append(fast_auroc(logits[:, c], Yte[:, c]))
    return float(sum(aurocs) / max(1, len(aurocs)))


@torch.inference_mode()
def encode_backbone_list(lit: Stage1LitModule, imgs_u8: list[torch.Tensor], batch_size: int = 64) -> torch.Tensor:
    """Extract frozen pooled visual encoder backbone features E_I(x) (pre-projection)."""
    out = []
    for i in range(0, len(imgs_u8), batch_size):
        x = torch.stack(imgs_u8[i : i + batch_size]).to(lit.device)
        if x.dtype == torch.uint8:
            x = x.float().div_(127.5).sub_(1.0)
        p = patchify_images(x, patch_size=16)
        with torch.autocast(lit.device.type, dtype=torch.bfloat16, enabled=(lit.device.type == "cuda")):
            if isinstance(lit.net, MultimodalRePR):
                toks, valid = lit.net._encode_media_tokens(p, keep=None)
                pooled = masked_mean_pool(toks, valid)
            else:
                # DualEncoderCLIP
                pos = torch.arange(1, p.size(1) + 1, device=p.device).expand(p.size(0), -1)
                toks = lit.net.media_encoder(lit.net.patch_proj(p), attention_mask=None, positions=pos)
                pooled = toks.mean(dim=1)
            out.append(pooled.float().cpu())
    return torch.cat(out, dim=0)


def eval_5caption_multimode(S: torch.Tensor, owner: torch.Tensor) -> dict[str, float]:
    """Evaluate how well an image retrieves ALL 5 of its distinct human captions (multi-perspective recall)."""
    # S: (N_img, N_cap), owner: (N_cap,)
    N_img, N_cap = S.shape
    ranks_all = []
    cov10, cov20, worst_r = [], [], []
    for i in range(N_img):
        pos_idx = torch.nonzero(owner == i, as_tuple=False).squeeze(-1)
        if pos_idx.numel() < 2:
            continue
        scores_i = S[i]
        pos_scores = scores_i[pos_idx]
        # 1-based rank of each of the 5 captions
        r = (scores_i[None, :] > pos_scores[:, None]).sum(dim=1) + 1  # (5,)
        ranks_all.append(r.float())
        cov10.append(float((r <= 10).float().mean().item()))
        cov20.append(float((r <= 20).float().mean().item()))
        worst_r.append(float(r.max().item()))
    all_r = torch.cat(ranks_all, dim=0)
    return {
        "all5_cov10": float(sum(cov10) / len(cov10)),
        "all5_cov20": float(sum(cov20) / len(cov20)),
        "all5_mrr": float((1.0 / all_r).mean().item()),
        "worst5_medR": float(torch.tensor(worst_r).median().item()),
    }


def build_real_not_pairs(
    vocab: list[str], Y: torch.Tensor, max_queries: int = 80, seed: int = 17
) -> list[tuple[str, str, torch.Tensor, torch.Tensor]]:
    """Build real ('A NOT B') test queries where both (A & ~B) and (A & B) have >= 8 real images."""
    rng = random.Random(seed)
    pairs = []
    K = len(vocab)
    cand = [(i, j) for i in range(K) for j in range(K) if i != j]
    rng.shuffle(cand)
    for i, j in cand:
        has_a = Y[:, i]
        has_b = Y[:, j]
        valid = has_a & (~has_b)
        distract = has_a & has_b
        if int(valid.sum()) >= 10 and int(distract.sum()) >= 8:
            pairs.append((vocab[i], vocab[j], valid, distract))
            if len(pairs) >= max_queries:
                break
    return pairs


@torch.inference_mode()
def evaluate_checkpoint_on_gallery(
    lit: Stage1LitModule,
    name: str,
    rows: list[tuple[torch.Tensor, list[str], str]],
    gallery_name: str,
    seed: int = 17,
) -> dict[str, float]:
    imgs = [r[0] for r in rows]
    caps: list[str] = []
    owner_list: list[int] = []
    for idx, (_, cs, _) in enumerate(rows):
        for c in cs:
            caps.append(c)
            owner_list.append(idx)
    owner = torch.tensor(owner_list, dtype=torch.long)

    # 1. Encode frozen head + frozen backbone
    z_img = F.normalize(lit.encode_images_list(imgs, batch_size=64).float(), dim=-1)
    z_txt = F.normalize(lit.encode_texts_list(caps, batch_size=128).float(), dim=-1)
    z_bb = encode_backbone_list(lit, imgs, batch_size=64)

    S_fast = z_img @ z_txt.T  # (N_img, N_cap)
    m_std = retrieval_metrics(S_fast, owner=owner, prefix_m="i", compute_auroc=False)
    m_5cap = eval_5caption_multimode(S_fast, owner)

    out: dict[str, float] = {
        "fast_mR": m_std["mR"],
        "fast_i2t_R1": m_std["i2t_R1"],
        "fast_t2i_R1": m_std["t2i_R1"],
        "head_rankme": _rankme(z_img),
        "backbone_rankme": _rankme(z_bb),
        **m_5cap,
    }

    # 2. Visual concept multi-label linear probe (Backbone vs Head feature suppression!)
    vocab, Y_con = _extract_img_concepts(rows, top_k=32)
    out["head_concept_auroc"] = _multilabel_linear_probe(z_img, Y_con, seed=seed)
    out["backbone_concept_auroc"] = _multilabel_linear_probe(z_bb, Y_con, seed=seed)

    # 3. Real Zero-Shot "A OR B" Disjunction (100 pairs of distinct images' first captions)
    rng = random.Random(seed)
    N_img = len(imgs)
    first_cap_idx = [owner_list.index(i) for i in range(N_img)]
    or_pairs = []
    idxs = list(range(N_img))
    rng.shuffle(idxs)
    for k in range(0, min(200, N_img - 1), 2):
        or_pairs.append((idxs[k], idxs[k + 1]))

    both10_cent, any10_cent, wmrr_cent = [], [], []
    both10_max, any10_max, wmrr_max = [], [], []
    for i1, i2 in or_pairs:
        c1, c2 = first_cap_idx[i1], first_cap_idx[i2]
        # Single-vector centroid (what CLIP does when encoding a combined OR query into 1 vector)
        q_cent = F.normalize(z_txt[c1] + z_txt[c2], dim=-1)
        s_cent = z_img @ q_cent
        r1 = int((s_cent > s_cent[i1]).sum().item()) + 1
        r2 = int((s_cent > s_cent[i2]).sum().item()) + 1
        both10_cent.append(1.0 if (r1 <= 10 and r2 <= 10) else 0.0)
        any10_cent.append(1.0 if (r1 <= 10 or r2 <= 10) else 0.0)
        wmrr_cent.append(1.0 / max(r1, r2))

        # Two-query max score (oracle upper bound for cosine!)
        s_max = torch.maximum(S_fast[:, c1], S_fast[:, c2])
        rm1 = int((s_max > s_max[i1]).sum().item()) + 1
        rm2 = int((s_max > s_max[i2]).sum().item()) + 1
        both10_max.append(1.0 if (rm1 <= 10 and rm2 <= 10) else 0.0)
        any10_max.append(1.0 if (rm1 <= 10 or rm2 <= 10) else 0.0)
        wmrr_max.append(1.0 / max(rm1, rm2))

    out["or_cent_both10"] = float(sum(both10_cent) / len(both10_cent))
    out["or_cent_any10"] = float(sum(any10_cent) / len(any10_cent))
    out["or_cent_worst_mrr"] = float(sum(wmrr_cent) / len(wmrr_cent))
    out["or_max_both10"] = float(sum(both10_max) / len(both10_max))
    out["or_max_worst_mrr"] = float(sum(wmrr_max) / len(wmrr_max))

    # 4. Real Zero-Shot "A NOT B" Negation (human-annotated concept pairs!)
    not_pairs = build_real_not_pairs(vocab, Y_con, max_queries=80, seed=seed)
    prompts = [f"a photo of {w}" for w in vocab]
    z_pr = F.normalize(lit.encode_texts_list(prompts, batch_size=64).float(), dim=-1)
    w2i = {w: idx for idx, w in enumerate(vocab)}
    gamma_not = 0.75
    not_p5, not_v5, not_cacc = [], [], []
    for wa, wb, valid_m, distract_m in not_pairs:
        q_not = F.normalize(z_pr[w2i[wa]] - gamma_not * z_pr[w2i[wb]], dim=-1)
        s = z_img @ q_not
        top5 = s.topk(5).indices
        not_p5.append(float(valid_m[top5].float().mean().item()))
        not_v5.append(float(distract_m[top5].float().mean().item()))
        # Pairwise accuracy: does s rank (A & ~B) above (A & B)?
        s_v = s[valid_m]
        s_d = s[distract_m]
        not_cacc.append(float((s_v[:, None] > s_d[None, :]).float().mean().item()))
    out["not_fast_prec5"] = float(sum(not_p5) / max(1, len(not_p5)))
    out["not_fast_viol5"] = float(sum(not_v5) / max(1, len(not_v5)))
    out["not_fast_contrast_acc"] = float(sum(not_cacc) / max(1, len(not_cacc)))

    # 5. Built-in Stage 2 Generative PMI ("A NOT B" contrast + "A OR B" LSE rerank!) for generative models
    is_gen = isinstance(lit.net, MultimodalRePR) and lit.mcfg.w_gen_text > 0
    if is_gen:
        # 5a. Stage 2 Generative PMI on "A NOT B" over all 32 concept prompts (only 1000 x 32 -> ~3 seconds on A100!)
        s_gen_pr = lit.slow_i2t_token_logps(imgs, prompts, chunk=256)["content_pmi"].float()  # (N_img, 32)
        g_p5, g_v5, g_cacc = [], [], []
        for wa, wb, valid_m, distract_m in not_pairs:
            s_g = s_gen_pr[:, w2i[wa]] - gamma_not * s_gen_pr[:, w2i[wb]]
            top5 = s_g.topk(5).indices
            g_p5.append(float(valid_m[top5].float().mean().item()))
            g_v5.append(float(distract_m[top5].float().mean().item()))
            g_cacc.append(float((s_g[valid_m][:, None] > s_g[distract_m][None, :]).float().mean().item()))
        out["not_stg2_prec5"] = float(sum(g_p5) / max(1, len(g_p5)))
        out["not_stg2_viol5"] = float(sum(g_v5) / max(1, len(g_v5)))
        out["not_stg2_contrast_acc"] = float(sum(g_cacc) / max(1, len(g_cacc)))

        # 5b. Stage 2 Generative PMI LSE on "A OR B" (rerank top-25 union from fast centroid + fast max!)
        or_b10_g, or_wmrr_g = [], []
        # Score top-20 from q1 U top-20 from q2 per pair via G_T content_pmi
        cand_rows = []
        or_cap_strs = []
        for i1, i2 in or_pairs:
            c1, c2 = first_cap_idx[i1], first_cap_idx[i2]
            t1 = S_fast[:, c1].topk(20).indices
            t2 = S_fast[:, c2].topk(20).indices
            u = torch.unique(torch.cat([t1, t2]))
            cand_rows.append((i1, i2, caps[c1], caps[c2], u))
        # Pre-encode all images once for fast G_T scoring
        mems = []
        for s_i in range(0, len(imgs), 64):
            x = torch.stack(imgs[s_i : s_i + 64]).to(lit.device).float().div_(127.5).sub_(1.0)
            p = patchify_images(x, patch_size=16)
            with torch.autocast(lit.device.type, dtype=torch.bfloat16, enabled=(lit.device.type == "cuda")):
                m, _ = lit.net._encode_media_tokens(p, keep=None)
            mems.append(m.cpu())
        mem_all = torch.cat(mems, dim=0)
        cmask_vocab = lit.content_vocab_mask.cpu()

        for i1, i2, s1, s2, u in cand_rows:
            tids, tmask = lit.tokenize([s1, s2], device=lit.device)
            cm = (cmask_vocab.to(lit.device)[tids] & tmask).float()
            empty = cm.sum(dim=1) == 0
            cm[empty] = tmask[empty].float()
            with torch.autocast(lit.device.type, dtype=torch.bfloat16, enabled=(lit.device.type == "cuda")):
                lp_u = (lit.net.text_gen.ar_log_probs(tids, tmask, media_mem=None).float() * cm).sum(dim=1)  # (2,)
                U = u.numel()
                mem_u = mem_all[u].to(lit.device)
                lp_c1 = (
                    lit.net.text_gen.ar_log_probs(tids[0:1].expand(U, -1), tmask[0:1].expand(U, -1), media_mem=mem_u).float()
                    * cm[0:1]
                ).sum(dim=1)
                lp_c2 = (
                    lit.net.text_gen.ar_log_probs(tids[1:2].expand(U, -1), tmask[1:2].expand(U, -1), media_mem=mem_u).float()
                    * cm[1:2]
                ).sum(dim=1)
            pmi1 = (lp_c1 - lp_u[0]).cpu()
            pmi2 = (lp_c2 - lp_u[1]).cpu()
            # Smooth LogSumExp disjunction over generative PMI (beta=1.0)
            s_lse = torch.logaddexp(pmi1, pmi2)
            order = u[torch.argsort(s_lse, descending=True)].tolist()
            r1 = order.index(i1) + 1 if i1 in order else 999
            r2 = order.index(i2) + 1 if i2 in order else 999
            or_b10_g.append(1.0 if (r1 <= 10 and r2 <= 10) else 0.0)
            or_wmrr_g.append(1.0 / max(r1, r2))
        out["or_stg2_both10"] = float(sum(or_b10_g) / len(or_b10_g))
        out["or_stg2_worst_mrr"] = float(sum(or_wmrr_g) / len(or_wmrr_g))

    print(f"[{name:24s} | {gallery_name:9s}] " + " | ".join(f"{k}={v:.4f}" for k, v in sorted(out.items())), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/eval_real_clip_limits.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    base = Path("/gpfs/scratch/acw749/sharing_is_caring")

    ckpts = [
        ("Base CLIP", base / "stage1/clip-vitb-b128-25k-40693696/checkpoints/last.ckpt"),
        ("CoCa + EMA-LeT", base / "stage2c/coca_ema_let_control-vitb-b128-25k-41750728/checkpoints/last.ckpt"),
        ("Online EMA+LeT 85%", base / "stage2b/online_ema_let_ar_txt-vitb-b128-25k-41600058/checkpoints/last.ckpt"),
        ("Online EMA+LeT +100%", base / "stage2c/online_ema_let_t2i100_ar_txt-vitb-b128-25k-41750726/checkpoints/last.ckpt"),
        ("S2e Arm1 Rand32", base / "stage2e/ema_let85_rand32_symkl-vitb-b128-25k-41996925/checkpoints/last.ckpt"),
        ("S2e Arm3 UnbiasedH32", base / "stage2e/ema_let85_unbiased_hardblk32_symkl-vitb-b128-25k-41996927/checkpoints/last.ckpt"),
    ]
    # Include S2e Arm2 Rand64 if its final checkpoint exists
    r64 = base / "stage2e/ema_let100_rand64_symkl-vitb-b128-25k-41996926/checkpoints/last.ckpt"
    if r64.exists():
        ckpts.append(("S2e Arm2 Rand64", r64))

    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, path in ckpts:
        if not path.exists():
            print(f"[SKIP] Missing {name}: {path}", flush=True)
            continue
        t0 = time.perf_counter()
        lit = Stage1LitModule.load_from_checkpoint(str(path), map_location="cpu", compile_model=False).to(device).eval()
        results[name] = {}
        for gname in ("flickr30k", "coco"):
            results[name][gname] = evaluate_checkpoint_on_gallery(lit, name, galleries[gname], gname)
        print(f"Finished {name} in {time.perf_counter() - t0:.1f}s\n", flush=True)
        del lit
        torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved real CLIP-limitations results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
