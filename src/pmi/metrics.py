"""PMI estimation, calibration, bank-z reranking, and retrieval evaluation utilities.

Borrowed and cleaned from ../llm-retrieval (RDR-001, RDR-010, audit_and_4a_cpu.py, llmret.py).
"""
from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
import torch

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "into", "about", "through", "over", "after",
    "before", "and", "or", "but", "so", "if", "then", "than", "while", "when", "where", "which", "who", "whom",
    "whose", "there", "here", "some", "any", "all", "very", "quite", "rather", "really", "just", "also", "too",
    "more", "most", "one", "two", "few", "many", "much", "well", "good", "great", "nice",
    # Media-caption boilerplate (from llm-retrieval)
    "image", "photo", "picture", "scene", "view", "shows", "showing", "depicts", "depicting",
    "track", "song", "piece", "music", "clip", "excerpt", "audio", "recording", "tune", "sound", "sounds",
    "features", "featuring", "has", "have", "having", "contains", "includes", "plays", "playing", "played",
}

_ALPHA_RE = re.compile(r"[a-z0-9]+")


def untie(S: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Deterministic tiny random tie-breaking so constant matrices score at chance instead of R@1 = 1."""
    g = torch.Generator(device=S.device).manual_seed(seed)
    S = torch.nan_to_num(S, nan=0.0)
    scale = 1e-9 * (S.abs().mean() + 1.0)
    return S + scale * torch.randn(S.shape, generator=g, device=S.device, dtype=S.dtype)


def lme(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Log-mean-exp along `dim`: log(mean(exp(x)))."""
    return torch.logsumexp(x, dim=dim) - math.log(x.size(dim))


def bank_prior_pmi(logp_pool: torch.Tensor, logp_bank: torch.Tensor) -> torch.Tensor:
    """Compute prior-corrected PMI using an unrelated reference bank (llm-retrieval RDR-001).

    Args:
        logp_pool: (N_media, N_text) log p(t | m) on evaluation pool
        logp_bank: (N_bank, N_text) log p(t | m') on unrelated reference media
    Returns:
        (N_media, N_text) matrix of log p(t | m) - log mean_{m' in bank} p(t | m')
    """
    prior = lme(logp_bank.double(), dim=0)
    return (logp_pool.double() - prior[None, :]).to(logp_pool.dtype)


def content_token_mask(tokens: Sequence[str], stopwords: set[str] | None = None) -> list[bool]:
    """Return True for alphanumeric non-stopword content tokens."""
    sw = STOPWORDS if stopwords is None else stopwords
    mask = []
    for tok in tokens:
        cleaned = tok.replace("##", "").replace("Ġ", "").replace("▁", "").strip().lower()
        m = _ALPHA_RE.findall(cleaned)
        if not m:
            mask.append(False)
        else:
            word = "".join(m)
            mask.append(word not in sw and len(word) > 1)
    return mask


def fast_auroc(S: torch.Tensor, match: torch.Tensor) -> float:
    """Exact rank-based AUROC in O(N log N) with exact average ranks for ties (vectorized GPU/CPU, zero Python loops)."""
    s_t = S.detach().reshape(-1)
    y_t = match.detach().reshape(-1).to(dtype=torch.bool, device=s_t.device)
    n = int(s_t.numel())
    n_pos = int(y_t.sum().item())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    if s_t.is_cuda:
        # GPU fast path: O(N log N) radix sort in ~25 ms even for 125M COCO entries!
        s_sorted, order = torch.sort(s_t.float())
        y_sorted = y_t[order]
        is_new = torch.ones(n, dtype=torch.bool, device=s_t.device)
        is_new[1:] = s_sorted[1:] != s_sorted[:-1]
        starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        if int(starts.numel()) == n:
            # Fast path when untied: exact 1-based positions
            pos_idx = torch.nonzero(y_sorted, as_tuple=False).squeeze(-1)
            sum_pos_ranks = (pos_idx.double() + 1.0).sum().item()
        else:
            ends = torch.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = n
            avg_rank = 0.5 * (starts.double() + ends.double() - 1.0) + 1.0
            gid = torch.cumsum(is_new, dim=0) - 1
            sum_pos_ranks = avg_rank[gid[y_sorted]].sum().item()
        return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    s = s_t.cpu().double().numpy() if n <= 5_000_000 else s_t.cpu().float().numpy()
    y = y_t.cpu().numpy()
    order = np.argsort(s, kind="quicksort")
    s_sorted = s[order]
    y_sorted = y[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(is_new)
    if len(starts) == n:
        sum_pos_ranks = float((np.flatnonzero(y_sorted).astype(np.float64) + 1.0).sum())
    else:
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n
        avg_rank = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64) - 1.0) + 1.0
        gid = np.cumsum(is_new) - 1
        sum_pos_ranks = float(avg_rank[gid[y_sorted]].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def retrieval_metrics(
    S: torch.Tensor,
    owner: torch.Tensor | None = None,
    prefix_m: str = "m",
    seed: int = 0,
    compute_auroc: bool = True,
) -> dict[str, float]:
    """Compute bidirectional retrieval metrics from a (N_media, N_text) similarity/PMI matrix.

    Supports both 1-to-1 pools (`owner=None`) and multi-caption pools (`owner` of shape (N_text,)
    mapping each caption to its media index in 0..N_media-1). Runs on `S.device` (GPU-accelerated if CUDA).
    """
    dev = S.device
    # Always rank in float64 (even COCO 5k x 25k is only ~1 GB in fp64) so reranking/tie-breaking never suffers fp32 ULP collapse!
    S = untie(S.detach().to(device=dev, dtype=torch.float64), seed=seed)
    n_m, n_t = S.shape
    if owner is None:
        assert n_m == n_t, f"Square matrix expected when owner is None, got {S.shape}"
        owner = torch.arange(n_m, dtype=torch.long, device=dev)
    else:
        owner = owner.detach().to(device=dev, dtype=torch.long)
        assert len(owner) == n_t

    # t -> m: rank of owner[j] in column j
    col_idx = torch.arange(n_t, device=dev)
    own_scores = S[owner, col_idx]
    r_t2m = (S > own_scores[None, :]).sum(dim=0) + 1

    # m -> t: rank of best matching caption for each media item i
    best_scores = torch.full((n_m,), -float("inf"), dtype=S.dtype, device=dev)
    best_scores.scatter_reduce_(0, owner, own_scores, reduce="amax", include_self=True)
    r_m2t = (S > best_scores[:, None]).sum(dim=1) + 1

    out: dict[str, float] = {}
    recalls = []
    for name, r in ((f"{prefix_m}2t", r_m2t), (f"t2{prefix_m}", r_t2m)):
        rf = r.float()
        out[f"{name}_R1"] = float((r <= 1).float().mean().item())
        out[f"{name}_R5"] = float((r <= 5).float().mean().item())
        out[f"{name}_R10"] = float((r <= 10).float().mean().item())
        out[f"{name}_mrr"] = float((1.0 / rf).mean().item())
        out[f"{name}_medR"] = float(rf.median().item())
        recalls.extend([out[f"{name}_R1"], out[f"{name}_R5"], out[f"{name}_R10"]])
    out["mR"] = float(sum(recalls) / len(recalls))
    if compute_auroc:
        match = torch.zeros((n_m, n_t), dtype=torch.bool, device=dev)
        match[owner, col_idx] = True
        out["auroc"] = fast_auroc(S, match)
    return out


def rerank_bank_z(
    B: torch.Tensor,
    L: torch.Tensor,
    k: int,
    alpha: float,
    bank_B: torch.Tensor,
    bank_L: torch.Tensor,
) -> torch.Tensor:
    """Zero-leakage bank-calibrated top-K reranking (llm-retrieval RDR-010).

    Standardises base scores B and slow generative PMI scores L using (mean, std)
    computed strictly on an unrelated reference bank, then blends (1 - alpha) * zB + alpha * zL
    on each row's top-K candidates from B.
    """
    mu_b, sd_b = bank_B.double().mean(), bank_B.double().std().clamp_min(1e-9)
    mu_l, sd_l = bank_L.double().mean(), bank_L.double().std().clamp_min(1e-9)
    zB = (B.double() - mu_b) / sd_b
    zL = (L.double() - mu_l) / sd_l
    k = min(k, B.size(1))
    top = torch.zeros_like(B, dtype=torch.bool).scatter_(1, B.topk(k, dim=1).indices, True)
    fused_raw = (1.0 - alpha) * zB + alpha * zL
    margin = float(B.double().max().item() - fused_raw.min().item()) + 50.0
    fused = fused_raw + margin
    return torch.where(top, fused, B.double())


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Vectorized C-speed average-tie rankdata (zero Python loops)."""
    n = len(x)
    order = np.argsort(x, kind="quicksort")
    xs = x[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_rank = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64) - 1.0) + 1.0
    gid = np.cumsum(is_new) - 1
    out = np.empty(n, dtype=np.float64)
    out[order] = avg_rank[gid]
    return out


def pmi_calibration_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Evaluate how accurately predicted dot-product / generative scores match ground-truth PMI."""
    p = pred.detach().cpu().flatten().double().numpy()
    t = target.detach().cpu().flatten().double().numpy()
    mse = float(np.mean((p - t) ** 2))
    mae = float(np.mean(np.abs(p - t)))
    var_t = float(np.var(t))
    r2 = float(1.0 - mse / max(var_t, 1e-12))
    p_std, t_std = float(np.std(p)), float(np.std(t))
    if p_std < 1e-12 or t_std < 1e-12:
        pearson, spearman = 0.0, 0.0
    else:
        pearson = float(np.corrcoef(p, t)[0, 1])
        spearman = float(np.corrcoef(_rankdata(p), _rankdata(t))[0, 1])
    return {
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
        "rmse": math.sqrt(mse),
        "mae": mae,
    }
