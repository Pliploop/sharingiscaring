"""Stage 0 Synthetic Multimodal PMI Sanity Check.

Compositional multimodal world (X, T) with EXACT analytical ground-truth PMI(X_i, T_j):
  - F=6 independent discrete semantic attributes (C=6 values each) + continuous visual-only background latents.
  - Continuous media X in R^(N x P): N=8 patches, P=16 dims; patches carry attribute prototypes + private background + noise.
  - Discrete caption T: variable length (2..4 attributes mentioned in random order + filler stopwords), label noise eps=0.05.
  - Exact ground-truth PMI(X_i, T_j) = m_match * log(C*(1-eps)) + m_wrong * log(C*eps/(C-1)).

Falsification experiments run in one script:
  1. Positive-only (K=0) vs Off-diagonal (K=3, K=7) Multimodal RePR vs InfoNCE (CLIP baseline):
     - Fast retrieval R@1 / AUROC
     - Exact PMI calibration (R^2, Spearman rho across full pool AND strictly off-diagonal partial/false-negative pairs!)
     - Slow generative PMI (G_T I->T, G_I MAR T->I, and bank-calibrated top-K reranking)
  2. Text generator comparison: Discrete AR vs Discrete MaskGIT/MDLM.
  3. Direction ablations: I->T only vs T->I (MAR) only vs Bidirectional (I->T + T->I) vs Full (+ I<->I).
  4. Feature Suppression (RePR §6.1 watermark shortcut): unique pair-ID watermark in both X and T ->
     linear probe accuracy of frozen media embeddings on clean (unwatermarked) semantic attributes.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mrepr import MRePRConfig, MultimodalRePR
from src.networks.rope_vit import RoPEViT
from src.pmi import pmi_calibration_metrics, rerank_bank_z, retrieval_metrics
from src.utils.masking import masked_mean_pool


# ------------------------------------------------------------------ Synthetic World
class CompositionalWorld:
    """Analytical compositional multimodal generator with exact ground-truth PMI."""

    def __init__(
        self,
        n_factors: int = 6,
        n_values: int = 6,
        n_patches: int = 8,
        patch_dim: int = 16,
        n_stopwords: int = 8,
        label_noise: float = 0.05,
        pixel_noise: float = 0.20,
        watermark_vocab: int = 0,
        seed: int = 42,
    ):
        self.F = n_factors
        self.C = n_values
        self.N = n_patches
        self.P = patch_dim
        self.eps = label_noise
        self.pixel_noise = pixel_noise
        self.watermark_vocab = watermark_vocab

        # Vocab layout: 0=PAD, 1=BOS, 2=MASK, 3..3+F*C-1 = attribute tokens, next = stopwords, next = watermarks
        self.pad_id = 0
        self.bos_id = 1
        self.mask_id = 2
        self.attr_offset = 3
        self.sw_offset = self.attr_offset + self.F * self.C
        self.wm_offset = self.sw_offset + n_stopwords
        self.n_stopwords = n_stopwords
        self.vocab_size = self.wm_offset + watermark_vocab

        g = torch.Generator().manual_seed(seed)
        # Unit-norm semantic prototypes per (factor, value)
        self.attr_protos = F.normalize(torch.randn(self.F, self.C, self.P, generator=g), dim=-1) * 1.5
        # Shared private visual basis (unmentioned in text)
        self.bg_basis = F.normalize(torch.randn(4, self.P, generator=g), dim=-1) * 0.6
        # Optional watermark visual code (injected into every patch when watermark_vocab > 0)
        if watermark_vocab > 0:
            self.wm_protos = F.normalize(torch.randn(watermark_vocab, self.P, generator=g), dim=-1) * 1.2
        else:
            self.wm_protos = None

        self.pmi_match = math.log(self.C * (1.0 - self.eps))
        self.pmi_wrong = math.log(self.C * self.eps / (self.C - 1))

    def sample(self, n: int, max_len: int = 10, seed: int | None = None, add_watermark: bool = False):
        g = None if seed is None else torch.Generator().manual_seed(seed)
        z = torch.randint(0, self.C, (n, self.F), generator=g)  # (n, F)

        # Build continuous patches (n, N, P): patches 0..F-1 hold factors; patches F..N-1 hold global summary + bg
        patches = torch.randn((n, self.N, self.P), generator=g) * self.pixel_noise
        bg_coef = torch.randn((n, 4), generator=g)
        bg = bg_coef @ self.bg_basis  # (n, P)
        patches = patches + bg[:, None, :]
        for f in range(self.F):
            patches[:, f, :] = patches[:, f, :] + self.attr_protos[f, z[:, f]]
        # Extra patches carry weak mixtures of factors (gives unimodal I<->I spatial correlation!)
        for extra in range(self.F, self.N):
            f1 = (extra * 2) % self.F
            f2 = (extra * 2 + 1) % self.F
            patches[:, extra, :] = (
                patches[:, extra, :]
                + 0.7 * self.attr_protos[f1, z[:, f1]]
                + 0.7 * self.attr_protos[f2, z[:, f2]]
            )

        wm_ids = None
        if add_watermark and self.watermark_vocab > 0:
            wm_ids = torch.randint(0, self.watermark_vocab, (n,), generator=g)
            patches = patches + self.wm_protos[wm_ids][:, None, :]

        # Build discrete captions mentioning m in {2, 3, 4} random attributes + 1..2 stopwords (+ optional watermark)
        text_ids = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        text_mask = torch.zeros((n, max_len), dtype=torch.bool)
        mentioned_f = torch.full((n, max_len), -1, dtype=torch.long)
        mentioned_v = torch.full((n, max_len), -1, dtype=torch.long)

        for i in range(n):
            m = int(torch.randint(2, 5, (1,), generator=g).item())  # 2, 3, or 4 attributes
            n_sw = int(torch.randint(1, 3, (1,), generator=g).item())  # 1 or 2 stopwords
            factors = torch.randperm(self.F, generator=g)[:m].tolist()
            toks = []
            for f in factors:
                if float(torch.rand((1,), generator=g).item()) < self.eps:
                    wrong = (int(z[i, f].item()) + int(torch.randint(1, self.C, (1,), generator=g).item())) % self.C
                    v = wrong
                else:
                    v = int(z[i, f].item())
                toks.append((self.attr_offset + f * self.C + v, f, v))
            for _ in range(n_sw):
                sw = self.sw_offset + int(torch.randint(0, self.n_stopwords, (1,), generator=g).item())
                toks.append((sw, -1, -1))
            # Shuffle order of attribute tokens and stopwords
            perm = torch.randperm(len(toks), generator=g).tolist()
            toks = [toks[p] for p in perm]
            if add_watermark and wm_ids is not None:
                toks = [(self.wm_offset + int(wm_ids[i].item()), -2, int(wm_ids[i].item()))] + toks
            toks = toks[:max_len]
            for pos, (tid, f, v) in enumerate(toks):
                text_ids[i, pos] = tid
                text_mask[i, pos] = True
                mentioned_f[i, pos] = f
                mentioned_v[i, pos] = v

        return {
            "patches": patches,
            "text_ids": text_ids,
            "text_mask": text_mask,
            "z": z,
            "mentioned_f": mentioned_f,
            "mentioned_v": mentioned_v,
            "wm_ids": wm_ids,
        }

    def exact_pmi_matrix(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute exact analytical PMI(X_i, T_j) for all (i, j) in batch (shape (N, N))."""
        z = batch["z"]  # (N, F)
        mf = batch["mentioned_f"]  # (N, L)
        mv = batch["mentioned_v"]  # (N, L)
        n = z.size(0)
        pmi = torch.zeros((n, n), dtype=torch.float32)
        for j in range(n):
            valid_attr = mf[j] >= 0
            fs = mf[j, valid_attr]
            vs = mv[j, valid_attr]
            if len(fs) == 0:
                continue
            # Compare z[:, fs] (n, m) against vs[None, :] (1, m)
            matches = (z[:, fs] == vs[None, :]).float()
            n_match = matches.sum(dim=1)
            n_wrong = len(fs) - n_match
            pmi[:, j] = n_match * self.pmi_match + n_wrong * self.pmi_wrong
        return pmi


# ------------------------------------------------------------------ Contrastive Baseline (InfoNCE / CLIP)
class ContrastiveBaseline(nn.Module):
    """Parameter-matched InfoNCE dual encoder baseline using the exact same RoPEViT encoders."""

    def __init__(self, cfg: MRePRConfig):
        super().__init__()
        self.patch_proj = nn.Linear(cfg.patch_dim, cfg.enc_dim)
        self.media_encoder = RoPEViT(
            embed_dim=cfg.enc_dim, depth=cfg.enc_depth, num_heads=cfg.enc_heads,
            grid=list(cfg.grid) if cfg.grid is not None else None, max_len=cfg.num_patches + 16, init_values=1e-4,
        )
        self.text_emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.text_encoder = RoPEViT(
            embed_dim=cfg.enc_dim, depth=cfg.enc_depth, num_heads=cfg.enc_heads,
            grid=None, max_len=cfg.max_text_len + 16, init_values=1e-4,
        )
        self.repr_media = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.repr_text = nn.Linear(cfg.enc_dim, cfg.repr_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def encode_media(self, patches: torch.Tensor) -> torch.Tensor:
        B, N, _ = patches.shape
        pos = torch.arange(1, N + 1, device=patches.device).expand(B, N)
        h = self.media_encoder(self.patch_proj(patches), positions=pos)
        return self.repr_media(h.mean(dim=1))

    def encode_text(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        B, L = text_ids.shape
        pos = torch.arange(1, L + 1, device=text_ids.device).expand(B, L)
        h = self.text_encoder(self.text_emb(text_ids), attention_mask=text_mask, positions=pos)
        return self.repr_text(masked_mean_pool(h, text_mask))

    def forward(self, patches: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        zm = F.normalize(self.encode_media(patches), dim=-1)
        zt = F.normalize(self.encode_text(text_ids, text_mask), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (zm @ zt.T)
        labels = torch.arange(patches.size(0), device=patches.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        return {"total": loss}

    @torch.no_grad()
    def fast_similarity(self, patches: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        zm = F.normalize(self.encode_media(patches), dim=-1)
        zt = F.normalize(self.encode_text(text_ids, text_mask), dim=-1)
        return self.logit_scale.exp().clamp(max=100.0) * (zm @ zt.T)


# ------------------------------------------------------------------ Evaluation & Linear Probe
@torch.no_grad()
def evaluate_linear_attribute_probe(
    model: nn.Module,
    world: CompositionalWorld,
    device: torch.device,
    n_train: int = 1024,
    n_val: int = 512,
) -> float:
    """Train a quick ridge/linear classifier on frozen media features to predict all F clean attributes."""
    model.eval()
    tr = world.sample(n_train, seed=7001, add_watermark=False)
    va = world.sample(n_val, seed=7002, add_watermark=False)
    X_tr = model.encode_media(tr["patches"].to(device)).float()
    X_va = model.encode_media(va["patches"].to(device)).float()
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp_min(1e-6)
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd

    # Closed-form multi-output ridge probe per factor (exact, deterministic, instant!)
    X_tr_b = torch.cat([X_tr, torch.ones((n_train, 1), device=device)], dim=1)
    X_va_b = torch.cat([X_va, torch.ones((n_val, 1), device=device)], dim=1)
    reg = 1.0 * torch.eye(X_tr_b.size(1), device=device)
    reg[-1, -1] = 0.0
    XtX_inv = torch.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T)

    accs = []
    for f in range(world.F):
        y_tr = F.one_hot(tr["z"][:, f].to(device), num_classes=world.C).float()
        W = XtX_inv @ y_tr
        pred = (X_va_b @ W).argmax(dim=1)
        accs.append((pred == va["z"][:, f].to(device)).float().mean().item())
    return float(sum(accs) / len(accs))


def train_and_eval_arm(
    name: str,
    world: CompositionalWorld,
    model: nn.Module,
    val_batch: dict[str, torch.Tensor],
    bank_batch: dict[str, torch.Tensor],
    true_pmi: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    add_watermark: bool = False,
    eval_slow: bool = True,
) -> dict:
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    t0 = time.time()
    warmup = max(1, steps // 10)

    for step in range(1, steps + 1):
        b = world.sample(batch_size, max_len=10, add_watermark=add_watermark)
        patches = b["patches"].to(device)
        text_ids = b["text_ids"].to(device)
        text_mask = b["text_mask"].to(device)

        opt.zero_grad(set_to_none=True)
        if isinstance(model, MultimodalRePR):
            # Gentle ramp on repr loss during warmup (RePR Table 1d hygiene)
            ramp = min(1.0, step / warmup)
            out = model(patches, text_ids, text_mask, repr_weight_scale=ramp)
        else:
            out = model(patches, text_ids, text_mask)
        loss = out["total"]
        assert torch.isfinite(loss), f"Non-finite loss in {name} at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = time.time() - t0
    model.eval()

    vp = val_batch["patches"].to(device)
    vt = val_batch["text_ids"].to(device)
    vm = val_batch["text_mask"].to(device)
    bp = bank_batch["patches"].to(device)
    bt = bank_batch["text_ids"].to(device)
    bm = bank_batch["text_mask"].to(device)

    S_fast = model.fast_similarity(vp, vt, vm).cpu()
    ret_fast = retrieval_metrics(S_fast, prefix_m="i")
    cal_fast = pmi_calibration_metrics(S_fast, true_pmi)

    # Strictly off-diagonal calibration: tests graded false-negative / partial-match ranking!
    n = true_pmi.size(0)
    off_mask = ~torch.eye(n, dtype=torch.bool)
    cal_offdiag = pmi_calibration_metrics(S_fast[off_mask], true_pmi[off_mask])

    probe_acc = evaluate_linear_attribute_probe(model, world, device)

    res = {
        "arm": name,
        "steps": steps,
        "sec": round(elapsed, 1),
        "fast_i2t_R1": round(ret_fast["i2t_R1"], 4),
        "fast_t2i_R1": round(ret_fast["t2i_R1"], 4),
        "fast_auroc": round(ret_fast["auroc"], 4),
        "fast_pmi_r2": round(cal_fast["r2"], 4),
        "fast_pmi_spearman": round(cal_fast["spearman"], 4),
        "offdiag_spearman": round(cal_offdiag["spearman"], 4),
        "clean_attr_probe": round(probe_acc, 4),
    }

    if isinstance(model, MultimodalRePR) and eval_slow:
        if model.cfg.w_gen_text > 0:
            S_i2t = model.slow_pmi_i2t(vp, vt, vm).cpu()
            B_fast = model.fast_similarity(bp, bt, bm).cpu()
            B_i2t = model.slow_pmi_i2t(bp, bt, bm).cpu()
            ret_i2t = retrieval_metrics(S_i2t, prefix_m="i")
            cal_i2t = pmi_calibration_metrics(S_i2t, true_pmi)
            S_rerank = rerank_bank_z(S_fast, S_i2t, k=15, alpha=0.5, bank_B=B_fast, bank_L=B_i2t)
            ret_rerank = retrieval_metrics(S_rerank, prefix_m="i")
            res.update({
                "slow_i2t_R1": round(0.5 * (ret_i2t["i2t_R1"] + ret_i2t["t2i_R1"]), 4),
                "slow_i2t_auroc": round(ret_i2t["auroc"], 4),
                "slow_i2t_pmi_r2": round(cal_i2t["r2"], 4),
                "slow_i2t_spearman": round(cal_i2t["spearman"], 4),
                "rerank_i2t_R1": round(ret_rerank["i2t_R1"], 4),
            })
        if model.cfg.w_gen_media > 0:
            S_t2i = model.slow_pmi_t2i(vp, vt, vm, n_mc=16, mask_ratio=1.0).cpu()
            ret_t2i = retrieval_metrics(S_t2i, prefix_m="i")
            cal_t2i = pmi_calibration_metrics(S_t2i, true_pmi)
            res.update({
                "slow_t2i_mar_R1": round(0.5 * (ret_t2i["i2t_R1"] + ret_t2i["t2i_R1"]), 4),
                "slow_t2i_mar_auroc": round(ret_t2i["auroc"], 4),
                "slow_t2i_mar_spearman": round(cal_t2i["spearman"], 4),
            })
            if model.cfg.w_gen_text > 0:
                cross_cal = pmi_calibration_metrics(S_t2i, S_i2t)
                res["corr_t2i_vs_i2t"] = round(cross_cal["spearman"], 4)

    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="experiments/stage0_synthetic/results.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 0] Running on {device} | steps={args.steps} | batch={args.batch_size} | val={args.val_size}", flush=True)

    # ---------------- Suite A: Clean compositional world (exact PMI, off-diagonal K, AR vs MDLM vs MAR)
    world = CompositionalWorld(n_factors=6, n_values=6, n_patches=8, patch_dim=16, watermark_vocab=0, seed=42)
    val_batch = world.sample(args.val_size, max_len=10, seed=1001, add_watermark=False)
    bank_batch = world.sample(64, max_len=10, seed=1002, add_watermark=False)
    true_pmi = world.exact_pmi_matrix(val_batch)
    oracle = retrieval_metrics(true_pmi, prefix_m="i")
    print(
        f"[Oracle Exact PMI] i2t_R1={oracle['i2t_R1']:.3f} t2i_R1={oracle['t2i_R1']:.3f} "
        f"AUROC={oracle['auroc']:.4f} | pos_mean={true_pmi.diag().mean():.2f} "
        f"offdiag_mean={true_pmi[~torch.eye(args.val_size, dtype=torch.bool)].mean():.2f}",
        flush=True,
    )

    base_kw = dict(
        patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=world.vocab_size, max_text_len=10,
        enc_dim=96, enc_depth=2, enc_heads=4, repr_dim=48,
        mar_dec_dim=96, mar_dec_depth=2, mar_dec_heads=4, flow_width=192, flow_depth=2,
        mar_n_mc=16, text_dec_depth=2, text_dec_heads=4,
        cond_drop=0.2, media_mask_ratio_cm=(0.0, 0.25), mar_mask_b_min=0.75,
    )

    arms = [
        ("InfoNCE_CLIP", None),
        ("MRePR_AR_K0_pos_only", MRePRConfig(**base_kw, text_mode="ar", k_neg=0, w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.2, w_t2i=0.0, w_i2i=0.0)),
        ("MRePR_AR_K3_i2t", MRePRConfig(**base_kw, text_mode="ar", k_neg=3, w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.2, w_t2i=0.0, w_i2i=0.0)),
        ("MRePR_AR_K7_i2t", MRePRConfig(**base_kw, text_mode="ar", k_neg=7, w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.2, w_t2i=0.0, w_i2i=0.0)),
        ("MRePR_MDLM_K7_i2t", MRePRConfig(**base_kw, text_mode="mdlm", k_neg=7, w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.2, w_t2i=0.0, w_i2i=0.0)),
        ("MRePR_MAR_K7_t2i_only", MRePRConfig(**base_kw, text_mode="ar", k_neg=7, w_gen_text=0.0, w_gen_media=1.0, w_i2t=0.0, w_t2i=0.2, w_i2i=0.05)),
        ("MRePR_Bidir_AR+MAR_K7", MRePRConfig(**base_kw, text_mode="ar", k_neg=7, w_gen_text=1.0, w_gen_media=1.0, w_i2t=0.2, w_t2i=0.1, w_i2i=0.05)),
    ]

    suite_a = []
    for name, cfg in arms:
        torch.manual_seed(args.seed)
        model = ContrastiveBaseline(MRePRConfig(**base_kw)) if cfg is None else MultimodalRePR(cfg)
        res = train_and_eval_arm(
            name, world, model, val_batch, bank_batch, true_pmi,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr, device=device,
        )
        suite_a.append(res)
        print(json.dumps(res), flush=True)

    # ---------------- Suite B: Feature Suppression (RePR §6.1 watermark shortcut!)
    print("\n[Suite B] Watermark Feature Suppression Test (train watermarked, eval clean)", flush=True)
    world_wm = CompositionalWorld(
        n_factors=6, n_values=6, n_patches=8, patch_dim=16, watermark_vocab=128, seed=42
    )
    val_clean = world_wm.sample(args.val_size, max_len=10, seed=2001, add_watermark=False)
    bank_clean = world_wm.sample(64, max_len=10, seed=2002, add_watermark=False)
    true_pmi_clean = world_wm.exact_pmi_matrix(val_clean)

    wm_kw = dict(base_kw, vocab_size=world_wm.vocab_size)
    wm_arms = [
        ("WM_InfoNCE_CLIP", None),
        ("WM_MRePR_Bidir_AR+MAR_K7", MRePRConfig(**wm_kw, text_mode="ar", k_neg=7, w_gen_text=1.0, w_gen_media=1.0, w_i2t=0.2, w_t2i=0.1, w_i2i=0.05)),
    ]
    suite_b = []
    for name, cfg in wm_arms:
        torch.manual_seed(args.seed)
        model = ContrastiveBaseline(MRePRConfig(**wm_kw)) if cfg is None else MultimodalRePR(cfg)
        res = train_and_eval_arm(
            name, world_wm, model, val_clean, bank_clean, true_pmi_clean,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr, device=device,
            add_watermark=True, eval_slow=True,
        )
        suite_b.append(res)
        print(json.dumps(res), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"args": vars(args), "device": str(device), "oracle": oracle, "suite_a": suite_a, "suite_b": suite_b}
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
