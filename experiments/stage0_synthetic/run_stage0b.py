"""Stage 0b Synthetic Sanity Check: Closing the Top-1 Gap to CLIP + Truly Negative-Free Vocab-PMI + Fixed Watermark.

Tests all four upgrades from Stage 0 diagnostics:
  1. Soft-target Symmetric KL-PMI (8x8 / 16x16 square blocks, zero hard negatives) & Clipped-PMI (SPPMI) MSE.
  2. Length normalization (pmi_norm="mean") & L2-normalized cosine + learnable scale (repr_cosine=True).
  3. Generator PMI reliability: mild label smoothing (0.03) on G_T + multi-patch averaged MAR PMI (~keep_b).
  4. Truly negative-free Vocab-Level Counterfactual PMI (K=0, zero cross-sample pairs!).
  5. Fixed non-position-shifting watermark (suffix token, watermark_vocab=2048, visual norm=2.0) so clean
     captions remain a valid in-distribution prefix for AR G_T.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.stage0_synthetic.run_sanity import (
    CompositionalWorld,
    ContrastiveBaseline,
    evaluate_linear_attribute_probe,
)
from src.models.mrepr import MRePRConfig, MultimodalRePR
from src.pmi import pmi_calibration_metrics, rerank_bank_z, retrieval_metrics


class SuffixWatermarkWorld(CompositionalWorld):
    """CompositionalWorld where optional watermark is appended at the END of captions (prefix-safe for AR!)."""

    def __init__(self, *args, wm_norm: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.watermark_vocab > 0:
            g = torch.Generator().manual_seed(999)
            self.wm_protos = F.normalize(torch.randn(self.watermark_vocab, self.P, generator=g), dim=-1) * wm_norm

    def sample(self, n: int, max_len: int = 10, seed: int | None = None, add_watermark: bool = False):
        out = super().sample(n, max_len=max_len, seed=seed, add_watermark=False)
        if not add_watermark or self.watermark_vocab <= 0:
            return out
        g = None if seed is None else torch.Generator().manual_seed(seed + 12345)
        wm_ids = torch.randint(0, self.watermark_vocab, (n,), generator=g)
        out["patches"] = out["patches"] + self.wm_protos[wm_ids][:, None, :]
        # Append watermark token right after the last valid token (never shifts prefix positions!)
        for i in range(n):
            length = int(out["text_mask"][i].sum().item())
            pos = min(length, max_len - 1)
            out["text_ids"][i, pos] = self.wm_offset + int(wm_ids[i].item())
            out["text_mask"][i, pos] = True
            out["mentioned_f"][i, pos] = -2
            out["mentioned_v"][i, pos] = int(wm_ids[i].item())
        out["wm_ids"] = wm_ids
        return out


def run_arm(
    name: str,
    world: CompositionalWorld,
    model: torch.nn.Module,
    val_batch: dict[str, torch.Tensor],
    bank_batch: dict[str, torch.Tensor],
    true_pmi: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    add_watermark: bool = False,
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

    vp, vt, vm = val_batch["patches"].to(device), val_batch["text_ids"].to(device), val_batch["text_mask"].to(device)
    bp, bt, bm = bank_batch["patches"].to(device), bank_batch["text_ids"].to(device), bank_batch["text_mask"].to(device)

    S_fast = model.fast_similarity(vp, vt, vm).cpu()
    ret_fast = retrieval_metrics(S_fast, prefix_m="i")
    cal_fast = pmi_calibration_metrics(S_fast, true_pmi)
    off = ~torch.eye(true_pmi.size(0), dtype=torch.bool)
    cal_off = pmi_calibration_metrics(S_fast[off], true_pmi[off])
    probe = evaluate_linear_attribute_probe(model, world, device)

    res = {
        "arm": name,
        "steps": steps,
        "sec": round(elapsed, 1),
        "fast_i2t_R1": round(ret_fast["i2t_R1"], 4),
        "fast_t2i_R1": round(ret_fast["t2i_R1"], 4),
        "fast_avg_R1": round(0.5 * (ret_fast["i2t_R1"] + ret_fast["t2i_R1"]), 4),
        "fast_auroc": round(ret_fast["auroc"], 4),
        "fast_spearman": round(cal_fast["spearman"], 4),
        "offdiag_spearman": round(cal_off["spearman"], 4),
        "clean_attr_probe": round(probe, 4),
    }

    if isinstance(model, MultimodalRePR):
        # Also check cosine readout if trained with raw dot product
        if not model.cfg.repr_cosine:
            S_cos = model.fast_similarity(vp, vt, vm, cosine=True).cpu()
            rc = retrieval_metrics(S_cos, prefix_m="i")
            res["fast_cos_avg_R1"] = round(0.5 * (rc["i2t_R1"] + rc["t2i_R1"]), 4)
        if model.cfg.w_gen_text > 0:
            S_i2t = model.slow_pmi_i2t(vp, vt, vm).cpu()
            B_fast = model.fast_similarity(bp, bt, bm).cpu()
            B_i2t = model.slow_pmi_i2t(bp, bt, bm).cpu()
            ret_s = retrieval_metrics(S_i2t, prefix_m="i")
            cal_s = pmi_calibration_metrics(S_i2t, true_pmi)
            S_rr = rerank_bank_z(S_fast, S_i2t, k=15, alpha=0.5, bank_B=B_fast, bank_L=B_i2t)
            ret_rr = retrieval_metrics(S_rr, prefix_m="i")
            res.update({
                "slow_i2t_avg_R1": round(0.5 * (ret_s["i2t_R1"] + ret_s["t2i_R1"]), 4),
                "slow_i2t_auroc": round(ret_s["auroc"], 4),
                "slow_i2t_spearman": round(cal_s["spearman"], 4),
                "rerank_avg_R1": round(0.5 * (ret_rr["i2t_R1"] + ret_rr["t2i_R1"]), 4),
            })
        if model.cfg.w_gen_media > 0:
            S_t2i = model.slow_pmi_t2i(vp, vt, vm, n_mc=16, mask_ratio=1.0).cpu()
            ret_m = retrieval_metrics(S_t2i, prefix_m="i")
            cal_m = pmi_calibration_metrics(S_t2i, true_pmi)
            res.update({
                "slow_mar_avg_R1": round(0.5 * (ret_m["i2t_R1"] + ret_m["t2i_R1"]), 4),
                "slow_mar_auroc": round(ret_m["auroc"], 4),
                "slow_mar_spearman": round(cal_m["spearman"], 4),
            })
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="experiments/stage0_synthetic/results_0b.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 0b] Running on {device} | steps={args.steps} | batch={args.batch_size}", flush=True)

    world = SuffixWatermarkWorld(n_factors=6, n_values=6, n_patches=8, patch_dim=16, watermark_vocab=0, seed=42)
    val_b = world.sample(args.val_size, max_len=10, seed=1001)
    bank_b = world.sample(64, max_len=10, seed=1002)
    true_pmi = world.exact_pmi_matrix(val_b)
    oracle = retrieval_metrics(true_pmi, prefix_m="i")
    print(
        f"[Oracle] i2t_R1={oracle['i2t_R1']:.4f} t2i_R1={oracle['t2i_R1']:.4f} "
        f"avg_R1={0.5*(oracle['i2t_R1']+oracle['t2i_R1']):.4f} AUROC={oracle['auroc']:.4f}",
        flush=True,
    )

    base = dict(
        patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=world.vocab_size, max_text_len=10,
        enc_dim=96, enc_depth=2, enc_heads=4, repr_dim=48,
        mar_dec_dim=96, mar_dec_depth=2, mar_dec_heads=4, flow_width=192, flow_depth=2,
        mar_n_mc=16, text_dec_depth=2, text_dec_heads=4,
        cond_drop=0.2, media_mask_ratio_cm=(0.0, 0.25), mar_mask_b_min=0.75,
        text_label_smoothing=0.03,
    )

    arms = [
        ("InfoNCE_CLIP", None),
        ("MRePR_ClippedPMI_mean_K7", MRePRConfig(
            **base, text_mode="ar", k_neg=7, pmi_norm="mean", repr_loss_type="clipped_mse", pmi_floor=-1.5,
            repr_cosine=False, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
        ("MRePR_SymKL_K7_dot", MRePRConfig(
            **base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="sym_kl", kl_temp=1.0,
            repr_cosine=False, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
        ("MRePR_SymKL_K7_cos", MRePRConfig(
            **base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="sym_kl", kl_temp=1.0,
            repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
        ("MRePR_SymKL_PPMI_K15_cos", MRePRConfig(
            **base, text_mode="ar", k_neg=15, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
            kl_temp=1.0, repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
        ("MRePR_Bidir_SymKL_AR+MAR_allmask", MRePRConfig(
            **base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
            kl_temp=1.0, repr_cosine=True, mar_pmi_all_masked=True,
            w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.3, w_i2i=0.05,
        )),
        ("MRePR_MAR_allmask_t2i_only", MRePRConfig(
            **base, text_mode="ar", k_neg=7, repr_loss_type="sym_kl", kl_temp=0.25,
            repr_cosine=True, mar_pmi_all_masked=True,
            w_gen_text=0.0, w_gen_media=1.0, w_i2t=0.0, w_t2i=1.0, w_i2i=0.05,
        )),
        ("MRePR_NegFree_VocabPMI_K0", MRePRConfig(
            **base, text_mode="ar", k_neg=0, repr_loss_type="vocab_pmi", pmi_floor=-2.0, kl_temp=1.0,
            repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
    ]

    suite_a = []
    for name, cfg in arms:
        torch.manual_seed(args.seed)
        model = ContrastiveBaseline(MRePRConfig(**base)) if cfg is None else MultimodalRePR(cfg)
        res = run_arm(name, world, model, val_b, bank_b, true_pmi, args.steps, args.batch_size, args.lr, device)
        suite_a.append(res)
        print(json.dumps(res), flush=True)

    # Suite B: Clean Suffix Watermark (watermark_vocab=2048, visual norm=2.0 — prefix-safe for AR!)
    print("\n[Suite B] Suffix Watermark Feature Suppression (vocab=2048, norm=2.0, eval clean)", flush=True)
    world_wm = SuffixWatermarkWorld(
        n_factors=6, n_values=6, n_patches=8, patch_dim=16, watermark_vocab=2048, wm_norm=2.0, seed=42
    )
    val_c = world_wm.sample(args.val_size, max_len=10, seed=2001, add_watermark=False)
    bank_c = world_wm.sample(64, max_len=10, seed=2002, add_watermark=False)
    true_pmi_c = world_wm.exact_pmi_matrix(val_c)
    wm_base = dict(base, vocab_size=world_wm.vocab_size)

    wm_arms = [
        ("WM_InfoNCE_CLIP", None),
        ("WM_MRePR_Bidir_SymKL_AR+MAR", MRePRConfig(
            **wm_base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
            kl_temp=1.0, repr_cosine=True, mar_pmi_all_masked=True,
            w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.3, w_i2i=0.05,
        )),
        ("WM_MRePR_NegFree_VocabPMI_K0", MRePRConfig(
            **wm_base, text_mode="ar", k_neg=0, repr_loss_type="vocab_pmi", pmi_floor=-2.0, kl_temp=1.0,
            repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )),
    ]

    suite_b = []
    for name, cfg in wm_arms:
        torch.manual_seed(args.seed)
        model = ContrastiveBaseline(MRePRConfig(**wm_base)) if cfg is None else MultimodalRePR(cfg)
        res = run_arm(
            name, world_wm, model, val_c, bank_c, true_pmi_c, args.steps, args.batch_size, args.lr, device,
            add_watermark=True,
        )
        suite_b.append(res)
        print(json.dumps(res), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"args": vars(args), "oracle": oracle, "suite_a": suite_a, "suite_b": suite_b}, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
