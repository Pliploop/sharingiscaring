"""Stage 0c Realism Stress Test, K-Plateau Sweep, and VocabPMI Combos.

Removes the two biggest Stage 0 synthetic shortcuts:
  1. Spatial unregistration: patches are randomly permuted per image (MAR cannot cheat via fixed patch slots!).
  2. Boilerplate prefix + compositional attribute binding:
     - Every image has 2 distinct bound objects (color_A, shape_A) + (color_B, shape_B) and 2 scene attributes (bg, style).
     - Each object's color and shape live inside the SAME patch (visual binding), randomly placed among the 8 patches.
     - Every caption starts with 2 boilerplate prefix stopwords (killing naive position-0 VocabPMI!), followed by
       bound 2-token object clauses [color_A, shape_A], [color_B, shape_B], scene attributes, and filler stopwords.
  3. Evaluates:
     - Full-pool bidirectional retrieval (val=128: fast i2t/t2i/avg R@1, AUROC, slow I->T, reranked R@1)
     - Hard Compositional Binding Accuracy (binding_acc): true "(c_A s_A, c_B s_B)" vs swapped "(c_B s_A, c_A s_B)"
       (identical bag of words -> chance = 50% for pure bag-of-words!).
     - K-plateau sweep (K in {0, 1, 3, 7, 15, 31}) for:
       * ClippedPMI_mean alone
       * SymKL_PPMI_cos alone
       * VocabPMI + ClippedPMI_mean (K=0, 1, 3, 7, 15)
       * VocabPMI + SymKL_PPMI_cos (K=1, 3, 7, 15)
     - RePR Causal Incremental Cross-Modal (<R_I(A_I), R_T(t_<=k) - R_T(t_<k)>)
     - Bidirectional Unregistered AR + MAR (K=7)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.stage0_synthetic.run_sanity import ContrastiveBaseline
from src.models.mrepr import MRePRConfig, MultimodalRePR
from src.pmi import rerank_bank_z, retrieval_metrics


class RealisticBindingWorld:
    """Spatially unregistered, boilerplate-prefixed, compositional attribute-binding world."""

    def __init__(
        self,
        n_values: int = 6,
        n_patches: int = 8,
        patch_dim: int = 16,
        label_noise: float = 0.03,
        pixel_noise: float = 0.20,
        seed: int = 42,
    ):
        self.C = n_values
        self.N = n_patches
        self.P = patch_dim
        self.eps = label_noise
        self.pixel_noise = pixel_noise

        # Vocab layout:
        # 0=PAD, 1=BOS, 2=MASK
        # 3..8: color (6), 9..14: shape (6), 15..20: bg (6), 21..26: style (6)
        # 27..34: 8 stopwords (27="this", 28="photo", 29="and", 30..34 filler)
        self.pad_id, self.bos_id, self.mask_id = 0, 1, 2
        self.col_off = 3
        self.shp_off = self.col_off + self.C
        self.bg_off = self.shp_off + self.C
        self.sty_off = self.bg_off + self.C
        self.sw_off = self.sty_off + self.C
        self.n_sw = 8
        self.vocab_size = self.sw_off + self.n_sw  # 35

        g = torch.Generator().manual_seed(seed)
        half = self.P // 2
        # Color lives in first half of patch dims, shape in second half -> bound within the SAME patch!
        self.col_protos = F.normalize(torch.randn(self.C, half, generator=g), dim=-1) * 1.6
        self.shp_protos = F.normalize(torch.randn(self.C, half, generator=g), dim=-1) * 1.6
        self.bg_protos = F.normalize(torch.randn(self.C, self.P, generator=g), dim=-1) * 1.4
        self.sty_protos = F.normalize(torch.randn(self.C, self.P, generator=g), dim=-1) * 1.4
        # Tag markers distinguish object patches vs bg/style patches in continuous space
        self.role_emb = F.normalize(torch.randn(4, self.P, generator=g), dim=-1) * 0.5
        self.bg_noise_basis = F.normalize(torch.randn(4, self.P, generator=g), dim=-1) * 0.4

    def _noisy_val(self, val: int, g: torch.Generator | None) -> int:
        if float(torch.rand((1,), generator=g).item()) < self.eps:
            return (val + int(torch.randint(1, self.C, (1,), generator=g).item())) % self.C
        return val

    def sample(self, n: int, max_len: int = 12, seed: int | None = None, clean_bind_eval: bool = False):
        g = None if seed is None else torch.Generator().manual_seed(seed)
        # Sample 2 distinct objects (cA != cB, sA != sB) + 2 scene attributes (bg, style)
        cA = torch.randint(0, self.C, (n,), generator=g)
        cB = (cA + torch.randint(1, self.C, (n,), generator=g)) % self.C
        sA = torch.randint(0, self.C, (n,), generator=g)
        sB = (sA + torch.randint(1, self.C, (n,), generator=g)) % self.C
        bg = torch.randint(0, self.C, (n,), generator=g)
        sty = torch.randint(0, self.C, (n,), generator=g)

        # Build 8 patches per image:
        # 2 copies of obj A, 2 copies of obj B, 2 scene patches (bg, sty), 2 background-mixed context patches
        patches = torch.randn((n, self.N, self.P), generator=g) * self.pixel_noise
        priv = torch.randn((n, 4), generator=g) @ self.bg_noise_basis
        patches = patches + priv[:, None, :]

        objA = torch.cat([self.col_protos[cA], self.shp_protos[sA]], dim=-1) + self.role_emb[0]
        objB = torch.cat([self.col_protos[cB], self.shp_protos[sB]], dim=-1) + self.role_emb[0]
        p_bg = self.bg_protos[bg] + self.role_emb[1]
        p_sty = self.sty_protos[sty] + self.role_emb[2]
        p_ctx = 0.5 * (p_bg + p_sty) + self.role_emb[3]

        patches[:, 0] += objA
        patches[:, 1] += objA
        patches[:, 2] += objB
        patches[:, 3] += objB
        patches[:, 4] += p_bg
        patches[:, 5] += p_sty
        patches[:, 6] += p_ctx
        patches[:, 7] += p_ctx

        # SPATIAL UNREGISTRATION: randomly permute all 8 patch positions independently per image!
        for i in range(n):
            perm = torch.randperm(self.N, generator=g)
            patches[i] = patches[i, perm]

        # Captions: ALWAYS start with 2 boilerplate prefix tokens [sw_0, sw_1] ("this photo")!
        text_ids = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        text_mask = torch.zeros((n, max_len), dtype=torch.bool)
        swapped_ids = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        swapped_mask = torch.zeros((n, max_len), dtype=torch.bool)

        for i in range(n):
            ca, sa = int(cA[i]), int(sA[i])
            cb, sb = int(cB[i]), int(sB[i])
            bgi, styi = int(bg[i]), int(sty[i])
            if not clean_bind_eval:
                ca, sa = self._noisy_val(ca, g), self._noisy_val(sa, g)
                cb, sb = self._noisy_val(cb, g), self._noisy_val(sb, g)
                bgi, styi = self._noisy_val(bgi, g), self._noisy_val(styi, g)

            # Randomize which object is mentioned first
            if float(torch.rand((1,), generator=g).item()) < 0.5:
                ca, sa, cb, sb = cb, sb, ca, sa

            if clean_bind_eval:
                # Exact minimal pair for Winoground/SugarCrepe binding evaluation!
                toks = [
                    self.sw_off + 0, self.sw_off + 1,
                    self.col_off + ca, self.shp_off + sa,
                    self.sw_off + 2,
                    self.col_off + cb, self.shp_off + sb,
                    self.bg_off + bgi, self.sty_off + styi,
                ]
                swap_toks = [
                    self.sw_off + 0, self.sw_off + 1,
                    self.col_off + cb, self.shp_off + sa,  # SWAPPED COLOR!
                    self.sw_off + 2,
                    self.col_off + ca, self.shp_off + sb,  # SWAPPED COLOR!
                    self.bg_off + bgi, self.sty_off + styi,
                ]
            else:
                # Variable-length natural-style captions: boilerplate + both objects (80%) or 1 object (20%) + 1-2 scene attrs
                toks = [self.sw_off + 0, self.sw_off + 1]
                toks += [self.col_off + ca, self.shp_off + sa]
                if float(torch.rand((1,), generator=g).item()) < 0.85:
                    toks += [self.sw_off + 2, self.col_off + cb, self.shp_off + sb]
                # Optional filler stopword + 1 or 2 scene attributes
                if float(torch.rand((1,), generator=g).item()) < 0.5:
                    toks.append(self.sw_off + int(torch.randint(3, self.n_sw, (1,), generator=g).item()))
                scene = [self.bg_off + bgi, self.sty_off + styi]
                n_sc = int(torch.randint(1, 3, (1,), generator=g).item())
                sc_perm = torch.randperm(2, generator=g)[:n_sc].tolist()
                for idx in sc_perm:
                    toks.append(scene[idx])
                swap_toks = toks

            toks = toks[:max_len]
            swap_toks = swap_toks[:max_len]
            for pos, tid in enumerate(toks):
                text_ids[i, pos] = tid
                text_mask[i, pos] = True
            for pos, tid in enumerate(swap_toks):
                swapped_ids[i, pos] = tid
                swapped_mask[i, pos] = True

        return {
            "patches": patches,
            "text_ids": text_ids,
            "text_mask": text_mask,
            "swapped_ids": swapped_ids,
            "swapped_mask": swapped_mask,
        }


@torch.no_grad()
def eval_binding_accuracy(model: nn.Module, bind_batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, float]:
    """Winoground/SugarCrepe-style compositional swap accuracy (chance = 0.50)."""
    model.eval()
    p = bind_batch["patches"].to(device)
    t_true, m_true = bind_batch["text_ids"].to(device), bind_batch["text_mask"].to(device)
    t_swap, m_swap = bind_batch["swapped_ids"].to(device), bind_batch["swapped_mask"].to(device)

    # Fast dual-encoder pairwise comparison (diagonal of similarity matrix)
    s_true = model.fast_similarity(p, t_true, m_true).diag()
    s_swap = model.fast_similarity(p, t_swap, m_swap).diag()
    out = {"fast_bind_acc": round(float((s_true > s_swap).float().mean().item()), 4)}

    if isinstance(model, MultimodalRePR) and model.cfg.w_gen_text > 0:
        # Slow generator exact PMI pairwise comparison
        mem, val = model._encode_media_tokens(p, keep=None)
        idx = torch.arange(p.size(0), device=device)[:, None]
        g_true = model._estimate_i2t_pmi_pairs(mem, val, t_true, m_true, idx).squeeze(1)
        g_swap = model._estimate_i2t_pmi_pairs(mem, val, t_swap, m_swap, idx).squeeze(1)
        out["slow_i2t_bind_acc"] = round(float((g_true > g_swap).float().mean().item()), 4)
    return out


def run_arm(
    name: str,
    world: RealisticBindingWorld,
    model: nn.Module,
    val_b: dict[str, torch.Tensor],
    bank_b: dict[str, torch.Tensor],
    bind_b: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict:
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    t0 = time.time()
    warmup = max(1, steps // 10)

    for step in range(1, steps + 1):
        b = world.sample(batch_size, max_len=12)
        patches = b["patches"].to(device)
        text_ids = b["text_ids"].to(device)
        text_mask = b["text_mask"].to(device)

        opt.zero_grad(set_to_none=True)
        if isinstance(model, MultimodalRePR):
            out = model(patches, text_ids, text_mask, repr_weight_scale=min(1.0, step / warmup))
        else:
            out = model(patches, text_ids, text_mask)
        loss = out["total"]
        assert torch.isfinite(loss), f"Non-finite loss in {name} at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = time.time() - t0
    model.eval()

    vp, vt, vm = val_b["patches"].to(device), val_b["text_ids"].to(device), val_b["text_mask"].to(device)
    bp, bt, bm = bank_b["patches"].to(device), bank_b["text_ids"].to(device), bank_b["text_mask"].to(device)

    S_fast = model.fast_similarity(vp, vt, vm).cpu()
    ret = retrieval_metrics(S_fast, prefix_m="i")
    bind = eval_binding_accuracy(model, bind_b, device)

    res = {
        "arm": name,
        "sec": round(elapsed, 1),
        "fast_i2t_R1": round(ret["i2t_R1"], 4),
        "fast_t2i_R1": round(ret["t2i_R1"], 4),
        "fast_avg_R1": round(0.5 * (ret["i2t_R1"] + ret["t2i_R1"]), 4),
        "fast_auroc": round(ret["auroc"], 4),
        **bind,
    }

    if isinstance(model, MultimodalRePR):
        if model.cfg.w_gen_text > 0:
            S_slow = model.slow_pmi_i2t(vp, vt, vm).cpu()
            B_fast = model.fast_similarity(bp, bt, bm).cpu()
            B_slow = model.slow_pmi_i2t(bp, bt, bm).cpu()
            rs = retrieval_metrics(S_slow, prefix_m="i")
            S_rr = rerank_bank_z(S_fast, S_slow, k=15, alpha=0.5, bank_B=B_fast, bank_L=B_slow)
            rr = retrieval_metrics(S_rr, prefix_m="i")
            res.update({
                "slow_i2t_avg_R1": round(0.5 * (rs["i2t_R1"] + rs["t2i_R1"]), 4),
                "slow_i2t_auroc": round(rs["auroc"], 4),
                "rerank_avg_R1": round(0.5 * (rr["i2t_R1"] + rr["t2i_R1"]), 4),
            })
        if model.cfg.w_gen_media > 0:
            S_mar = model.slow_pmi_t2i(vp, vt, vm, n_mc=16, mask_ratio=0.75).cpu()
            rm = retrieval_metrics(S_mar, prefix_m="i")
            res.update({
                "slow_mar_avg_R1": round(0.5 * (rm["i2t_R1"] + rm["t2i_R1"]), 4),
                "slow_mar_auroc": round(rm["auroc"], 4),
            })
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="experiments/stage0_synthetic/results_0c.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 0c Realism + K-Sweep] device={device} | steps={args.steps} | batch={args.batch_size}", flush=True)

    world = RealisticBindingWorld(n_values=6, n_patches=8, patch_dim=16, seed=42)
    val_b = world.sample(args.val_size, max_len=12, seed=3001)
    bank_b = world.sample(64, max_len=12, seed=3002)
    bind_b = world.sample(256, max_len=12, seed=3003, clean_bind_eval=True)

    base = dict(
        patch_dim=16, num_patches=8, grid=None, vocab_size=world.vocab_size, max_text_len=12,
        enc_dim=96, enc_depth=2, enc_heads=4, repr_dim=48,
        mar_dec_dim=96, mar_dec_depth=2, mar_dec_heads=4, flow_width=192, flow_depth=2,
        mar_n_mc=16, text_dec_depth=2, text_dec_heads=4,
        cond_drop=0.2, media_mask_ratio_cm=(0.0, 0.25), mar_mask_b_min=0.75,
        text_label_smoothing=0.03,
    )

    arms = [("InfoNCE_CLIP", None)]

    # 1. K-sweep: ClippedPMI_mean alone
    for k in (1, 3, 7, 15, 31):
        arms.append((f"ClippedPMI_mean_K{k}", MRePRConfig(
            **base, text_mode="ar", k_neg=k, pmi_norm="mean", repr_loss_type="clipped_mse", pmi_floor=-1.5,
            repr_cosine=False, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )))

    # 2. K-sweep: SymKL_PPMI_cos alone
    for k in (1, 3, 7, 15, 31):
        arms.append((f"SymKL_PPMI_cos_K{k}", MRePRConfig(
            **base, text_mode="ar", k_neg=k, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
            kl_temp=1.0, repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
        )))

    # 3. Combo 1: KL-VocabPMI + ClippedPMI_mean (K=0, 1, 3, 7, 15)
    arms.append(("VocabPMI_only_K0", MRePRConfig(
        **base, text_mode="ar", k_neg=0, repr_loss_type="vocab_pmi", pmi_floor=-2.0, kl_temp=1.0,
        repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
    )))
    for k in (1, 3, 7, 15):
        arms.append((f"VocabPMI+ClippedPMI_K{k}", MRePRConfig(
            **base, text_mode="ar", k_neg=k, pmi_norm="mean", repr_loss_type="clipped_mse", pmi_floor=-1.5,
            kl_temp=1.0, repr_cosine=False, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_vocab_pmi=0.3, w_t2i=0.0, w_i2i=0.0,
        )))

    # 4. Combo 2: KL-VocabPMI + SymKL_PPMI_cos (K=1, 3, 7, 15)
    for k in (1, 3, 7, 15):
        arms.append((f"VocabPMI+SymKL_PPMI_K{k}", MRePRConfig(
            **base, text_mode="ar", k_neg=k, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
            kl_temp=1.0, repr_cosine=True, w_gen_text=1.0, w_gen_media=0.0, w_i2t=1.0, w_vocab_pmi=0.3, w_t2i=0.0, w_i2i=0.0,
        )))

    # 5. RePR Causal Incremental Cross-Modal (<R_I(A_I), R_T(t_<=k) - R_T(t_<k)>)
    arms.append(("RePR_CausalInc_K7", MRePRConfig(
        **base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="clipped_mse", pmi_floor=-2.0,
        repr_cosine=False, causal_text_enc=True,
        w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.5, w_inc_i2t=1.0, w_t2i=0.0, w_i2i=0.0,
    )))

    # 6. Bidirectional Unregistered AR + MAR (K=7)
    arms.append(("Bidir_Unreg_AR+MAR_K7", MRePRConfig(
        **base, text_mode="ar", k_neg=7, pmi_norm="sum", repr_loss_type="sym_kl_ppmi", pmi_floor=-2.5,
        kl_temp=1.0, repr_cosine=True, mar_pmi_all_masked=True,
        w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_vocab_pmi=0.3, w_t2i=0.3, w_i2i=0.05,
    )))

    results = []
    for name, cfg in arms:
        torch.manual_seed(args.seed)
        model = ContrastiveBaseline(MRePRConfig(**base)) if cfg is None else MultimodalRePR(cfg)
        res = run_arm(name, world, model, val_b, bank_b, bind_b, args.steps, args.batch_size, args.lr, device)
        results.append(res)
        print(json.dumps(res), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nSaved Stage 0c results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
