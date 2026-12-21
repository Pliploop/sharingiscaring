# Experiment Ledger — SharingIsCaring (Multimodal RePR)

Append-preserving record of all runs, sanity checks, configs, and quantitative outcomes.
Maturity tags: `Unverified` | `Preliminary` | `Verified` | `Superseded` | `Falsified`.

---

## Run S0-001 — Stage 0 Synthetic Multimodal PMI Sanity Check `[Preliminary — single seed, synthetic]`

- **Date:** 2026-12-21
- **SLURM Job / Host:** `40435515` (`gpushort`, `sbg5`, NVIDIA A100-PCIE-40GB)
- **Script:** `experiments/stage0_synthetic/run_sanity.py --steps 800 --batch-size 64 --val-size 128 --lr 1e-3 --seed 0`
- **Artifacts:** `experiments/stage0_synthetic/results.json`, `experiments/stage0_synthetic/slurm-40435515.log`
- **Unit Tests:** `pytest -v tests/` — 10/10 passed (includes stop-grad generator isolation, chunked AR/MDLM scoring, `bank_z` reranking, `RoPEViT` gather equivalence).
- **World:** Compositional world ($F=6$ factors $\times$ $C=6$ values, $N=8$ continuous patches $\times$ $P=16$ dims + 4 private background latents + $\sigma_x=0.20$ noise; captions mention 2–4 random attributes + 1–2 stopwords with $\varepsilon=0.05$ label noise). Analytical exact PMI oracle on `val=128`: `i2t_R1=0.6016`, `t2i_R1=0.5078`, `AUROC=0.9865`, `pos_mean=4.30`, `offdiag_mean=-6.17`.

### Suite A — Clean Compositional World (800 steps, batch 64, val 128)

| Arm | Sec | Fast i2t R@1 | Fast t2i R@1 | Fast AUROC | Fast PMI $R^2$ | Fast Spearman | Off-diag Spearman | Clean Probe | Slow I→T R@1 / Sp. | Rerank i2t R@1 | Slow T→I MAR AUROC / Sp. | Corr(T→I, I→T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Oracle (Exact PMI)* | — | *0.6016* | *0.5078* | *0.9865* | *1.0000* | *1.0000* | *1.0000* | — | — | — | — | — |
| `InfoNCE_CLIP` | 26.7 | **0.5625** | **0.5156** | **0.9781** | -2.5429 | 0.6763 | 0.6687 | **0.9980** | — | — | — | — |
| `MRePR_AR_K0_pos_only` | 41.4 | 0.2031 | 0.3047 | 0.8960 | -4.0346 | 0.2538 | 0.2396 | 0.9359 | 0.4805 / 0.7763 | 0.4219 | — | — |
| `MRePR_AR_K3_i2t` | 40.2 | 0.3828 | 0.4531 | 0.9743 | -0.4855 | 0.6770 | 0.6695 | 0.9746 | 0.5039 / 0.8033 | **0.4844** | — | — |
| `MRePR_AR_K7_i2t` | 41.4 | 0.3750 | 0.4609 | 0.9723 | **-0.3262** | 0.7152 | 0.7087 | 0.9883 | **0.5273** / 0.8081 | 0.4531 | — | — |
| `MRePR_MDLM_K7_i2t` | 52.4 | 0.3203 | 0.4609 | 0.9637 | -0.4526 | 0.6920 | 0.6850 | 0.9902 | 0.3945 / 0.7238 | **0.4844** | — | — |
| `MRePR_MAR_K7_t2i_only` | 88.0 | 0.0391 | 0.1016 | 0.7411 | -2.9681 | 0.2689 | 0.2617 | 0.8923 | — | — | **0.9260** / **0.5592** | — |
| `MRePR_Bidir_AR+MAR_K7` | 98.0 | 0.3828 | 0.4766 | 0.9689 | -0.4212 | **0.7446** | **0.7388** | 0.9899 | 0.5000 / **0.8150** | 0.4766 | 0.9033 / 0.4754 | 0.4744 |

### Suite B — Watermark Feature Suppression (train with `watermark_vocab=128` prepended at text pos 0 + added to all patches; eval clean)

| Arm | Fast i2t R@1 | Fast t2i R@1 | Fast AUROC | Off-diag Spearman | Clean Probe | Slow I→T R@1 / $R^2$ | Slow T→I MAR AUROC / Sp. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WM_InfoNCE_CLIP` | 0.4375 | 0.3828 | 0.9520 | 0.4678 | 0.9551 | — | — |
| `WM_MRePR_Bidir_AR+MAR_K7` | 0.2188 | 0.2266 | 0.9203 | 0.4227 | 0.8789 | 0.2773 / -3.6444 | **0.9308** / **0.6122** |

### Observations & Diagnostic Notes
- **Off-diagonal $K$ confirmed:** `K=0` positive-only fails fast retrieval (`0.2031` i2t R@1, `0.2396` off-diagonal Spearman) despite a strong slow generator (`0.7763` Spearman). Adding `K=3` or `K=7` jumps fast AUROC to `0.974` and off-diagonal Spearman to `0.7087` (`AR`) / `0.7388` (`Bidir`), beating `InfoNCE_CLIP` (`0.6687`) with zero InfoNCE.
- **Bidirectional gain confirmed:** `MRePR_Bidir_AR+MAR_K7` beat every unidirectional MRePR arm on fast t2i R@1 (`0.4766`, 94% of oracle `0.5078`), fast Spearman (`0.7446`), off-diagonal Spearman (`0.7388`), and slow I→T Spearman (`0.8150`).
- **Two clear actionable gaps observed:**
  1. `fast_i2t_R1` (`0.3828`) lags `fast_t2i_R1` (`0.4766`) and `InfoNCE_CLIP` (`0.5625`), consistent with unnormalized `pmi_norm="sum"` favoring longer 4-attribute captions over shorter 2-attribute captions in `i2t` ranking.
  2. `MRePR_MAR_K7_t2i_only` learns a strong MAR generator (`slow_t2i_mar_auroc=0.9260`), yet its fast head stalls (`0.7411` AUROC) because training regressed `pred_cm` against **one random patch `target_p`** (unrelated to the caption >50% of the time) rather than averaging over masked patches `~keep_b`.
- **Suite B confound flagged:** Prepending the watermark token at position 0 of every training caption shifted clean evaluation captions out-of-distribution for AR `G_T` (`slow_i2t_pmi_r2=-3.6444`). By contrast, MAR `G_I` was completely unaffected (`0.9308` AUROC, `0.6122` Spearman). A clean feature-suppression test should use a non-position-shifting watermark (e.g., visual watermark + unique-per-sample ID, or MDLM/suffix placement).

---

## Run S1-000 — MONET 224×224 Pipeline Readiness Smoke Check `[Verified — contract check]`

- **Date:** 2026-12-21
- **Script:** `scripts/check_monet_ready.py`
- **Verified:** Loaded `/gpfs/scratch/acw749/nclap/results/pliap_curated_20261219/image-heldout.pt` (2,048 pairs), offline `bert-base-uncased` (vocab 30,522), patchified `(4, 3, 224, 224) -> (4, 196, 768)`, ran clean forward + backward of `MultimodalRePR` (`gen_text=10.4805`, `gen_media=2.7723`, `total=13.5691`).
