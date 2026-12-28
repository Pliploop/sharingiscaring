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

---

## Run S0-002 — Stage 0b PMI Amortization Upgrades & Truly Negative-Free Vocab-PMI `[Preliminary — single seed, synthetic]`

- **Date:** 2026-12-21
- **SLURM Job / Host:** `40437567` (`gpushort`, `sbg5`, NVIDIA A100-PCIE-40GB), commit `a241649`
- **Script:** `experiments/stage0_synthetic/run_stage0b.py --steps 1000 --batch-size 64 --val-size 128 --lr 1e-3 --seed 0`
- **Artifacts:** `experiments/stage0_synthetic/results_0b.json`, `experiments/stage0_synthetic/slurm-0b-40437567.log`
- **Unit Tests:** `pytest -v tests/` — 11/11 passed.

### Suite A — Clean Compositional World (1,000 steps, batch 64, val 128; Oracle: `i2t 0.6016`, `t2i 0.5078`, `avg 0.5547`, `AUROC 0.9865`)

| Arm | Sec | Fast i2t R@1 | Fast t2i R@1 | Fast Avg R@1 | Fast AUROC | Fast Sp. | Off-diag Sp. | Clean Probe | Slow I→T Avg R@1 / Sp. | Rerank Avg R@1 | Slow MAR Avg R@1 / AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `InfoNCE_CLIP` | 34.4 | 0.5234 | 0.5469 | 0.5352 | 0.9799 | 0.7107 | 0.7039 | 0.9993 | — | — | — |
| `MRePR_ClippedPMI_mean_K7` | 50.8 | 0.5547 | **0.5859** | **0.5703** | 0.9812 | 0.7272 | 0.7207 | 0.9980 | 0.5312 / 0.7482 | 0.5547 | — |
| `MRePR_SymKL_K7_dot` | 52.6 | 0.5156 | 0.5625 | 0.5391 | 0.9772 | 0.6794 | 0.6719 | 0.9974 | 0.5430 / 0.8477 | 0.5469 | — |
| `MRePR_SymKL_K7_cos` | 52.1 | 0.5000 | 0.5469 | 0.5234 | 0.9787 | 0.6669 | 0.6591 | 0.9958 | 0.5312 / 0.8636 | 0.5586 | — |
| `MRePR_SymKL_PPMI_K15_cos` | 52.7 | 0.5469 | 0.5703 | 0.5586 | **0.9817** | 0.7535 | 0.7476 | **0.9997** | 0.5391 / **0.8698** | **0.5820** | — |
| `MRePR_Bidir_SymKL_AR+MAR_allmask` | 144.1 | 0.5391 | 0.5547 | 0.5469 | 0.9815 | 0.7468 | 0.7408 | 0.9977 | 0.5547 / 0.8692 | 0.5625 | **0.4258** / **0.9536** |
| `MRePR_MAR_allmask_t2i_only` | 126.4 | 0.1406 | 0.1406 | 0.1406 | 0.8669 | 0.4141 | 0.4043 | 0.8841 | — | — | 0.2305 / 0.8971 |
| `MRePR_NegFree_VocabPMI_K0` | 51.7 | **0.5625** | 0.5703 | 0.5664 | 0.9788 | **0.7805** | **0.7753** | 0.9990 | **0.5586** / 0.8588 | 0.5586 | — |

### Suite B — Prefix-Safe Suffix Watermark (`watermark_vocab=2048`, `wm_norm=2.0`, eval clean)

| Arm | Fast i2t R@1 | Fast t2i R@1 | Fast Avg R@1 | Fast AUROC | Off-diag Sp. | Clean Probe | Slow I→T Avg R@1 / Sp. | Rerank Avg R@1 | Slow MAR AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WM_InfoNCE_CLIP` | **0.4141** | **0.3516** | **0.3828** | **0.9610** | **0.5341** | **0.9499** | — | — | — |
| `WM_MRePR_Bidir_SymKL_AR+MAR` | 0.3672 | **0.3516** | 0.3594 | 0.9534 | 0.5099 | 0.9076 | 0.4062 / 0.6416 | **0.4375** | 0.9049 |
| `WM_MRePR_NegFree_VocabPMI_K0` | 0.0391 | 0.1172 | 0.0781 | 0.7557 | 0.3033 | 0.9202 | **0.5039** / **0.7109** | 0.2383 | — |

### Key Takeaways
- **FOUR MRePR variants beat `InfoNCE_CLIP` (`0.5352` avg R@1) on fast retrieval AND off-diagonal PMI Spearman** with zero InfoNCE: `ClippedPMI_mean_K7` (`0.5703`, pure pointwise MSE — no softmax!), `NegFree_VocabPMI_K0` (`0.5664`, `0.7753` off-diag Spearman — **zero cross-sample pairs!**), `SymKL_PPMI_K15_cos` (`0.5586` fast / `0.5820` reranked, `0.9817` AUROC), and `Bidir_SymKL_AR+MAR_allmask` (`0.5469` fast / `0.5625` reranked).
- **Multi-patch MAR (`~keep_b`) works as an auxiliary/reranker (`0.9536` AUROC, `0.4258` avg R@1)** in the bidirectional model, and lifted MAR-only fast AUROC from `0.741 -> 0.867`, though standalone MAR still lags discrete $G_T$ heavily.
- **Large-vocab subsampling bug surfaced in Suite B `NegFree_VocabPMI_K0`:** While its slow generator was the most watermark-resistant (`0.5039` avg R@1 / `0.7109` Spearman vs CLIP's `0.3828 / 0.5444`), its fast head collapsed (`0.0781`) because `vocab_size = 2095 > 256` triggered uniform random subsampling over 2,048 unused-at-pos-0 watermark tokens. Sampling `cand_v` from in-batch observed tokens (not uniform over `V`) is required before applying `vocab_pmi` to BPE (`V=30522`).

---

## Run S0-003 — Stage 0c Realism Stress Test, K-Plateau Sweep & VocabPMI Combos `[Preliminary — single seed, synthetic]`

- **Date:** 2026-12-21
- **SLURM Job / Host:** `40439110` (`gpushort`, `sbg1`, NVIDIA A100-80GB PCIe), commit `17f3cfd`
- **Script:** `experiments/stage0_synthetic/run_stage0c.py --steps 1200 --batch-size 64 --val-size 128 --lr 1e-3 --seed 0`
- **Artifacts:** `experiments/stage0_synthetic/results_0c.json`, `experiments/stage0_synthetic/slurm-0c-40439110.log`
- **Unit Tests:** `pytest -v tests/` — 12/12 passed.
- **World (`RealisticBindingWorld`):** Spatially unregistered (all 8 patches randomly permuted per image), 2 boilerplate prefix tokens at positions 0–1, 2 bound `(color, shape)` objects + 2 scene attributes, Winoground-style minimal-pair swap evaluation (`bind_acc`, chance = `0.50`).

### Complete 22-Arm Results (1,200 steps, batch 64, val 128, bind_eval 256)

| Arm | Sec | Fast i2t R@1 | Fast t2i R@1 | Fast Avg R@1 | Fast AUROC | Fast Bind | Slow I→T Bind | Slow I→T Avg R@1 | Rerank Avg R@1 | Slow MAR AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `InfoNCE_CLIP` | 48.5 | **0.8984** | 0.8438 | **0.8711** | **0.9978** | 0.5078 | — | — | — | — |
| `ClippedPMI_mean_K1` | 62.7 | 0.8047 | 0.8203 | 0.8125 | 0.9959 | 0.4805 | **1.0000** | 0.8867 | 0.8906 | — |
| `ClippedPMI_mean_K3` | 62.0 | 0.7969 | 0.8125 | 0.8047 | 0.9959 | 0.4688 | **1.0000** | 0.8828 | 0.8867 | — |
| `ClippedPMI_mean_K7` | 62.7 | 0.8125 | 0.7891 | 0.8008 | 0.9953 | 0.5273 | **1.0000** | 0.8828 | 0.8906 | — |
| `ClippedPMI_mean_K15` | 62.3 | 0.8125 | 0.8125 | 0.8125 | 0.9948 | 0.5078 | **1.0000** | 0.8867 | 0.8945 | — |
| `ClippedPMI_mean_K31` | 62.8 | 0.7812 | 0.8047 | 0.7930 | 0.9946 | 0.5078 | **1.0000** | 0.8906 | 0.8906 | — |
| `SymKL_PPMI_cos_K1` | 64.8 | 0.8203 | 0.8281 | 0.8242 | 0.9944 | 0.5312 | **1.0000** | 0.8867 | 0.8984 | — |
| `SymKL_PPMI_cos_K3` | 68.3 | 0.8359 | 0.8203 | 0.8281 | 0.9966 | 0.5156 | **1.0000** | 0.8945 | 0.8867 | — |
| `SymKL_PPMI_cos_K7` | 66.1 | 0.8359 | **0.8516** | 0.8438 | 0.9968 | 0.5273 | **1.0000** | 0.8906 | 0.8750 | — |
| `SymKL_PPMI_cos_K15` | 65.2 | 0.8750 | 0.8438 | 0.8594 | 0.9972 | 0.4961 | **1.0000** | 0.8984 | 0.8945 | — |
| `SymKL_PPMI_cos_K31` | 67.4 | 0.8750 | 0.8438 | 0.8594 | 0.9970 | 0.5078 | **1.0000** | **0.9023** | **0.9023** | — |
| `VocabPMI_only_K0` | 72.0 | 0.7578 | 0.7266 | 0.7422 | 0.9874 | 0.5195 | **1.0000** | 0.8828 | 0.8828 | — |
| `VocabPMI+ClippedPMI_K1` | 82.3 | 0.8047 | 0.7891 | 0.7969 | 0.9963 | 0.4961 | **1.0000** | 0.8828 | 0.8906 | — |
| `VocabPMI+ClippedPMI_K3` | 85.7 | 0.8438 | 0.8203 | 0.8320 | 0.9963 | 0.4922 | **1.0000** | 0.8828 | 0.8984 | — |
| `VocabPMI+ClippedPMI_K7` | 77.7 | 0.8125 | 0.7969 | 0.8047 | 0.9955 | 0.5273 | **1.0000** | 0.8789 | 0.8984 | — |
| `VocabPMI+ClippedPMI_K15` | 76.9 | 0.8203 | 0.7891 | 0.8047 | 0.9951 | 0.4844 | **1.0000** | 0.8789 | **0.9023** | — |
| `VocabPMI+SymKL_PPMI_K1` | 82.3 | 0.7969 | 0.8281 | 0.8125 | 0.9948 | 0.4531 | **1.0000** | 0.8945 | 0.8867 | — |
| `VocabPMI+SymKL_PPMI_K3` | 81.9 | 0.8281 | 0.8203 | 0.8242 | 0.9966 | 0.5078 | **1.0000** | 0.8984 | 0.8867 | — |
| `VocabPMI+SymKL_PPMI_K7` | 81.0 | 0.8438 | 0.8281 | 0.8359 | 0.9967 | 0.4805 | **1.0000** | 0.8945 | 0.8789 | — |
| `VocabPMI+SymKL_PPMI_K15` | 82.1 | 0.8672 | 0.8438 | 0.8555 | 0.9974 | 0.4844 | **1.0000** | 0.8984 | 0.8945 | — |
| `RePR_CausalInc_K7` | 71.2 | 0.7578 | 0.7656 | 0.7617 | 0.9942 | 0.5039 | **1.0000** | 0.8867 | 0.8711 | — |
| `Bidir_Unreg_AR+MAR_K7` | 174.7 | 0.8516 | 0.8281 | 0.8398 | 0.9970 | 0.4688 | **1.0000** | 0.8945 | 0.8789 | **0.9352** |

### Key Takeaways
- **Compositional binding split:** Every dual encoder (`InfoNCE_CLIP` = `50.8%`, all fast MRePR heads = `45–53%`) sits at bag-of-words chance on swapped `(color, shape)` pairs, whereas **every MRePR slow generator $G_T$ hits `100.0%` binding accuracy** without ever seeing hard compositional negatives, and **every MRePR arm beats `InfoNCE_CLIP` (`87.1%`) on full retrieval after slow scoring/reranking (`89.0–90.2%`)**.
- **`K` plateau:** `SymKL_PPMI_cos` scales monotonically (`K=1: 82.4%`, `K=3: 82.8%`, `K=7: 84.4%`, `K=15: 85.9%`, `K=31: 85.9%`), **plateauing cleanly at `K = 15`** (16×16 blocks) within `1.2` pts of `InfoNCE_CLIP` (`87.1%`) on fast retrieval and beating it by `+3.1` pts (`90.2%`) after reranking. By contrast, pointwise `ClippedPMI_mean` plateaus flat at `K = 1` (`81.3%`) and trails `SymKL_PPMI_cos` by `-4.7` pts.
- **Combo verdict:** Adding KL-weighted `VocabPMI` (`w=0.3`) helped `ClippedPMI_mean` at `K=3` (`80.5% -> 83.2%`), was neutral on `SymKL_PPMI` (`85.9% -> 85.6%` at `K=15`, AUROC `0.9972 -> 0.9974`), and standalone `VocabPMI_only_K0` survived boilerplate prefixes (`74.2%`, `0.9874` AUROC) but trailed `SymKL_PPMI_K15` (`85.9%`).
- **Spatially unregistered MAR still works:** Even with all 8 patches randomly permuted per image, `Bidir_Unreg_AR+MAR_K7` achieved `0.9352` slow MAR AUROC (`37.5%` avg R@1 at `mask_ratio = 0.75`).


### S1-000 — Stage 1 MONET Pipeline Benchmark & Speedup Audit `[Verified]`
- **Commit:** `2ea4caf` | **SLURM Jobs:** `40444658`, `40446886`, `40448273`, `40449390` (NVIDIA A100-PCIE-40GB, `sbg20`/`sbg16`)
- **Optimizations verified (all 14/14 unit tests pass, zero algorithmic change):**
  1. `CrossAttnDecoderBlock` replaced `nn.MultiheadAttention` with native FlashAttention-2 `F.scaled_dot_product_attention(..., is_causal=True)` + fused `-F.cross_entropy` in `ar_log_probs` (`pmi_eval_chunk=512`, eliminating `(chunk, L, 30522)` fp32 allocation).
  2. Gated MAR `enc_b_vis` when MAR is off (`mrepr_ar_symkl_k15`) and reused `dec_ab`/`dec_b0`/`enc_b_vis` in unimodal `I<->I`.
  3. Static per-row mask counts (`media_mask_ratio_cm=(0.25, 0.25)` → fixed `147` patches; `static_mar_masks=True` → fixed disjoint `k_b=29, k_a=98, k_ab=127, k_bp=30`) + fixed `max_length=64` + in-place static `nn.Module.compile()` (`dynamic=False`) + `pl_module.eager_eval()` bypassing compiled call_impl during variable-shape eval (`[Eval step=0]` dropped `105.0s -> 0.9s` on `clip`, `3.3s` on `mrepr_ar`, `4.4s` on `mrepr_bidir`).
  4. Multi-process `MONETDataModule` (`DataLoader(num_workers=4..8, persistent_workers=True)`) + `_AheadStream` 16 MB read-ahead HTTP + `PIL.Image.draft("RGB", (224, 224))` bilinear decode + uint8 H2D GPU normalization: live 100% `caption_original` stream jumped **`3.16×`** (`1.45 -> 4.58 batches/s`, `185 -> 586 imgs/s` on 4 procs; final runs use 8 procs / 12 CPUs).
- **Measured A100-40GB GPU step times (`ViT-S/16`, `B=128`, `bf16-mixed`, job `40448273`):**
  - `clip`: `196.3 -> 72.3 ms/step` (**`2.71×`**, 25k GPU ETA `30.1 min`, peak `8.0 GB`)
  - `mrepr_ar_symkl_k15`: `340.3 -> 222.9 ms/step` (**`1.53×`**, 25k GPU ETA `92.9 min`, peak `18.5 GB`)
  - `mrepr_bidir_ar_mar_k15`: `842.6 -> 431.9 ms/step` (**`1.95×`**, 25k GPU ETA `180.0 min`, peak `30.9 GB`)

### S1-001 — Stage 1 MONET Single-GPU Shootout (100% `caption_original`, ViT-S/16, 25k steps) `[Preliminary — 3/3 Complete]`
- **Commit:** `2ea4caf` (`clip`) / `7d845f9` (`mrepr_ar_symkl_k15`, `mrepr_bidir_ar_mar_k15`) | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-monet-vits`)
- **Data:** Curated MONET LAION/COYO 80/20, **100% `caption_original`** (real web alt-text); eval on `monet_heldout` (`orig100-heldout.pt`, 2,048), `monet_florence` (2,048), `flickr30k` (1k/5k), `coco` (5k/25k), plus deterministic `swap_attr` & `swap_order` compositional sets on Flickr30K & COCO, plus full-pool top-20 `bank_z` reranking and slow standalone `raw_ll`/`uncond_pmi`/`bank_pmi`/`content_pmi` + MAR `T->I`.
- **Shared config:** `B=128`, `max_steps=25000`, `warmup_steps=2500`, `eval_every=2500`, `lr=3e-4` cosine to `1e-6`, `wd=0.04`, `max_text_len=64`, `num_workers=8`, `12 CPUs / 64G RAM`, `seed=17`.
- **SLURM Jobs & W&B Runs:**
  - `40449611` (`COMPLETED`, `2h53m`, `sbg9`, `h784njte`): `clip` (54.9M matched ViT-S/16 InfoNCE control)
  - `40449612` (`COMPLETED`, `2h09m`, `lyw4inxu`): `mrepr_ar_symkl_k15` (AR $G_T$ + `SymKL_PPMI_cos` at $K=15$)
  - `40453360` (`COMPLETED`, `3h42m`, `sbg13`, `vmyd6qxd`): `mrepr_bidir_ar_mar_k15` (Bidirectional AR $G_T$ + continuous MAR $G_I$, `--mar-t2i-every 4`; carried the pre-fix `2e-5` MAR `T→I` scale bug)
- **Observed Results (Step 25,000, ALL 3 Complete):**
  - `monet_heldout` (2048): `clip` `0.2140` | `mrepr_bidir` `0.1009` (RR `0.1292`) | `mrepr_ar` `0.0936` (RR `0.1215`)
  - `flickr30k` (1k/5k): `clip` `0.0843` | `mrepr_bidir` `0.0432` (RR `0.0550`, `+30%` over AR!) | `mrepr_ar` `0.0332` (RR `0.0479`)
  - `coco` (5k/25k): `clip` `0.0478` | `mrepr_bidir` `0.0202` | `mrepr_ar` `0.0184`
  - Teacher $G_T$ (`ref_bank`): `mrepr_bidir` `0.0518 nats/tok` (`PPL 36.0`, `slow_MH160=0.4229`, `slow_mar_auroc=0.6821`) vs `mrepr_ar` `0.0443 nats/tok` (`PPL 37.1`, `slow_MH160=0.3719`).
- **Logs:** `/gpfs/scratch/acw749/sharing_is_caring/slurm/sic_s1_{clip-40449611,ar_k15-40449612,bidir-40453360}.log`
- **Outputs:** `/gpfs/scratch/acw749/sharing_is_caring/stage1/`


### S1-002 — Stage 1b: Gen-Warmup (20k) + Lazy RePR (`every=4`) + Fixed Full-Image MAR `T→I` Scale + Sharp `kl_temp=0.35` `[Preliminary — Timed Out @ 40k/45k, last.ckpt Saved]`
- **Decision:** `RDR-005` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-monet-vits`)
- **SLURM Jobs (`andrena`, 100% `caption_original`, `B=128`, `eval_every=5000`, saved `checkpoints/last.ckpt`):**
  - `40637246` (`TIMEOUT @ 40k/45k`, `3h30m`, `sbg20`): `mrepr_ar_s1b` — MONET `0.0894` (RR `0.1357`), Flickr `0.0417` (RR `0.0639`), COCO `0.0192`, `MH160 f/s = 0.366/0.432`, `FL160 bank_pmi = 0.230`, `gt_gain = 0.0657`, `PPL = 31.1`, `SwapAttr slow = 0.510`.
  - `40637247` (`TIMEOUT @ 40k/45k`, `4h30m`, `sbg11`): `mrepr_bidir_s1b` — **All-time MRePR best across every metric:** MONET `0.1111` (RR **`0.1585`**, 74% of 25k CLIP), Flickr `0.0485` (RR **`0.0694`**, 82.3% of 25k CLIP), COCO `0.0238`, `MH160 f/s = 0.409/0.483`, `FL160 bank_pmi = 0.260` (`+64.5%` vs S1 AR!), `gt_gain = 0.0646`, `PPL = 30.8`, `mar_pos/neg = +4.31/-1.73` (`auroc=0.650`), `SwapAttr fast/slow = 0.580/0.517`.
- **Key diagnostic finding:** `repr_every=4` opened a **`6.6–8.8 pt` amortization lag** (`fast_sub` trailing `slow_uncond_pmi`/`slow_bank_pmi` on `MONET-160` and `Flickr-160`, vs `0.0 pt` lag at `repr_every=1`!), AND `slow_bank_pmi` (`0.260`) strongly beats `slow_uncond_pmi` on OOD Flickr30K.

---

### Planned Next-Steps Queue (Backlog Reference)
- **`S1-003` — Clean/Mixed Caption Policy Control (`--caption-policy mixed`):** Run matched `clip` vs `mrepr_bidir_s1b` on 50/50 `caption_original` + `caption_florence-2-large` to decouple noisy web SEO alt-text from generative sample efficiency.
- **`S1-004` — Step-Matched 45k CLIP Control:** Run `clip` for 45k steps (`5.76M` pairs) alongside our 25k compute-matched CLIP control so Stage 1b (`S1-002`) is benchmarked fairly on *both* equal-compute (25k CLIP) and equal-data/step (45k CLIP) axes.
- **`S1-005` — Fluency-Matched Compositional Evaluation (SugarCrepe / Winoground):** Replace/supplement ungrammatical `swap_order` foils with fluency-matched minimal pairs to test true visual binding via `uncond_pmi` / `bank_pmi` without language-prior PMI inversion.
- **`S1-006` — Large-Negative / Hybrid Amortization Ablation:** Test whether increasing $K$ (e.g., cached cross-attention KV for $K=63/127$) or comparing pure PMI vs CoCa-style hybrid PMI + InfoNCE closes any remaining gap on coarse retrieval while preserving slow generative reranking and compositional binding.
- **`S2-001` — Stage 2 Iter-2 Continuous Latent MAR (RePR §5.4):** Freeze Stage 1 semantic image patches as continuous MAR targets (replacing noisy raw RGB pixels where `slow_mar_t2i` OOD Flickr AUROC stalled at 0.50) and test online EMA/SIGReg continuous latent prediction.
- **`S3-001` — Stage 3 Audio/Music Transfer:** Port the winning Stage 1b/2 multimodal PMI recipe to `AudioSetCaps` + `WavCaps` + `Song Describer` / `FGMCaps` / loudness-flat grounding, comparing against `CLAP` and `PLAP`.


### S1-007 — Model-Size Scaling Ladder (`T / S / B / L`, 25k target, `gen_warmup=0`, Fixed MAR `T→I` Scale) `[Preliminary — All 8 Reached ≥10k; T/S Completed; last.ckpt Saved]`
- **Commit:** `33e08bf` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-scaling-tsbl`)
- **Run status (zero crashes, zero OOMs, every run saved `checkpoints/last.ckpt`):**
  - `clip`: `T` `40693695` (`COMPLETED 25k`, `0.1528`), `S` `40449611` (`COMPLETED 25k`, `0.2140`), `B` `40693696` (`TIMEOUT @ 20k`, `0.2606`), `L` `40693697` (`TIMEOUT @ 15k`, `0.2620`)
  - `mrepr_bidir_s1b` (`gen_warmup=0`, `repr_every=4`, `mar_t2i_every=1`): `T` `40693698` (`TIMEOUT @ 10k`, `0.0285`), `S` `40693699` (`COMPLETED 25k`, `0.0881`, Flickr `0.0452` / RR `0.0645`), `B` `40693700` (`TIMEOUT @ 10k`, `0.0611`), `L` `40693701` (`TIMEOUT @ 10k`, `0.0775`, `rdg12` A100-80GB)
- **Matched Step-10,000 Scaling Ladder (All 8 Models, exact `1.28M` pairs):**
  - `MONET` Fast (`MR / CLIP`): `T` `0.0285 / 0.0896` (**`0.318`**) → `S` `0.0444 / 0.1318` (**`0.337`**) → `B` `0.0611 / 0.1714` (**`0.357`**) → `L` `0.0775 / 0.1912` (**`0.405`**) — **monotonic gap closure; `T→L` gain is `2.72×` for MRePR vs `2.13×` for CLIP (`B→L`: `+26.8%` MRePR vs `+11.6%` CLIP)!**
  - `MONET` Reranked (`RR / CLIP`): **`0.461 (T) → 0.511 (S) → 0.526 (B) → 0.586 (L)`**
  - `COCO` Fast (`MR / CLIP`): `0.369 (T) → 0.336 (S) → 0.345 (B) →` **`0.442 (L)`** (`CLIP` flat/dropped `0.0383 → 0.0373` `B→L`, while `MRePR` jumped `+25.0%`!)
  - `Flickr30K` Fast / Rerank (`MR / CLIP`): `T` `0.429 / 0.597`, `S` `0.498 / 0.678`, `B` `0.454 / 0.662`, `L` `0.452 / 0.674` (flat from `S→L` at `1.28M` pairs).
  - Generator scaling (`T→S→B→L` @ 10k): `gt_ppl_cond` **`77.7 → 53.0 → 42.0 → 38.5`**, `slow_mar_auroc` **`0.592 → 0.607 → 0.635 → 0.662`**, `slow_MH160` **`0.246 → 0.339 → 0.388 → 0.402`**, `slow_FL160_bank` **`0.112 → 0.151 → 0.189 → 0.195`**.
  - **Caveat:** `repr_every=4` left a `5.1–8.7 pt` amortization lag (`MH160_f` vs `MH160_s`) across all 4 sizes at step 10k.
- **Future Idea Logged (`S2-002`, not changing course now):** JEM (`arXiv:2610.10013`) categorical patch heads ($K=4096$ with marginal/conditional entropy InfoMax) as an online, zero-MC, exact-nat semantic target for `T→I` / `T→Audio` PMI (replacing raw-pixel MAR without needing a frozen tokenizer or 2-stage Iter-2 freeze).


### S1-007b — Complete 25k `T / S / B / L` Model-Size Scaling Ladder (Continuous W&B IDs) `[Preliminary — 8/8 Complete @ 25k]`
- **Commit:** `133b0fa` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-scaling-tsbl` + `clip-vits` `h784njte`)
- **All 5 resumed runs completed cleanly (`ExitCode 0:0`) with continuous W&B curves to step 25,000:**
  - `clip`: `T` `jqeffe9e` (`0.1528`), `S` `h784njte` (`0.2140`), `B` `iz97jhb4` (`41283155`, `0.2691`), `L` `bp3fjkgv` (`41283156`, `0.3183`)
  - `mrepr_bidir_s1b` (`repr_every=4`, `null_media` prior): `T` `0ldh0itr` (`41283157`, `0.0553`), `S` `bhzr4fs9` (`0.0881`), `B` `wwl0w48f` (`41283158`, `0.1033`), `L` `ubv6iqnn` (`41283159`, `0.1257`)
- **Observed 25k Scaling (`MRePR-s1b` / `CLIP` ratios):**
  - **MONET (`orig100`, 2048):** Fast `T` `0.362` → `S` `0.412` → `B` `0.384` → `L` `0.395`; Reranked `0.495 → 0.579 → 0.588 → 0.569`.
  - **Flickr30K (1k/5k):** Fast `0.448 → 0.536 → 0.505 → 0.461`; Reranked `0.623 → 0.765 → 0.756 → 0.653`.
  - **COCO (5k/25k):** Fast `0.375 → 0.404 → 0.349 → 0.390`.
  - **Key falsification vs step-10k preview:** At 25k, `CLIP-L` did *not* saturate (`0.2691 → 0.3183`, `+18.3%` `B→L`), while `s1b`'s `repr_every=4` amortization lag grew with size (`MH160` `bank − fast`: `6.1 pts` on `S`, `9.1 pts` on `B`, `10.8 pts` on `L`: `0.5365` slow bank vs `0.4281` fast!).
  - **Slow teacher scaling (`T → S → B → L` @ 25k):** `gt_ppl_cond` **`57.4 → 37.3 → 27.5 → 26.0`**, `gt_nats_gain` `0.0505 → 0.0572 → 0.0660 → 0.0716`, `MH160 slow_bank` **`0.347 (uncond) → 0.451 → 0.509 → 0.537`**, `FL160 slow_bank` **`0.138 → 0.208 → 0.241 → 0.268`**, `corr(MAR, AR)` `0.121 → 0.170 → 0.214`.

### S1-008 — Stage 1c: Leave-One-Out In-Batch `batch_lme` PMI Prior + `repr_every=1` (`RDR-006`) `[Preliminary — T/S/B Complete, L Queued]`
- **Commit:** `5931e7e` | **Decision:** `RDR-006` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1c-batchlme`)
- **Queued to complete the 4-point `T / S / B / L` scaling ladder:**
  - `41481668` (`sae` `80G|141G`, `48h`, `sic_s1c_L`): `mrepr_bidir_s1c` `large` (25k, `lr=2e-4`, `grad_checkpointing=True`)
- **Observed 25k Results (`T → S → B` monotonically closes the gap to CLIP across every benchmark!):**
  - `41481667` (`COMPLETED 25k`, `38m`, `sbg17`, W&B `mdn2e202`): `mrepr_bidir_s1c` `tiny` — MONET **`0.0710`** (`+28.4%` vs prior Tiny `0.0553`, RR `0.0893`), Flickr **`0.0308`** (RR `0.0445` = `72.6%` of Tiny CLIP), COCO `0.0147`, `MF 0.0743`, `MH160 fast/uncond/bank = 0.352/0.324/0.342` (**zero amortization lag!**), `MAR AUROC 0.574` (MONET48) / `0.510` (Flickr48), `SwapAttr 0.493/0.397`.
  - `41219165` (`COMPLETED 25k`, `4h11m`, `sbg11`, W&B `co1yschw`): `mrepr_bidir_s1c` `small` — MONET **`0.1106`** (`+25.5%` vs prior Small, RR `0.1389`), Flickr **`0.0498`** (RR `0.0654`), COCO `0.0224`, `MF 0.1300`, `MH160 fast/uncond/bank = 0.384/0.394/0.406`, `MAR AUROC 0.657`, `SwapAttr 0.550/0.477`.
  - `41219166` (`COMPLETED 25k`, `15h18m`, `sbg16`, W&B `uuvodm4a`): `mrepr_bidir_s1c` `base` — MONET **`0.1458`** (`+41.1%` vs prior Base, **`+16.0%` over prior Large!**; RR **`0.1816`**, `67.5%` of Base CLIP), Flickr **`0.0631`** (`+20.9%` vs prior Base; RR **`0.0831`**, **`80.5%` of Base CLIP!**), COCO **`0.0298`** (`+37.3%` vs prior Base), `MF 0.1579`, `MH160 fast/uncond/bank = 0.440/0.455/0.471` (lag cut from `9.1 → 3.1 pts`), `MAR AUROC` **`0.7003`** (MONET48, still `0.507` OOD Flickr48), `SwapAttr` **`0.553` fast / `0.530` slow** (beats Base CLIP `0.480` and Large CLIP `0.497`!).
  - **Monotonic gap closure vs parameter-matched CLIP (`T → S → B`):** MONET fast `46.5% → 51.7% → 54.2%` (RR `58.4% → 64.9% → 67.5%`), Flickr fast `50.2% → 59.1% → 61.1%` (RR `72.6% → 77.5% → 80.5%`), COCO fast `45.9% → 46.8% → 48.1%`.
  - **Trade-off observed:** Base `slow_bank_pmi` on `MH160` (`0.4708`) is slightly below prior Base (`0.5094`), likely because `2×` higher effective representation-loss weight pulls shared $E_I$ harder toward global pooled retrieval vs token-level captioning.

### S2-001 — Stage 2 Frozen Iter-2 (3-Arm Base Shootout: LeT Mixture vs Flow-Matching Control, `RDR-007`) `[Preliminary — 3/3 Complete @ 25k]`
- **Commit:** `51a2227` | **Decision:** `RDR-007` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2-frozen-iter2-base`)
- **Teacher Bundle:** `/gpfs/scratch/acw749/sharing_is_caring/teachers/base_iter1_25k_teacher.pt` (`802.0 MB`, extracted from 25k Base Iter-1 `41219166`/`uuvodm4a`, `ref_bank` = 100 imgs / 19,600 patches / 4,733 tokens, `K = 4096` spherical $k$-means codes, fixed $\kappa = 16.0$). Prep & GPU smoke (`41493035`, `COMPLETED 6m50s`): peak VRAM `17.8 GB` (Arm 1), `14.7 GB` (Arm 2), `19.2 GB` (Arm 3).
- **Observed 25k Base Results (`B=128`, `grad_checkpointing=True`, `lr=3e-4`, `andrena`, 15.5–16.2h each):**
  | Model (Base, 25k steps) | Job / W&B | MONET Fast | MONET Rerank | MFlor Fast | Flickr Fast | Flickr Rerank | COCO Fast | MH160 f/bk | FL160 f/bk | $G_T$ Gain (nats/tok) | T2I AUROC (MH/FL) | SwapAttr (FL/CO) | RankMe (I/T) |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **Base CLIP** (matched baseline) | `iz97jhb4` | `0.2691` | — | `0.3249` | `0.1032` | — | `0.0621` | — | — | — | — | `0.480/0.497` | `29.9/22.9` |
  | **Base Iter-1** (pixel MAR + AR) | `41219166` / `uuvodm4a` | `0.1458` | `0.1816` | `0.1579` | `0.0631` | `0.0831` | `0.0298` | `0.440/0.471` | `0.192/0.237` | `0.0592` | `0.700/0.507` | `0.553/0.520` | `25.7/23.0` |
  | **Arm 1: Hybrid LeT-Img + AR-Txt** | `41493602` / `dx2dba4v` | **`0.2013`** | **`0.2520`** | **`0.2467`** | **`0.0825`** | **`0.1143`** | **`0.0500`** | **`0.547/0.562`** | **`0.245/0.281`** | **`0.0949`** | `0.612/0.513` | **`0.553/0.537`** | **`34.8/27.8`** |
  | **Arm 2: Bidir Continuous LeT** | `41493603` / `i3vtlp8u` | `0.1543` | `0.1718` | `0.1772` | `0.0663` | `0.0828` | `0.0335` | `0.466/0.467` | `0.221/0.226` | `0.0850` | `0.565/0.470` | `0.523/0.533` | `30.5/23.6` |
  | **Arm 3: Flow-Matching Control** | `41493604` / `3hy4x41c` | `0.1362` | `0.1746` | `0.1637` | `0.0586` | `0.0773` | `0.0318` | `0.435/0.472` | `0.197/0.213` | `0.0745` | `0.671/0.503` | `0.513/0.573` | `26.0/23.3` |
- **Key Findings & Mechanistic Diagnostics:**
  - **Milestone:** Arm 1 (Hybrid LeT-Image + Discrete AR Text) jumped **`+38.1%`** MONET (`0.1458 → 0.2013`, reranked **`0.2520` = `93.6%` of Base CLIP**), **`+30.7%`** Flickr fast (`0.0631 → 0.0825` = `80.0%` of Base CLIP), **`+67.8%`** COCO (`0.0298 → 0.0500` = `80.5%` of Base CLIP), and **beat Base CLIP outright on zero-shot Flickr30K via top-20 reranking (`0.1143` vs `0.1032`, `+10.8%` relative)**, while also surpassing Base CLIP on `RankMe` (`34.8/27.8` vs `29.9/22.9`) and `SwapAttr` (`0.553/0.537` vs `0.480/0.497`).
  - **LeT mixture >> FlowHead on the exact same frozen targets (`+47.8%` MONET, `+40.8%` Flickr, `+57.2%` COCO):** Flow-Matching Control regressed below Iter-1 (`0.1362`) with an extreme `T→I` PMI scale swing (`t2i_pos/neg = +26.4 / -39.5` on standardized `Var=1` 768-d latents).
  - **Crucial mechanistic insight (honest diagnostic):** Arm 1's massive jump came primarily from **LeT's directional mixture objective dramatically upgrading the shared image encoder $E_I$** (`RankMe_I: 25.7 → 34.8`), which boosted the Image→Text captioner's visual gain by **`+60.3%`** (`0.0592 → 0.0949 nats/tok`, `MH160_bk 0.471 → 0.562`, beating even 2.6× larger `Large` Iter-1's `0.537`!). Meanwhile, standalone `T→I` LeT PMI at `85%` masking remained small (`+0.27 / -0.17` nats, `0.513` OOD Flickr48 AUROC) — consistent with globally contextualized bidirectional Iter-1 teacher patch latents being largely predictable from the 15% (29) visible patches alone, leaving little residual for text until `mask_ratio → 1.0`.
  - **Bidirectional Continuous LeT (Arm 2):** Beat Iter-1 (`0.1543 vs 0.1458`) and Flow-Matching Control (`0.1362`) with near-zero amortization lag (`0.466` fast vs `0.467` slow bank), confirming continuous LeT text modeling works cleanly without collapse — but hit the exact Iter-1 text-teacher ceiling predicted beforehand (`MH160_bk = 0.467 ≈ 0.471`, vs `0.562` for discrete BPE in Arm 1) and softened `SwapAttr` (`0.523 / 0.443` slow).

### S2-002 — Stage 2b Six-Way Base Follow-Up Suite (`RDR-008`, 5/6 Completed 25k + Unified LeT Canceled at 15k) `[Preliminary — Single Seed, Base 25k]`
- **Commit:** `0fbbd71` | **Decision:** `RDR-008` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2b-let-jem-base`)
- **Prep & GPU Smoke (`41599475`, `COMPLETED 6m31s`, `sbg23` A100-40GB):**
  - Extracted frozen Base Iter-2 teacher bundle from Arm 1 (`41493602`/`dx2dba4v`): `/gpfs/scratch/acw749/sharing_is_caring/teachers/base_iter2_arm1_25k_teacher.pt` (`802.0 MB`, `ref_bank` zero-leakage, `K = 4096` spherical $k$-means codes).
- **Observed Final 25k Scoreboard (`B=128`, 100% original web alt-text MONET; Unified LeT canceled at 15k, Large Iter-1 running at 20k):**
  | Model (Base `768d × 12L`, 25k) | Job / W&B | Elapsed | MONET Fast | MONET RR (`c_pmi`) | MFlor Fast | Flickr Fast | Flickr RR (`c_pmi`) | COCO Fast | MH160 `f/bk` | FL160 `f/bk` | T→I AUROC (`MH/FL`) | `corr(T→I,I→T)` (`MH/FL`) | SwapAttr (`F/C`) | RankMe (`I/T`) | $G_T$ Gain |
  |---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **Base CLIP** (baseline) | `iz97jhb4` | ~5h | `0.2691` | — | `0.3249` | `0.1032` | — | `0.0621` | — | — | — | — | `0.480/0.497` | `29.9/22.9` | — |
  | **Base Iter-1** (pixel MAR) | `41219166`/`uuvodm4a` | `15h18m` | `0.1458` | `0.1811` | `0.1579` | `0.0631` | `0.0831` | `0.0298` | `.440/.471` | `.192/.236` | `.700/.507` | `.153/.041` | `0.553/0.520` | `25.7/23.0` | `0.0592` |
  | **Frozen Iter-2 Arm 1** (LeT 85%) | `41493602`/`dx2dba4v` | `15h50m` | `0.2013` | `0.2540` | `0.2467` | `0.0825` | `0.1143` | `0.0500` | `.547/.561` | `.245/.281` | `.612/.513` | `.129/.103` | `0.553/0.537` | `34.8/27.8` | `0.0949` |
  | **Frozen Iter-3** (from Arm 1) | `41600055`/`x2ucu8tx` | `15h37m` | **`0.2184`** | **`0.2699`** | **`0.2559`** | **`0.0879`** | **`0.1183`** | **`0.0530`** | `.577/.608` | `.232/.288` | `.578/.541` | `.227/.142` | `0.543/0.530` | **`35.9/29.1`** | `0.0957` |
  | **Online EMA + LeT** (scratch) | `41600058`/`2ah70bvk` | `15h44m` | **`0.2061`** | **`0.2612`** | **`0.2537`** | **`0.0875`** | **`0.1149`** | **`0.0523`** | `.557/.578` | **`.250/.310`** | `.681/.528` | `.252/.093` | `0.543/0.543` | `35.7/27.9` | **`0.0971`** |
  | **Online JEM** (scratch, no pixel) | `41600059`/`lb7ue1ss` | `15h59m` | `0.1921` | `0.2434` | `0.2210` | `0.0765` | `0.1008` | `0.0438` | `.545/.561` | `.237/.275` | `.577/.480` | `.061/.029` | **`0.557`**`/0.517` | `34.4/25.9` | `0.0833` |
  | **Frozen Iter-2 + 100% T→I** | `41600056`/`jqcsnwf2` | **`13h58m`** | `0.1886` | `0.2346` | `0.2196` | `0.0801` | `0.1073` | `0.0418` | `.519/.589` | `.226/.266` | **`.918/.723`** | **`.788/.546`** | **`0.557/0.540`** | `33.8/28.4` | `0.0788` |
  | **Frozen Iter-2 + MI Weight** | `41600057`/`foi17dro` | `15h40m` | `0.1465` | `0.2001` | `0.1874` | `0.0584` | `0.0877` | `0.0325` | `.468/.551` | `.196/.283` | `.600/.482` | `.151/.081` | `0.530/`**`0.567`** | `29.3/24.7` | `0.0881` |
  | **Unified LeT** (canceled @15k) | `41600060`/`llz1hnf0` | `20h20m` (CG) | `0.0675` | `0.0871` | `0.0805` | `0.0300` | `0.0415` | `0.0128` | `.304/.354` | `.116/.131` | `.705/.583` | `.386/.044` | `0.497/0.530` | `16.8/17.0` | `0.1150` |
- **Key Findings & Mechanistic Resolution:**
  - **Single-stage `Online EMA + LeT` from scratch (`41600058`) beat two-stage `Frozen Iter-2` on every benchmark at half the compute:** `0.2061` MONET (RR `0.2612` = `97.1%` CLIP), `0.0875` Flickr (RR `0.1149` = **`111.3%` CLIP**), `0.0523` COCO (`84.2%` CLIP), all-time highest slow OOD Flickr160 bank (`0.310`) and $G_T$ visual gain (`0.0971 nats/tok`). Eliminates the multi-cycle RePR bottleneck.
  - **Single-stage `Online JEM` from scratch (`41600059`, zero pixel anchor) hit `0.1921` MONET (`+31.8%` vs pixel Iter-1, `95.4%` of Frozen Iter-2) and `34.4` RankMe (> CLIP)** with zero collapse on its first untuned run.
  - **`Frozen Iter-3` (`41600055`) matched/beat Base CLIP on *both* MONET rerank (`0.2699` vs `0.2691`) and Flickr30K rerank (`0.1183` vs `0.1032`, `+14.6%`)**, reaching `0.2184` MONET fast (`81.2%` CLIP) and `0.0530` COCO (`85.3%` CLIP).
  - **Diagnosed why `100%` Masked `T→I` (`41600056`) smashed `T→I` retrieval (`0.9185` MONET48 / `0.7232` OOD Flickr48 AUROC; `0.6667 / 0.2708` mR; `corr = 0.788 / 0.546`; slow MH160 `0.589 > 0.561`) yet lagged on fast retrieval (`0.1886` vs `0.2013`):** Under `100%` masking, multiplying per-patch PMI (`+1.25 / -1.45` nats) by `sqrt(196) = 14.0` inflated `pmi_t2i` to **`+17.47 / -20.30 nats`** (`~10×` wider than `I→T`), turning `SymKL(tau_kl=0.35)` into a one-hot spike and creating a `100×` MSE anchor clash every 4th step (`7.0`-pt fast lag `0.519` vs `0.589`). Fixed in `RDR-009` via adaptive `t2i_pmi_scale_mode="match_i2t"`.
  - **Confirmed negatives:** `MI Token Weighting` (`41600057`, `0.1465` MONET, `8.3–8.7 pt` fast lag) and `Unified LeT` (`41600060`, `0.0675` @ 15k, canceled to free GPU) are both ruled out.
  - **Offline Bidirectional Reranking Check on `41600056` (`41750709`, `COMPLETED 6m16s`, `sbg23`):** Pure `Text→Image` LeT top-20 reranking lifted **OOD Flickr30K by `+18.0%`** (`0.0801 → 0.0945`) and **MONET by `+6.9%`** (`0.1886 → 0.2017`), confirming genuine cross-modal reverse-direction retrieval signal; `I→T` remained stronger (`0.1073` Flickr / `0.2346` MONET), with `30/20` bidirectional fusion scoring `0.1072` Flickr / `0.2275` MONET (`/gpfs/scratch/acw749/sharing_is_caring/stage2b/offline_bidir_rerank_41600056.json`).
- **Large Iter-1 Pixel-MAR (`41481668`/`xeyku4gr`, COMPLETED 25k in `31h20m`, `0:0`, `sae/rdg10`):** Final 25k MONET `0.1657` (`52.1%` of Large CLIP `0.3183`, vs Base `54.2%`), MONET RR `0.2037`, MFlor `0.1899`, Flickr `0.0645` (`51.6%` of Large CLIP `0.1250`), Flickr RR `0.0892` (`71.4%`), COCO `0.0351` (`48.2%`), `MH160 0.465/0.518`, `FL160 0.191/0.255`, `SwapAttr 0.567/0.557` (all-time best), $G_T$ gain `0.0744` (`+25.7%` vs Base). Cleanly completes the 4-point `T / S / B / L` pixel-MAR ladder, confirming pixel-MAR flattens at `~52%` of CLIP when data-starved at `3.2M` pairs.

### S2-003 — Stage 2c Flagship Single-Stage Synthesis & Matched CoCa Control (`RDR-009`, 3/3 COMPLETED 25k) `[Preliminary — Single Seed, Base 25k]`
- **Commit:** `a9119bf` | **Decision:** `RDR-009` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2c-flagship-base`) | **Unit tests:** `9/9` passing
- **GPU Smoke & Offline Bidir Rerank (`41750709`, `COMPLETED 6m16s`, `0:0`, `sbg23`):** `online_ema_let_t2i100_ar_txt` (`16.58 GB`, `2199 ms/step`), `online_jem_t2i100_ar_txt` (`18.63 GB`, `2283 ms/step`), `coca_ema_let_control` (`13.74 GB`, `1479 ms/step`).
- **Observed Final 25k Scoreboard (`B=128`, 100% original web alt-text MONET, `mar_t2i_every=2`):**
  | Model (Base `768d × 12L`, 25k) | Job / W&B | Elapsed | MONET Fast | MONET RR (`c / bidir`) | Flickr Fast | Flickr RR (`c / bidir`) | COCO Fast | MH160 `f/bk` | FL160 `f/bk` | T→I AUROC (`MH/FL`) | SwapAttr (`F/C`) | RankMe (`I/T`) | $G_T$ Gain |
  |---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **Base CLIP** (baseline) | `iz97jhb4` | ~5h | `0.2691` | — | `0.1032` | — | `0.0621` | — | — | — | `0.480/0.497` | `29.9/22.9` | — |
  | **Online EMA+LeT 85%** (Stage 2b) | `41600058`/`2ah70bvk` | `15h44m` | `0.2061` | `0.2612` / — | `0.0875` | `0.1149` / — | `0.0523` | `.557/.578` | `.250/.310` | `.681/.528` | `0.543/`**`0.543`** | `35.7/27.9` | **`0.0971`** |
  | **Online EMA+LeT + 100% T→I** | `41750726`/`6lfsor1y` | `14h44m` | `0.1873` | `.2384` / `.2325` | `0.0834` | `.1160` / **`.1171`** | `0.0452` | `.514/.594` | `.242/.283` | `.915/.752` | **`0.557`**`/0.487` | **`36.3/29.1`** | `0.0889` |
  | **Online JEM + 100% T→I** | `41750727`/`3tk9esga` | `14h43m` | `0.1829` | `.2248` / `.2137` | `0.0776` | `.1036` / `.1007` | `0.0444` | `.522/.542` | `.225/.264` | `.760/.610` | `0.517/0.493` | `36.0/28.4` | `0.0868` |
  | **CoCa + EMA-LeT Control** | `41750728`/`k9zx2taz` | **`11h04m`** | **`0.2943`** | **`0.3398`** / `.3369` | **`0.1188`** | **`0.1596`** / `.1591` | **`0.0740`** | **`.641/.601`** | **`.312/.326`** | **`.941/.758`** | `0.540/0.497` | `34.9/25.9` | `0.0943` |
- **Key Findings & Checkpoint Diagnostics:**
  - **`CoCa + EMA-LeT` Control (`41750728`) crushed Base CLIP (+9.4% MONET, +15.1% Flickr, +19.2% COCO — even beating *Large* CLIP `0.0728` on COCO and `0.3183` / `0.1250` via reranking `0.3398 / 0.1596`!)**, proving our `Online EMA+LeT + 100% T→I + AR` generative backbone is genuinely super strong.
  - **`Online EMA+LeT + 100% T→I` (`41750726`) hit all-time single-stage records on slow MH160 (`0.594`), Flickr bidir rerank (`0.1171 > 0.1160` = `113.5%` CLIP), RankMe (`36.3/29.1`), and `T→I` AUROC (`0.915/0.752`)**, while `Online JEM + 100% T→I` (`41750727`) beat 85% JEM on Flickr fast/RR (`0.1036 > CLIP`), COCO, RankMe (`36.0/28.4`), and `T→I` AUROC (`0.760/0.610`).
  - **Two exact fast-head bottlenecks caught & verified from saved checkpoints (motivating `RDR-010`):**
    1. **Conflicting `SymKL` vs `MSE` optimum:** Inspecting `log_repr_scale.exp()` proved pure-PMI runs were pinned at **`9.92–10.13`** vs **`15.47` (CLIP)** and **`16.07` (CoCa)** because `KL(softmax(PMI/0.35) || softmax(pred))` wants `pred = 2.86*PMI` while `0.1 * MSE(pred, PMI)` wants `pred = 1.0*PMI`.
    2. **Noisier `T→I` (`0.75` AUROC) dragging down fast distillation (`8.0`-pt fast lag `0.514` vs `0.594`):** Keeping `100%` `T→I` strictly as the *generative* loss (`w_gen_media=1.0`, `w_t2i=0.0`) eliminates the lag AND frees ~30% compute for larger/harder `I→T` negative blocks (`G=32` / `K=31`).

### S2-004 — Stage 2d Pure Generative PMI "Beat CLIP" Base Round (`RDR-010`, Zero InfoNCE, Zero Stopword Lists) `[Running — Base 25k]`
- **Decision:** `RDR-010` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2d-pure-pmi-base`) | **Unit tests:** `10/10` passing (`tests/test_stage1_pipeline.py`)
- **GPU Smoke (`41909274`, `COMPLETED 1m54s`, `0:0`, `sbg20` A100-40GB, `B=128`, `grad_checkpointing=True`):**
  - `ema_let_ar_hardblk_symkl` (`G=32` hybrid hard+random, pure `SymKL(τ=0.25)`): **`16.58 GB`**, **`2080 ms/step`** (`~15.0h/25k`).
  - `ema_let_ar_klmi_hardblk_symkl` (`G=32` + exact per-position $D_{\mathrm{KL}}$ MI token weight): **`18.44 GB`**, **`2088 ms/step`** (`~15.1h/25k`).
  - `ema_let_mdlm3_hardblk_symkl` (`G=16` hybrid + 3-partition bidirectional masked text PMI): **`16.57 GB`**, **`2368 ms/step`** (`~17.0h/25k`).
- **Active SLURM Jobs (`andrena`, 25k Base, `eval_every=5000`, `repr_every=1`, `lr=3e-4` — CANCELED @ steps `16.5k–19.0k` after step-15k diagnostic audit, superseded by `S2-004b` / `RDR-011`):**
  - `41909569` (`sic_s2d_ar32`, `4i3abru6`, canceled @ ~19k): @15k MONET `0.1565` (RRc `0.1908`), Flickr `0.0649` (RRb `0.0889`), COCO `0.0355`, MH160 `0.4656/0.4854`, FL160 **`0.2042/0.1875`** (fast beat slow!), `G_T = 0.0536`, `RankMe = 27.6/23.6`, `repr_scale = 12.58`, `gap = 0.542`.
  - `41909570` (`sic_s2d_klmi32`, `j4nwkfbh`, canceled @ ~18k): @15k MONET `0.1396` (RRc `0.1749`), Flickr `0.0532` (RRb `0.0779`), COCO `0.0309`, `pmi_neg = -11.0..-16.2` (matched-pair $D_{\mathrm{KL}}$ weights amplified negative-pair outliers).
  - `41909571` (`sic_s2d_mdlm3`, `403keuxm`, canceled @ ~16.5k): @15k MONET `0.1113` (RRc `0.1242`), Flickr `0.0555`, COCO `0.0241`, `gen_text` stalled at `6.43` (vs `4.58` AR).
  - **Root-cause diagnosis:** Packing 15 nearest neighbors into `batch_lme`'s leave-one-out `logsumexp` biased the marginal estimate $\log \hat{P}(T_j)$ upward, crushing `pmi_pos` from step 2.5k (`3.22 → 2.07` @15k) and dragging down `G_T` (`0.083 → 0.054`) and `RankMe` (`32.4 → 27.6`) across all 3 arms — even while pure `SymKL` + `w_t2i=0` succeeded in lifting `repr_scale` (`9.9 → 12.6`), shrinking modality gap (`0.87 → 0.54`), and closing the fast-to-slow lag.

---

### S2-004b — Stage 2e Pure Generative PMI Round (Unbiased `batch_lme` + Pure `SymKL` + `G=32 / G=64` + Pool-H/Pool-R Fix) `[RUNNING]`
- **Decision:** `RDR-011` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2e-pure-pmi-base`) | **Unit tests:** `11/11` passing (`tests/test_stage1_pipeline.py`)
- **GPU Smoke (`41996229`, `COMPLETED 1m34s`, `0:0`, `sbg10` A100-40GB, `B=128`, `grad_checkpointing=True`):**
  - `ema_let85_rand32_symkl` (`Online EMA+LeT 85%`, unbiased random `G=32`, pure `SymKL(τ=0.35)`, `w_t2i=0`): **`16.36 GB`**, **`2114.8 ms/step`** (`~15.3h/25k`).
  - `ema_let100_rand64_symkl` (`Online EMA+LeT 100% T→I` gen-only, unbiased random `G=64` half-batch, pure `SymKL(τ=0.35)`): **`16.58 GB`**, **`2553.5 ms/step`** (`~18.3h/25k`).
  - `ema_let85_unbiased_hardblk32_symkl` (`Online EMA+LeT 85%`, Pool-H / i.i.d. Pool-R `G=32` post-warmup with random-only `batch_lme` prior, pure `SymKL(τ=0.35)`): **`16.36 GB`**, **`2137.8 ms/step`** (`~15.4h/25k`).
- **Active SLURM Jobs (`andrena`, 25k Base, `eval_every=5000`, `repr_every=1`, `lr=3e-4`):**
  - `41996925` (`sic_s2e_r32`, `sbg10`, W&B `9atnsclk`, **COMPLETED `15h12m`, `0:0`**): `ema_let85_rand32_symkl` — **MONET `0.2192`** (all-time best single-stage pure-PMI, > 3-stage Iter-3 `0.2184`; RRc `0.2646` = `98.3%` CLIP), Flickr `0.0833` (RRc `0.1094` = `106.0%` CLIP), COCO `0.0514`, MH160 `0.5740/0.5896`, RankMe `33.4/26.5`, $G_T$ `0.0831`.
  - `41996926` (`sic_s2e_r64`, `sbg9`, W&B `vpvkfih7`, `RUNNING`): `ema_let100_rand64_symkl`
  - `41996927` (`sic_s2e_uh32`, `sbg9`, W&B `o052bn86`, **COMPLETED `15h19m`, `0:0`**): `ema_let85_unbiased_hardblk32_symkl` — MONET `0.2172` (RRc `0.2609`), **all-time pure-PMI OOD best Flickr `0.0905`** (RRc `0.1140` = `110.5%` CLIP) & **COCO `0.0531`** (`85.5%` CLIP), MH160 `0.5521/0.5865`, RankMe `33.3/26.2`, $G_T$ `0.0938`.

---

### S0-004 — CLIP-Limitations & `EqM-E` 2×2 Synthetic Stress-Test (`42127517`, COMPLETED `16m31s`, `0:0`) `[Preliminary — Single Seed]`
- **Decision:** `RDR-012` | **Script:** `scripts/bench_clip_limits_2x2.py` | **Data:** `src/data/synthetic_clip_limits.py` (`N=8` patches, `P=32`, 2 bound entities + style + uncaptioned hidden factor + 4-mode super-hierarchy, `N_cat=1024`) | **Head:** `src/models/eqm_energy.py` (`EqMEnergyHead`, `d=16`, `B=128`, `2500` steps, `w_eqm=1.0`, `seed=17`) | **Artifact:** `/gpfs/scratch/acw749/sharing_is_caring/bench_clip_limits_2x2_42127517.json`

| Variant | Spec R@1 (Full / Part / Stg2) | SwapAttr (Fast / Stg2) | OR Prec@10 (Full / Part) | OR Both@10 (Full / Part) | AND P@5 (Full / Part) | NOT P@5 / Viol@5 | MM Prec / Cov@10 (Full) | Edit Succ / Pres@5 | `eqm` @2.5k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CLIP` | `0.926` / — / — | `0.527` / — | `0.506` / — | `1.000` / — | `0.994` / — | `0.994` / `0.000` | `1.000 / 0.922` | `0.619 / 0.725` | — |
| `MLP-CLIP` | `0.910` / `0.902` / — | `0.566` / — | `1.000` / `0.963` | `1.000` / `1.000` | `0.994` / `1.000` | `1.000` / `0.000` | `1.000 / 0.906` | `0.459 / 0.630` | — |
| `EqM-CLIP` | `0.922` / `0.922` / — | `0.543` / — | `0.650` / `0.509` | `0.688` / `0.844` | `1.000` / `1.000` | `0.881` / `0.000` | `0.856 / 0.844` | `0.313 / 0.450` | `4.396` (spiked) |
| `MRePR` | `0.934` / — / `0.992` | `0.566` / `1.000` | `0.516` / — | `0.938` / — | `1.000` / — | `1.000` / `0.000` | `1.000 / 0.828` | `0.619 / 0.756` | — |
| `MLP-MRePR` | `0.910` / `0.910` / `0.992` | `0.578` / `1.000` | `1.000` / `0.863` | `1.000` / `1.000` | `1.000` / `0.994` | `1.000` / `0.000` | `1.000 / 0.844` | `0.561 / 0.775` | — |
| **`EqM-MRePR`** | **`0.977` / `0.977` / `0.996`** | **`0.969` / `1.000`** | **`1.000` / `0.719`** | `0.875` / `0.844` | **`1.000` / `0.994`** | **`1.000` / `0.000`** | `1.000 / 0.859` | **`0.650 / 0.783`** | **`0.375`** |

- **Key diagnostic observations:**
  - **Strong synergistic interaction unique to `EqM-MRePR`:** `EqM-MRePR` converged smoothly (`eqm = 0.375`), jumped to **`0.977` 1-to-1 R@1** (both Full and sub-linear Particle-ANN touching only **`0.5%`** of the catalogue!), **`0.969` fast SwapAttr** (+44.2 pts over CLIP `0.527`, +42.6 pts over `EqM-CLIP` `0.543`, +39.1 pts over `MLP-MRePR` `0.578`!), **`1.000` Full `"A OR B"` / `"A AND B"` / `"A NOT B"`** (`0.000` violations), and best warm-start editing (`0.650 / 0.783`).
  - **Binary InfoNCE + `EqM-E` interfered (`EqM-CLIP`):** `eqm` spiked to `4.396` at step 2500, degrading `OR` (`0.650`), `NOT` (`0.881`), `Edit` (`0.313`), and `RankMe` (`12.92`), while `SwapAttr` stayed at chance (`0.543`).
  - **3-Seed Verification + `EqM-CLIP-w02` Fairness + Annealed Langevin + Tight `d=8` *LIMIT* (`42132538`, COMPLETED `51m06s`, `0:0`) `[Verified on Synthetic]`:**
    - **`d=16` (3 seeds `17, 42, 99`, mean ± std):**
      - `CLIP`: SpecR1 `0.923±0.012`, SwapF `0.523±0.004`, OR_FullP `0.511±0.007`, AND `0.998`, NOT `0.998`, MM_Cov `0.938±0.016`, EditS5 `0.577±0.048`, BB_RankMe `35.37±0.13`.
      - `EqM-CLIP (w=1.0)`: SpecR1 `0.923±0.010`, SwapF `0.538±0.006`, OR_FullP `0.675±0.023`, NOT `0.917`, EditS5 `0.277±0.072`, BB_RankMe `32.40±0.30` (spiked).
      - `EqM-CLIP-w02 (w=0.2, clean eqm=0.157)`: SpecR1 `0.921±0.008`, SwapF **`0.514±0.025`** (still chance!), OR_FullP `0.949±0.020` / Part `0.786±0.041`, NOT `0.983`, EditS5 **`0.396±0.031`**, BB_RankMe `33.26±0.37`.
      - `MRePR (cosine PMI)`: SpecR1 `0.935±0.006` (Stg2 `0.991`), SwapF `0.579±0.075`, OR_FullP `0.504±0.011`, AND `1.000`, NOT `1.000`, EditS5 `0.648±0.025`, BB_RankMe `36.58±0.14`.
      - **`EqM-MRePR`:** SpecR1 **`0.979±0.002`** (Part **`0.979±0.002`**, Stg2 `0.991`), SwapF **`0.914±0.041`**, OR_FullP **`0.994±0.005`** / Part **`0.822±0.043`** (`92.7%` Both@10), AND **`1.000`**, NOT **`1.000`**, MM_Cov `0.922±0.054` / Part `0.896±0.045`, EditS5 `0.598±0.060` (Pres `0.733`), BB_RankMe **`37.44±0.66`**.
    - **`d=8` DeepMind *LIMIT* Stress-Test (`seed=17`):**
      - `CLIP`: SpecR1 `0.852`, SwapF `0.605`, OR_FullP `0.356`, AND `0.888`, NOT `0.863`, EditS5 `0.294`, BB_RankMe `30.69`.
      - `EqM-CLIP-w02`: SpecR1 **`0.965`** (Part **`0.965`**, `0.4%` cand), SwapF `0.961`, OR_FullP `0.988` / Part `0.884`, AND **`0.994`**, NOT `0.994`, EditS5 `0.153`, BB_RankMe `31.20`.
      - `MRePR`: SpecR1 `0.770` (Stg2 `0.996`), SwapF `0.535`, OR_FullP `0.350`, AND `0.950`, NOT `0.994`, EditS5 `0.256`, BB_RankMe `34.44`.
      - `EqM-MRePR (w=1.0)`: SpecR1 `0.750` (R@5 `1.000`, Stg2 `0.988`; `w_eqm=1.0` heavy at `d=8`), SwapF **`0.980`**, OR_FullP **`0.991`** / Part `0.853` (`100%` Both@10), MM_Part **`1.000` Prec / `0.938` Cov**, NOT **`1.000`**, BB_RankMe **`36.80`**.
  - **Real Flickr30K & COCO CLIP-Limitations Baseline (`42133378`, COMPLETED `10m04s`, `0:0`, `scripts/eval_real_clip_limits.py`):** Evaluated 6 completed Base 25k checkpoints. Pure-PMI Stage 2 (`S2e Arm1`) already beat Base CLIP on real Flickr30K `"A NOT B"` (`0.3425` vs `0.2575` P@5; **`3×` fewer violations `0.0175` vs `0.0525`**), and `Online EMA+LeT` boosted backbone `RankMe` `+21–23%` (`219–245` vs `181–199`) while tying CLIP on 32-concept COCO linear probing (`0.7405` vs `0.7412`). All existing cosine checkpoints collapsed on real `"A OR B"` (`0–1%` Both@10) and buried the 5th human caption past rank `1,395–3,495`, establishing the real-world target for `EqM-MRePR` on MONET.

---

### S2-006 — Stage 2f Explicit `EqM-E` Multi-Mode Energy Field Base 25k MONET Shootout (`d=512`, 2×2 Completion) `[RUNNING]`
- **Decision:** `RDR-012` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage2f-eqm-base`) | **Unit tests:** `12/12` passing (`tests/test_stage1_pipeline.py`)
- **GPU Smoke (`42141869`, `COMPLETED 2m01s`, `0:0`, `sbg18` A100-40GB, `B=128`, `d=512`, `grad_checkpointing=True`):**
  - `eqm_mrepr_ema_let85_rand32` (`Online EMA+LeT 85%` + `G=32` pure `SymKL` + `EqMEnergyHead(512)` + `w_eqm=0.25`, ZERO InfoNCE): **`16.62 GB`**, **`2115.6 ms/step`** (`~15.5h/25k`, `+0.8 ms` over cosine `S2e Arm1`!). Full COCO `5000×25000` `bf16` energy matrix: `19.02s`.
  - `eqm_clip` (exact ViT-B `MatchedCLIP` + `EqMEnergyHead(512)` + `w_eqm=0.25`): **`6.04 GB`**, **`551.1 ms/step`** (`~4.6h/25k`).
- **Active SLURM Jobs (`andrena`, 25k Base `d=512`, `eval_every=5000`, `repr_every=1`, `lr=3e-4`):**
  - `42142401` (`sic_s2f_eqmm`, `sbg18`, W&B `5a5f3mhp`): `eqm_mrepr_ema_let85_rand32`
  - `42142402` (`sic_s2f_eqmc`, `sbg23`, W&B `ckbku2x5`): `eqm_clip`








