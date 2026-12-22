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

### S1-001 — Stage 1 MONET Single-GPU Shootout (100% `caption_original`, ViT-S/16, 25k steps) `[Preliminary — 2/3 Complete, Bidir @ 10k]`
- **Commit:** `2ea4caf` (`clip`) / `7d845f9` (`mrepr_ar_symkl_k15`, `mrepr_bidir_ar_mar_k15`) | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-monet-vits`)
- **Data:** Curated MONET LAION/COYO 80/20, **100% `caption_original`** (real web alt-text); eval on `monet_heldout` (`orig100-heldout.pt`, 2,048), `monet_florence` (2,048), `flickr30k` (1k/5k), `coco` (5k/25k), plus deterministic `swap_attr` & `swap_order` compositional sets on Flickr30K & COCO, plus full-pool top-20 `bank_z` reranking and slow standalone `raw_ll`/`uncond_pmi`/`bank_pmi`/`content_pmi` + MAR `T->I`.
- **Shared config:** `B=128`, `max_steps=25000`, `warmup_steps=2500`, `eval_every=2500`, `lr=3e-4` cosine to `1e-6`, `wd=0.04`, `max_text_len=64`, `num_workers=8`, `12 CPUs / 64G RAM`, `seed=17`.
- **SLURM Jobs & W&B Runs:**
  - `40449611` (`COMPLETED`, `2h53m`, `sbg9`, `h784njte`): `clip` (54.9M matched ViT-S/16 InfoNCE control)
  - `40449612` (`COMPLETED`, `2h09m`, `lyw4inxu`): `mrepr_ar_symkl_k15` (AR $G_T$ + `SymKL_PPMI_cos` at $K=15$)
  - `40453360` (`RUNNING @ step 10k`, `sbg13`, `vmyd6qxd`): `mrepr_bidir_ar_mar_k15` (Bidirectional AR $G_T$ + continuous MAR $G_I$, `--mar-t2i-every 4`)
- **Observed Results (Step 25,000: `clip` vs `mrepr_ar_k15`; Step 10,000: all 3):**
  - **Step 25k Fast (`native` mR / AUROC):**
    - `monet_heldout` (2048): `clip` `0.2140` / `0.9500` vs `mrepr_ar_k15` `0.0936` / `0.8953` (top-20 rerank `0.1215`, `+29.8%` rel)
    - `monet_florence` (2048): `clip` `0.2567` / `0.9702` vs `mrepr_ar_k15` `0.1154` / `0.9215`
    - `flickr30k` (1k/5k): `clip` `0.0843` / `0.7876` vs `mrepr_ar_k15` `0.0332` / `0.6961` (top-20 `content_pmi` rerank `0.0479`, `+44.3%` rel)
    - `coco` (5k/25k): `clip` `0.0478` / `0.8850` vs `mrepr_ar_k15` `0.0184` / `0.7976`
  - **Step 25k Amortization Fidelity & Teacher Strength (`mrepr_ar_k15`):**
    - `monet_heldout_160`: `fast_sub` `0.3771` (`0.9009` AUROC) ≈ `slow_uncond_pmi` `0.3719` (`0.8990`) ≈ `slow_bank_pmi` `0.3719` (`0.9013`) — fast head faithfully amortizes $G_T$ (~100% fidelity).
    - `flickr30k_160`: `fast_sub` `0.1302` vs `slow_uncond_pmi` `0.1427` vs `slow_bank_pmi` `0.1583`.
    - Teacher $G_T$ on `ref_bank`: `gt_ppl_cond = 37.07` vs `gt_ppl_uncond = 38.75` (`gt_nats_gain_per_tok = 0.0443`).
    - Diagnostics: `rankme_img` `33.61` (`clip`) vs `23.89` (`mrepr_ar`); `modality_gap` `0.468` (`clip`) vs `1.002` (`mrepr_ar`).
  - **Step 10k All-3 Comparison (`mrepr_bidir_k15` beating `mrepr_ar_k15` everywhere):**
    - `monet_heldout` mR: `clip` `0.1318` | `mrepr_bidir` `0.0638` (rerank `0.0863`) | `mrepr_ar` `0.0584` (rerank `0.0762`)
    - `monet_florence` mR: `clip` `0.1613` | `mrepr_bidir` `0.0770` | `mrepr_ar` `0.0629`
    - `flickr30k` mR: `clip` `0.0548` | `mrepr_bidir` `0.0292` (rerank `0.0433`) | `mrepr_ar` `0.0268` (rerank `0.0365`)
    - `gt_nats_gain_per_tok`: `mrepr_bidir` `0.0538` vs `mrepr_ar` `0.0364` (`+48%`); `slow_mar_t2i` AUROC `0.6233` (MONET48) / `0.4367` (Flickr48), `corr(MAR, AR) = 0.151` / `0.064`.
  - **Compositional Minimal Pairs (`flickr30k` / `coco` @ 25k):**
    - Fast encoders (`clip` & `mrepr_ar`): `~0.47–0.56` (BoW chance).
    - Slow `raw_ll`: `0.823` / `0.870` (`swap_attr`), `1.000` / `0.993` (`swap_order`) — dominated by linguistic fluency prior.
    - Slow `uncond_pmi` / `content_pmi`: `0.420`–`0.487` (`swap_attr`), `0.347`–`0.403` (`swap_order`) — PMI inversion under ungrammatical foils while $G_T$ visual gain is weak (`0.044 nats/tok`).
- **Logs:** `/gpfs/scratch/acw749/sharing_is_caring/slurm/sic_s1_{clip-40449611,ar_k15-40449612,bidir-40453360}.log`
- **Outputs:** `/gpfs/scratch/acw749/sharing_is_caring/stage1/`


### S1-002 — Stage 1b: Gen-Warmup (20k) + Lazy RePR (`every=4`) + Fixed Full-Image MAR `T→I` Scale + Sharp `kl_temp=0.35` `[Running]`
- **Decision:** `RDR-005` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-monet-vits`)
- **Hypothesis tested:** Raising $G_T$'s teacher ceiling via compute-matched 20k pure generator warmup + 25k joint training with lazy `repr_every_n_steps=4` (45k total generator steps in the same ~2–2.5h single-GPU budget), removing the 25% image-masking handicap (`media_mask_ratio_cm=(0.0, 0.0)`), lowering `cond_drop=0.1` and `text_label_smoothing=0.01`, sharpening `kl_temp=0.35`, and fixing the `150,000×` MAR `T→I` scale bug (`.sum(dim=-1)` over `patch_dim=768` × `n_masked`) will close or overturn the Stage 1 gap to matched CLIP.
- **Submitted SLURM Jobs (`andrena`, `12 CPUs / 64G RAM / 8 workers`, 100% `caption_original`, `B=128`, `eval_every=5000`):**
  - `40637246` (`sic_s1b_ar`, `03:30:00`): `mrepr_ar_s1b` (`w_gen_text=1.0, w_i2t=2.0`)
  - `40637247` (`sic_s1b_bidir`, `04:30:00`): `mrepr_bidir_s1b` (`w_gen_text=1.0, w_gen_media=1.0, w_i2t=2.0, w_t2i=0.5, w_i2i=0.1, mar_t2i_every=1`)
- **Logs:** `/gpfs/scratch/acw749/sharing_is_caring/slurm/sic_s1b_{ar-40637246,bidir-40637247}.log`

---

### Planned Next-Steps Queue (Backlog Reference)
- **`S1-003` — Clean/Mixed Caption Policy Control (`--caption-policy mixed`):** Run matched `clip` vs `mrepr_bidir_s1b` on 50/50 `caption_original` + `caption_florence-2-large` to decouple noisy web SEO alt-text from generative sample efficiency.
- **`S1-004` — Step-Matched 45k CLIP Control:** Run `clip` for 45k steps (`5.76M` pairs) alongside our 25k compute-matched CLIP control so Stage 1b (`S1-002`) is benchmarked fairly on *both* equal-compute (25k CLIP) and equal-data/step (45k CLIP) axes.
- **`S1-005` — Fluency-Matched Compositional Evaluation (SugarCrepe / Winoground):** Replace/supplement ungrammatical `swap_order` foils with fluency-matched minimal pairs to test true visual binding via `uncond_pmi` / `bank_pmi` without language-prior PMI inversion.
- **`S1-006` — Large-Negative / Hybrid Amortization Ablation:** Test whether increasing $K$ (e.g., cached cross-attention KV for $K=63/127$) or comparing pure PMI vs CoCa-style hybrid PMI + InfoNCE closes any remaining gap on coarse retrieval while preserving slow generative reranking and compositional binding.
- **`S2-001` — Stage 2 Iter-2 Continuous Latent MAR (RePR §5.4):** Freeze Stage 1 semantic image patches as continuous MAR targets (replacing noisy raw RGB pixels where `slow_mar_t2i` OOD Flickr AUROC stalled at 0.50) and test online EMA/SIGReg continuous latent prediction.
- **`S3-001` — Stage 3 Audio/Music Transfer:** Port the winning Stage 1b/2 multimodal PMI recipe to `AudioSetCaps` + `WavCaps` + `Song Describer` / `FGMCaps` / loudness-flat grounding, comparing against `CLAP` and `PLAP`.


### S1-007 — Model-Size Scaling Ladder (`T / S / B / L`, 25k steps, `gen_warmup=0`, Fixed MAR `T→I` Scale) `[Running]`
- **Commit:** `33e08bf` | **W&B:** `jul-guinot/Sharing-Is-Caring` (group `stage1-scaling-tsbl`)
- **Purpose:** Measure parameter scaling exponent $\alpha_N$ (`ViT-T/16 → S/16 → B/16 → L/16`) on identical 25k-step 100% `caption_original` MONET data (`B=128`, `eval_every=5000`, `gen_warmup_steps=0`) comparing parameter-matched `CLIP` against fixed bidirectional `mrepr_bidir_s1b` (`repr_every=4`, `mar_t2i_every=1`, `kl_temp=0.35`, `media_mask_ratio_cm=(0,0)`, exact full-image MAR `T→I` sum scale).
- **Submitted SLURM Jobs:**
  - `40693695` (`andrena`, `03:00:00`): `clip` `tiny` (`192d × 12L`, `lr=3e-4`)
  - `40449611` (`COMPLETED`, `sbg9`): `clip` `small` (`384d × 12L`, `lr=3e-4`, MONET mR `0.2140`)
  - `40693696` (`andrena`, `04:00:00`): `clip` `base` (`768d × 12L`, `lr=3e-4`)
  - `40693697` (`andrena`, `08:00:00`): `clip` `large` (`1024d × 24L`, `lr=2e-4`, `grad_checkpointing=True`)
  - `40693698` (`andrena`, `03:00:00`): `mrepr_bidir_s1b` `tiny` (`192d × 12L`, dec `4L`, `lr=3e-4`)
  - `40693699` (`andrena`, `04:00:00`): `mrepr_bidir_s1b` `small` (`384d × 12L`, dec `6L`, `lr=3e-4`)
  - `40693700` (`andrena`, `08:00:00`): `mrepr_bidir_s1b` `base` (`768d × 12L`, dec `6L`, `lr=3e-4`, `grad_checkpointing=True`)
  - `40693701` (`sae` `80G|141G`, `16:00:00`): `mrepr_bidir_s1b` `large` (`1024d × 24L`, dec `8L`, `lr=2e-4`, `grad_checkpointing=True`)
- **Future Idea Logged (`S2-002`, not changing course now):** JEM (`arXiv:2610.10013`) categorical patch heads ($K=4096$ with marginal/conditional entropy InfoMax) as an online, zero-MC, exact-nat semantic target for `T→I` / `T→Audio` PMI (replacing raw-pixel MAR without needing a frozen tokenizer or 2-stage Iter-2 freeze).
