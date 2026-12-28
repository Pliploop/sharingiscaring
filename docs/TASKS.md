# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- **S2-005 Two-Axis Scaling Program (Axis A: `T / S / B / L` Model Scale; Axis B: WSD `1M → 3.2M → 10M → 32M` Data Scale at `B=1024` 4-GPU DDP):** queued until pure generative PMI closes/crosses Base CLIP (`S2-004`), then run the locked flagship across parameter and data horizons against matched CLIP and CoCa (~720 A100-hrs / ~350 H200-hrs).
- **S1-003 Clean/Mixed Caption Control (`--caption-policy mixed`):** decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency on 50/50 alt-text + Florence-2 captions.
- **S1-005 Fluency-Matched Compositional Eval (SugarCrepe / Winoground) + Frozen Visual Linear Probing:** evaluate visual binding without language-prior inversion and test whether higher `RankMe` (`36.3` vs CLIP `29.9`) translates into stronger dense/classification visual features.
- **S3-001 Stage 3 Audio/Music Transfer:** transfer the locked single-stage generative PMI method to `AudioSetCaps`, `WavCaps`, `Song Describer`, and `FGMCaps` vs matched `CLAP`/`PLAP` (including controllable generative query sampling).

## Running
- **S2-006 Stage 2f Explicit `EqM-E` Multi-Mode Energy Field Base 25k MONET Shootout (`d=512`, `w_eqm=0.25`, W&B `stage2f-eqm-base`, `RDR-012`):**
  - `42142401` (`sic_s2f_eqmm`, `eqm_mrepr_ema_let85_rand32`): `Online EMA+LeT 85%` + `G=32` pure `SymKL` + `EqMEnergyHead(512)` (ZERO InfoNCE, `16.6 GB`, `~15.5h`, `+0.8 ms/step` overhead).
  - `42142402` (`sic_s2f_eqmc`, `eqm_clip`): exact ViT-B `MatchedCLIP` + `EqMEnergyHead(512)` (`6.0 GB`, `~4.6h`, completes real-image 2×2 matrix).
- **S2-004b Stage 2e Arm 2 (`41996926`, `sic_s2e_r64`, `sbg9`, ~1h remaining):** `ema_let100_rand64_symkl` (`0.1844` MONET @20k).

## Agent Done (Needs Review)
- **S0-004 CLIP-Limitations 2×2 Synthetic Verification (`42127517` + 3-seed & `d=8` `42132538`) & Real Flickr30K/COCO Baseline (`42133378`, `RDR-012`):**
  - **3-seed Synthetic (`d=16`, Verified):** `EqM-MRePR` beat both `CLIP` and clean `EqM-CLIP-w02` on Spec R@1 (`0.979±0.002` Full & Particle-ANN vs `0.923`/`0.921`), `SwapAttr` (`0.914±0.041` vs `0.523`/`0.514`), `"A OR B"` (`0.994` Full / `0.822` Part vs `0.511`), `"A AND B"` (`1.000`), `"A NOT B"` (`1.000`), Edit (`0.598` vs `0.396`), and Backbone `RankMe` (`37.44`).
  - **Real Flickr30K/COCO Baseline (6 Base 25k checkpoints):** Pure-PMI Stage 2 (`S2e Arm1`) already beat Base CLIP on real `"A NOT B"` (`0.3425` vs `0.2575` P@5, `3×` fewer violations) with `+21%` higher Backbone `RankMe`. All cosine checkpoints collapsed on real `"A OR B"` (`0–1%` Both@10).
- **S2-004b Stage 2e Pure-PMI `G=32` Winners (2/3 COMPLETED 25k, `RDR-011`):**
  - `41996925` (`S2e Arm1 Rand32`): new all-time single-stage pure-PMI MONET best **`0.2192`** (beating 3-stage Iter-3 `0.2184`; RRc `0.2646` = `98.3%` CLIP), `MH160 = 0.574/0.590`.
  - `41996927` (`S2e Arm3 UnbiasedHard32`): new all-time pure-PMI OOD best **Flickr `0.0905`** (RRc `0.1140` = `110.5%` CLIP) & **COCO `0.0531`** (`85.5%` CLIP).
- **S2-004 Stage 2d Pure-PMI Diagnostic Round (3/3 Canceled @16.5–19k after Step-15k Audit, `RDR-010 → RDR-011`):**
  - Caught exact math bug: packing 15 nearest neighbors into `batch_lme`'s `logsumexp` biased $\log \hat{P}(T_j)$ upward (`pmi_pos` `3.22 → 2.07`, `G_T` `0.083 → 0.054`, `RankMe` `32.4 → 27.6`), while Arm 2 (`D_KL` MI) blew up `pmi_neg` (`-12.6`) and Arm 3 (MDLM3) stalled at `gen_text = 6.43`. Positive signal preserved: pure `SymKL` + `w_t2i=0` lifted `repr_scale` (`9.9 → 12.6`), cut modality gap (`0.87 → 0.54`), and closed fast-to-slow lag (`FL160` fast `0.204 > 0.188` slow).
- **S2-003 Stage 2c Flagship Synthesis & Matched CoCa Control (3/3 COMPLETED 25k, `RDR-009`, W&B `stage2c-flagship-base`):**
  - **`CoCa + EMA-LeT Control` (`41750728`/`k9zx2taz`, `11h04m`):** crushed Base CLIP everywhere (`0.2943` MONET `+9.4%` / RR `0.3398`, `0.1188` Flickr `+15.1%` / RR `0.1596` `+54.7%`, `0.0740` COCO `+19.2%` > Large CLIP `0.0728`), proving our `Online EMA+LeT + 100% T→I + AR` generative backbone is super strong.
  - **`Online EMA+LeT + 100% T→I` (`41750726`/`6lfsor1y`, `14h44m`):** all-time single-stage best slow MH160 (`0.594`), Flickr bidir rerank (`0.1171 > 0.1160` = `113.5%` CLIP), RankMe (`36.3/29.1`), and `T→I` AUROC (`0.915/0.752`), while revealing the `SymKL`-vs-`MSE` `log_repr_scale` bug (`9.9–10.1` vs CLIP/CoCa `15.5–16.1`) and `w_t2i=0.5` `8.0`-pt lag (`0.514` vs `0.594`).
  - **`Online JEM + 100% T→I` (`41750727`/`3tk9esga`, `14h43m`, zero pixel anchor):** improved over 85% JEM on Flickr fast/RR (`0.0776` / `0.1036` > Base CLIP), COCO (`0.0444`), RankMe (`36.0/28.4`), and `T→I` AUROC (`0.760/0.610`).
- **S1-008b Large Iter-1 Pixel-MAR (`41481668`/`xeyku4gr`, COMPLETED 25k in `31h20m`, `0:0`):** finished the 4-point `T / S / B / L` pixel-MAR ladder (`0.1657` MONET = `52.1%` Large CLIP, `0.0645` Flickr, `0.0351` COCO, all-time best `SwapAttr 0.567/0.557`), confirming pixel-MAR flattens at `~52%` when data-starved at `3.2M` pairs.
- **S2-002 Stage 2b Six-Way Base Follow-Up Suite (5/6 COMPLETED 25k + Unified LeT canceled @15k, `RDR-008`, W&B `stage2b-let-jem-base`):** `Online EMA+LeT` from scratch (`0.2061` MONET / `0.1149` Flickr RR / `0.310` slow FL160) beat two-stage `Frozen Iter-2` everywhere at half compute; `Frozen Iter-3` beat CLIP on both MONET RR (`0.2699`) and Flickr RR (`0.1183`); `MI Weighting` and `Unified LeT` confirmed negative.
- **S2-001 Stage 2 Frozen Iter-2 3-Arm Base Shootout (3/3 COMPLETED 25k, `RDR-007`):** Arm 1 Hybrid LeT beat Base CLIP on Flickr30K reranking (`0.1143` vs `0.1032`), proving directional mixture likelihood drove the leap over Flow Control (`0.1362`).
- **S1-008 Best Iter-1 Recipe (`Tiny` `mdn2e202`, `Small` `co1yschw`, `Base` `uuvodm4a`, `Large` `xeyku4gr` — 4/4 Sizes COMPLETED 25k):** monotonic gap closure `T → S → B` (`46.5% → 51.7% → 54.2%` MONET; `70.3% → 77.5% → 80.5%` Flickr RR), flattening at `Large` (`52.1%`) under `3.2M` data budget.
- **S1-007b / S1-007 / S1-002 / S1-001 / S0-001..003:** earlier Stage 0/1 baselines, speedups, and workspace consolidation (see `docs/LEDGER.md`).

## Understood / Integrated
*(Only the researcher moves items here.)*
