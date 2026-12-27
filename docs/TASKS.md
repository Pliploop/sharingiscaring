# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- **S2-005 Two-Axis Scaling Program (Axis A: `T / S / B / L` Model Scale; Axis B: WSD `1M → 3.2M → 10M → 32M` Data Scale at `B=1024` 4-GPU DDP):** queued until pure generative PMI closes/crosses Base CLIP (`S2-004`), then run the locked flagship across parameter and data horizons against matched CLIP and CoCa (~720 A100-hrs / ~350 H200-hrs).
- **S1-003 Clean/Mixed Caption Control (`--caption-policy mixed`):** decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency on 50/50 alt-text + Florence-2 captions.
- **S1-005 Fluency-Matched Compositional Eval (SugarCrepe / Winoground) + Frozen Visual Linear Probing:** evaluate visual binding without language-prior inversion and test whether higher `RankMe` (`36.3` vs CLIP `29.9`) translates into stronger dense/classification visual features.
- **S3-001 Stage 3 Audio/Music Transfer:** transfer the locked single-stage generative PMI method to `AudioSetCaps`, `WavCaps`, `Song Describer`, and `FGMCaps` vs matched `CLAP`/`PLAP` (including controllable generative query sampling).

## Running
- **S2-004 Stage 2d Pure Generative PMI "Beat CLIP" Base Round (W&B `stage2d-pure-pmi-base`, `RDR-010`, 25k Base on `andrena`, zero InfoNCE, zero stopword lists):**
  - `41909569` (`sic_s2d_ar32`, `sbg14`, `ema_let_ar_hardblk_symkl`): `Online EMA+LeT` + `100%`-masked `T→I` gen loss (`w_t2i=0`) + pure `SymKL(τ=0.25)` + label-free hybrid hard+random `32×32` blocks (`K=31`, `16.6 GB`, `~15.0h`).
  - `41909570` (`sic_s2d_klmi32`, `sbg9`, `ema_let_ar_klmi_hardblk_symkl`): identical + exact per-position conditional MI $D_{\mathrm{KL}}$ token weighting inside sequence-level `batch_lme` (`18.4 GB`, `~15.1h`).
  - `41909571` (`sic_s2d_mdlm3`, `sbg9`, `ema_let_mdlm3_hardblk_symkl`): identical backbone + 3-partition Bidirectional Masked Text PMI (`MDLM`, `G=16` hybrid blocks, automatic Bayes-optimal stopword cancellation; `16.6 GB`, `~17.0h`).

## Agent Done (Needs Review)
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
