# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- **S2-005 Two-Axis Scaling Program (Axis A: `T / S / B / L` Model Scale; Axis B: WSD `1M → 3.2M → 10M → 32M` Data Scale at `B=1024` 4-GPU DDP):** run the locked Stage 2c flagship single-stage method across parameter and data horizons against matched CLIP and CoCa to test power-law slopes and crossover (~720 A100-hrs / ~350 H200-hrs).
- **S1-003 Clean/Mixed Caption Control (`--caption-policy mixed`):** decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency on 50/50 alt-text + Florence-2 captions.
- **S1-005 Fluency-Matched Compositional Eval (SugarCrepe / Winoground) + Frozen Visual Linear Probing:** evaluate visual binding without language-prior inversion and test whether higher `RankMe` (`35.7` vs CLIP `29.9`) translates into stronger dense/classification visual features.
- **S3-001 Stage 3 Audio/Music Transfer:** transfer the locked single-stage generative PMI method to `AudioSetCaps`, `WavCaps`, `Song Describer`, and `FGMCaps` vs matched `CLAP`/`PLAP` (including controllable generative query sampling).

## Running
- **S2-003 Stage 2c Flagship Single-Stage Synthesis & Matched CoCa Control (W&B `stage2c-flagship-base`, `RDR-009`, 25k Base on `andrena`, `mar_t2i_every=2`):**
  - `41750726` (`sic_s2c_ema100`, `online_ema_let_t2i100_ar_txt`): Flagship `Online EMA + LeT` + scale-matched (`match_i2t`) `100%`-masked `T→I` + online bidirectional reranking (`16.6 GB`, `2.20 s/step`).
  - `41750727` (`sic_s2c_jem100`, `online_jem_t2i100_ar_txt`): Pure-generative `Online JEM` (zero pixel anchor) + scale-matched `100%`-masked `T→I` + online bidirectional reranking (`18.6 GB`, `2.28 s/step`).
  - `41750728` (`sic_s2c_coca`, `coca_ema_let_control`): Matched `CoCa + EMA-LeT` control (identical encoders + visual EMA-LeT + `100%`-masked `T→I` + AR captioner, swapping only PMI factorization for InfoNCE; `13.7 GB`, `1.48 s/step`).
- **S1-008b Completing the 4-Point `T / S / B / L` Iter-1 Scaling Ladder (W&B `stage1c-batchlme`):** `Large` (`41481668`, `xeyku4gr`) RUNNING on `sae/rdg10` (step-20k MONET `0.1583` / RR `0.1975`, Flickr `0.0642` / RR `0.0840`, COCO `0.0338` `+21.1%` vs Base; ~6h left).

## Agent Done (Needs Review)
- **S2-002 Stage 2b Six-Way Base Follow-Up Suite (5/6 COMPLETED 25k + Unified LeT canceled @15k, `RDR-008`, W&B `stage2b-let-jem-base`):**
  - **`Online EMA + LeT` from scratch (`41600058`/`2ah70bvk`) beat two-stage `Frozen Iter-2` on every benchmark at half the compute:** MONET `0.2061` (RR `0.2612` = `97.1%` CLIP), Flickr `0.0875` (RR `0.1149` = `111.3%` CLIP), COCO `0.0523` (`84.2%` CLIP), all-time highest slow FL160 (`0.310`) and $G_T$ gain (`0.0971`).
  - **`Online JEM` from scratch (`41600059`/`lb7ue1ss`, zero pixel anchor):** `0.1921` MONET (`+31.8%` vs pixel Iter-1), `34.4` RankMe (> CLIP), zero collapse.
  - **`Frozen Iter-3` (`41600055`/`x2ucu8tx`):** matched/beat Base CLIP on *both* MONET rerank (`0.2699` vs `0.2691`) and Flickr rerank (`0.1183` vs `0.1032`, `+14.6%`); `0.2184` MONET fast (`81.2%` CLIP).
  - **`100%` Masked `T→I` (`41600056`/`jqcsnwf2`):** `4×` jump in `T→I` mR (`0.9185` MONET48 / `0.7232` OOD Flickr48 AUROC; `corr = 0.788 / 0.546`; slow MH160 `0.589 > 0.561`), and exposed the `sqrt(196)` `38`-nat scale bug (`+17.5 / -20.3`) fixed in `RDR-009`.
  - **Confirmed negatives:** `MI Token Weighting` (`41600057`, `0.1465` MONET) and `Unified LeT` (`41600060`, `0.0675` @ 15k, canceled).
- **S2-001 Stage 2 Frozen Iter-2 3-Arm Base Shootout (3/3 COMPLETED 25k, `RDR-007`, W&B `stage2-frozen-iter2-base`):** Arm 1 (Hybrid LeT-Image + Discrete AR Text, `41493602`/`dx2dba4v`) beat Base CLIP on zero-shot Flickr30K via top-20 reranking (`0.1143` vs `0.1032`, `+10.8%`), jumped `+38.1%` MONET (`0.2013` / `0.2540` RR) and `+67.8%` COCO (`0.0500`), while Flow Control (`0.1362`) regressed below Iter-1.
- **S1-008 Best Iter-1 Recipe (`Tiny` `mdn2e202`, `Small` `co1yschw`, `Base` `uuvodm4a` — 3/4 Sizes COMPLETED 25k):** monotonic gap closure against parameter-matched CLIP across all benchmarks (`T → S → B`: MONET `46.5% → 51.7% → 54.2%`, Flickr `50.2% → 59.1% → 61.1%`, Flickr rerank `72.6% → 77.5% → 80.5%`).
- **S1-007b Complete 25k `T / S / B / L` Scaling Ladder (8/8 COMPLETED 25k, continuous W&B IDs):** `CLIP` scales cleanly (`0.153 → 0.214 → 0.269 → 0.318`); diagnosed `repr_every=4` size-growing lag (`6.1 → 9.1 → 10.8 pts`).
- **S1-007 Initial Step-10k Model-Size Scaling Check (`T / S / B / L`):** first evidence of steeper generative scaling at Base → Large (`+26.8%` vs `+11.6%` CLIP on MONET; `+25.0%` vs `-2.6%` on COCO).
- **S1-002 Fixed Text→Image Scale + Reference-Bank Prior Validation (`40637246`, `40637247`):** fixed `150,000×` MAR scale bug and verified `bank_prior_pmi` OOD gain.
- **S1-001 Initial MONET 25k Shootout (`40449611`, `40449612`, `40453360`):** bidirectional generative PMI beat AR-only across every gallery.
- **4-Tab Research Workspace (`docs/workspace/index.html` + `build.py`) & Decision Log (`RDR-001`–`RDR-009`):** synced camera-ready Slides, Decision Board, Technical Report, and sleek Kanban.
- **Stage 1 Pipeline & Speedup Pass (`2ea4caf`, `7d845f9`):** FlashAttention SDPA $G_T$, static `.compile()` (`1.53×–2.71×`), vectorized GPU `fast_auroc` (`427s -> 87s`), 3.16× multi-process stream.
- **Stage 0 / 0b / 0c Synthetic Sanity Checks (`40435515`, `40437567`, `40439110`):** verified `SymKL_PPMI_cos` at $K=15$ (`RDR-003`), beat CLIP on synthetic fast & reranked retrieval, and confirmed `100.0%` slow $G_T$ swap binding.
- **Clean Detached Repo Scaffold (`38d7fee`) & Core `MultimodalRePR` (`src/models/mrepr.py`, 9/9 pipeline tests passing).**

## Understood / Integrated
*(Only the researcher moves items here.)*
