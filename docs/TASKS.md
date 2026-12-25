# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- **S2-003 Flagship Single-Stage Synthesis (After Current 25k Batch):** combine the winning online visual objective (`Online EMA + LeT` or `Online JEM`, or `Unified LeT`) with `100%` Masked `Text→Image` and **bidirectional slow reranking** (`PMI_{I→T} + PMI_{T→I}`), keeping the method sleek and purely generative.
- **S2-004 Matched CoCa + EMA-LeT Control:** identical visual EMA-LeT + captioning backbone, swapping only our PMI factorization for InfoNCE, to isolate what explicit bidirectional PMI factorization uniquely buys.
- **S2-005 Two-Axis Scaling Program (Axis A: `T / S / B / L` Model Scale; Axis B: WSD `1M → 3.2M → 10M → 25M` Data Scale):** run our locked flagship single-stage method across parameter and data horizons against matched CLIP (and CoCa) to test steeper generative scaling and fast-retrieval crossover.
- **S1-003 Clean/Mixed Caption Control (`--caption-policy mixed`):** decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency on 50/50 alt-text + Florence-2 captions.
- **S1-005 Fluency-Matched Compositional Eval (SugarCrepe / Winoground) + Frozen Visual Linear Probing:** evaluate visual binding without language-prior inversion and test whether higher `RankMe` translates into stronger dense/classification visual features.
- **S3-001 Stage 3 Audio/Music Transfer:** transfer the locked single-stage generative PMI method to `AudioSetCaps`, `WavCaps`, `Song Describer`, and `FGMCaps` vs matched `CLAP`/`PLAP` (including controllable generative query sampling).

## Running
- **S2-002 Stage 2b Six-Way Base Suite (W&B `stage2b-let-jem-base`, `RDR-008`, 25k Base on `andrena` — Step 5k Snapshot In!):**
  - `41600056` (`jqcsnwf2`, `100%` Masked `T→I`): **5k breakthrough** — `T→I` OOD Flickr48 AUROC `0.497 → 0.707`, MONET48 `0.609 → 0.900`, `corr(T→I,I→T)` `0.723/0.547`, MONET `0.0858`, COCO `0.0200` (`90.5%` of Base CLIP fast).
  - `41600058` (`2ah70bvk`, `Online EMA + LeT` from scratch): **5k breakthrough** — `0.0801` MONET (`+50.8%` vs pixel Iter-1, tied with Frozen Iter-2), Flickr rerank `0.0531` (> Base CLIP `0.0485`) with zero frozen teacher.
  - `41600055` (`x2ucu8tx`, `Frozen Iter-3`): 5k MONET `0.0836`, strongest slow bank `0.407` & `RankMe_I = 25.6`.
  - `41600059` (`lb7ue1ss`, `Online JEM` from scratch): 5k MONET `0.0720` (`+35.6%` vs Iter-1), `RankMe_I = 23.6` (> Base CLIP), zero collapse.
  - `41600057` (`foi17dro`, `MI Token Weighting`): 5k MONET `0.0688` (trailing unweighted `0.0802` due to noisy early weights).
  - `41600060` (`llz1hnf0`, `From-Scratch Unified LeT + Decoupled Student`): running (`4h+`, approaching step 5k).
- **S1-008b Completing the 4-Point `T / S / B / L` Iter-1 Scaling Ladder (W&B `stage1c-batchlme`):** `Large` (`41481668`, `xeyku4gr`) RUNNING on `sae` (`rdg10`, `10h17m` in; 5k MONET `0.0575`, Flickr `0.0284` / rerank `0.0379`).

## Agent Done (Needs Review)
- **S2-001 Stage 2 Frozen Iter-2 3-Arm Base Shootout (3/3 COMPLETED 25k, `RDR-007`, W&B `stage2-frozen-iter2-base`):** **Arm 1 (Hybrid LeT-Image + Discrete AR Text, `41493602`/`dx2dba4v`) beat Base CLIP outright on zero-shot Flickr30K via top-20 reranking (`0.1143` vs `0.1032`, `+10.8%`)** and jumped `+38.1%` MONET (`0.2013` fast / `0.2520` reranked = `93.6%` of Base CLIP), `+67.8%` COCO (`0.0500` = `80.5%` of Base CLIP), and `+60.3%` $G_T$ visual gain (`0.0949 nats/tok`). Arm 2 (Bidir Continuous LeT, `41493603`/`i3vtlp8u`) beat Iter-1 (`0.1543`) with zero lag (`0.466/0.467`) but hit the Iter-1 text-teacher ceiling; Arm 3 (Flow-Matching Control, `41493604`/`3hy4x41c`) regressed (`0.1362`), proving **LeT's directional mixture head — not just latent targets — drove the breakthrough**.
- **S1-008 Best Iter-1 Recipe (`Tiny` `mdn2e202`, `Small` `co1yschw`, `Base` `uuvodm4a` — 3/4 Sizes COMPLETED 25k):** monotonic gap closure against parameter-matched CLIP across all benchmarks (`T → S → B`: MONET `46.5% → 51.7% → 54.2%`, Flickr `50.2% → 59.1% → 61.1%`, Flickr rerank `72.6% → 77.5% → 80.5%`), zero lag on Tiny (`0.352` fast vs `0.342` slow bank), and Base `SwapAttr` (`0.553/0.530`) beating Base & Large CLIP.
- **S1-007b Complete 25k `T / S / B / L` Scaling Ladder (8/8 COMPLETED 25k, continuous W&B IDs):** `CLIP` scales cleanly without saturating (`0.153 → 0.214 → 0.269 → 0.318`); `s1b`'s fast ratio stayed flat (`~0.38–0.41`) because `repr_every=4` lag grew with model size (`6.1 → 9.1 → 10.8 pts` on `MH160`), even while slow `bank_pmi` scaled strongly (`0.347 → 0.451 → 0.509 → 0.537` MONET160; `0.138 → 0.208 → 0.241 → 0.268` Flickr160).
- **S1-007 Model-Size Scaling Ladder (`T / S / B / L`, 8/8 runs reached ≥10k; zero OOMs):** matched step-10k comparison shows **monotonic gap closure with scale** (`MONET` fast `MR/CLIP`: `0.318 (T) → 0.337 (S) → 0.357 (B) → 0.405 (L)`; reranked `0.461 → 0.586`; `B→L` `+26.8%` MRePR vs `+11.6%` CLIP on MONET and `+25.0%` vs `-2.6%` on COCO). Timed-out runs (`clip-B@20k`, `clip-L@15k`, `mr-T/B/L@10k`) all saved `last.ckpt` for optional resume.
- **S1-002 Stage 1b Gen-Warmup + Fixed `T→I` Scale (`40637246`, `40637247`, reached 40k/45k):** `mrepr_bidir_s1b` hit all-time MRePR bests (`MONET 0.1111 / RR 0.1585`, `Flickr 0.0485 / RR 0.0694` = `82.3%` of 25k CLIP, `slow_FL160_bank 0.260`, `SwapAttr 0.580/0.517`, `mar_pos/neg = +4.31/-1.73`). Exposed a `6–9 pt` amortization lag from `repr_every=4` and a large OOD advantage of `bank_prior_pmi` over `null_media`.
- **S1-001 Stage 1 MONET 25k Shootout (3/3 Complete: `40449611`, `40449612`, `40453360`):** `mrepr_bidir` (`0.1009` / Flickr `0.0432`) beat `mrepr_ar` (`0.0936` / `0.0332`) across every gallery even before the `T→I` fix; matched `clip` finished at `0.2140` / `0.0843`.
- **4-Tab Research Workspace (`docs/workspace/index.html` + `build.py`) & Decision Log (`RDR-001`–`RDR-005`):** synced Slides, Living Paper (with collapsible "What Didn't Work & Why"), Technical Report, and Kanban board.
- **Stage 1 Pipeline & Speedup Pass (`2ea4caf`, `7d845f9`):** FlashAttention SDPA $G_T$, static `.compile()` (`1.53×–2.71×`), `eager_eval()`, vectorized GPU `fast_auroc` (`427s -> 87s` eval), 100% `caption_original` multi-process stream (`3.16×`).
- **Stage 0 / 0b / 0c Synthetic Sanity Checks (`40435515`, `40437567`, `40439110`):** verified `SymKL_PPMI_cos` at $K=15$ (`RDR-003`), beat CLIP on synthetic fast & reranked retrieval, and confirmed `100.0%` slow $G_T$ swap binding.
- **Clean Detached Repo Scaffold (`38d7fee`) & Core `MultimodalRePR` (`src/models/mrepr.py`, 15/15 unit tests passing).**

## Understood / Integrated
*(Only the researcher moves items here.)*
