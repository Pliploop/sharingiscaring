# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- **S1-003 Clean/Mixed Caption Control (`--caption-policy mixed`):** decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency by comparing `clip` vs `mrepr_bidir_s1b` on 50/50 alt-text + Florence-2 captions.
- **S1-004 Step-Matched 45k CLIP Control:** provide an equal-step (`5.76M` pairs) CLIP baseline alongside our equal-compute 25k CLIP baseline for evaluating Stage 1b (`S1-002`).
- **S1-005 Fluency-Matched Compositional Eval (SugarCrepe / Winoground):** measure visual attribute/relation binding without the language-prior PMI inversion observed on ungrammatical `swap_order` foils.
- **S1-006 Larger-$K$ Cached-KV Cross-Attn & Pure-PMI vs CoCa Hybrid Control:** test whether $K=15 \to 63/127$ or a hybrid control isolates coarse instance-discrimination scaling from generative PMI geometry.
- **S2-001 Stage 2 Iter-2 Continuous Latent MAR (RePR §5.4):** freeze Stage 1 semantic patches as continuous MAR targets (and test online EMA/SIGReg continuous latent targets) to overcome raw-RGB pixel MAR semantic limits.
- **S2-002 JEM-style Categorical Patch Heads (`arXiv:2610.10013`) for Multimodal PMI:** replace raw-pixel MAR targets with online EMA $K=4096$ categorical patch distributions (high marginal + low conditional entropy InfoMax), giving zero-MC exact-nat `T→I` cross-entropy PMI without frozen external tokenizers.
- **S3-001 Stage 3 Audio/Music Transfer:** transfer the winning Multimodal RePR recipe to `AudioSetCaps` + `WavCaps` + `Song Describer` / `FGMCaps` / loudness-flat grounding vs `CLAP`/`PLAP`.

## Running
- **S1-007b Resumed `T / S / B / L` Scaling Ladder to 25k (`last.ckpt` -> `25k`, W&B `stage1-scaling-tsbl`):** complete the full 25k model-size scaling curves for `CLIP` vs `mrepr_bidir_s1b`.
  - `clip-B` (`20k→25k`): `41219160` (`andrena`), `clip-L` (`15k→25k`): `41219161` (`andrena`).
  - `mr-T` (`10k→25k`): `41219162`, `mr-B` (`10k→25k`): `41219163` (`andrena`), `mr-L` (`10k→25k`): `41219164` (`sae` `80G|141G`).
- **S1-008 Stage 1c (`mrepr_bidir_s1c`, `RDR-006`, 25k, W&B `stage1c-batchlme`):** test zero-extra-FLOP leave-one-out `batch_lme` PMI prior (`cond_drop=0.05`) + `repr_every=1` (`mar_t2i_every=4`) to close the `6–9 pt` amortization lag and OOD `null_media` prior gap.
  - `mrepr_bidir_s1c-S`: `41219165` (`andrena`, `6h`); `mrepr_bidir_s1c-B`: `41219166` (`andrena`, `24h`).

## Agent Done (Needs Review)
- **S1-007 Model-Size Scaling Ladder (`T / S / B / L`, 8/8 runs reached ≥10k; zero OOMs):** matched step-10k comparison shows **monotonic gap closure with scale** (`MONET` fast `MR/CLIP`: `0.318 (T) → 0.337 (S) → 0.357 (B) → 0.405 (L)`; reranked `0.461 → 0.586`; `B→L` `+26.8%` MRePR vs `+11.6%` CLIP on MONET and `+25.0%` vs `-2.6%` on COCO). Timed-out runs (`clip-B@20k`, `clip-L@15k`, `mr-T/B/L@10k`) all saved `last.ckpt` for optional resume.
- **S1-002 Stage 1b Gen-Warmup + Fixed `T→I` Scale (`40637246`, `40637247`, reached 40k/45k):** `mrepr_bidir_s1b` hit all-time MRePR bests (`MONET 0.1111 / RR 0.1585`, `Flickr 0.0485 / RR 0.0694` = `82.3%` of 25k CLIP, `slow_FL160_bank 0.260`, `SwapAttr 0.580/0.517`, `mar_pos/neg = +4.31/-1.73`). Exposed a `6–9 pt` amortization lag from `repr_every=4` and a large OOD advantage of `bank_prior_pmi` over `null_media`.
- **S1-001 Stage 1 MONET 25k Shootout (3/3 Complete: `40449611`, `40449612`, `40453360`):** `mrepr_bidir` (`0.1009` / Flickr `0.0432`) beat `mrepr_ar` (`0.0936` / `0.0332`) across every gallery even before the `T→I` fix; matched `clip` finished at `0.2140` / `0.0843`.
- **4-Tab Research Workspace (`docs/workspace/index.html` + `build.py`) & Decision Log (`RDR-001`–`RDR-005`):** synced Slides, Living Paper (with collapsible "What Didn't Work & Why"), Technical Report, and Kanban board.
- **Stage 1 Pipeline & Speedup Pass (`2ea4caf`, `7d845f9`):** FlashAttention SDPA $G_T$, static `.compile()` (`1.53×–2.71×`), `eager_eval()`, vectorized GPU `fast_auroc` (`427s -> 87s` eval), 100% `caption_original` multi-process stream (`3.16×`).
- **Stage 0 / 0b / 0c Synthetic Sanity Checks (`40435515`, `40437567`, `40439110`):** verified `SymKL_PPMI_cos` at $K=15$ (`RDR-003`), beat CLIP on synthetic fast & reranked retrieval, and confirmed `100.0%` slow $G_T$ swap binding.
- **Clean Detached Repo Scaffold (`38d7fee`) & Core `MultimodalRePR` (`src/models/mrepr.py`, 15/15 unit tests passing).**

## Understood / Integrated
*(Only the researcher moves items here.)*
