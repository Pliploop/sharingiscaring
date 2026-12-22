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
- **S1-001 Stage 1 MONET 25k Shootout (`mrepr_bidir_ar_mar_k15` finishing):**
  - `mrepr_bidir_ar_mar_k15` — SLURM `40453360` (`andrena`, `sbg13`, past step 12.5k/25k, ~2h left; W&B `vmyd6qxd`).
- **S1-002 Stage 1b MONET 45k Fix Bundle (`RDR-005`: 20k gen warmup + 25k lazy RePR `every=4`, exact full-image MAR `T→I` sum scale, `kl_temp=0.35`, 0% image masking, `cond_drop=0.1`):**
  - `mrepr_ar_s1b` — SLURM `40637246` (`andrena`, `sbg20`, running).
  - `mrepr_bidir_s1b` — SLURM `40637247` (`andrena`, `sbg11`, running).
- **S1-007 Model-Size Scaling Ladder (`T / S / B / L`, 25k steps, `gen_warmup=0`, W&B group `stage1-scaling-tsbl`):** measure parameter scaling exponent $\alpha_N$ of matched `CLIP` vs fixed `mrepr_bidir_s1b` (`repr_every=4`, `mar_t2i_every=1`) on identical 100% `caption_original` MONET data.
  - `clip` — `T`: `40693695`, `S`: `40449611` (done), `B`: `40693696`, `L`: `40693697` (`andrena`).
  - `mrepr_bidir_s1b` — `T`: `40693698`, `S`: `40693699`, `B`: `40693700` (`andrena`), `L`: `40693701` (`sae` 80G/141G).

## Agent Done (Needs Review)
- **S1-001 Completed 25k Runs (`clip` `40449611` & `mrepr_ar_symkl_k15` `40449612`) + Diagnostic Post-Mortem:** matched CLIP (`0.2140` MONET mR) beats `mrepr_ar_k15` (`0.0936`, reranked `0.1215`); diagnostics prove ~100% amortization fidelity (`0.377` vs `0.372`) with weak scratch $G_T$ (`0.044 nats/tok`) as bottleneck, and uncover `150,000×` MAR `T→I` scale bug (`RDR-005`).
- **4-Tab Research Workspace (`docs/workspace/index.html` + `build.py`) & Decision Log (`RDR-001`–`RDR-005`):** synced Slides, Living Paper (with collapsible "What Didn't Work & Why"), Technical Report, and Kanban board.
- **Stage 1 Pipeline & Speedup Pass (`2ea4caf`, `7d845f9`):** FlashAttention SDPA $G_T$, static `.compile()` (`1.53×–2.71×`), `eager_eval()`, vectorized GPU `fast_auroc` (`427s -> 87s` eval), 100% `caption_original` multi-process stream (`3.16×`).
- **Stage 0 / 0b / 0c Synthetic Sanity Checks (`40435515`, `40437567`, `40439110`):** verified `SymKL_PPMI_cos` at $K=15$ (`RDR-003`), beat CLIP on synthetic fast & reranked retrieval, and confirmed `100.0%` slow $G_T$ swap binding.
- **Clean Detached Repo Scaffold (`38d7fee`) & Core `MultimodalRePR` (`src/models/mrepr.py`, 15/15 unit tests passing).**

## Understood / Integrated
*(Only the researcher moves items here.)*
