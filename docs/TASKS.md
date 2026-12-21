# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- Stage 2 Iter-2 continuous latent MAR: freeze Stage 1 $R_I$ patches as MAR targets (RePR §5.4).
- Stage 3 Audio/Music transfer: AudioSetCaps + WavCaps + Song Describer / FGMCaps / loudness-flat grounding.

## Running
- **Stage 1 MONET 25k shootout (100% `caption_original`, ViT-S/16, W&B `jul-guinot/Sharing-Is-Caring`):** test whether our top 2 MRePR recipes beat parameter-matched `CLIP` on fast retrieval, top-20 `bank_z` generative reranking, and compositional attribute/order binding across `monet_heldout` (`orig100`), `monet_florence`, `flickr30k`, and `coco`.
  - `clip` — SLURM `40449611` (`andrena`, 12 CPUs / 64G)
  - `mrepr_ar_symkl_k15` — SLURM `40449612` (`andrena`, 12 CPUs / 64G)
  - `mrepr_bidir_ar_mar_k15` — SLURM `40449613` (`sae`, 12 CPUs / 64G)

## Agent Done (Needs Review)
- Clean detached fork of core `nCLAP` primitives + borrowed `llm-retrieval` PMI/metrics utilities (`src/`, `tests/`, `docs/`).
- `MultimodalRePR` implementation (`src/models/mrepr.py`) with 12/12 unit tests passing.
- Stage 0 synthetic PMI sanity check (`job 40435515`, `experiments/stage0_synthetic/results.json`).
- Stage 0b synthetic PMI upgrades (`job 40437567`, `experiments/stage0_synthetic/results_0b.json`): 4 MRePR variants beat `InfoNCE_CLIP` on simple compositional world (`ClippedPMI_mean_K7` `57.0%`, `NegFree_VocabPMI_K0` `56.6%`, `SymKL_PPMI_K15_cos` `55.9%`/`58.2%` rerank vs CLIP `53.5%`).
- Stage 0c realism stress test & `K`-plateau (`job 40439110`, `experiments/stage0_synthetic/results_0c.json`): `SymKL_PPMI_cos` plateaus at **`K=15`** (`85.9%` fast / `90.2%` reranked vs CLIP `87.1%`); **all slow $G_T$ hit `100.0%` compositional binding** vs `50.8%` for CLIP & fast encoders; unregistered MAR hits `0.9352` AUROC.
- Stage 1 MONET 224×224 cache + offline BERT smoke check (`scripts/check_monet_ready.py`).

## Understood / Integrated
*(Only the researcher moves items here.)*
