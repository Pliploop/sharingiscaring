# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- Stage 1 MONET 10k–20k diagnostic: port top Stage 0b winners (`ClippedPMI_mean_K7`, `SymKL_PPMI_K15_cos`, `Bidir_SymKL_AR+MAR`, and batch-token-sampled `NegFree_VocabPMI_K0`) to the curated MONET pipeline and compare fast + slow reranking against matched `CLIP` / `PLIP` ViT-B/16 controls on MONET held-out, COCO, and Flickr30K.
- Stage 2 Iter-2 continuous latent MAR: freeze Stage 1 $R_I$ patches as MAR targets (RePR §5.4).
- Stage 3 Audio/Music transfer: AudioSetCaps + WavCaps + Song Describer / FGMCaps / loudness-flat grounding.

## Running
*(None)*

## Agent Done (Needs Review)
- Clean detached fork of core `nCLAP` primitives + borrowed `llm-retrieval` PMI/metrics utilities (`src/`, `tests/`, `docs/`).
- `MultimodalRePR` implementation (`src/models/mrepr.py`) with 12/12 unit tests passing.
- Stage 0 synthetic PMI sanity check (`job 40435515`, `experiments/stage0_synthetic/results.json`).
- Stage 0b synthetic PMI upgrades (`job 40437567`, `experiments/stage0_synthetic/results_0b.json`): 4 MRePR variants beat `InfoNCE_CLIP` on simple compositional world (`ClippedPMI_mean_K7` `57.0%`, `NegFree_VocabPMI_K0` `56.6%`, `SymKL_PPMI_K15_cos` `55.9%`/`58.2%` rerank vs CLIP `53.5%`).
- Stage 0c realism stress test & `K`-plateau (`job 40439110`, `experiments/stage0_synthetic/results_0c.json`): `SymKL_PPMI_cos` plateaus at **`K=15`** (`85.9%` fast / `90.2%` reranked vs CLIP `87.1%`); **all slow $G_T$ hit `100.0%` compositional binding** vs `50.8%` for CLIP & fast encoders; unregistered MAR hits `0.9352` AUROC.
- Stage 1 MONET 224×224 cache + offline BERT smoke check (`scripts/check_monet_ready.py`).

## Understood / Integrated
*(Only the researcher moves items here.)*
