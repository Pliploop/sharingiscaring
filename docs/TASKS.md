# Tasks — SharingIsCaring (Multimodal RePR)

## Backlog
- Stage 0b quick follow-up (5 min on `gpushort`): test `pmi_norm="mean"` / `"sqrt"`, multi-patch averaged `pmi_t2i` (`~keep_b` instead of single `target_p`), and a non-position-shifting watermark test.
- Stage 1 MONET 10k–20k diagnostic: test raw-pixel MAR $T \to I$ PMI signal vs discrete AR/MDLM $I \to T$ PMI, and compare fast + slow reranking against matched `CLIP` / `PLIP` controls.
- Stage 2 Iter-2 continuous latent MAR: freeze Stage 1 $R_I$ patches as MAR targets (RePR §5.4).
- Stage 3 Audio/Music transfer: AudioSetCaps + WavCaps + Song Describer / FGMCaps / loudness-flat grounding.

## Running
*(None)*

## Agent Done (Needs Review)
- Clean detached fork of core `nCLAP` primitives + borrowed `llm-retrieval` PMI/metrics utilities (`src/`, `tests/`, `docs/`).
- `MultimodalRePR` implementation (`src/models/mrepr.py`) with 10/10 unit tests passing.
- Stage 0 synthetic PMI sanity check (`job 40435515`, `experiments/stage0_synthetic/results.json`) across 9 arms (`InfoNCE`, `K=0/3/7`, `AR` vs `MDLM`, `MAR T->I`, `Bidir AR+MAR`, and Watermark Suite B).
- Stage 1 MONET 224×224 cache + offline BERT smoke check (`scripts/check_monet_ready.py`).

## Understood / Integrated
*(Only the researcher moves items here.)*
