# SharingIsCaring — Multimodal Generative Representation Learning via PMI Factorization

A clean, detached research codebase forked from core primitives of `nCLAP` (`RoPEViT`, `GenViT`/`FlowHead`, patch/text frontends, `CLAPLoss`) and evaluation/PMI tools from `llm-retrieval` (exact PMI scoring, stopword/content-word masking, bank-calibrated `bank_z` reranking, retrieval metrics).

## Research Goal

Unify generative modeling and multimodal representation learning through **explicit Pointwise Mutual Information (PMI) factorization** (extending RePR, arXiv:2610.20533, to multimodal image–text and audio–text learning):

- **Media generator $G_I$ (MAR):** Continuous MAE encoder/decoder + `FlowHead` diffusion MLP over image patches (and later Iter-2 latents / audio mel patches), optionally conditioned on text $T$ (with modality dropout). Provides $I \leftrightarrow I$ and $T \to I$ PMI.
- **Text generator $G_T$ (Discrete AR or MaskGIT/MDLM):** Discrete token generator over text tokens, optionally conditioned on image/audio $I$ (with modality dropout). Provides $T \leftrightarrow T$ and $I \to T$ PMI in exact nats.
- **Representation encoders $R_I, R_T$:** Amortize the generators' graded PMI (across both matched and $K$ off-diagonal mismatched pairs, without InfoNCE false-negative bias) into fast $O(P+Q)$ embeddings, while retaining $G_T, G_I$ for calibrated $O(K)$ generative reranking and local grounding.

## Layout

```text
.
├── src/
│   ├── models/         # MultimodalRePR (mrepr.py), CLAP baseline (clap.py), BaseModule
│   ├── networks/       # RoPEViT, TokenTower, GenViT/FlowHead (MAR), patch/text frontends
│   ├── pmi/            # Borrowed llm-retrieval PMI/reranking/content-word/retrieval metrics
│   ├── callbacks/      # MAWeightUpdate (optional generator EMA for sampling)
│   └── utils/          # Masking helpers, schedulers, losses, Hydra/Dora utilities
├── experiments/
│   └── stage0_synthetic/  # Analytical ground-truth PMI sanity checks (off-diag K, FN, watermark)
├── configs/            # Minimal Hydra/Dora configuration scaffold
├── tests/              # Unit & mathematical contract tests
└── docs/               # LEDGER.md, DECISIONS.md, TASKS.md
```

## Quickstart

```bash
/data/home/acw749/conda-envs/dyno/bin/python -m pytest tests/
/data/home/acw749/conda-envs/dyno/bin/python experiments/stage0_synthetic/run_sanity.py
```
