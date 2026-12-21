# CLAUDE.md

Multimodal Generative Representation Learning via PMI Factorization (Multimodal RePR).
Clean detached fork of core primitives from `../nCLAP` + PMI/reranking utilities from `../llm-retrieval`.

## Environment & Commands

- Python env: `/data/home/acw749/conda-envs/dyno/bin/python` (PyTorch 2.5.1+cu124, timm, transformers, lightning, hydra)
- Tests: `/data/home/acw749/conda-envs/dyno/bin/python -m pytest tests/`
- Stage 0 synthetic sanity check: `/data/home/acw749/conda-envs/dyno/bin/python experiments/stage0_synthetic/run_sanity.py`
- SLURM partitions: `gpushort` (1h A100-80GB), `andrena` (`-A pilot_andrena`), `sae` (`-A pilot_sae_gpu`), `apini` (H200/L40S).

## Conventions

- Keep `../nCLAP` and `../llm-retrieval` strictly read-only.
- Log every experiment in `docs/LEDGER.md` and every methodological pivot in `docs/DECISIONS.md`.
- Maintain strict epistemic hygiene: separate observations from interpretations, keep maturity tags, and never hide negative/null ablations.
