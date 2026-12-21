#!/bin/bash
#SBATCH --job-name=mrepr_stage0c
#SBATCH --partition=gpushort
#SBATCH --exclude=rdg1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=experiments/stage0_synthetic/slurm-0c-%j.log

set -euo pipefail
cd /data/home/acw749/SharingIsCaring
export PYTHONPATH=/data/home/acw749/SharingIsCaring
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
"$PY" -m pytest -v tests/
"$PY" -u experiments/stage0_synthetic/run_stage0c.py --steps 1200 --batch-size 64 --val-size 128 --lr 1e-3 --seed 0
