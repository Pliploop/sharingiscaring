#!/bin/bash
#SBATCH --job-name=sic_eqm_2x2
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/eqm-2x2-bench-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm
cd /data/home/acw749/SharingIsCaring

export PYTHONPATH=/data/home/acw749/SharingIsCaring
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== CLIP-Limitations 2x2 Benchmark | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

exec "$PY" -u scripts/bench_clip_limits_2x2.py \
    --steps 2500 \
    --batch-size 128 \
    --repr-dim 16 \
    --lr 1e-3 \
    --w-eqm 1.0 \
    --seed 17 \
    --out-json /gpfs/scratch/acw749/sharing_is_caring/bench_clip_limits_2x2_${SLURM_JOB_ID}.json
