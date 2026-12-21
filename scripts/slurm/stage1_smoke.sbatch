#!/bin/bash
#SBATCH --job-name=sic_s1_smoke
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/smoke-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm
cd /data/home/acw749/SharingIsCaring

export PYTHONPATH=/data/home/acw749/SharingIsCaring
export HF_HOME=/gpfs/scratch/acw749/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== Compiled-Train + Eager-Eval Smoke | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
for recipe in clip mrepr_ar_symkl_k15 mrepr_bidir_ar_mar_k15; do
    echo "=== Lightning GPU smoke (compiled train + eager eval): $recipe ==="
    "$PY" -u src/train_stage1.py --recipe "$recipe" --smoke --no-wandb \
        --out-dir /gpfs/scratch/acw749/sharing_is_caring/smoke \
        --batch-size 16 --max-steps 4 --warmup-steps 2 --eval-every 4 --mar-t2i-every 2
done
echo "=== ALL COMPILED-TRAIN + EAGER-EVAL SMOKE CHECKS PASSED ==="
