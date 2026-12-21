#!/bin/bash
#SBATCH --job-name=sic_stage1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/%x-%j.log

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
export WANDB_DISABLE_CODE=true
export WANDB_CONSOLE=off
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/data/home/acw749/conda-envs/dyno/bin/python
RECIPE="${1:?Usage: sbatch stage1_monet.sbatch <recipe> [extra args...]}"
shift

echo "=== Stage 1 | Recipe=$RECIPE | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
exec "$PY" -u src/train_stage1.py --recipe "$RECIPE" "$@"
