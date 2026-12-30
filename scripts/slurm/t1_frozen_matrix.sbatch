#!/bin/bash
#SBATCH --job-name=sic_t1_mat
#SBATCH --account=pilot_andrena
#SBATCH --partition=andrena
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/t1-%x-%j.log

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
ARM="${1:?Usage: sbatch t1_frozen_matrix.sbatch <arm> [extra args...]}"
shift

echo "=== T1 Frozen-Teacher Matrix | Arm=$ARM | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
exec "$PY" -u scripts/train_t1_frozen_teacher_matrix.py --arm "$ARM" "$@"
