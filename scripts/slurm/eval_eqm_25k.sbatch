#!/bin/bash
#SBATCH --job-name=sic_eqm25k
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/eqm-clip-25k-vs-clip-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm
cd /data/home/acw749/SharingIsCaring

export PYTHONPATH=/data/home/acw749/SharingIsCaring
export HF_HOME=/gpfs/scratch/acw749/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== 25k Head-to-Head: EqM-CLIP (Particle Dropping) vs Base CLIP (Cosine) | Host=$(hostname) ==="

exec "$PY" -u scripts/eval_eqm_clip_25k_vs_clip.py \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_clip_25k_vs_clip_${SLURM_JOB_ID}.json"
