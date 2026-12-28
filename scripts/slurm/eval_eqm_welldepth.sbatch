#!/bin/bash
#SBATCH --job-name=sic_eqm_wd
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:10:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/eqm-welldepth-or-%j.log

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

echo "=== EqM-E Well-Depth Normalization Test | Host=$(hostname) ==="
exec "$PY" -u scripts/eval_eqm_welldepth_or.py \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_welldepth_or_${SLURM_JOB_ID}.json"
