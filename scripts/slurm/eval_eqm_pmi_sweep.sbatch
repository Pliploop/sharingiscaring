#!/bin/bash
#SBATCH --job-name=sic_pmi_swp
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/eqm-pmi-25k-sweep-%j.log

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

echo "=== 25k EqM-PMI Particle-Count + 9-Optimizer Sweep | Host=$(hostname) ==="
exec "$PY" -u scripts/eval_eqm_pmi_25k_sweep.py \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/eval_eqm_pmi_25k_sweep_${SLURM_JOB_ID}.json"
