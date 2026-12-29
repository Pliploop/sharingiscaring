#!/bin/bash
#SBATCH --job-name=sic_demo_exp
#SBATCH --partition=gpushort
#SBATCH --account=pilot
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/export-demo-%j.log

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

echo "=== Exporting Real 25k EqM Particle Demo Data | Host=$(hostname) ==="
exec "$PY" -u scripts/export_particle_demo_data.py \
    --out-json /data/home/acw749/SharingIsCaring/docs/demo/demo_data.json
