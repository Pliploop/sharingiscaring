#!/bin/bash
#SBATCH --job-name=sic_syn_pmw
#SBATCH --partition=gpushort
#SBATCH --account=pilot
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/bench-eqm-pmimw-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm
cd /data/home/acw749/SharingIsCaring

export PYTHONPATH=/data/home/acw749/SharingIsCaring
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== Synthetic Benchmark: Old Diag EqM vs Sym+Detach vs Full-PMI Multi-Well (d=16 & d=8) | Host=$(hostname) ==="

"$PY" -u scripts/bench_clip_limits_2x2.py \
    --steps 2500 --batch-size 128 --repr-dim 16 --lr 1e-3 --w-eqm 0.25 --seed 17 \
    --variants CLIP EqM-CLIP-w02 EqM-CLIP-SymDet EqM-MRePR EqM-MRePR-SymDet EqM-MRePR-PMIMW-t10 EqM-MRePR-PMIMW-t05 EqM-MRePR-PMIMW-t035 \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/bench_eqm_pmimw_d16_${SLURM_JOB_ID}.json"

echo ""
echo "=== Tight d=8 LIMIT Stress-Test ==="

"$PY" -u scripts/bench_clip_limits_2x2.py \
    --steps 2500 --batch-size 128 --repr-dim 8 --lr 1e-3 --w-eqm 0.25 --seed 17 \
    --variants CLIP EqM-CLIP-SymDet EqM-MRePR EqM-MRePR-SymDet EqM-MRePR-PMIMW-t10 EqM-MRePR-PMIMW-t05 EqM-MRePR-PMIMW-t035 \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/bench_eqm_pmimw_d8_${SLURM_JOB_ID}.json"
