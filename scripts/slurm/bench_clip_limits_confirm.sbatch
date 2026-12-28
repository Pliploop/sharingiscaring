#!/bin/bash
#SBATCH --job-name=sic_eqm_conf
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/eqm-2x2-confirm-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm
cd /data/home/acw749/SharingIsCaring

export PYTHONPATH=/data/home/acw749/SharingIsCaring
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4

PY=/data/home/acw749/conda-envs/dyno/bin/python

echo "=== Synthetic Confirmation Pass (3 seeds + w_eqm=0.2 + backbone probe + Langevin + d=8 LIMIT) | Host=$(hostname) ==="

for S in 17 42 99; do
  echo ">>> Seed=$S (d=16) <<<"
  "$PY" -u scripts/bench_clip_limits_2x2.py \
      --steps 2500 --batch-size 128 --repr-dim 16 --lr 1e-3 --w-eqm 1.0 --seed "$S" \
      --variants CLIP EqM-CLIP EqM-CLIP-w02 MRePR EqM-MRePR \
      --out-json "/gpfs/scratch/acw749/sharing_is_caring/bench_eqm_confirm_d16_s${S}_${SLURM_JOB_ID}.json"
done

echo ">>> Tight Sign-Rank LIMIT Stress-Test (d=8, seed=17) <<<"
"$PY" -u scripts/bench_clip_limits_2x2.py \
    --steps 2500 --batch-size 128 --repr-dim 8 --lr 1e-3 --w-eqm 1.0 --seed 17 \
    --variants CLIP EqM-CLIP-w02 MRePR EqM-MRePR \
    --out-json "/gpfs/scratch/acw749/sharing_is_caring/bench_eqm_confirm_d8_s17_${SLURM_JOB_ID}.json"
