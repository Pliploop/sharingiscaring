#!/bin/bash
#SBATCH --job-name=sic_s2e_smoke
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/stage2e-smoke-%j.log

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

echo "=== Stage 2e Pure-PMI Smoke | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

"$PY" -u - <<'PY'
import time, torch
from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import patchify_images

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True

B = 128
imgs = torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8, device="cuda")
tids = torch.randint(100, 25000, (B, 64), dtype=torch.long, device="cuda")
tmask = torch.zeros((B, 64), dtype=torch.bool, device="cuda")
tmask[:, :18] = True

for recipe in ("ema_let85_rand32_symkl", "ema_let100_rand64_symkl", "ema_let85_unbiased_hardblk32_symkl"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = Stage1LitModule(
        recipe=recipe, model_size="base", grad_checkpointing=True, compile_model=False
    ).cuda().train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4)
    times = []
    for st in range(4):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        x = imgs.permute(0, 3, 1, 2).float().mul_(1.0 / 127.5).sub_(1.0)
        patches = patchify_images(x, patch_size=16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.net(patches, tids, tmask, repr_weight_scale=1.0)
            loss = out["total"]
        assert torch.isfinite(loss), f"Non-finite loss for {recipe}: {out}"
        loss.backward()
        opt.step()
        m.net.update_ema(0.996)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    i2t_pos = float(out["pmi_i2t_pos"].item())
    est_h = (sum(times[1:]) / 3.0) * 25000 / 3600000.0 + 0.6
    print(
        f"[OK] {recipe:36s} | peak={peak_gb:5.2f} GB | step_ms={sum(times[1:])/3:6.1f} (~{est_h:4.1f}h/25k) | "
        f"loss={loss.item():.3f} | pmi_i2t={i2t_pos:.3f} | scale={float(out['repr_scale'].item()):.2f}",
        flush=True,
    )
    del m, opt
    torch.cuda.empty_cache()
PY
