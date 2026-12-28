#!/bin/bash
#SBATCH --job-name=sic_s2f_smoke
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/stage2f-eqm-smoke-%j.log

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

echo "=== Stage 2f EqM-E Base (d=512) Smoke | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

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

for recipe in ("eqm_mrepr_ema_let85_rand32", "eqm_clip"):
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
        if hasattr(m.net, "update_ema") and m.mcfg.online_ema_mode != "none":
            m.net.update_ema(0.996)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    est_h = (sum(times[1:]) / 3.0) * 25000 / 3600000.0 + 0.8
    print(
        f"[OK] {recipe:30s} | d={m.mcfg.repr_dim} | peak={peak_gb:5.2f} GB | "
        f"step_ms={sum(times[1:])/3:6.1f} (~{est_h:4.1f}h/25k) | loss={loss.item():.3f} | eqm={float(out['eqm'].item()):.3f}",
        flush=True,
    )

    # Benchmark COCO-scale (5000 x 25000) full score_matrix eval speed in bf16!
    if recipe == "eqm_mrepr_ema_let85_rand32":
        m.eval()
        zi = torch.randn(5000, 512, device="cuda")
        zt = torch.randn(25000, 512, device="cuda")
        torch.cuda.synchronize()
        t_ev = time.perf_counter()
        S_coco = m.fast_similarity_from_embeds(zi, zt, mode="native")
        torch.cuda.synchronize()
        print(f"[EVAL OK] COCO 5000x25000 EqM score_matrix: {time.perf_counter() - t_ev:.2f}s | shape={tuple(S_coco.shape)}", flush=True)
        del zi, zt, S_coco

    del m, opt
    torch.cuda.empty_cache()
PY
