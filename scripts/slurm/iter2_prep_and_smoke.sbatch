#!/bin/bash
#SBATCH --job-name=sic_i2_prep
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/iter2-prep-%j.log

set -euo pipefail
mkdir -p /gpfs/scratch/acw749/sharing_is_caring/slurm /gpfs/scratch/acw749/sharing_is_caring/teachers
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
CKPT=/gpfs/scratch/acw749/sharing_is_caring/stage1/mrepr_bidir_s1c-vitb-b128-25k-41219166/checkpoints/last.ckpt
BUNDLE=/gpfs/scratch/acw749/sharing_is_caring/teachers/base_iter1_25k_teacher.pt

echo "=== Iter-2 Prep & Smoke | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

echo "=== 1. Building lightweight frozen Base Iter-1 teacher bundle (ref_bank zero-leakage stats + spherical k-means) ==="
"$PY" -u -m src.models.iter2_teacher --ckpt "$CKPT" --out "$BUNDLE" --num-codes 4096 --device cuda

echo "=== 2. Base (B=128, grad_checkpointing=True) VRAM + ms/step + PMI scale check across all 3 Frozen Iter-2 arms ==="
"$PY" -u - <<'PY'
import time, torch
from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import patchify_images

bundle = "/gpfs/scratch/acw749/sharing_is_caring/teachers/base_iter1_25k_teacher.pt"
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True

B = 128
imgs = torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8, device="cuda")
tids = torch.randint(100, 25000, (B, 64), dtype=torch.long, device="cuda")
tmask = torch.zeros((B, 64), dtype=torch.bool, device="cuda")
tmask[:, :18] = True

for recipe in ("iter2_let_img_ar_txt", "iter2_let_bidir", "iter2_flow_img_ar_txt"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lit = Stage1LitModule(
        recipe=recipe, model_size="base", grad_checkpointing=True,
        compile_model=False, teacher_bundle=bundle,
    ).cuda().train()
    opt = torch.optim.AdamW(lit.parameters(), lr=3e-4, foreach=True)
    x = imgs.permute(0, 3, 1, 2).float().mul_(1.0 / 127.5).sub_(1.0)
    patches = patchify_images(x, 16)
    times = []
    for step in range(4):
        torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mt = lit.extract_media_targets(patches)
            tt = lit.extract_text_targets(tids, tmask) if lit.mcfg.text_head_type == "let" else None
            out = lit.net(patches, tids, tmask, repr_weight_scale=1.0, media_targets=mt, text_targets=tt)
            loss = out["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lit.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        if step >= 1:
            times.append((time.time() - t0) * 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    ms = sum(times) / len(times)
    print(
        f"{recipe:24s} | {ms:6.1f} ms/step (25k ETA ~{ms*25000/3.6e6:.1f}h) | peak={peak_gb:5.1f} GB | "
        f"gen_t={out['gen_text'].item():.3f} gen_m={out['gen_media'].item():.3f} "
        f"i2t_pos={out['pmi_i2t_pos'].item():.3f} t2i_pos={out['pmi_t2i_pos'].item():.3f}",
        flush=True,
    )
    del lit, opt
PY

echo "=== 3. Full Lightning Smoke (train + fast/slow/rerank/comp eval) across all 3 Frozen Iter-2 Base arms ==="
for recipe in iter2_let_img_ar_txt iter2_let_bidir iter2_flow_img_ar_txt; do
    echo "--- Smoke: $recipe ---"
    "$PY" -u src/train_stage1.py --recipe "$recipe" --model-size base --grad-checkpointing \
        --teacher-bundle "$BUNDLE" --smoke --no-wandb \
        --out-dir /gpfs/scratch/acw749/sharing_is_caring/smoke_iter2 \
        --batch-size 16 --max-steps 4 --warmup-steps 2 --eval-every 4 --mar-t2i-every 2
done
echo "=== ALL FROZEN ITER-2 PREP & SMOKE CHECKS PASSED ==="
