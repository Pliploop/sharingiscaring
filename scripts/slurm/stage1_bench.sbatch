#!/bin/bash
#SBATCH --job-name=sic_s1_bench
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/bench-%j.log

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

echo "=== Bench Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

echo "=== 1. Live MONET 100% caption_original stream throughput (6 procs, im.draft, 24 batches x 128) ==="
"$PY" -u -c '
import time
from src.data.monet import MONETDataModule
dm = MONETDataModule(batch_size=128, caption_policy="original", smoke=False, num_workers=4, tokenizer_name="bert-base-uncased", max_text_len=64)
dm.setup()
dl = dm.train_dataloader()
it = iter(dl)
# Warmup 6 batches (one from each worker process)
b0 = next(it)
for _ in range(5):
    next(it)
print("Sample batch:", tuple(b0["images"].shape), b0["images"].dtype, "ids=", tuple(b0["input_ids"].shape), "cap0=", repr(b0["texts"][0][:75]), flush=True)
t0 = time.perf_counter()
n_b = 24
for _ in range(n_b):
    b = next(it)
dt = time.perf_counter() - t0
print(f"Stream throughput: {n_b/dt:.2f} batches/s ({n_b*128/dt:.0f} imgs/s, {dt/n_b*1000:.1f} ms/batch)", flush=True)
'

echo "=== 2. GPU step-time benchmark at B=128 (eager vs torch.compile) ==="
"$PY" -u -c '
import time, torch
from src.models.lit_stage1 import Stage1LitModule
from src.models.mrepr import patchify_images
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
device = torch.device("cuda")
B = 128
imgs_u8 = torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8, device=device)
ids = torch.randint(100, 10000, (B, 64), dtype=torch.long, device=device)
mask = torch.ones((B, 64), dtype=torch.bool, device=device)

def run_step(m, step):
    imgs = imgs_u8.permute(0, 3, 1, 2).float().mul_(1.0 / 127.5).sub_(1.0)
    patches = patchify_images(imgs, patch_size=16)
    if m.model_kind == "clip":
        return m.net(patches, ids, mask)["total"]
    run_mar = (step % 4 == 0)
    m.mcfg.w_t2i = m._base_w_t2i if run_mar else 0.0
    m.mcfg.w_i2i = m._base_w_i2i if run_mar else 0.0
    try:
        return m.net(patches, ids, mask, repr_weight_scale=1.0)["total"]
    finally:
        m.mcfg.w_t2i = m._base_w_t2i
        m.mcfg.w_i2i = m._base_w_i2i

for recipe in ("clip", "mrepr_ar_symkl_k15", "mrepr_bidir_ar_mar_k15"):
    for comp in (False, True):
        m = Stage1LitModule(recipe=recipe, max_steps=100, warmup_steps=10, compile_model=comp).to(device).train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=True)
        t_warm = time.perf_counter()
        for step in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = run_step(m, step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        warm_s = time.perf_counter() - t_warm
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(16):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = run_step(m, step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ms = dt / 16 * 1000
        eta_min = (25000 * dt / 16) / 60.0
        mem_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"{recipe:24s} compile={str(comp):5s} | {ms:6.1f} ms/step ({16/dt:5.2f} step/s) | 25k ETA={eta_min:5.1f} min | peak={mem_gb:4.1f} GB | warm={warm_s:.1f}s", flush=True)
        del m, opt
        torch.cuda.empty_cache()
'

echo "=== 3. Full Lightning smoke + eval callback check (compiled!) ==="
for recipe in clip mrepr_ar_symkl_k15 mrepr_bidir_ar_mar_k15; do
    echo "--- Lightning GPU smoke: $recipe ---"
    "$PY" -u src/train_stage1.py --recipe "$recipe" --smoke --no-wandb \
        --out-dir /gpfs/scratch/acw749/sharing_is_caring/smoke \
        --batch-size 16 --max-steps 4 --warmup-steps 2 --eval-every 4 --mar-t2i-every 2
done
echo "=== ALL BENCH + SMOKE CHECKS PASSED ==="
