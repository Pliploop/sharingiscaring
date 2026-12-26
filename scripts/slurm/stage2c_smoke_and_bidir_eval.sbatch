#!/bin/bash
#SBATCH --job-name=sic_s2c_smoke
#SBATCH --partition=andrena
#SBATCH --account=pilot_andrena
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/gpfs/scratch/acw749/sharing_is_caring/slurm/stage2c-smoke-%j.log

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

echo "=== Stage 2c Smoke + Offline Bidir Rerank | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

echo "=== 1. Base (B=128, grad_checkpointing=True) VRAM + speed smoke across 3 Stage 2c recipes ==="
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

for recipe in ("online_ema_let_t2i100_ar_txt", "online_jem_t2i100_ar_txt", "coca_ema_let_control"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = Stage1LitModule(
        recipe=recipe, model_size="base", grad_checkpointing=True, compile_model=False, mar_t2i_every_n_steps=2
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
    i2t_pos = float(out["pmi_i2t_pos"].item()) if "pmi_i2t_pos" in out else float("nan")
    t2i_pos = float(out["pmi_t2i_pos"].item()) if "pmi_t2i_pos" in out else float("nan")
    nce_v = float(out["infonce"].item()) if "infonce" in out else float("nan")
    print(
        f"[OK] {recipe:30s} | peak={peak_gb:5.2f} GB | step_ms={sum(times[1:])/3:6.1f} | "
        f"loss={loss.item():.3f} | pmi_i2t={i2t_pos:.3f} | pmi_t2i={t2i_pos:.3f} | nce={nce_v:.3f}",
        flush=True,
    )
    del m, opt
    torch.cuda.empty_cache()
PY

echo "=== 2. Offline Bidirectional Reranking Check on 41600056 (Iter-2 + 100% Masked T->I, 25k ckpt) ==="
"$PY" -u - <<'PY'
import json, time, torch
from pathlib import Path
from src.callbacks.stage1_eval import Stage1EvalCallback, _rerank_topk_bidir, _rerank_topk_directional
from src.data.monet import load_eval_galleries
from src.models.lit_stage1 import Stage1LitModule
from src.pmi import retrieval_metrics

ckpt = "/gpfs/scratch/acw749/sharing_is_caring/stage2b/iter2_let_img_t2i100_ar_txt-vitb-b128-25k-41600056/checkpoints/last.ckpt"
teacher = "/gpfs/scratch/acw749/sharing_is_caring/teachers/base_iter1_25k_teacher.pt"
m = Stage1LitModule.load_from_checkpoint(ckpt, map_location="cuda", compile_model=False, teacher_bundle=teacher).cuda().eval()

gals, _, _ = load_eval_galleries()
ref_rows = gals["ref_bank"]
ref_imgs = [r[0] for r in ref_rows[:64]]
ref_caps = [r[1][0] for r in ref_rows[:64]]
z_ref_i = m.encode_images_list(ref_imgs)
z_ref_t = m.encode_texts_list(ref_caps)
bank_fast = m.fast_similarity_from_embeds(z_ref_i, z_ref_t, mode="native")
bank_i2t = m.slow_i2t_token_logps(ref_imgs, ref_caps)["content_pmi"]
bank_t2i = m.slow_mar_t2i_matrix(ref_imgs, ref_caps, mask_ratio=1.0, p_repeat=32)

out_summary = {}
for pool in ("monet_heldout", "flickr30k"):
    t0 = time.time()
    rows = gals[pool]
    imgs = [r[0] for r in rows]
    texts = [c for r in rows for c in r[1]]
    owner = torch.tensor([i for i, r in enumerate(rows) for _ in r[1]], dtype=torch.long)
    zi = m.encode_images_list(imgs)
    zt = m.encode_texts_list(texts)
    S_fast = m.fast_similarity_from_embeds(zi, zt, mode="native")
    K = 20
    top_i2t = S_fast.topk(K, dim=1).indices
    top_t2i = S_fast.T.topk(K, dim=1).indices
    s_i2t_ar = m.slow_i2t_token_logps(imgs, texts, cand_idx=top_i2t, chunk=512)["content_pmi"]
    s_t2i_ar = Stage1EvalCallback._score_t2i_pairs(m, imgs, texts, top_t2i, chunk=512)["content_pmi"]
    s_i2t_mar = m.slow_mar_t2i_matrix(imgs, texts, cand_idx=top_i2t, mask_ratio=1.0, p_repeat=32, chunk=64)
    s_t2i_mar = Stage1EvalCallback._score_t2i_mar_pairs(m, imgs, texts, top_t2i, p_repeat=32)

    def _eval_rr(Si, St):
        ri = retrieval_metrics(Si, owner=owner, prefix_m="i", compute_auroc=False)
        rt = retrieval_metrics(St, owner=owner, prefix_m="i", compute_auroc=False)
        return (ri["i2t_R1"] + ri["i2t_R5"] + ri["i2t_R10"] + rt["t2i_R1"] + rt["t2i_R5"] + rt["t2i_R10"]) / 6.0

    rm_fast = retrieval_metrics(S_fast, owner=owner, prefix_m="i", compute_auroc=False)["mR"]
    rm_i2t = _eval_rr(
        _rerank_topk_directional(S_fast, top_i2t, s_i2t_ar, bank_fast, bank_i2t, alpha=0.40),
        _rerank_topk_directional(S_fast.T, top_t2i, s_t2i_ar, bank_fast.T, bank_i2t.T, alpha=0.40).T,
    )
    rm_t2i = _eval_rr(
        _rerank_topk_directional(S_fast, top_i2t, s_i2t_mar, bank_fast, bank_t2i, alpha=0.40),
        _rerank_topk_directional(S_fast.T, top_t2i, s_t2i_mar, bank_fast.T, bank_t2i.T, alpha=0.40).T,
    )
    rm_bidir = _eval_rr(
        _rerank_topk_bidir(S_fast, top_i2t, s_i2t_ar, s_i2t_mar, bank_fast, bank_i2t, bank_t2i, w_i2t=0.30, w_t2i=0.20),
        _rerank_topk_bidir(S_fast.T, top_t2i, s_t2i_ar, s_t2i_mar, bank_fast.T, bank_i2t.T, bank_t2i.T, w_i2t=0.30, w_t2i=0.20).T,
    )
    rm_bidir_eq = _eval_rr(
        _rerank_topk_bidir(S_fast, top_i2t, s_i2t_ar, s_i2t_mar, bank_fast, bank_i2t, bank_t2i, w_i2t=0.25, w_t2i=0.25),
        _rerank_topk_bidir(S_fast.T, top_t2i, s_t2i_ar, s_t2i_mar, bank_fast.T, bank_i2t.T, bank_t2i.T, w_i2t=0.25, w_t2i=0.25).T,
    )
    out_summary[pool] = dict(fast=rm_fast, rr_i2t=rm_i2t, rr_t2i=rm_t2i, rr_bidir_30_20=rm_bidir, rr_bidir_25_25=rm_bidir_eq)
    print(
        f"[{pool:14s}] ({time.time()-t0:.1f}s) fast={rm_fast:.4f} | rr_i2t={rm_i2t:.4f} | rr_t2i={rm_t2i:.4f} | "
        f"rr_bidir(30/20)={rm_bidir:.4f} | rr_bidir(25/25)={rm_bidir_eq:.4f}",
        flush=True,
    )

Path("/gpfs/scratch/acw749/sharing_is_caring/stage2b/offline_bidir_rerank_41600056.json").write_text(
    json.dumps(out_summary, indent=2)
)
echo_done = "DONE"
print(echo_done, flush=True)
PY
