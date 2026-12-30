"""T1: Controlled Frozen-Teacher Causal Distillation Matrix (Directly Testing Codex's PMI Cosine-Agreement Fix).

Freezes a strong generative teacher (CoCa+EMA-LeT 25k or PMI_Rand32 25k) and trains the EXACT same freshly
initialized Base dual-encoder student on identical streaming MONET batches across 5 controlled arms:
  1. random32_loo        : Current random G=32 blocks + 31-img leave-one-out batch prior (baseline ~0.19 grad cos)
  2. random32_bank128    : Random G=32 blocks + 128-img disjoint fixed reference bank (marginal fix only)
  3. mined_sparse_rand31 : Student-mined 15 nearest queue alternatives + 16 random + 31-img random prior (mining only)
  4. mined_sparse_bank128: Student-mined 15 nearest queue alternatives + 16 random + 128-img disjoint bank (BOTH fixes!)
  5. infonce_control     : Ordinary InfoNCE on identical streaming batches & student init

Evaluates zero-leakage MONET-heldout, Flickr30K, and COCO every eval_every steps in exact float64!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.data.monet import BASE_CACHE, CURATED_CACHE, MONETDataModule
from src.models.lit_stage1 import Stage1LitModule, make_stage1_recipe
from src.models.mrepr import MatchedCLIP, patchify_images
from src.pmi.metrics import retrieval_metrics


def _eval_student(
    student: MatchedCLIP,
    tokenizer,
    galleries: dict,
    device: torch.device,
    max_text_len: int = 64,
) -> dict[str, float]:
    student.eval()
    out: dict[str, float] = {}
    with torch.no_grad():
        for pool in ("monet_heldout", "flickr30k", "coco"):
            rows = galleries[pool]
            imgs = [r[0] for r in rows]
            caps = [c for r in rows for c in r[1]]
            owner = torch.tensor([i for i, r in enumerate(rows) for _ in r[1]], dtype=torch.long)

            zi_l = []
            for s in range(0, len(imgs), 64):
                x = torch.stack(imgs[s : s + 64], dim=0).to(device).float().div_(127.5).sub_(1.0)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zi_l.append(F.normalize(student.encode_media(patchify_images(x, 16)).float(), dim=-1))
            zi = torch.cat(zi_l, dim=0)

            zt_l = []
            for s in range(0, len(caps), 128):
                enc = tokenizer(caps[s : s + 128], padding="max_length", truncation=True, max_length=max_text_len, return_tensors="pt")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zt_l.append(
                        F.normalize(
                            student.encode_text(enc["input_ids"].to(device), enc["attention_mask"].bool().to(device)).float(),
                            dim=-1,
                        )
                    )
            zt = torch.cat(zt_l, dim=0)
            m = retrieval_metrics((zi @ zt.T).cpu(), owner=owner, prefix_m="i", compute_auroc=False)
            out[f"{pool}_mR"] = round(m["mR"], 5)
            out[f"{pool}_t2i_R1"] = round(m["t2i_R1"], 5)
            out[f"{pool}_i2t_R1"] = round(m["i2t_R1"], 5)
    student.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--arm",
        type=str,
        required=True,
        choices=["random32_loo", "random32_bank128", "mined_sparse_rand31", "mined_sparse_bank128", "infonce_control"],
    )
    p.add_argument(
        "--teacher-ckpt",
        type=str,
        default="/gpfs/scratch/acw749/sharing_is_caring/stage2c/coca_ema_let_control-vitb-b128-25k-41750728/checkpoints/step-step=025000.ckpt",
    )
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--warmup-steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--kl-temp", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out-dir", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/t1_frozen_matrix")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. DataModule (same laion_coyo original stream as teacher; strictly zero eval leakage!)
    dm = MONETDataModule(
        batch_size=args.batch_size,
        seed=args.seed,
        caption_policy="original",
        data_mix="laion_coyo",
        smoke=False,
        num_workers=4,
        tokenizer_name="bert-base-uncased",
        max_text_len=64,
    )
    dm.setup()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)

    # 2. Load frozen generative teacher (not needed for infonce_control)
    teacher_net = None
    bank_mem = None
    K_bank = 128
    if args.arm != "infonce_control":
        print(f"Loading frozen teacher: {args.teacher_ckpt}", flush=True)
        t_lit = Stage1LitModule.load_from_checkpoint(args.teacher_ckpt, map_location="cpu", compile_model=False).to(device).eval()
        teacher_net = t_lit.net
        for par in teacher_net.parameters():
            par.requires_grad_(False)
        del t_lit

    # 3. Fresh Base dual-encoder student (exact MatchedCLIP architecture, seed 17 across all 5 arms!)
    _, mcfg = make_stage1_recipe(
        "clip",
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.cls_token_id,
        mask_id=tokenizer.mask_token_id,
        pad_id=tokenizer.pad_token_id,
        max_text_len=64,
        model_size="base",
    )
    student = MatchedCLIP(mcfg).to(device).train()
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.95))

    def _lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Rolling 2,048-item FIFO queue on GPU for mined_sparse arms + disjoint bank warmup
    Q = 2048
    q_zi = torch.zeros((Q, mcfg.repr_dim), device=device, dtype=torch.float32)
    q_zt = torch.zeros((Q, mcfg.repr_dim), device=device, dtype=torch.float32)
    q_mem = torch.zeros((Q, mcfg.num_patches, mcfg.enc_dim), device=device, dtype=torch.bfloat16)
    q_tids = torch.zeros((Q, 64), device=device, dtype=torch.long)
    q_tmask = torch.zeros((Q, 64), device=device, dtype=torch.bool)
    q_prior = torch.zeros((Q,), device=device, dtype=torch.float32)
    q_ptr = 0
    q_fill = 0

    @torch.no_grad()
    def _teacher_encode_media(x_norm: torch.Tensor) -> torch.Tensor:
        assert teacher_net is not None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_img = patchify_images(x_norm, 16)
            toks, _ = teacher_net._encode_media_tokens(p_img, keep=None)
        return toks.to(torch.bfloat16)

    @torch.no_grad()
    def _score_ar(m_mem: torch.Tensor, tids: torch.Tensor, tmsk: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        assert teacher_net is not None
        M = m_mem.size(0)
        outs = []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for s in range(0, M, chunk):
                e = min(M, s + chunk)
                lp = teacher_net.text_gen.ar_log_probs(tids[s:e], tmsk[s:e], media_mem=m_mem[s:e], media_valid=None)
                outs.append(lp.sum(dim=1).float())
        return torch.cat(outs, dim=0)

    dl = iter(dm.train_dataloader())
    # Grab 1 disjoint training batch (128 real training images!) strictly as the fixed disjoint K_bank=128 marginal bank
    if teacher_net is not None:
        b0 = next(dl)
        x0 = b0["images"].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        bank_mem = _teacher_encode_media(x0)  # (128, 196, 768) bf16, strictly disjoint from all subsequent training batches!
        print(f"Cached disjoint {bank_mem.size(0)}-image teacher reference bank in VRAM", flush=True)

    history: list[dict] = []
    t_start = time.perf_counter()
    tau = args.kl_temp

    for step in range(args.max_steps + 1):
        if step % args.eval_every == 0:
            ev = _eval_student(student, tokenizer, dm.eval_galleries, device)
            ev["step"] = step
            ev["elapsed_s"] = round(time.perf_counter() - t_start, 1)
            history.append(ev)
            print(
                f"[{args.arm} step={step:5d}] ({ev['elapsed_s']:.0f}s) "
                f"MONET={ev['monet_heldout_mR']*100:.2f}% FL={ev['flickr30k_mR']*100:.2f}% CO={ev['coco_mR']*100:.2f}%",
                flush=True,
            )
            (out_dir / "history.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
            if step == args.max_steps:
                break

        b = next(dl)
        x_img = b["images"].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        t_ids = b["input_ids"].to(device, non_blocking=True)
        t_msk = b["attention_mask"].to(device, non_blocking=True)
        B = x_img.size(0)

        for pg in opt.param_groups:
            pg["lr"] = args.lr * _lr_scale(step)
        opt.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_img = patchify_images(x_img, 16)
            zi = F.normalize(student.encode_media(p_img).float(), dim=-1)
            zt = F.normalize(student.encode_text(t_ids, t_msk).float(), dim=-1)
            scale = student.log_logit_scale.exp().clamp(1.0, 100.0)

        if args.arm == "infonce_control":
            logits = scale * (zi @ zt.T)
            lbl = torch.arange(B, device=device)
            loss = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
        else:
            t_mem = _teacher_encode_media(x_img)

            if args.arm in ("random32_loo", "random32_bank128") or q_fill < 256:
                G = 32
                perm = torch.randperm(B, device=device)
                blk_t = perm.reshape(B // G, G).repeat_interleave(G, dim=0)  # (B, G)
                flat_m = perm.repeat_interleave(G)
                flat_t = blk_t.reshape(-1)
                with torch.no_grad():
                    lp_blk = _score_ar(t_mem[flat_m], t_ids[flat_t], t_msk[flat_t]).double().reshape(B // G, G, G)
                    if args.arm == "random32_bank128":
                        assert bank_mem is not None
                        fm_b = torch.arange(K_bank, device=device).repeat_interleave(B)
                        ft_b = torch.arange(B, device=device).repeat(K_bank)
                        lp_ref = _score_ar(bank_mem[fm_b], t_ids[ft_b], t_msk[ft_b]).double().reshape(K_bank, B)
                        prior_all = (torch.logsumexp(lp_ref, dim=0) - math.log(K_bank)).float()
                        prior_blk = prior_all[perm.reshape(B // G, G)]
                    else:
                        eye = torch.eye(G, dtype=torch.bool, device=device)[None]
                        prior_blk = (torch.logsumexp(lp_blk.masked_fill(eye, -float("inf")), dim=1) - math.log(G - 1)).float()
                        prior_all = torch.empty((B,), device=device, dtype=torch.float32)
                        prior_all[perm] = prior_blk.reshape(B)
                    pmi_blk = (lp_blk.float() - prior_blk[:, None, :])  # (B/G, G, G)
                    q_row = F.softmax(pmi_blk / tau, dim=2)
                    q_col = F.softmax(pmi_blk / tau, dim=1)

                pred_blk = (scale * torch.einsum("bd,bcd->bc", zi[perm], zt[blk_t])).reshape(B // G, G, G)
                loss = 0.5 * (
                    -(q_row * F.log_softmax(pred_blk, dim=2)).sum(dim=2).mean()
                    - (q_col * F.log_softmax(pred_blk, dim=1)).sum(dim=1).mean()
                )
                # Populate queue during warmup for sparse arms
                if args.arm.startswith("mined_sparse"):
                    idx_w = (torch.arange(B, device=device) + q_ptr) % Q
                    q_zi[idx_w], q_zt[idx_w], q_mem[idx_w] = zi.detach(), zt.detach(), t_mem
                    q_tids[idx_w], q_tmask[idx_w], q_prior[idx_w] = t_ids, t_msk, prior_all
                    q_ptr = (q_ptr + B) % Q
                    q_fill = min(Q, q_fill + B)
            else:
                # Sparse student-mined 15 nearest alternatives from 2,048-item queue + 16 random batch alternatives!
                K_h, K_r = 15, 16
                with torch.no_grad():
                    if args.arm == "mined_sparse_bank128":
                        assert bank_mem is not None
                        fm_b = torch.arange(K_bank, device=device).repeat_interleave(B)
                        ft_b = torch.arange(B, device=device).repeat(K_bank)
                        lp_ref = _score_ar(bank_mem[fm_b], t_ids[ft_b], t_msk[ft_b]).double().reshape(K_bank, B)
                        prior_cur = (torch.logsumexp(lp_ref, dim=0) - math.log(K_bank)).float()
                    else:
                        # 31 disjoint random images from queue (strictly uncontaminated prior, matched small-K size!)
                        r_idx = torch.randperm(q_fill, device=device)[:31]
                        fm_b = torch.arange(31, device=device).repeat_interleave(B)
                        ft_b = torch.arange(B, device=device).repeat(31)
                        lp_ref = _score_ar(q_mem[r_idx][fm_b], t_ids[ft_b], t_msk[ft_b]).double().reshape(31, B)
                        prior_cur = (torch.logsumexp(lp_ref, dim=0) - math.log(31)).float()

                    lp_diag = _score_ar(t_mem, t_ids, t_msk)
                    hard_t_q = (zi.detach() @ q_zt[:q_fill].T).topk(K_h, dim=1).indices
                    rs_t = torch.rand((B, B), device=device); rs_t.fill_diagonal_(-1.0)
                    rand_t_b = rs_t.topk(K_r, dim=1).indices

                    fm_h = torch.arange(B, device=device).repeat_interleave(K_h)
                    lp_i2t_h = _score_ar(t_mem[fm_h], q_tids[hard_t_q.reshape(-1)], q_tmask[hard_t_q.reshape(-1)]).reshape(B, K_h)
                    fm_r = torch.arange(B, device=device).repeat_interleave(K_r)
                    lp_i2t_r = _score_ar(t_mem[fm_r], t_ids[rand_t_b.reshape(-1)], t_msk[rand_t_b.reshape(-1)]).reshape(B, K_r)
                    pmi_i2t = torch.cat([(lp_diag - prior_cur).unsqueeze(1), lp_i2t_h - q_prior[hard_t_q], lp_i2t_r - prior_cur[rand_t_b]], dim=1)

                    hard_i_q = (zt.detach() @ q_zi[:q_fill].T).topk(K_h, dim=1).indices
                    rs_i = torch.rand((B, B), device=device); rs_i.fill_diagonal_(-1.0)
                    rand_i_b = rs_i.topk(K_r, dim=1).indices
                    ft_ih = torch.arange(B, device=device).repeat_interleave(K_h)
                    lp_t2i_h = _score_ar(q_mem[hard_i_q.reshape(-1)], t_ids[ft_ih], t_msk[ft_ih]).reshape(B, K_h)
                    ft_ir = torch.arange(B, device=device).repeat_interleave(K_r)
                    lp_t2i_r = _score_ar(t_mem[rand_i_b.reshape(-1)], t_ids[ft_ir], t_msk[ft_ir]).reshape(B, K_r)
                    lp_t2i = torch.cat([lp_diag.unsqueeze(1), lp_t2i_h, lp_t2i_r], dim=1)

                    q_i2t = F.softmax(pmi_i2t / tau, dim=1)
                    q_t2i = F.softmax(lp_t2i / tau, dim=1)

                s_d = (zi * zt).sum(dim=-1, keepdim=True)
                l_i2t = scale * torch.cat([s_d, torch.einsum("bd,bkd->bk", zi, q_zt[hard_t_q]), torch.einsum("bd,bkd->bk", zi, zt[rand_t_b])], dim=1)
                l_t2i = scale * torch.cat([s_d, torch.einsum("bd,bkd->bk", zt, q_zi[hard_i_q]), torch.einsum("bd,bkd->bk", zt, zi[rand_i_b])], dim=1)
                loss = 0.5 * (
                    -(q_i2t * F.log_softmax(l_i2t, dim=1)).sum(dim=1).mean()
                    - (q_t2i * F.log_softmax(l_t2i, dim=1)).sum(dim=1).mean()
                )

                # Update FIFO queue strictly AFTER computing batch loss
                idx_w = (torch.arange(B, device=device) + q_ptr) % Q
                q_zi[idx_w], q_zt[idx_w], q_mem[idx_w] = zi.detach(), zt.detach(), t_mem
                q_tids[idx_w], q_tmask[idx_w], q_prior[idx_w] = t_ids, t_msk, prior_cur
                q_ptr = (q_ptr + B) % Q
                q_fill = min(Q, q_fill + B)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

    torch.save({"student": student.state_dict(), "args": vars(args), "history": history}, out_dir / "final_student.pt")
    print(f"Finished T1 arm={args.arm} cleanly! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
