"""Stage 1 MONET single-GPU PyTorch Lightning trainer (W&B project: Sharing-Is-Caring)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/gpfs/scratch/acw749/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from src.callbacks.stage1_eval import Stage1EvalCallback
from src.data.monet import MONETDataModule
from src.models.lit_stage1 import Stage1LitModule


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--recipe",
        type=str,
        required=True,
        choices=[
            "clip",
            "mrepr_ar_symkl_k15",
            "mrepr_bidir_ar_mar_k15",
            "mrepr_ar_clipped_k7",
            "mrepr_ar_s1b",
            "mrepr_bidir_s1b",
            "mrepr_bidir_s1c",
            "iter2_let_img_ar_txt",
            "iter2_let_bidir",
            "iter2_flow_img_ar_txt",
            "iter3_let_img_ar_txt",
            "iter2_let_img_t2i100_ar_txt",
            "iter2_let_img_miw_ar_txt",
            "online_ema_let_ar_txt",
            "online_jem_ar_txt",
            "unified_let_decoupled",
            "online_ema_let_t2i100_ar_txt",
            "online_jem_t2i100_ar_txt",
            "coca_ema_let_control",
            "coca_ar_only",
            "clip_ema_let_only",
            "clip_unimodal_ema_let",
            "ema_let85_sparse_cosfix_symkl",
            "ema_let_ar_hardblk_symkl",
            "ema_let_ar_klmi_hardblk_symkl",
            "ema_let_mdlm3_hardblk_symkl",
            "ema_let85_rand32_symkl",
            "ema_let100_rand64_symkl",
            "ema_let85_unbiased_hardblk32_symkl",
            "eqm_mrepr_ema_let85_rand32",
            "eqm_clip",
            "eqm_clip_sym",
            "eqm_clip_sym_det",
            "eqm_mrepr_sym_ema_let85_rand32",
            "eqm_mrepr_sym_det_ema_let85_rand32",
            "eqm_mrepr_pmimw_uh32_det",
            "eqm_mrepr_pmimw_t05_uh32_det",
            "eqm_mrepr_pmimw_uh32_nodet",
        ],
    )
    p.add_argument("--teacher-bundle", type=str, default=None, help="Path to frozen Iter-1 teacher bundle (.pt) for Iter-2")
    p.add_argument("--model-size", type=str, default="small", choices=["tiny", "small", "base", "large"])
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default="stage1-monet-vits")
    p.add_argument("--out-dir", type=str, default="/gpfs/scratch/acw749/sharing_is_caring/stage1")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=25000)
    p.add_argument("--warmup-steps", type=int, default=2500)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--max-text-len", type=int, default=64)
    p.add_argument("--mar-t2i-every", type=int, default=4)
    p.add_argument("--gen-warmup-steps", type=int, default=0)
    p.add_argument("--repr-every", type=int, default=1)
    p.add_argument("--caption-policy", type=str, default="original", choices=["original", "mixed", "multicap"])
    p.add_argument("--data-mix", type=str, default="laion_coyo", choices=["laion_coyo", "all5"])
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--wandb-project", type=str, default="Sharing-Is-Caring")
    p.add_argument("--wandb-entity", type=str, default="jul-guinot")
    p.add_argument("--wandb-id", type=str, default=None, help="Existing W&B run ID to resume continuously (resume='must')")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume-from", type=str, default=None, help="Path to Lightning checkpoint (.ckpt) to resume cleanly")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    sz_tag = {"tiny": "vitt", "small": "vits", "base": "vitb", "large": "vitl"}[args.model_size]
    if args.resume_from:
        ckpt_p = Path(args.resume_from).resolve()
        # Reuse the original run directory so all eval-step-*.json and checkpoints stay unified!
        run_dir = ckpt_p.parent.parent if ckpt_p.parent.name == "checkpoints" else Path(args.out_dir) / f"{args.recipe}-{sz_tag}-resume-{job_id}"
        run_name = args.run_name or run_dir.name
        # Auto-discover original W&B ID from run_dir/wandb if not explicitly passed
        if not args.wandb_id and (run_dir / "wandb").exists():
            wb_runs = sorted((run_dir / "wandb").glob("run-*"))
            if wb_runs:
                args.wandb_id = wb_runs[0].name.rsplit("-", 1)[-1]
    else:
        run_name = args.run_name or f"{args.recipe}-{sz_tag}-b{args.batch_size}-{args.max_steps // 1000}k-{job_id}"
        run_dir = Path(args.out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = Stage1LitModule(
        recipe=args.recipe,
        model_size=args.model_size,
        grad_checkpointing=args.grad_checkpointing,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_text_len=args.max_text_len,
        mar_t2i_every_n_steps=args.mar_t2i_every,
        gen_warmup_steps=args.gen_warmup_steps,
        repr_every_n_steps=args.repr_every,
        compile_model=(not args.no_compile and not args.grad_checkpointing),
        teacher_bundle=args.teacher_bundle,
    )
    dm = MONETDataModule(
        batch_size=args.batch_size,
        seed=args.seed,
        caption_policy=args.caption_policy,
        data_mix=args.data_mix,
        smoke=args.smoke,
        num_workers=args.num_workers,
        tokenizer_name="bert-base-uncased",
        max_text_len=args.max_text_len,
    )

    eval_cb = Stage1EvalCallback(
        out_dir=run_dir / "evals",
        eval_every=args.eval_every,
        smoke=args.smoke,
    )
    ckpt_cb = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="step-{step:06d}",
        every_n_train_steps=args.eval_every,
        save_last=True,
        save_top_k=-1,
    )

    logger = False
    if not args.no_wandb:
        wb_kwargs = dict(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            save_dir=str(run_dir),
            group=args.wandb_group,
            log_model=False,
        )
        if args.wandb_id:
            wb_kwargs["id"] = args.wandb_id
            wb_kwargs["resume"] = "must"
        logger = WandbLogger(**wb_kwargs)
        logger.experiment.config.update(vars(args), allow_val_change=True)

    use_gpu = torch.cuda.is_available()
    trainer = pl.Trainer(
        accelerator="gpu" if use_gpu else "cpu",
        devices=1,
        precision="bf16-mixed" if use_gpu else "32-true",
        max_steps=args.max_steps,
        gradient_clip_val=1.0,
        log_every_n_steps=1 if args.smoke else 25,
        enable_checkpointing=not args.smoke,
        callbacks=[eval_cb] if args.smoke else [eval_cb, ckpt_cb],
        logger=logger,
        enable_progress_bar=False,
        limit_val_batches=0,
    )
    print(f"Starting Stage 1 run: {run_name} | dir={run_dir} | gpu={use_gpu} | resume={args.resume_from}", flush=True)
    trainer.fit(model, datamodule=dm, ckpt_path=args.resume_from)
    print(f"Finished Stage 1 run: {run_name}", flush=True)


if __name__ == "__main__":
    main()
