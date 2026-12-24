"""Frozen Iter-1 teacher loader and lightweight bundle builder for Frozen Iter-2 training.

Extracts ONLY the frozen media and text encoders (patch_proj, media_encoder, text_emb, text_encoder)
from a trained Iter-1 checkpoint, computes zero-leakage per-channel standardization statistics on
`ref_bank`, and initializes spherical k-means codebooks for LeT directional mixture heads.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mrepr import MRePRConfig, patchify_images
from src.networks.rope_vit import RoPEViT


def spherical_kmeans_init(
    vectors: torch.Tensor,
    num_codes: int,
    n_iters: int = 12,
    seed: int = 17,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Fast deterministic spherical k-means returning `num_codes` unit vectors (num_codes, D)."""
    g = torch.Generator(device=vectors.device).manual_seed(seed)
    X = F.normalize(vectors.float(), dim=-1)
    M, D = X.shape
    if M >= num_codes:
        perm = torch.randperm(M, generator=g, device=X.device)[:num_codes]
        codes = X[perm].clone()
    else:
        # Pad gracefully with lightly jittered duplicates if sample pool < num_codes
        reps = (num_codes + M - 1) // M
        base = X.repeat(reps, 1)[:num_codes]
        noise = torch.randn((num_codes, D), generator=g, device=X.device) * 0.05
        noise[:M] = 0.0
        codes = F.normalize(base + noise, dim=-1)

    for _ in range(n_iters):
        sums = torch.zeros_like(codes)
        counts = torch.zeros(num_codes, device=X.device, dtype=torch.float32)
        for s in range(0, M, batch_size):
            xb = X[s : s + batch_size]
            assign = (xb @ codes.T).argmax(dim=-1)  # (b,)
            sums.index_add_(0, assign, xb)
            counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
        alive = counts > 0
        if alive.any():
            codes[alive] = F.normalize(sums[alive], dim=-1)
        if (~alive).any():
            # Re-seed any dead code to a random data vector with tiny perturbation
            n_dead = int((~alive).sum().item())
            ridx = torch.randint(0, M, (n_dead,), generator=g, device=X.device)
            jitter = torch.randn((n_dead, D), generator=g, device=X.device) * 0.02
            codes[~alive] = F.normalize(X[ridx] + jitter, dim=-1)
    return F.normalize(codes, dim=-1)


class FrozenIter1Teacher(nn.Module):
    """Lightweight frozen encoder-only Iter-1 teacher producing standardized Z_I and Z_T targets."""

    def __init__(
        self,
        enc_cfg: dict[str, Any],
        media_mean: torch.Tensor,
        media_std: torch.Tensor,
        text_mean: torch.Tensor,
        text_std: torch.Tensor,
        media_codes_init: torch.Tensor | None = None,
        text_codes_init: torch.Tensor | None = None,
    ):
        super().__init__()
        self.enc_cfg = dict(enc_cfg)
        self.enc_dim = int(enc_cfg["enc_dim"])
        self.num_patches = int(enc_cfg["num_patches"])
        self.max_text_len = int(enc_cfg["max_text_len"])

        self.patch_proj = nn.Linear(int(enc_cfg["patch_dim"]), self.enc_dim)
        self.media_encoder = RoPEViT(
            embed_dim=self.enc_dim,
            depth=int(enc_cfg["enc_depth"]),
            num_heads=int(enc_cfg["enc_heads"]),
            grid=list(enc_cfg["grid"]) if enc_cfg.get("grid") is not None else None,
            max_len=self.num_patches + 16,
            init_values=1e-4,
            grad_checkpointing=False,
        )
        self.text_emb = nn.Embedding(int(enc_cfg["vocab_size"]), self.enc_dim)
        self.text_encoder = RoPEViT(
            embed_dim=self.enc_dim,
            depth=int(enc_cfg["enc_depth"]),
            num_heads=int(enc_cfg["enc_heads"]),
            grid=None,
            max_len=self.max_text_len + 16,
            init_values=1e-4,
            grad_checkpointing=False,
        )
        self.register_buffer("media_mean", media_mean.float().reshape(1, 1, -1))
        self.register_buffer("media_std", media_std.float().clamp_min(1e-5).reshape(1, 1, -1))
        self.register_buffer("text_mean", text_mean.float().reshape(1, 1, -1))
        self.register_buffer("text_std", text_std.float().clamp_min(1e-5).reshape(1, 1, -1))
        self.media_codes_init = None if media_codes_init is None else F.normalize(media_codes_init.float(), dim=-1)
        self.text_codes_init = None if text_codes_init is None else F.normalize(text_codes_init.float(), dim=-1)
        self.eval()
        self.requires_grad_(False)

    @torch.no_grad()
    def encode_media_targets(self, patches: torch.Tensor) -> torch.Tensor:
        """Return per-channel standardized full-image patch latents (B, N, enc_dim)."""
        B, N, _ = patches.shape
        pos = torch.arange(1, N + 1, device=patches.device).expand(B, N)
        with torch.autocast(patches.device.type, dtype=torch.bfloat16, enabled=(patches.device.type == "cuda")):
            z = self.media_encoder(self.patch_proj(patches), attention_mask=None, positions=pos)
        return ((z.float() - self.media_mean) / self.media_std).to(patches.dtype)

    @torch.no_grad()
    def encode_text_targets(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """Return per-channel standardized bidirectional contextual text latents (B, L, enc_dim)."""
        B, L = text_ids.shape
        pos = torch.arange(1, L + 1, device=text_ids.device).expand(B, L)
        with torch.autocast(text_ids.device.type, dtype=torch.bfloat16, enabled=(text_ids.device.type == "cuda")):
            z = self.text_encoder(self.text_emb(text_ids), attention_mask=text_mask, positions=pos)
        return (z.float() - self.text_mean) / self.text_std

    @classmethod
    def from_bundle(cls, bundle_path: str | Path, map_location: str | torch.device = "cpu") -> "FrozenIter1Teacher":
        blob = torch.load(bundle_path, map_location=map_location, weights_only=False)
        teacher = cls(
            enc_cfg=blob["enc_cfg"],
            media_mean=blob["media_mean"],
            media_std=blob["media_std"],
            text_mean=blob["text_mean"],
            text_std=blob["text_std"],
            media_codes_init=blob.get("media_codes_init"),
            text_codes_init=blob.get("text_codes_init"),
        )
        teacher.load_state_dict(blob["state_dict"], strict=True)
        teacher.eval()
        teacher.requires_grad_(False)
        return teacher


def build_teacher_bundle(
    ckpt_path: str | Path,
    out_path: str | Path,
    num_codes: int = 4096,
    device: str = "cpu",
    kmeans_iters: int = 12,
) -> Path:
    """Extract encoder-only teacher bundle + zero-leakage ref_bank standardization & spherical k-means codes."""
    from src.data.monet import load_eval_galleries
    from src.models.lit_stage1 import make_stage1_recipe
    from transformers import AutoTokenizer

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = raw["hyper_parameters"]
    tok = AutoTokenizer.from_pretrained(hp.get("tokenizer_name", "bert-base-uncased"), local_files_only=True)
    _, mcfg = make_stage1_recipe(
        recipe=hp["recipe"],
        vocab_size=len(tok),
        bos_id=tok.cls_token_id,
        mask_id=tok.mask_token_id,
        pad_id=tok.pad_token_id,
        max_text_len=int(hp.get("max_text_len", 64)),
        model_size=hp.get("model_size", "base"),
        grad_checkpointing=False,
    )
    assert isinstance(mcfg, MRePRConfig)
    enc_cfg = dict(
        patch_dim=mcfg.patch_dim,
        num_patches=mcfg.num_patches,
        grid=list(mcfg.grid) if mcfg.grid is not None else None,
        vocab_size=mcfg.vocab_size,
        max_text_len=mcfg.max_text_len,
        enc_dim=mcfg.enc_dim,
        enc_depth=mcfg.enc_depth,
        enc_heads=mcfg.enc_heads,
    )

    # Extract ONLY encoder weights from Lightning checkpoint state_dict
    sd_full = raw["state_dict"]
    keep_prefixes = ("net.patch_proj.", "net.media_encoder.", "net.text_emb.", "net.text_encoder.")
    enc_sd = {k[len("net.") :]: v for k, v in sd_full.items() if k.startswith(keep_prefixes)}
    del raw, sd_full

    dev = torch.device(device)
    dummy = torch.zeros(mcfg.enc_dim)
    teacher = FrozenIter1Teacher(enc_cfg, dummy, torch.ones(mcfg.enc_dim), dummy, torch.ones(mcfg.enc_dim))
    teacher.load_state_dict(enc_sd, strict=False)
    teacher.to(dev).eval()

    # Zero-leakage stats & spherical k-means strictly on ref_bank (never heldout/flickr/coco!)
    gals, _, _ = load_eval_galleries(smoke=False)
    ref_rows = gals["ref_bank"]
    imgs_u8 = [r[0] for r in ref_rows]
    caps = [r[1][0] for r in ref_rows]

    zi_chunks, zt_chunks = [], []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), 32):
            x = torch.stack(imgs_u8[i : i + 32]).to(dev).float().div_(127.5).sub_(1.0)
            p = patchify_images(x, 16)
            B, N, _ = p.shape
            pos = torch.arange(1, N + 1, device=dev).expand(B, N)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                z = teacher.media_encoder(teacher.patch_proj(p), attention_mask=None, positions=pos)
            zi_chunks.append(z.float().cpu())
        for i in range(0, len(caps), 64):
            enc = tok(caps[i : i + 64], padding=True, truncation=True, max_length=mcfg.max_text_len, return_tensors="pt")
            ti = enc["input_ids"].to(dev)
            tm = enc["attention_mask"].bool().to(dev)
            B, L = ti.shape
            pos = torch.arange(1, L + 1, device=dev).expand(B, L)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                z = teacher.text_encoder(teacher.text_emb(ti), attention_mask=tm, positions=pos)
            zt_chunks.append(z.float()[tm].cpu())

    zi_all = torch.cat(zi_chunks, dim=0).reshape(-1, mcfg.enc_dim)  # (N_ref * 196, D)
    zt_all = torch.cat(zt_chunks, dim=0)                            # (N_tok, D)

    media_mean = zi_all.mean(dim=0)
    media_std = zi_all.std(dim=0).clamp_min(1e-5)
    text_mean = zt_all.mean(dim=0)
    text_std = zt_all.std(dim=0).clamp_min(1e-5)

    zi_std = (zi_all - media_mean) / media_std
    zt_std = (zt_all - text_mean) / text_std

    media_codes_init = spherical_kmeans_init(zi_std.to(dev), num_codes=num_codes, n_iters=kmeans_iters, seed=17).cpu()
    text_codes_init = spherical_kmeans_init(zt_std.to(dev), num_codes=num_codes, n_iters=kmeans_iters, seed=23).cpu()

    # Store final state_dict including exact standardization buffers
    final_sd = {
        **enc_sd,
        "media_mean": media_mean.reshape(1, 1, -1),
        "media_std": media_std.reshape(1, 1, -1),
        "text_mean": text_mean.reshape(1, 1, -1),
        "text_std": text_std.reshape(1, 1, -1),
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "source_ckpt": str(ckpt_path),
            "enc_cfg": enc_cfg,
            "state_dict": final_sd,
            "media_mean": media_mean,
            "media_std": media_std,
            "text_mean": text_mean,
            "text_std": text_std,
            "media_codes_init": media_codes_init,
            "text_codes_init": text_codes_init,
            "ref_bank_n_images": len(imgs_u8),
            "ref_bank_n_patches": int(zi_all.size(0)),
            "ref_bank_n_tokens": int(zt_all.size(0)),
        },
        out,
    )
    print(
        f"Saved Iter-2 teacher bundle -> {out} ({out.stat().st_size / 1e6:.1f} MB) | "
        f"ref_bank={len(imgs_u8)} imgs, {zi_all.size(0)} patches, {zt_all.size(0)} tokens | "
        f"codes={num_codes}",
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--num-codes", type=int, default=4096)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    build_teacher_bundle(args.ckpt, args.out, num_codes=args.num_codes, device=args.device)


if __name__ == "__main__":
    main()
