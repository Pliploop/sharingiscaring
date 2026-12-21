"""Read-only Stage 1 readiness check: verify MONET heldout cache + offline BERT tokenizer + ViT-B/16 MRePR step."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/gpfs/scratch/acw749/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer

from src.models.mrepr import MRePRConfig, MultimodalRePR, patchify_images

MONET_HELDOUT = Path("/gpfs/scratch/acw749/nclap/results/pliap_curated_20261219/image-heldout.pt")


def main():
    assert MONET_HELDOUT.exists(), f"Missing {MONET_HELDOUT}"
    rows = torch.load(MONET_HELDOUT, weights_only=True, map_location="cpu")
    print(f"Loaded MONET heldout: {len(rows)} pairs")
    sample = rows[:4]
    imgs = torch.stack([r[0] for r in sample]).float() / 127.5 - 1.0  # (4, 3, 224, 224) in [-1, 1]
    texts = [r[1][0] if isinstance(r[1], list) else r[1] for r in sample]
    print(f"Sample image tensor: {tuple(imgs.shape)}, range=[{imgs.min():.2f}, {imgs.max():.2f}]")
    print(f"Sample captions[0]: {texts[0][:100]!r}")

    tok = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    enc = tok(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    patches = patchify_images(imgs, patch_size=16)  # (4, 196, 768)
    print(f"Patchified shape: {tuple(patches.shape)}, vocab_size={len(tok)}")

    cfg = MRePRConfig(
        patch_dim=768, num_patches=196, grid=(14, 14),
        vocab_size=len(tok), max_text_len=64,
        bos_token_id=tok.cls_token_id, mask_token_id=tok.mask_token_id, pad_token_id=tok.pad_token_id,
        enc_dim=256, enc_depth=2, enc_heads=4, repr_dim=128,
        mar_dec_dim=256, mar_dec_depth=2, mar_dec_heads=4, flow_width=256, flow_depth=2,
        mar_n_mc=4, text_mode="ar", text_dec_depth=2, text_dec_heads=4,
        k_neg=2, w_gen_text=1.0, w_gen_media=1.0, w_i2t=0.05, w_t2i=0.05, w_i2i=0.01,
    )
    model = MultimodalRePR(cfg)
    out = model(patches, enc["input_ids"], enc["attention_mask"].bool())
    out["total"].backward()
    print(
        "MONET 224x224 MRePR smoke step OK | "
        + " ".join(f"{k}={float(v):.4f}" for k, v in out.items())
    )


if __name__ == "__main__":
    main()
