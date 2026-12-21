import torch

from src.models.mrepr import MRePRConfig, MultimodalRePR, patchify_images


def _make_batch(B=6, N=8, P=16, L=10, V=64):
    torch.manual_seed(0)
    patches = torch.randn(B, N, P)
    text_ids = torch.randint(3, V, (B, L))
    text_mask = torch.ones(B, L, dtype=torch.bool)
    text_mask[:, -2:] = False
    return patches, text_ids, text_mask


def test_patchify_images_shape():
    imgs = torch.randn(2, 3, 224, 224)
    p = patchify_images(imgs, patch_size=16)
    assert p.shape == (2, 196, 768)


def test_mrepr_ar_and_mdlm_forward_backward_and_stopgrad():
    for mode in ("ar", "mdlm"):
        cfg = MRePRConfig(
            patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=64, max_text_len=12,
            enc_dim=32, enc_depth=2, enc_heads=4, repr_dim=16,
            mar_dec_dim=32, mar_dec_depth=2, mar_dec_heads=4, flow_width=64, flow_depth=2,
            mar_n_mc=4, text_mode=mode, text_dec_depth=2, text_dec_heads=4,
            k_neg=3, w_gen_text=1.0, w_gen_media=1.0, w_i2t=0.1, w_t2i=0.1, w_i2i=0.1,
        )
        model = MultimodalRePR(cfg)
        patches, text_ids, text_mask = _make_batch()
        out = model(patches, text_ids, text_mask)
        assert torch.isfinite(out["total"])
        out["total"].backward()

        # Verify gradients flow to encoders, representation heads, and both generators
        for name in ("patch_proj.weight", "text_emb.weight", "repr_media_cm.weight", "repr_text_cm.weight",
                     "text_gen.lm_head.weight", "media_gen.flow_head.inp.weight"):
            p = dict(model.named_parameters())[name]
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name} ({mode})"


def test_mrepr_stopgrad_isolates_generators_from_repr_loss():
    """When generative losses are zero, repr PMI losses must NOT push gradients into generators (stop-grad contract)."""
    cfg = MRePRConfig(
        patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
        mar_n_mc=4, text_mode="ar", k_neg=2,
        w_gen_text=0.0, w_gen_media=0.0, w_i2t=1.0, w_t2i=1.0, w_i2i=1.0,
    )
    model = MultimodalRePR(cfg)
    patches, text_ids, text_mask = _make_batch()
    out = model(patches, text_ids, text_mask)
    out["total"].backward()
    for name, p in model.named_parameters():
        if name.startswith("text_gen.") or name.startswith("media_gen."):
            assert p.grad is None, f"Generator param {name} leaked gradient from repr loss!"


def test_mrepr_fast_and_slow_inference_shapes():
    for mode in ("ar", "mdlm"):
        cfg = MRePRConfig(
            patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=64, max_text_len=12,
            enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
            mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
            mar_n_mc=4, text_mode=mode, text_dec_depth=1, text_dec_heads=4,
        )
        model = MultimodalRePR(cfg).eval()
        patches, text_ids, text_mask = _make_batch(B=5)
        s_fast = model.fast_similarity(patches, text_ids, text_mask)
        # Use chunk=2 < B=5 to explicitly exercise chunked cross-modal scoring in both AR and MDLM modes!
        s_i2t = model.slow_pmi_i2t(patches, text_ids, text_mask, chunk=2)
        s_t2i = model.slow_pmi_t2i(patches, text_ids, text_mask, n_mc=4, mask_ratio=1.0, chunk=2)
        assert s_fast.shape == (5, 5) and torch.isfinite(s_fast).all()
        assert s_i2t.shape == (5, 5) and torch.isfinite(s_i2t).all()
        assert s_t2i.shape == (5, 5) and torch.isfinite(s_t2i).all()


def test_mrepr_stage0b_repr_loss_modes():
    """Verify clipped_mse, sym_kl, sym_kl_ppmi, vocab_pmi, repr_cosine, and mar_pmi_all_masked."""
    patches, text_ids, text_mask = _make_batch(B=6)
    for loss_type, cos, all_m, k_neg in (
        ("clipped_mse", False, False, 3),
        ("sym_kl", True, True, 2),       # 6 divides cleanly by G=3
        ("sym_kl_ppmi", True, False, 5), # G=6
        ("vocab_pmi", True, False, 0),   # truly negative-free
    ):
        cfg = MRePRConfig(
            patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=64, max_text_len=12,
            enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
            mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
            mar_n_mc=4, text_mode="ar", text_dec_depth=1, text_dec_heads=4,
            k_neg=k_neg, repr_loss_type=loss_type, repr_cosine=cos,
            text_label_smoothing=0.03, mar_pmi_all_masked=all_m,
            w_gen_text=1.0, w_gen_media=1.0, w_i2t=0.5, w_t2i=0.2, w_i2i=0.05,
        )
        model = MultimodalRePR(cfg)
        out = model(patches, text_ids, text_mask)
        assert torch.isfinite(out["total"]), f"Non-finite loss for {loss_type}"
        out["total"].backward()
        s = model.fast_similarity(patches, text_ids, text_mask)
        assert s.shape == (6, 6) and torch.isfinite(s).all()


def test_mrepr_kl_vocab_combo_and_causal_incremental():
    """Verify orthogonal w_vocab_pmi combo + causal RePR incremental cross-modal telescoping."""
    patches, text_ids, text_mask = _make_batch(B=6)
    cfg = MRePRConfig(
        patch_dim=16, num_patches=8, grid=(2, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
        mar_n_mc=4, text_mode="ar", text_dec_depth=1, text_dec_heads=4,
        k_neg=2, repr_loss_type="clipped_mse", repr_cosine=False, causal_text_enc=True,
        w_gen_text=1.0, w_gen_media=0.0, w_i2t=0.5, w_vocab_pmi=0.5, w_inc_i2t=0.5, w_t2i=0.0, w_i2i=0.0,
    )
    model = MultimodalRePR(cfg)
    out = model(patches, text_ids, text_mask)
    assert torch.isfinite(out["total"])
    assert out["repr_vocab_pmi"].item() > 0 and out["repr_inc_i2t"].item() > 0
    out["total"].backward()
    s = model.fast_similarity(patches, text_ids, text_mask)
    assert s.shape == (6, 6) and torch.isfinite(s).all()
