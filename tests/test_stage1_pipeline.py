"""End-to-end Lightning contract tests for Stage 1 recipes and compositional swap builder."""
import torch

from src.callbacks.stage1_eval import build_compositional_swaps
from src.models.mrepr import MRePRConfig, MultimodalRePR


def test_compositional_swap_builder_produces_same_bow_minimal_pairs():
    img = torch.zeros(3, 224, 224, dtype=torch.uint8)
    rows = [
        (img, ["A man in a red shirt holding a blue ball in the park."], "d1"),
        (img, ["A dog chasing a cat across the green lawn near a tall tree."], "d2"),
        (img, ["A young woman wearing a white hat next to an old wooden house."], "d3"),
    ]
    swaps = build_compositional_swaps(rows, max_pairs=10, seed=0)
    a_imgs, a_pos, a_neg = swaps["swap_attr"]
    o_imgs, o_pos, o_neg = swaps["swap_order"]
    assert len(a_imgs) >= 2 and len(o_imgs) >= 2
    for p, n in zip(a_pos, a_neg):
        assert p.lower() != n.lower()
        assert sorted(p.lower().replace(".", "").split()) == sorted(n.lower().replace(".", "").split())
    for p, n in zip(o_pos, o_neg):
        assert p.lower() != n.lower()
        assert sorted(p.lower().replace(".", "").split()) == sorted(n.lower().replace(".", "").split())


def test_mrepr_mar_p_repeat_and_chunked_pmi():
    torch.manual_seed(0)
    cfg = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
        mar_n_mc=4, mar_p_repeat=4, pmi_eval_chunk=5,
        text_mode="ar", text_dec_depth=1, text_dec_heads=4,
        k_neg=3, repr_loss_type="sym_kl_ppmi", repr_cosine=True,
        w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.2, w_i2i=0.05,
    )
    model = MultimodalRePR(cfg)
    patches = torch.randn(4, 16, 16)
    tids = torch.randint(3, 64, (4, 10))
    tmask = torch.ones(4, 10, dtype=torch.bool)
    out = model(patches, tids, tmask)
    assert torch.isfinite(out["total"])
    out["total"].backward()


def test_stage1b_gen_warmup_skip_and_full_image_mar_scale():
    from src.models.lit_stage1 import make_stage1_recipe

    torch.manual_seed(0)
    kind, cfg = make_stage1_recipe("mrepr_bidir_s1b", vocab_size=64, bos_id=1, mask_id=2, pad_id=0, max_text_len=12)
    assert kind == "mrepr" and cfg.kl_temp == 0.35 and cfg.cond_drop == 0.1 and cfg.media_mask_ratio_cm == (0.0, 0.0)
    small_cfg = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
        mar_n_mc=4, mar_p_repeat=4, static_mar_masks=True, media_mask_ratio_cm=(0.0, 0.0),
        text_mode="ar", text_dec_depth=1, text_dec_heads=4,
        k_neg=3, repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
        w_gen_text=1.0, w_gen_media=1.0, w_i2t=2.0, w_t2i=0.5, w_i2i=0.1,
    )
    model = MultimodalRePR(small_cfg)
    patches = torch.randn(4, 16, 16)
    tids = torch.randint(3, 64, (4, 10))
    tmask = torch.ones(4, 10, dtype=torch.bool)
    # 1. Pure generator warmup step (repr_weight_scale=0.0): skips repr cleanly, no grad on repr_media_cm
    out_w = model(patches, tids, tmask, repr_weight_scale=0.0)
    assert float(out_w["repr_i2t"].item()) == 0.0 and float(out_w["repr_t2i"].item()) == 0.0
    out_w["total"].backward()
    assert model.repr_media_cm.weight.grad is None
    model.zero_grad()
    # 2. Active joint step: finite full-image MAR PMI + gradients on repr heads
    out_j = model(patches, tids, tmask, repr_weight_scale=1.0)
    assert torch.isfinite(out_j["total"]) and "pmi_t2i_pos" in out_j
    out_j["total"].backward()
    assert model.repr_media_cm.weight.grad is not None


def test_stage1c_batch_lme_prior_and_recipe():
    import math
    from src.models.lit_stage1 import make_stage1_recipe

    torch.manual_seed(0)
    kind, cfg = make_stage1_recipe("mrepr_bidir_s1c", vocab_size=64, bos_id=1, mask_id=2, pad_id=0, max_text_len=12)
    assert kind == "mrepr" and cfg.pmi_prior_mode == "batch_lme" and cfg.cond_drop == 0.05 and cfg.w_i2t == 1.0
    small_cfg = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
        mar_n_mc=4, mar_p_repeat=4, static_mar_masks=True, media_mask_ratio_cm=(0.0, 0.0),
        text_mode="ar", text_dec_depth=1, text_dec_heads=4, cond_drop=0.05,
        k_neg=3, pmi_prior_mode="batch_lme", repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
        w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.1,
    )
    model = MultimodalRePR(small_cfg)
    patches = torch.randn(4, 16, 16)
    tids = torch.randint(3, 64, (4, 10))
    tmask = torch.ones(4, 10, dtype=torch.bool)
    out = model(patches, tids, tmask, repr_weight_scale=1.0)
    assert torch.isfinite(out["total"]) and torch.isfinite(out["pmi_i2t_pos"])
    out["total"].backward()
    # Verify exact leave-one-out LME math (no log(G) ceiling on matched diagonal!)
    G = 4
    lp = torch.tensor([[10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0], [0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 0.0, 10.0]], dtype=torch.float64)
    eye = torch.eye(G, dtype=torch.bool)
    prior = torch.logsumexp(lp.masked_fill(eye, -float("inf")), dim=0) - math.log(G - 1)
    pmi_diag = (lp - prior[None, :]).diag()
    assert torch.allclose(pmi_diag, torch.full((G,), 10.0, dtype=torch.float64), atol=1e-6)
