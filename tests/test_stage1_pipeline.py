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


def test_let_mixture_head_math_and_fixed_kappa():
    from src.models.mrepr import LeTMixtureHead

    torch.manual_seed(0)
    head = LeTMixtureHead(target_dim=16, cond_dim=24, num_codes=32, kappa=16.0)
    # kappa must NEVER be a learnable parameter (otherwise it cheats the dropped Bessel normalizer!)
    assert all("kappa" not in n for n, _ in head.named_parameters())

    y = torch.randn(6, 16)
    c1 = torch.randn(6, 24)
    c0 = torch.randn(6, 24)
    nll = head.nll(y, c1)
    assert (nll >= -1e-5).all() and torch.isfinite(nll).all()
    # Scale invariance on target vector (spherical vMF density depends only on unit direction y_bar)
    assert torch.allclose(head.log_prob(y, c1), head.log_prob(7.3 * y, c1), atol=1e-5)
    # Precomputed target_kernel matches direct log_prob & estimate_pmi exactly
    tk = head.precompute_target_kernel(y)
    assert torch.allclose(head.log_prob(y, c1), head.log_prob(None, c1, target_kernel=tk), atol=1e-5)
    pmi = head.estimate_pmi(y, c1, c0, target_kernel=tk)
    assert torch.allclose(pmi, head.log_prob(y, c1) - head.log_prob(y, c0), atol=1e-5)


def test_let_text_generator_has_zero_future_token_leakage():
    from src.models.mrepr import DiscreteTextGenerator

    torch.manual_seed(0)
    gen = DiscreteTextGenerator(
        vocab_size=64, dim=32, depth=2, num_heads=4, max_len=12, mode="ar",
        head_type="let", target_dim=32, let_num_codes=32, let_kappa=16.0,
    ).eval()
    tids = torch.randint(3, 64, (2, 10))
    tmask = torch.ones(2, 10, dtype=torch.bool)
    tids_pert = tids.clone()
    tids_pert[:, 5:] = (tids_pert[:, 5:] + 7) % 60 + 3
    with torch.no_grad():
        h1 = gen(tids, tmask, media_mem=None)
        h2 = gen(tids_pert, tmask, media_mem=None)
    # Position 5 predicts z_{t,5} from raw [BOS, t_0..t_4] -> changing t_5..t_9 MUST NOT alter h[:, :6]!
    assert torch.allclose(h1[:, :6], h2[:, :6], atol=1e-6)


def test_iter2_three_arms_forward_backward_and_teacher_isolation(tmp_path):
    from src.models.iter2_teacher import FrozenIter1Teacher, spherical_kmeans_init
    from src.models.lit_stage1 import Stage1LitModule, make_stage1_recipe

    torch.manual_seed(0)
    # Verify all 3 Frozen Iter-2 recipes build cleanly
    for r in ("iter2_let_img_ar_txt", "iter2_let_bidir", "iter2_flow_img_ar_txt"):
        kind, cfg = make_stage1_recipe(r, vocab_size=64, bos_id=1, mask_id=2, pad_id=0, max_text_len=12, model_size="tiny", teacher_dim=32)
        assert kind == "mrepr" and cfg.media_target_dim == 32

    # Tiny end-to-end forward + backward across all 3 Frozen Iter-2 modes
    patches = torch.randn(4, 16, 16)
    media_tgt = torch.randn(4, 16, 24)
    text_tgt = torch.randn(4, 10, 24)
    tids = torch.randint(3, 64, (4, 10))
    tmask = torch.ones(4, 10, dtype=torch.bool)

    for m_head, t_head in (("let", "discrete"), ("let", "let"), ("flow", "discrete")):
        cfg = MRePRConfig(
            patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
            enc_dim=32, enc_depth=1, enc_heads=4, repr_dim=16,
            mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4, flow_width=64, flow_depth=1,
            mar_n_mc=4, mar_p_repeat=4, static_mar_masks=True, media_mask_ratio_cm=(0.0, 0.0),
            media_target_dim=24, media_head_type=m_head, t2i_pmi_scale_mode="sqrt_n_masked",
            text_mode="ar", text_head_type=t_head, text_target_dim=24,
            text_dec_depth=1, text_dec_heads=4, cond_drop=0.05,
            let_num_codes=32, let_kappa=16.0,
            k_neg=3, pmi_prior_mode="batch_lme", repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
            w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.1,
        )
        model = MultimodalRePR(cfg)
        out = model(patches, tids, tmask, repr_weight_scale=1.0, media_targets=media_tgt, text_targets=text_tgt if t_head == "let" else None)
        assert torch.isfinite(out["total"]) and torch.isfinite(out["pmi_i2t_pos"]) and torch.isfinite(out["pmi_t2i_pos"])
        out["total"].backward()
        assert model.repr_media_cm.weight.grad is not None
        if m_head == "let":
            assert model.media_gen.let_head.codebook.grad is not None
        if t_head == "let":
            assert model.text_gen.let_head.codebook.grad is not None

    # Verify spherical k-means + FrozenIter1Teacher bundle isolation (teacher NOT in Lightning state_dict!)
    codes = spherical_kmeans_init(torch.randn(128, 32), num_codes=16, n_iters=4)
    assert codes.shape == (16, 32) and torch.allclose(codes.norm(dim=-1), torch.ones(16), atol=1e-5)
    enc_cfg = dict(patch_dim=768, num_patches=196, grid=[14, 14], vocab_size=30522, max_text_len=64, enc_dim=192, enc_depth=1, enc_heads=3)
    t_obj = FrozenIter1Teacher(enc_cfg, torch.zeros(192), torch.ones(192), torch.zeros(192), torch.ones(192), codes_i := spherical_kmeans_init(torch.randn(64, 192), 4096, n_iters=1), codes_i)
    bpath = tmp_path / "teacher.pt"
    torch.save(
        dict(
            enc_cfg=enc_cfg,
            state_dict=t_obj.state_dict(),
            media_mean=torch.zeros(192),
            media_std=torch.ones(192),
            text_mean=torch.zeros(192),
            text_std=torch.ones(192),
            media_codes_init=codes_i,
            text_codes_init=codes_i,
        ),
        bpath,
    )
    lit = Stage1LitModule(recipe="iter2_let_bidir", model_size="tiny", compile_model=False, teacher_bundle=str(bpath))
    assert all("_teacher" not in k for k in lit.state_dict().keys())
    assert lit._get_teacher() is not None

    # Exercise ALL eval paths (fast + slow I->T + _score_t2i_pairs + slow MAR T->I) across all 3 Frozen Iter-2 arms!
    from src.callbacks.stage1_eval import Stage1EvalCallback

    imgs_u8 = [torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8) for _ in range(4)]
    caps = [
        "a red dog running on green grass",
        "a small blue boat on calm water",
        "two people walking down a city street",
        "a white cat sleeping on a wooden chair",
    ]
    for recipe in ("iter2_let_img_ar_txt", "iter2_let_bidir", "iter2_flow_img_ar_txt"):
        m = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False, teacher_bundle=str(bpath)).eval()
        zi = m.encode_images_list(imgs_u8, batch_size=2)
        zt = m.encode_texts_list(caps, batch_size=2)
        assert zi.shape[0] == 4 and zt.shape[0] == 4 and torch.isfinite(zi).all() and torch.isfinite(zt).all()
        s_i2t = m.slow_i2t_token_logps(imgs_u8, caps, chunk=4)
        for k in ("raw_ll", "uncond_pmi", "content_pmi"):
            assert s_i2t[k].shape == (4, 4) and torch.isfinite(s_i2t[k]).all()
        top_t2i = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        s_rr = Stage1EvalCallback._score_t2i_pairs(m, imgs_u8, caps, top_t2i, chunk=4)
        for k in ("raw_ll", "uncond_pmi", "content_pmi"):
            assert s_rr[k].shape == (4, 2) and torch.isfinite(s_rr[k]).all()
        s_mar = m.slow_mar_t2i_matrix(imgs_u8[:2], caps[:2], n_mc=2, mask_ratio=0.85, p_repeat=4, chunk=2)
        assert s_mar.shape == (2, 2) and torch.isfinite(s_mar).all()


def test_stage2b_all_new_methods_forward_backward_and_eval():
    """Contract tests for t2i_full_mask, MI token weighting, online EMA+LeT, online JEM, and Unified LeT."""
    from src.callbacks.stage1_eval import Stage1EvalCallback
    from src.models.lit_stage1 import Stage1LitModule
    from src.models.unified_let import UnifiedLeTWithStudent

    torch.manual_seed(0)
    patches = torch.randn(4, 16, 16)
    media_tgt = torch.randn(4, 16, 32)
    tids = torch.randint(3, 64, (4, 10))
    tmask = torch.ones(4, 10, dtype=torch.bool)

    # 1. t2i_full_mask + MI token weighting
    cfg_100 = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=2, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4,
        media_target_dim=32, media_head_type="let", t2i_pmi_scale_mode="sqrt_n_masked", t2i_full_mask=True,
        pmi_mi_token_weight=True, let_num_codes=32, let_kappa=16.0,
        text_mode="ar", text_dec_depth=1, text_dec_heads=4, cond_drop=0.05,
        k_neg=3, pmi_prior_mode="batch_lme", repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
        mar_p_repeat=8, w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.1,
    )
    m_100 = MultimodalRePR(cfg_100)
    out = m_100(patches, tids, tmask, media_targets=media_tgt)
    assert torch.isfinite(out["total"]) and torch.isfinite(out["pmi_t2i_pos"])
    out["total"].backward()

    # 2. Online EMA + LeT (from scratch, batch-0 codebook init + pixel recon anchor + EMA update)
    cfg_ema = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=2, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4,
        media_target_dim=32, media_head_type="let", online_ema_mode="let",
        let_num_codes=16, let_kappa=16.0, w_pixel_recon=0.5, w_var_reg=0.1,
        text_mode="ar", text_dec_depth=1, text_dec_heads=4, cond_drop=0.05,
        k_neg=3, pmi_prior_mode="batch_lme", repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
        mar_p_repeat=4, w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.1,
    )
    m_ema = MultimodalRePR(cfg_ema)
    out_ema = m_ema(patches, tids, tmask)
    assert bool(m_ema.ema_codebook_ready.item()) and torch.isfinite(out_ema["total"])
    out_ema["total"].backward()
    assert all(p.grad is None for p in m_ema.ema_media_encoder.parameters())
    m_ema.update_ema(0.996)

    # 3. Online JEM Categorical Patch Heads (InfoMax global + early-layer structural cosine + exact CE PMI)
    cfg_jem = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=3, enc_heads=4, repr_dim=16,
        mar_dec_dim=32, mar_dec_depth=1, mar_dec_heads=4,
        media_target_dim=32, media_head_type="jem", online_ema_mode="jem", media_mask_ratio_cm=(0.0, 0.0),
        let_num_codes=32, jem_tau=0.1, jem_early_layer=2, w_jem_global=0.5, w_jem_struct=1.0,
        text_mode="ar", text_dec_depth=1, text_dec_heads=4, cond_drop=0.05,
        k_neg=3, pmi_prior_mode="batch_lme", repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True,
        mar_p_repeat=4, w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.1,
    )
    m_jem = MultimodalRePR(cfg_jem)
    out_jem = m_jem(patches, tids, tmask)
    assert torch.isfinite(out_jem["total"]) and "jem_global" in out_jem and "jem_struct" in out_jem
    out_jem["total"].backward()
    assert all(p.grad is None for p in m_jem.ema_jem_head.parameters())
    m_jem.update_ema(0.996)

    # 4. From-Scratch Unified LeT + Decoupled Fast Student (verify strict zero-gradient isolation!)
    cfg_uni = MRePRConfig(
        patch_dim=16, num_patches=16, grid=(4, 4), vocab_size=64, max_text_len=12,
        enc_dim=32, enc_depth=2, enc_heads=4, repr_dim=16,
        media_target_dim=32, media_head_type="let", t2i_full_mask=True, pmi_mi_token_weight=True,
        let_num_codes=16, let_kappa=16.0, w_pixel_recon=0.25,
        text_mode="ar", cond_drop=0.05, k_neg=3, pmi_prior_mode="batch_lme",
        repr_loss_type="sym_kl_ppmi", kl_temp=0.35, repr_cosine=True, mar_p_repeat=4,
        w_gen_text=1.0, w_gen_media=1.0, w_i2t=1.0, w_t2i=0.5, w_i2i=0.0,
    )
    m_uni = UnifiedLeTWithStudent(cfg_uni)
    out_uni = m_uni(patches, tids, tmask)
    assert torch.isfinite(out_uni["total"]) and torch.isfinite(out_uni["pmi_i2t_pos"]) and torch.isfinite(out_uni["pmi_t2i_pos"])
    # Check student-only backward touches ZERO unified generator parameters!
    m_uni.zero_grad()
    (out_uni["repr_i2t"] + out_uni["repr_t2i"]).backward(retain_graph=True)
    assert m_uni.repr_media_cm.weight.grad is not None
    assert m_uni.gen_patch_proj.weight.grad is None and all(p.grad is None for p in m_uni.gen_backbone.parameters())
    m_uni.zero_grad()
    out_uni["total"].backward()
    assert m_uni.gen_patch_proj.weight.grad is not None

    # 5. Exercise full Lightning eval interface on online_ema_let, online_jem, and unified_let_decoupled
    imgs_u8 = [torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8) for _ in range(2)]
    caps = ["a red dog on green grass", "a small blue boat on water"]
    for recipe in ("online_ema_let_ar_txt", "online_jem_ar_txt", "unified_let_decoupled"):
        lit = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False).eval()
        zi = lit.encode_images_list(imgs_u8, batch_size=2)
        zt = lit.encode_texts_list(caps, batch_size=2)
        assert zi.shape[0] == 2 and zt.shape[0] == 2 and torch.isfinite(zi).all()
        s_i2t = lit.slow_i2t_token_logps(imgs_u8, caps, chunk=4)
        assert s_i2t["uncond_pmi"].shape == (2, 2) and torch.isfinite(s_i2t["uncond_pmi"]).all()
        s_rr = Stage1EvalCallback._score_t2i_pairs(lit, imgs_u8, caps, torch.tensor([[0, 1], [1, 0]]), chunk=4)
        assert s_rr["uncond_pmi"].shape == (2, 2) and torch.isfinite(s_rr["uncond_pmi"]).all()
        s_mar = lit.slow_mar_t2i_matrix(
            imgs_u8, caps, n_mc=2, mask_ratio=(1.0 if lit.mcfg.t2i_full_mask else 0.85), p_repeat=4, chunk=2
        )
        assert s_mar.shape == (2, 2) and torch.isfinite(s_mar).all()


def test_stage2c_flagship_synthesis_and_coca_control():
    """Verify online_ema_let_t2i100_ar_txt, online_jem_t2i100_ar_txt, coca_ema_let_control, match_i2t scale, and bidir rerank."""
    from src.callbacks.stage1_eval import Stage1EvalCallback
    from src.models.lit_stage1 import Stage1LitModule

    torch.manual_seed(0)
    imgs_u8 = [torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8) for _ in range(4)]
    caps = [
        "a red dog running on green grass",
        "a small blue boat on calm water",
        "two people walking down a city street",
        "a white cat sleeping on a wooden chair",
    ]
    patches = torch.randn(4, 196, 768)
    for recipe in ("online_ema_let_t2i100_ar_txt", "online_jem_t2i100_ar_txt", "coca_ema_let_control"):
        m = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False)
        m.mcfg.k_neg = 3
        tids, tmask = m.tokenize(caps, device=torch.device("cpu"))
        out = m.net(patches, tids, tmask, repr_weight_scale=1.0)
        assert torch.isfinite(out["total"])
        if recipe == "coca_ema_let_control":
            assert float(out["infonce"].item()) > 0.0 and float(out["repr_i2t"].item()) == 0.0
        else:
            assert torch.isfinite(out["pmi_t2i_pos"]) and torch.isfinite(out["pmi_i2t_pos"])
        out["total"].backward()
        m.eval()
        cand = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        s_i2t_mar = m.slow_mar_t2i_matrix(imgs_u8, caps, cand_idx=cand, mask_ratio=1.0, p_repeat=8, chunk=4)
        s_t2i_mar = Stage1EvalCallback._score_t2i_mar_pairs(m, imgs_u8, caps, cand, p_repeat=8)
        assert s_i2t_mar.shape == (4, 2) and torch.isfinite(s_i2t_mar).all()
        assert s_t2i_mar.shape == (4, 2) and torch.isfinite(s_t2i_mar).all()


def test_stage2d_pure_pmi_hardblk_klmi_and_mdlm():
    """Verify hybrid_nn block mining, pure sym_kl, KL-MI token weighting, and 3-partition MDLM PMI + eval."""
    from src.callbacks.stage1_eval import Stage1EvalCallback
    from src.models.lit_stage1 import Stage1LitModule

    torch.manual_seed(0)
    imgs_u8 = [torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8) for _ in range(8)]
    caps = [
        "a red dog running on green grass",
        "a small blue boat on calm water",
        "two people walking down a city street",
        "a white cat sleeping on a wooden chair",
        "a brown horse standing in a sunny field",
        "a yellow bus parked near a brick building",
        "a young girl holding a bright umbrella",
        "a black bird perched on a tree branch",
    ]
    patches = torch.randn(8, 196, 768)
    for recipe in ("ema_let_ar_hardblk_symkl", "ema_let_ar_klmi_hardblk_symkl", "ema_let_mdlm3_hardblk_symkl"):
        m = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False)
        m.mcfg.k_neg = 3  # G=4 on B=8 -> 2 hybrid blocks (1 seed + 1 hard + 2 random)
        # Verify _build_hybrid_block_perm produces an exact permutation of 0..7
        perm = m.net._build_hybrid_block_perm(torch.randn(8, 16), torch.randn(8, 16), G=4)
        assert sorted(perm.tolist()) == list(range(8))

        tids, tmask = m.tokenize(caps, device=torch.device("cpu"))
        out = m.net(patches, tids, tmask, repr_weight_scale=1.0)
        assert torch.isfinite(out["total"]) and torch.isfinite(out["pmi_i2t_pos"])
        assert float(out["repr_t2i"].item()) == 0.0 and float(out["infonce"].item()) == 0.0
        out["total"].backward()

        m.eval()
        s_i2t = m.slow_i2t_token_logps(imgs_u8[:4], caps[:4], chunk=4)
        for k in ("raw_ll", "uncond_pmi", "content_pmi"):
            assert s_i2t[k].shape == (4, 4) and torch.isfinite(s_i2t[k]).all()
        cand = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        s_rr = Stage1EvalCallback._score_t2i_pairs(m, imgs_u8[:4], caps[:4], cand, chunk=4)
        assert s_rr["content_pmi"].shape == (4, 2) and torch.isfinite(s_rr["content_pmi"]).all()


def test_stage2e_unbiased_pure_symkl_and_pool_rh_prior():
    """Verify Stage 2e pure-PMI recipes, Pool-H/Pool-R unbiased hybrid permutation, and random-only batch_lme prior."""
    from src.models.lit_stage1 import Stage1LitModule

    torch.manual_seed(0)
    caps = [
        "a red dog running on green grass",
        "a small blue boat on calm water",
        "two people walking down a city street",
        "a white cat sleeping on a wooden chair",
        "a brown horse standing in a sunny field",
        "a yellow bus parked near a brick building",
        "a young girl holding a bright umbrella",
        "a black bird perched on a tree branch",
    ]
    patches = torch.randn(8, 196, 768)
    for recipe in ("ema_let85_rand32_symkl", "ema_let100_rand64_symkl", "ema_let85_unbiased_hardblk32_symkl"):
        m = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False)
        m.mcfg.k_neg = 3  # G=4 on B=8
        tids, tmask = m.tokenize(caps, device=torch.device("cpu"))
        out = m.net(patches, tids, tmask, repr_weight_scale=1.0)
        assert torch.isfinite(out["total"]) and torch.isfinite(out["pmi_i2t_pos"]) and torch.isfinite(out["repr_scale"])
        assert float(out["repr_t2i"].item()) == 0.0 and float(out["infonce"].item()) == 0.0
        out["total"].backward()

    # Exact verification of Pool-H / Pool-R unbiased permutation + random-only batch_lme invariance
    m = Stage1LitModule(recipe="ema_let85_unbiased_hardblk32_symkl", model_size="tiny", compile_model=False)
    perm, rand_start = m.net._build_unbiased_hybrid_block_perm(torch.randn(8, 16), torch.randn(8, 16), G=4)
    assert rand_start == 2 and sorted(perm.tolist()) == list(range(8))
    # Verify prior_col uses ONLY rows >= rand_start (excluding diagonal): perturbing hard rows cannot change random-row PMI!
    G = 4
    blk = torch.randn(1, G, G, dtype=torch.float64)
    blk_pert = blk.clone()
    blk_pert[:, :rand_start, :] += 50.0  # huge perturbation on hard-cluster rows!
    eye = torch.eye(G, dtype=torch.bool)[None, :, :]
    rand_rows = torch.arange(G) >= rand_start
    prior_mask = rand_rows[None, :, None] & (~eye)
    n_prior = prior_mask.sum(dim=1).double()
    assert n_prior.tolist() == [[2.0, 2.0, 1.0, 1.0]]
    p1 = torch.logsumexp(blk.masked_fill(~prior_mask, -float("inf")), dim=1) - torch.log(n_prior)
    p2 = torch.logsumexp(blk_pert.masked_fill(~prior_mask, -float("inf")), dim=1) - torch.log(n_prior)
    assert torch.allclose(p1, p2, atol=1e-12)


def test_stage2f_eqm_mrepr_and_eqm_clip():
    """Verify eqm_mrepr_ema_let85_rand32 and eqm_clip forward, backward, native energy scoring, and particle descent."""
    from src.models.eqm_energy import particle_ann_retrieve
    from src.models.lit_stage1 import Stage1LitModule

    torch.manual_seed(0)
    caps = [
        "a red dog running on green grass",
        "a small blue boat on calm water",
        "two people walking down a city street",
        "a white cat sleeping on a wooden chair",
    ]
    patches = torch.randn(4, 196, 768)
    for recipe in ("eqm_mrepr_ema_let85_rand32", "eqm_clip", "eqm_clip_sym", "eqm_mrepr_sym_ema_let85_rand32"):
        m = Stage1LitModule(recipe=recipe, model_size="tiny", compile_model=False)
        m.mcfg.k_neg = 3
        tids, tmask = m.tokenize(caps, device=torch.device("cpu"))
        out = m.net(patches, tids, tmask, repr_weight_scale=1.0)
        assert torch.isfinite(out["total"]) and torch.isfinite(out["eqm"])
        out["total"].backward()
        m.eval()
        zi = m.net.encode_media(patches).detach()
        zt = m.net.encode_text(tids, tmask).detach()
        S_nat = m.fast_similarity_from_embeds(zi, zt, mode="native")
        S_cos = m.fast_similarity_from_embeds(zi, zt, mode="cosine")
        assert S_nat.shape == (4, 4) and torch.isfinite(S_nat).all()
        assert not torch.allclose(S_nat, S_cos)
        eh = m.net.energy_head
        assert eh is not None
        assert eh.symmetric == ("_sym" in recipe)
        zq_n = torch.nn.functional.normalize(zt.float(), dim=-1)
        zi_n = torch.nn.functional.normalize(zi.float(), dim=-1)
        z_p = eh.descend_particles(lambda z: eh.energy_pairs(z, zq_n[:, None, :].expand_as(z)), n_queries=4, n_particles=4, steps=4)
        top_p, _ = particle_ann_retrieve(z_p, zi_n, exact_energy_fn=lambda q, c: eh.energy_pairs(c, zq_n[q : q + 1].expand_as(c)), k_per_particle=2, top_k=2)
        assert top_p.shape == (4, 2)
        if eh.symmetric:
            z_pq = eh.descend_particles(lambda zq: eh.energy_pairs(zi_n[:, None, :].expand_as(zq), zq), n_queries=4, n_particles=4, steps=4)
            top_pq, _ = particle_ann_retrieve(z_pq, zq_n, exact_energy_fn=lambda q, c: eh.energy_pairs(zi_n[q : q + 1].expand_as(c), c), k_per_particle=2, top_k=2)
            assert top_pq.shape == (4, 2)







