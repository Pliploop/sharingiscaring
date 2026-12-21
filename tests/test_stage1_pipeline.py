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
