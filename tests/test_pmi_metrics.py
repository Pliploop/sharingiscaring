import math
import torch

from src.pmi import (
    bank_prior_pmi,
    content_token_mask,
    fast_auroc,
    lme,
    pmi_calibration_metrics,
    rerank_bank_z,
    retrieval_metrics,
    untie,
)


def test_untie_breaks_constant_matrix_to_chance():
    S = torch.zeros(20, 20)
    m = retrieval_metrics(S)
    assert m["m2t_R1"] < 0.25
    assert 0.35 < m["auroc"] < 0.65


def test_retrieval_metrics_perfect_and_multicaption():
    # 4 media items, 2 captions each -> 8 captions
    owner = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    S = torch.zeros(4, 8)
    for j, o in enumerate(owner):
        S[o, j] = 10.0
    m = retrieval_metrics(S, owner=owner, prefix_m="i")
    assert m["i2t_R1"] == 1.0
    assert m["t2i_R1"] == 1.0
    assert m["auroc"] == 1.0


def test_bank_prior_pmi_removes_caption_bias():
    # Generic caption 0 gets +5 bias across every media item; true match is diagonal +2
    n_pool, n_bank, n_cap = 10, 20, 10
    bias = torch.linspace(5.0, 0.0, n_cap)
    pool = bias[None, :].repeat(n_pool, 1) + 2.0 * torch.eye(n_pool)
    bank = bias[None, :].repeat(n_bank, 1)
    raw = retrieval_metrics(pool)
    pmi = bank_prior_pmi(pool, bank)
    fixed = retrieval_metrics(pmi)
    assert raw["m2t_R1"] < 0.5
    assert fixed["m2t_R1"] == 1.0
    assert fixed["t2m_R1"] == 1.0


def test_rerank_bank_z_lifts_base_without_leakage():
    torch.manual_seed(0)
    n = 30
    # Base gets true match in top-5, slow PMI nails top-1
    base = torch.randn(n, n)
    base += 2.0 * torch.eye(n)
    slow = torch.randn(n, n) * 0.2 + 4.0 * torch.eye(n)
    bank_b = torch.randn(40, n)
    bank_l = torch.randn(40, n) * 0.2
    fused = rerank_bank_z(base, slow, k=5, alpha=0.5, bank_B=bank_b, bank_L=bank_l)
    m_base = retrieval_metrics(base)
    m_fused = retrieval_metrics(fused)
    assert m_fused["m2t_R1"] >= m_base["m2t_R1"]


def test_content_token_mask_and_calibration():
    mask = content_token_mask(["The", "song", "features", "##guitar", "and", "piano", "."])
    assert mask == [False, False, False, True, False, True, False]
    x = torch.linspace(-3.0, 3.0, 50)
    cal = pmi_calibration_metrics(x, x)
    assert math.isclose(cal["r2"], 1.0, abs_tol=1e-6)
    assert math.isclose(cal["spearman"], 1.0, abs_tol=1e-6)
