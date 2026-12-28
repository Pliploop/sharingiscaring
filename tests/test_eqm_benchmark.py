"""Unit tests for the CLIP-Limitations synthetic benchmark and EqM-E explicit energy head."""
import torch

from scripts.bench_clip_limits_2x2 import UnifiedBenchModel, evaluate_model, run_variant
from src.data.synthetic_clip_limits import SyntheticMultimodalWorld, WorldSpec
from src.models.eqm_energy import EqMEnergyHead, particle_ann_retrieve


def test_eqm_energy_head_grad_and_particle_descent():
    torch.manual_seed(0)
    eh = EqMEnergyHead(repr_dim=16, hidden_dim=64, num_blocks=2)
    zx = torch.randn(8, 16)
    zq = torch.randn(8, 16)
    loss = eh.eqm_loss(zx, zq, n_draws=2)
    assert torch.isfinite(loss)
    loss.backward()
    for n, p in eh.named_parameters():
        if n in ("log_score_scale", "out_proj.bias"):
            # Additive scalar energy bias and logit temperature do not enter grad_z E_theta
            assert p.grad is None
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/bad grad on {n}"

    eh.eval()
    zq_n = torch.nn.functional.normalize(zq[:4], dim=-1)
    z_cat = torch.nn.functional.normalize(torch.randn(32, 16), dim=-1)
    z_p = eh.descend_particles(
        lambda z: eh.energy_pairs(z, zq_n[:, None, :].expand_as(z)),
        n_queries=4,
        n_particles=6,
        steps=5,
    )
    assert z_p.shape == (4, 6, 16) and torch.isfinite(z_p).all()
    top_idx, avg_u = particle_ann_retrieve(
        z_p,
        z_cat,
        exact_energy_fn=lambda q, cand: eh.energy_pairs(cand, zq_n[q : q + 1].expand_as(cand)),
        k_per_particle=3,
        top_k=5,
    )
    assert top_idx.shape == (4, 5) and avg_u.item() > 0


def test_synthetic_world_and_all_2x2_variants_smoke():
    world = SyntheticMultimodalWorld(WorldSpec(seed=42))
    suite = world.build_eval_suite(n_catalogue=128, seed=99)
    device = torch.device("cpu")
    for variant in ("CLIP", "MLP-CLIP", "EqM-CLIP", "MRePR", "MLP-MRePR", "EqM-MRePR"):
        res = run_variant(
            variant=variant,
            world=world,
            suite=suite,
            steps=3,
            batch_size=32,
            repr_dim=16,
            lr=1e-3,
            w_eqm=1.0,
            seed=7,
            device=device,
        )
        for k in ("spec_t2i_R1", "mm_full_cov10", "or_full_both10", "and_full_prec5", "not_full_prec5", "swap_attr_fast", "edit_succ5", "hidden_probe_acc", "rankme_img"):
            assert k in res and torch.isfinite(torch.tensor(res[k])), f"Bad {k} for {variant}: {res.get(k)}"
