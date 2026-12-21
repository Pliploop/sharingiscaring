import torch

from src.networks.rope_vit import RoPEViT


def test_gathered_tokens_with_positions_match_key_masked_full_sequence():
    """JEMPAv1 gathers the context tokens before the latent encoder; with their positions passed, RoPEViT must give
    the outputs a key-padding mask over the full sequence gives at those positions (FullPoolRetrieval reranking)."""
    torch.manual_seed(0)
    for grid, n in (([2, 4], 9), (None, 9)):
        vit = RoPEViT(embed_dim=32, depth=2, num_heads=4, grid=grid, max_len=8, init_values=None).eval()  # no LayerScale: blocks matter
        x = torch.randn(2, n, 32)
        ctx = torch.zeros(2, n, dtype=torch.bool)
        ctx[0, [0, 2, 3, 7]] = ctx[1, [1, 4, 5, 8]] = True
        pos = torch.arange(n).expand(2, n)[ctx].view(2, -1)
        gathered = vit(x[ctx].view(2, 4, 32), positions=pos)
        full = vit(x, attention_mask=ctx)[ctx].view(2, 4, 32)
        assert torch.allclose(gathered, full, atol=1e-5)
        assert not torch.allclose(gathered, vit(x[ctx].view(2, 4, 32)), atol=1e-3)  # positions matter
