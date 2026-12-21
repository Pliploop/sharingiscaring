"""Token masking and gathering utilities (ported from nCLAP's MJEMPA + 2D block masking for RePR)."""
import torch


def keep_mask(
    valid: torch.Tensor,
    ratio: float,
    generator: torch.Generator | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean mask keeping fraction (1 - ratio) of each row's valid tokens (at least 1).

    Pads with invalid slots when row valid counts differ so every row has the same kept count K
    (allowing direct gather to (B, K, D)). If ratio >= 1.0, keeps nothing.
    """
    B, N = valid.shape
    if ratio >= 1.0:
        return torch.zeros_like(valid)
    k = ((1.0 - ratio) * valid.sum(1)).round().long().clamp(min=1)
    K = int(k.max())
    noise = torch.rand(B, N, device=valid.device, generator=generator) if noise is None else noise
    rank_valid = noise.masked_fill(~valid, 2.0).argsort(1).argsort(1)
    rank_pad = noise.masked_fill(valid, 2.0).argsort(1).argsort(1)
    return (valid & (rank_valid < k[:, None])) | (~valid & (rank_pad < (K - k)[:, None]))


def gather_tokens(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Gather kept positions from (B, N, ...) -> (B, K, ...)."""
    return x[keep].view(keep.size(0), -1, *x.shape[2:])


def masked_mean_pool(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """Mean-pool (B, N, D) over valid positions."""
    if valid is None:
        return x.mean(1)
    w = valid[..., None].to(x.dtype)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


def block_mask_2d_noise(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    block_size: int = 2,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate block-correlated noise on a 2D patch grid (B, grid_h * grid_w) in [0, 2) for keep_mask."""
    bh = max(1, (grid_h + block_size - 1) // block_size)
    bw = max(1, (grid_w + block_size - 1) // block_size)
    coarse = torch.rand(batch_size, bh, bw, device=device, generator=generator)
    up = coarse.repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)
    up = up[:, :grid_h, :grid_w]
    jitter = 1e-3 * torch.rand(batch_size, grid_h, grid_w, device=device, generator=generator)
    return (up + jitter).reshape(batch_size, grid_h * grid_w)


def sample_repr_masks(
    batch_size: int,
    num_tokens: int,
    min_mask_a: float = 0.75,
    min_mask_b: float = 0.90,
    valid: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample RePR views (A, B, AB, target_idx p) with mask ratios ~ U[min_mask, 1.0].

    Returns:
      keep_a: (B, N) bool
      keep_b: (B, N) bool
      keep_ab: (B, N) bool = keep_a | keep_b (excluding target p)
      target_idx: (B,) long index of target patch p not in A or B
    """
    if valid is None:
        valid = torch.ones(batch_size, num_tokens, dtype=torch.bool, device=device)

    # First pick one valid target patch p per sample so p is guaranteed disjoint from A and B.
    p_noise = torch.rand(batch_size, num_tokens, device=device).masked_fill(~valid, 2.0)
    target_idx = p_noise.argmin(dim=1)  # (B,)
    avail = valid.clone()
    avail.scatter_(1, target_idx[:, None], False)

    ratio_a = float(torch.empty(()).uniform_(min_mask_a, 1.0))
    ratio_b = float(torch.empty(()).uniform_(min_mask_b, 1.0))
    # Cap so at least 1 token is kept in A unless ratio == 1
    keep_a = keep_mask(avail, min(ratio_a, 0.999)) if avail.any() else torch.zeros_like(valid)
    keep_b = keep_mask(avail, min(ratio_b, 0.999)) if avail.any() else torch.zeros_like(valid)
    keep_ab = keep_a | keep_b
    return keep_a, keep_b, keep_ab, target_idx
