"""Explicit Equilibrium Matching Energy Head (EqM-E) for Multi-Mode & Compositional Retrieval.

Implements an explicit, twice-differentiable neural compatibility energy E_theta(z_x, z_q) in R:
  - Low energy = high compatibility (modes are local minima with grad_z E_theta = 0).
  - Decoupled from training loss: works identically with InfoNCE (EqM-CLIP) or Generative PMI SymKL (EqM-MRePR).
  - EqM-E gradient shaping (Wang & Du, arXiv:2510.02300):
      L_EqM-E = E_{gamma, eps}[ || grad_z E_theta(z_gamma, z_q) - c(gamma) * (eps - z_x) ||^2 ]
    with truncated linear decay c(gamma) vanishing at gamma=1 (clean data manifold).
  - Sub-linear multi-mode inference: drop S particles -> Nesterov Accelerated Gradient (NAG) descent on
    grad_z E_theta -> S parallel ANN lookups in catalogue z_x -> exact 1-pass -E_theta rerank on union.
  - Native zero-shot compositional algebra:
      AND(q1, q2):   E(z, q1) + E(z, q2)
      NOT(q1, q2):   E(z, q1) - gamma * E(z, q2)   (descent on q1, ascent on q2)
      OR(q1, q2):    -(1/beta) * log(exp(-beta * E(z, q1)) + exp(-beta * E(z, q2)))
      Edit(x0, q- -> q+): warm-start at z_x0, descend E(z, q+) - E(z, q-) + lam * ||z - z_x0||^2
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SmoothResBlock(nn.Module):
    """C^inf smooth residual MLP block (SiLU + LayerNorm) safe for create_graph=True EqM-E gradients."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a, b = self.fc1(self.norm(h)).chunk(2, dim=-1)
        return h + self.fc2(F.silu(a) * b)


class EqMEnergyHead(nn.Module):
    """Explicit scalar neural energy E_theta(z_x, z_q) with confining quadratic prior and EqM-E loss."""

    def __init__(
        self,
        repr_dim: int,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        eqm_cutoff: float = 0.6,
        eqm_grad_scale: float = 1.0,
        init_score_scale: float = 5.0,
        symmetric: bool = False,
    ):
        super().__init__()
        self.repr_dim = repr_dim
        self.eqm_cutoff = float(eqm_cutoff)
        self.eqm_grad_scale = float(eqm_grad_scale)
        self.symmetric = bool(symmetric)

        # Pairwise smooth interaction trunk: [z_x, z_q, z_x * z_q, z_x - z_q] -> scalar residual energy
        self.inp = nn.Linear(4 * repr_dim, hidden_dim)
        self.blocks = nn.ModuleList([_SmoothResBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

        # Learnable positive score scale decoupling InfoNCE/SymKL logit temperature from EqM gradient scale
        self.log_score_scale = nn.Parameter(torch.tensor(math.log(init_score_scale), dtype=torch.float32))
        # Optional learnable bilinear skip weight (gives clean warm-start geometry while allowing full nonlinearity)
        self.bilinear_w = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def c_schedule(self, gamma: torch.Tensor) -> torch.Tensor:
        """Wang & Du (2025) truncated linear decay: constant for gamma <= a, linearly vanishing to 0 at gamma = 1."""
        a = self.eqm_cutoff
        decay = ((1.0 - gamma) / max(1.0 - a, 1e-4)).clamp(0.0, 1.0)
        return self.eqm_grad_scale * decay

    def energy_pairs(self, z_x: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        """Compute scalar energy E_theta(z_x, z_q) for aligned pairs (..., d) -> (...,).

        Includes confining quadratic prior 0.5 * ||z_x||^2 (constant = 0.5 on unit sphere, guarantees coercivity
        during gradient descent / negative prompting so particles never diverge to infinity).
        """
        feat = torch.cat([z_x, z_q, z_x * z_q, z_x - z_q], dim=-1)
        h = F.silu(self.inp(feat))
        for blk in self.blocks:
            h = blk(h)
        res_e = self.out_proj(F.silu(self.out_norm(h))).squeeze(-1)
        if self.symmetric:
            quad = 0.5 * (z_x.pow(2).sum(dim=-1) + z_q.pow(2).sum(dim=-1))
        else:
            quad = 0.5 * z_x.pow(2).sum(dim=-1)
        bilin = -self.bilinear_w * (z_x * z_q).sum(dim=-1)
        return quad + bilin + res_e

    def energy_matrix(
        self, z_x: torch.Tensor, z_q: torch.Tensor, chunk_q: int = 128, chunk_x: int = 1024
    ) -> torch.Tensor:
        """Compute full (N_x, N_q) energy matrix E_theta(z_x[i], z_q[j]) with bounded peak memory."""
        nx, d = z_x.shape
        nq = z_q.size(0)
        if nx <= chunk_x and nq <= chunk_q:
            zx_exp = z_x[:, None, :].expand(nx, nq, d).reshape(nx * nq, d)
            zq_exp = z_q[None, :, :].expand(nx, nq, d).reshape(nx * nq, d)
            return self.energy_pairs(zx_exp, zq_exp).reshape(nx, nq)
        rows = []
        for sx in range(0, nx, chunk_x):
            zx_c = z_x[sx : sx + chunk_x]
            cx = zx_c.size(0)
            cols = []
            for sq in range(0, nq, chunk_q):
                zq_c = z_q[sq : sq + chunk_q]
                cq = zq_c.size(0)
                zx_exp = zx_c[:, None, :].expand(cx, cq, d).reshape(cx * cq, d)
                zq_exp = zq_c[None, :, :].expand(cx, cq, d).reshape(cx * cq, d)
                cols.append(self.energy_pairs(zx_exp, zq_exp).reshape(cx, cq))
            rows.append(torch.cat(cols, dim=1))
        return torch.cat(rows, dim=0)

    def score_pairs(self, z_x: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        """Compatibility score = -alpha * E_theta(z_x, z_q) (higher = more compatible)."""
        alpha = self.log_score_scale.exp().clamp(0.5, 100.0)
        return -alpha * self.energy_pairs(z_x, z_q)

    def score_matrix(
        self, z_x: torch.Tensor, z_q: torch.Tensor, chunk_q: int = 128, chunk_x: int = 1024
    ) -> torch.Tensor:
        """Compatibility score matrix (N_x, N_q) = -alpha * E_theta(z_x, z_q)."""
        alpha = self.log_score_scale.exp().clamp(0.5, 100.0)
        return -alpha * self.energy_matrix(z_x, z_q, chunk_q=chunk_q, chunk_x=chunk_x)

    def eqm_loss(
        self,
        z_x_clean: torch.Tensor,
        z_q: torch.Tensor,
        n_draws: int = 2,
        detach_target: bool = True,
        detach_cond: bool = False,
    ) -> torch.Tensor:
        """Explicit Equilibrium Matching loss on E_theta(z_gamma, z_q) in pure fp32 for stable 2nd-order grads.

        Target clean embeddings z_x_clean are L2-normalized onto S^{d-1} and detached by default so EqM-E
        cannot collapse z_x -> 0; noise eps ~ N(0, I/d) has unit expected norm matching S^{d-1}.
        """
        B, d = z_x_clean.shape
        with torch.autocast(device_type=z_x_clean.device.type, enabled=False):
            zx = F.normalize(z_x_clean.detach() if detach_target else z_x_clean, dim=-1).float()
            zq = F.normalize(z_q.detach() if detach_cond else z_q, dim=-1).float()
            if n_draws > 1:
                zx = zx.repeat(n_draws, 1)
                zq = zq.repeat(n_draws, 1)

            N = zx.size(0)
            gamma = torch.rand((N, 1), device=zx.device, dtype=torch.float32)
            eps = torch.randn_like(zx) / math.sqrt(d)
            z_gamma = (gamma * zx + (1.0 - gamma) * eps).detach().requires_grad_(True)

            e = self.energy_pairs(z_gamma, zq)
            grad_z = torch.autograd.grad(
                outputs=e.sum(),
                inputs=z_gamma,
                create_graph=self.training,
                retain_graph=self.training,
            )[0]
            target_grad = self.c_schedule(gamma) * (eps - zx)
            return (grad_z - target_grad).pow(2).sum(dim=-1).mean()

    def eqm_loss_q(
        self,
        z_x: torch.Tensor,
        z_q_clean: torch.Tensor,
        n_draws: int = 2,
        detach_target: bool = True,
        detach_cond: bool = False,
    ) -> torch.Tensor:
        """Reverse-direction (I->T) Explicit Equilibrium Matching loss on grad_{z_q} E_theta(z_x, z_{q,gamma})."""
        B, d = z_q_clean.shape
        with torch.autocast(device_type=z_q_clean.device.type, enabled=False):
            zx = F.normalize(z_x.detach() if detach_cond else z_x, dim=-1).float()
            zq = F.normalize(z_q_clean.detach() if detach_target else z_q_clean, dim=-1).float()
            if n_draws > 1:
                zx = zx.repeat(n_draws, 1)
                zq = zq.repeat(n_draws, 1)

            N = zq.size(0)
            gamma = torch.rand((N, 1), device=zq.device, dtype=torch.float32)
            eps = torch.randn_like(zq) / math.sqrt(d)
            zq_gamma = (gamma * zq + (1.0 - gamma) * eps).detach().requires_grad_(True)

            e = self.energy_pairs(zx, zq_gamma)
            grad_zq = torch.autograd.grad(
                outputs=e.sum(),
                inputs=zq_gamma,
                create_graph=self.training,
                retain_graph=self.training,
            )[0]
            target_grad = self.c_schedule(gamma) * (eps - zq)
            return (grad_zq - target_grad).pow(2).sum(dim=-1).mean()

    def eqm_loss_bidir(
        self,
        z_x_clean: torch.Tensor,
        z_q_clean: torch.Tensor,
        n_draws: int = 2,
        detach_target: bool = True,
        detach_cond: bool = False,
    ) -> torch.Tensor:
        """Symmetric bidirectional EqM-E loss: 0.5 * L_EqM(T->I) + 0.5 * L_EqM(I->T)."""
        lx = self.eqm_loss(z_x_clean, z_q_clean, n_draws=n_draws, detach_target=detach_target, detach_cond=detach_cond)
        lq = self.eqm_loss_q(z_x_clean, z_q_clean, n_draws=n_draws, detach_target=detach_target, detach_cond=detach_cond)
        return 0.5 * (lx + lq)

    def descend_particles(
        self,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        n_queries: int,
        n_particles: int = 16,
        steps: int = 30,
        step_size: float = 0.25,
        momentum: float = 0.75,
        langevin_noise: float = 0.0,
        init_z: torch.Tensor | None = None,
        init_noise: float = 0.0,
        project_sphere: bool = True,
        seed: int = 0,
    ) -> torch.Tensor:
        """Run Nesterov Accelerated Gradient (NAG) descent with optional annealed Langevin noise on energy_fn(z).

        Args:
            energy_fn: maps z of shape (n_queries, n_particles, d) -> scalar energies (n_queries, n_particles).
            langevin_noise: initial exploration noise scale (annealed linearly to 0 over first 70% of steps)
                            to encourage multi-basin spreading across disconnected energy wells.
            init_z: optional (n_queries, d) warm-start anchor (e.g. for local editing!).
        Returns:
            Converged unit-normalized particle coordinates (n_queries, n_particles, d).
        """
        with torch.inference_mode(False), torch.enable_grad():
            dev = self.inp.weight.device
            d = self.repr_dim
            g = torch.Generator(device=dev).manual_seed(seed)
            if init_z is not None:
                z = init_z.detach().clone()[:, None, :].expand(n_queries, n_particles, d).clone().float()
                if init_noise > 0:
                    z = z + torch.randn(z.shape, generator=g, device=dev) * (init_noise / math.sqrt(d))
            else:
                z = torch.randn((n_queries, n_particles, d), generator=g, device=dev) / math.sqrt(d)

            vel = torch.zeros_like(z)
            noise_end = max(1, int(0.7 * steps))
            for t in range(steps):
                # Lookahead Nesterov step
                z_look = (z + momentum * vel).detach().clone().requires_grad_(True)
                e = energy_fn(z_look)
                grad = torch.autograd.grad(e.sum(), z_look, create_graph=False)[0]
                # Mild step-size cosine decay for crisp well settling
                lr_t = step_size * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * t / max(steps, 1))))
                # Clamp extreme gradient norms (important under negative prompting / ascent!)
                gnorm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                grad = grad * (gnorm.clamp_max(5.0) / gnorm)
                vel = momentum * vel - lr_t * grad
                z = z + vel
                if langevin_noise > 0.0 and t < noise_end:
                    sigma_t = langevin_noise * (1.0 - float(t) / float(noise_end)) / math.sqrt(d)
                    z = z + torch.randn(z.shape, generator=g, device=dev) * sigma_t
                if project_sphere and (t == steps - 1 or z.norm(dim=-1).max().item() > 2.5):
                    z = F.normalize(z, dim=-1)
            return F.normalize(z.detach(), dim=-1)


def particle_ann_retrieve(
    z_particles: torch.Tensor,
    z_catalogue: torch.Tensor,
    exact_energy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    k_per_particle: int = 4,
    top_k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-linear multi-mode search: ANN lookup per converged particle -> union -> exact 1-pass energy rerank.

    Args:
        z_particles: (Q, S, d) unit-normalized converged particles
        z_catalogue: (N, d) unit-normalized catalogue embeddings
        exact_energy_fn: optional (q_idx, cand_z) -> energies (lower = better); if None, ranks by max particle cosine.
    Returns:
        top_idx: (Q, top_k) retrieved catalogue indices
        n_unique_mean: scalar tensor of average candidate pool size touched (< N)
    """
    Q, S, d = z_particles.shape
    N = z_catalogue.size(0)
    zn_p = F.normalize(z_particles.float(), dim=-1)
    zn_c = F.normalize(z_catalogue.float(), dim=-1)

    # Cosine similarity of each particle to catalogue: (Q, S, N)
    sim = torch.einsum("qsd,nd->qsn", zn_p, zn_c)
    k_p = min(k_per_particle, N)
    nn_vals, nn_idx = sim.topk(k_p, dim=-1)  # (Q, S, k_p)

    out_idx = torch.zeros((Q, top_k), dtype=torch.long, device=z_particles.device)
    uniq_counts = []
    for q in range(Q):
        flat_idx = nn_idx[q].reshape(-1)
        uniq = torch.unique(flat_idx)
        uniq_counts.append(int(uniq.numel()))
        if exact_energy_fn is not None:
            with torch.no_grad():
                e_cand = exact_energy_fn(q, zn_c[uniq])  # (U,) lower = better
            order = torch.argsort(e_cand)[:top_k]
            chosen = uniq[order]
        else:
            # Rank union by max similarity to any particle
            max_sim = sim[q, :, uniq].max(dim=0).values
            order = torch.argsort(max_sim, descending=True)[:top_k]
            chosen = uniq[order]
        if chosen.numel() < top_k:
            # Pad with remaining best by max_sim if fewer than top_k unique candidates
            rest = torch.argsort(sim[q].max(dim=0).values, descending=True)[:top_k]
            chosen = torch.cat([chosen, rest])[:top_k]
        out_idx[q] = chosen
    return out_idx, torch.tensor(uniq_counts, dtype=torch.float32).mean()
