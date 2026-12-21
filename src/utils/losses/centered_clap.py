"""Opt-in PLAP T2. Keep CLAPLoss and existing checkpoints unchanged."""
from .clap import CLAPLoss


class CenteredCLAPLoss(CLAPLoss):
    """Centre each local batch before CLAPLoss normalises and gathers features."""

    def forward(self, z_a, z_t):
        def center(z):
            z = z.float()
            return z - z.mean(dim=0)
        return super().forward(center(z_a), center(z_t))
