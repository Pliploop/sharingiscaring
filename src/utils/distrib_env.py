"""Distributed environment fix-ups needed before Dora's main reads the environment."""
import os
from typing import MutableMapping


def fill_rank_from_lightning(env: MutableMapping[str, str] = os.environ) -> None:
    """Set RANK for processes started by Lightning's subprocess launcher (single-node DDP without SLURM or torchrun,
    e.g. a multi-GPU SageMaker instance). Lightning gives its child processes WORLD_SIZE, NODE_RANK and LOCAL_RANK but
    not RANK, and dora.distrib.get_distrib_spec reads RANK whenever WORLD_SIZE is set (KeyError: 'RANK')."""
    if "WORLD_SIZE" not in env or "RANK" in env or "LOCAL_RANK" not in env:
        return  # not a Lightning child, or the launcher (SLURM / torchrun) already set it
    if int(env.get("NODE_RANK", "0")) != 0:
        raise RuntimeError("Multi-node Lightning subprocess launch: RANK cannot be derived from LOCAL_RANK alone.")
    env["RANK"] = env["LOCAL_RANK"]
