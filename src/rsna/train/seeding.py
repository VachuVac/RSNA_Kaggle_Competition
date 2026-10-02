"""Process-wide seeding and determinism for a run unit, and DataLoader worker seeding.

Seeds what a unit draws outside the determinism contract of `rsna.data.dataset` (weight
initialisation, dropout, drop path). Called once at the start of every (fold, seed) unit.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed `random`, numpy and torch (all devices) with `seed`.

    `deterministic` turns on `torch.use_deterministic_algorithms` (with the cuBLAS workspace
    setting it needs); slower, for debugging a metric. `cudnn.benchmark` stays off either way: the
    encoder's batch is the packed real Series, whose count changes from step to step, and
    autotuning every new shape cost ~40 s per shape on an A5000 (ticket 05 demo).
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds libraries that draw from the global numpy state
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` for every DataLoader: seeds numpy and `random` from torch's worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002 - the global state, as above
    random.seed(worker_seed)
