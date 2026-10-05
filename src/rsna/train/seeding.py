"""Process-wide seeding and determinism for a run unit, and DataLoader worker seeding.

Seeds what a unit draws outside the determinism contract of `rsna.data.dataset` (weight
initialisation, dropout, drop path). `seed_everything` is called once at the start of every
(fold, seed) unit, `seed_step` before each of its optimizer steps.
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
    autotuning every new shape cost ~40 s per shape on an A5000 (docs/adr/0009).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` for every DataLoader: seeds numpy and `random` from torch's worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seed_step(seed: int, epoch: int, step: int, rank: int = 0) -> None:
    """Reseed torch's global generators (all devices) from (`seed`, `epoch`, `step`, DDP `rank`).

    Called before every optimizer step, so the model's own draws (dropout, drop path) depend only
    on where the step sits in the unit, never on what the process ran before it: a unit resumed
    mid-epoch draws as an uninterrupted one does, with no generator state in the checkpoint. Each
    rank draws its own masks. Those draws do depend on the device count and micro-batch, since a
    mask is drawn per forward pass; with no stochastic layer, those change nothing.
    """
    key = [seed, epoch, step] + ([rank] if rank else [])  # rank 0 draws as before multi-GPU
    torch.manual_seed(int(np.random.SeedSequence(key).generate_state(1)[0]))
