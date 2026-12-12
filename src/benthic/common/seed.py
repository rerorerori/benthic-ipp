"""Deterministic random number generation and seeding utilities."""

from __future__ import annotations

import random

import numpy as np
import torch


def make_rng(seed: int) -> np.random.Generator:
    """Create an isolated NumPy random Generator initialized with ``seed``."""
    return np.random.default_rng(int(seed))


def make_torch_generator(
    seed: int,
    device: str | torch.device = "cpu",
) -> torch.Generator:
    """Create an isolated PyTorch Generator initialized with ``seed``."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def seed_everything(seed: int) -> None:
    """Seed Python ``random``, NumPy legacy RNG, and PyTorch (CPU and CUDA)."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
