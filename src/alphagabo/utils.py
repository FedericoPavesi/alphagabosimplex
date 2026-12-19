"""Device selection and seeding."""

import os
import random
from functools import lru_cache

import numpy as np
import torch

# Seed protocol used for all experiments of the paper: seed `i` of a run is the i-th entry of
# np.random.RandomState(1234).randint(0, 2**16, size=100).
BASE_SEED = 1234
N_SEEDS = 100


@lru_cache(maxsize=None)
def get_device() -> torch.device:
    """Torch device used by alphagabo. Set the environment variable ALPHAGABO_DEVICE (e.g. "cpu") to override."""
    name = os.environ.get("ALPHAGABO_DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_value(seed_id: int) -> int:
    """Seed value associated with the run index `seed_id` (0 <= seed_id < 100)."""
    if not 0 <= seed_id < N_SEEDS:
        raise ValueError(f"seed_id must be in [0, {N_SEEDS}), got {seed_id}")
    seeds = np.random.RandomState(BASE_SEED).randint(0, 2 ** 16, size=N_SEEDS)
    return int(seeds[seed_id])


def seed_everything(seed_id: int) -> int:
    """Seed python, numpy and torch for the run `seed_id` and return the seed value."""
    value = seed_value(seed_id)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return value
