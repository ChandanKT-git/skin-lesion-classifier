"""Reproducibility utilities: random seed management, deterministic workers, and environment logging."""

import os
import platform
import random
import sys
from typing import Any, Dict

import numpy as np
import torch


def seed_everything(seed: int = 42) -> int:
    """Sets deterministic seeds across Python, NumPy, PyTorch (CPU and CUDA),

    and forces deterministic cuDNN algorithms.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader worker initialization function ensuring per-worker seed determinism."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = 42) -> torch.Generator:
    """Creates a seeded PyTorch Generator for reproducible DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def get_environment_metadata() -> Dict[str, Any]:
    """Captures runtime environment details for experiment audit and model cards."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else "N/A",
    }

