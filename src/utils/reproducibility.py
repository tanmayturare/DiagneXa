"""
Reproducibility utilities for deterministically reproducible experiments.

Sets seeds for Python random, NumPy, PyTorch, and CUDA to ensure
exact reproducibility across runs. Provides device detection with
detailed hardware diagnostics.
"""

import random
import os
from typing import Tuple

import numpy as np
import torch
import torch.cuda as t_cuda


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for deterministic reproducibility.

    Configures seeds for:
    - Python's random module
    - NumPy's pseudo-random number generator
    - PyTorch's CPU random number generator
    - PyTorch's CUDA random number generator
    - CuDNN RNG (requires deterministic algorithms)

    Args:
        seed: Random seed to use (default: 42)

    Note:
        - Setting `torch.backends.cudnn.deterministic = True` may
          slightly reduce performance but ensures reproducibility.
        - For actual multi-GPU training, additional synchronization
          is required via DataLoader workers or torch.distributed.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if t_cuda.is_available():
        t_cuda.manual_seed(seed)
        t_cuda.manual_seed_all(seed)
        t_cuda.empty_cache()

        # Enable deterministic algorithms
        t_cuda.backends.cudnn.deterministic = True
        t_cuda.backends.cudnn.benchmark = False


def get_device() -> Tuple[str, str, str]:
    """
    Detect and return the appropriate computation device with diagnostics.

    Returns a tuple of (device_str, device_name, vram_info):
    - device_str: 'cuda' if GPU available, else 'cpu'
    - device_name: Detected GPU name or 'CPU'
    - vram_info: VRAM amount in GB (if GPU) or None

    Returns:
        Tuple[str, str, Optional[str]]: (device_type, device_name, vram_gb)

    Example:
        >>> dev, name, vram = get_device()
        >>> print(f"Using {dev}: {name} ({vram} GB)")
    """
    if t_cuda.is_available():
        device_name = t_cuda.get_device_name(t_cuda.current_device())
        vram_total = t_cuda.get_device_properties(t_cuda.current_device()).total_memory / (1024**3)

        return "cuda", device_name, f"{vram_total:.2f}"
    else:
        return "cpu", "CPU", None