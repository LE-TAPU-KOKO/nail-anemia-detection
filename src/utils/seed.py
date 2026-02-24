"""Reproducibility utilities for nail anemia detection."""

import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    Reproducibility is critical in medical ML to ensure:
    - Consistent results across runs
    - Debuggable experiments
    - Verifiable model behavior
    
    Args:
        seed: Random seed value. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # For complete reproducibility on CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_generator(seed: Optional[int] = None) -> torch.Generator:
    """
    Get a PyTorch generator with the specified seed.
    
    Args:
        seed: Random seed value. If None, uses RANDOM_SEED from config.
    
    Returns:
        torch.Generator with the specified seed.
    """
    if seed is None:
        from src.config import RANDOM_SEED
        seed = RANDOM_SEED
    
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
