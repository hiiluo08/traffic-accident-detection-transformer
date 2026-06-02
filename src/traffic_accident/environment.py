"""Environment, reproducibility, and device helpers."""

from __future__ import annotations

from pathlib import Path
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[✓] Seed cố định: {seed}")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_kaggle_environment(kaggle_input_root: Path = Path("/kaggle/input")) -> bool:
    return kaggle_input_root.exists() and Path("/kaggle/working").exists()
