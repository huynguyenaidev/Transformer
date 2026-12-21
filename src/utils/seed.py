"""Tiện ích cố định random seed để đảm bảo khả năng tái lập kết quả (reproducibility)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Cố định random seed cho Python, NumPy và PyTorch (CPU & CUDA).

    Args:
        seed: Giá trị seed cần cố định.
        deterministic: Nếu ``True``, bật chế độ deterministic của cuDNN để kết quả
            nhất quán giữa các lần chạy (có thể chậm hơn nhẹ).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
