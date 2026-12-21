"""Tiện ích lưu và nạp checkpoint mô hình PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    epoch: int = 0,
    best_metric: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Lưu trạng thái mô hình cùng optimizer/scheduler và metadata xuống file.

    Args:
        path: Đường dẫn file checkpoint đầu ra (ví dụ: ``outputs/transformer/best.pt``).
        model: Mô hình PyTorch cần lưu trọng số.
        optimizer: Optimizer tùy chọn cần lưu state.
        scheduler: Learning rate scheduler tùy chọn có phương thức ``state_dict()``.
        epoch: Số thứ tự epoch hiện tại.
        best_metric: Giá trị metric tốt nhất (ví dụ: ``val_loss`` thấp nhất).
        extra: Dictionary metadata bổ sung tùy chọn (config, vocab sizes...).

    Returns:
        Đường dẫn ``Path`` tới file checkpoint đã lưu.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra is not None:
        payload["extra"] = extra

    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Nạp checkpoint đã lưu vào mô hình (và tùy chọn optimizer/scheduler).

    Chỉ nên dùng cho các file checkpoint cục bộ đáng tin cậy (``weights_only=False``
    để hỗ trợ metadata Python trong ``extra``).

    Args:
        path: Đường dẫn file checkpoint cần nạp.
        model: Mô hình PyTorch nhận trọng số.
        optimizer: Optimizer tùy chọn để khôi phục state.
        scheduler: Learning rate scheduler tùy chọn có phương thức ``load_state_dict()``.
        map_location: Thiết bị ánh xạ tensor khi nạp (mặc định ``"cpu"``).
        strict: Có yêu cầu khớp chính xác toàn bộ khóa của ``state_dict`` hay không.

    Returns:
        Dictionary payload đã nạp từ file checkpoint.

    Raises:
        FileNotFoundError: Nếu file checkpoint không tồn tại.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    payload: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    model.load_state_dict(payload["model_state_dict"], strict=strict)

    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if (
        scheduler is not None
        and "scheduler_state_dict" in payload
        and hasattr(scheduler, "load_state_dict")
    ):
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return payload
