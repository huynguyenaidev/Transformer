"""Learning rate schedulers dùng chung, gồm Noam scheduler cho Transformer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


class NoamScheduler:
    """Noam learning rate scheduler theo bài báo *Attention Is All You Need*.

    Công thức cập nhật tại bước ``step`` (1-indexed):
        ``lr = factor * (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)``
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 2000,
        factor: float = 1.0,
    ) -> None:
        """Khởi tạo NoamScheduler.

        Args:
            optimizer: Optimizer PyTorch cần điều chỉnh learning rate.
            d_model: Số chiều biểu diễn của mô hình Transformer.
            warmup_steps: Số bước tăng tuyến tính learning rate ban đầu.
            factor: Hệ số nhân tỷ lệ cho learning rate (mặc định ``1.0``).

        Raises:
            ValueError: Nếu ``d_model <= 0``, ``warmup_steps <= 0`` hoặc ``factor <= 0``.
        """
        if d_model <= 0:
            raise ValueError(f"d_model phải > 0, nhận được {d_model}.")
        if warmup_steps <= 0:
            raise ValueError(f"warmup_steps phải > 0, nhận được {warmup_steps}.")
        if factor <= 0:
            raise ValueError(f"factor phải > 0, nhận được {factor}.")

        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self._step = 0
        self._last_lr = 0.0
        # Đặt lr ban đầu về 0.0 để tránh vô tình step với lr=1.0 từ config
        for group in self.optimizer.param_groups:
            group["lr"] = 0.0

    def _compute_lr(self, step: int) -> float:
        """Tính giá trị learning rate tại một bước cụ thể.

        Args:
            step: Chỉ số bước cập nhật optimizer (``>= 1``).

        Returns:
            Giá trị learning rate tương ứng.
        """
        scale = min(step**-0.5, step * (self.warmup_steps**-1.5))
        return float(self.factor * (self.d_model**-0.5) * scale)

    def step(self) -> float:
        """Tăng bộ đếm bước và cập nhật learning rate cho mọi param group.

        Returns:
            Giá trị learning rate mới sau khi cập nhật.
        """
        self._step += 1
        lr = self._compute_lr(self._step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self._last_lr = lr
        return lr

    def get_last_lr(self) -> list[float]:
        """Trả về danh sách learning rate hiện tại của từng param group.

        Returns:
            Danh sách chứa giá trị learning rate mới nhất.
        """
        return [self._last_lr for _ in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        """Trả về trạng thái hiện tại để lưu checkpoint.

        Returns:
            Dictionary chứa ``_step`` và ``_last_lr``.
        """
        return {
            "step": self._step,
            "last_lr": self._last_lr,
            "d_model": self.d_model,
            "warmup_steps": self.warmup_steps,
            "factor": self.factor,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Khôi phục trạng thái scheduler từ checkpoint.

        Args:
            state_dict: Dictionary trạng thái đã lưu từ ``state_dict()``.
        """
        self._step = int(state_dict["step"])
        self._last_lr = float(state_dict["last_lr"])
        if self._step > 0:
            for group in self.optimizer.param_groups:
                group["lr"] = self._last_lr


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: Mapping[str, Any] | None,
    d_model: int | None = None,
    total_epochs: int | None = None,
) -> tuple[Any | None, bool]:
    """Khởi tạo learning rate scheduler từ dictionary cấu hình.

    Args:
        optimizer: Optimizer PyTorch đã khởi tạo.
        scheduler_cfg: Dictionary cấu hình nhánh ``scheduler`` (hoặc ``None``).
        d_model: Số chiều mô hình (bắt buộc khi ``name == "noam"``).
        total_epochs: Tổng số epochs (dùng cho ``cosine`` nếu không đặt ``t_max``).

    Returns:
        Bộ ``(scheduler, step_per_batch)`` trong đó ``step_per_batch=True`` nếu
        scheduler cần gọi sau mỗi optimizer step (như ``NoamScheduler``).

    Raises:
        ValueError: Nếu tên scheduler không hợp lệ hoặc thiếu ``d_model`` cho Noam.
    """
    if not scheduler_cfg:
        return None, False

    name = str(scheduler_cfg.get("name", "none")).lower()
    if name == "none":
        return None, False

    if name == "noam":
        if d_model is None:
            raise ValueError("Cần truyền d_model khi dùng Noam scheduler.")
        scheduler = NoamScheduler(
            optimizer=optimizer,
            d_model=d_model,
            warmup_steps=int(scheduler_cfg.get("warmup_steps", 2000)),
            factor=float(scheduler_cfg.get("factor", 1.0)),
        )
        return scheduler, True

    if name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(scheduler_cfg.get("mode", "min")),
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 2)),
        )
        return scheduler, False

    if name == "cosine":
        t_max = int(scheduler_cfg.get("t_max", total_epochs or 30))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(scheduler_cfg.get("eta_min", 1e-6)),
        )
        return scheduler, False

    if name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(scheduler_cfg.get("step_size", 10)),
            gamma=float(scheduler_cfg.get("gamma", 0.5)),
        )
        return scheduler, False

    raise ValueError(
        f"Scheduler không hợp lệ: '{name}'. Chọn 'noam', 'plateau', 'cosine', 'step' hoặc 'none'."
    )
