"""Cơ chế dừng sớm (Early Stopping) theo validation metric."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class EarlyStopping:
    """Theo dõi validation metric và báo dừng huấn luyện khi không còn cải thiện."""

    def __init__(
        self,
        patience: int = 6,
        mode: str = "min",
        min_delta: float = 0.0,
    ) -> None:
        """Khởi tạo EarlyStopping.

        Args:
            patience: Số epoch liên tiếp không cải thiện trước khi dừng sớm.
            mode: ``"min"`` (càng nhỏ càng tốt, ví dụ ``val_loss``) hoặc
                ``"max"`` (càng lớn càng tốt, ví dụ ``BLEU``).
            min_delta: Ngưỡng cải thiện tối thiểu để được tính là tốt hơn.

        Raises:
            ValueError: Nếu ``patience < 1``, ``min_delta < 0`` hoặc ``mode`` không hợp lệ.
        """
        if patience < 1:
            raise ValueError(f"patience phải >= 1, nhận được {patience}.")
        if min_delta < 0:
            raise ValueError(f"min_delta phải >= 0, nhận được {min_delta}.")
        if mode not in ("min", "max"):
            raise ValueError(f"mode phải là 'min' hoặc 'max', nhận được '{mode}'.")

        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: float | None = None
        self.should_stop = False
        self.is_best = False

    def _is_improvement(self, score: float) -> bool:
        """Kiểm tra ``score`` mới có cải thiện so với ``best_score`` hay không.

        Args:
            score: Giá trị metric mới.

        Returns:
            ``True`` nếu tốt hơn ``best_score`` vượt ngưỡng ``min_delta``.
        """
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, score: float) -> bool:
        """Cập nhật trạng thái sau một epoch validation.

        Args:
            score: Giá trị validation metric ở epoch hiện tại.

        Returns:
            ``True`` nếu đã chạm ngưỡng ``patience`` và nên dừng huấn luyện.
        """
        if self._is_improvement(score):
            self.best_score = score
            self.counter = 0
            self.is_best = True
        else:
            self.counter += 1
            self.is_best = False
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def state_dict(self) -> dict[str, Any]:
        """Trả về trạng thái hiện tại để lưu checkpoint nếu cần.

        Returns:
            Dictionary chứa ``counter``, ``best_score`` và ``should_stop``.
        """
        return {
            "counter": self.counter,
            "best_score": self.best_score,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Khôi phục trạng thái EarlyStopping.

        Args:
            state_dict: Dictionary trạng thái đã lưu.
        """
        self.counter = int(state_dict["counter"])
        best = state_dict["best_score"]
        self.best_score = float(best) if best is not None else None
        self.should_stop = bool(state_dict["should_stop"])
