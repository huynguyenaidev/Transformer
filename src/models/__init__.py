"""Factory function khởi tạo mô hình seq2seq từ dictionary cấu hình."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from src.models.transformer import Transformer


def build_model(
    config: Mapping[str, Any],
    src_vocab_size: int,
    tgt_vocab_size: int,
    pad_idx: int = 0,
) -> nn.Module:
    """Khởi tạo mô hình seq2seq dựa trên trường ``model.name`` trong config.

    Hiện tại hỗ trợ ``"transformer"``. Khi bổ sung ``src/models/lstm.py`` và
    ``src/models/lstm_attention.py``, chỉ cần đăng ký thêm hai nhánh tương ứng
    tại đây để ``scripts/train.py`` và ``scripts/evaluate.py`` dùng chung cho
    cả ba kiến trúc.

    Args:
        config: Dictionary cấu hình đầy đủ (có khóa ``"model"``) hoặc riêng
            nhánh ``model``.
        src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn (source).
        tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích (target).
        pad_idx: Index của special token ``<PAD>``.

    Returns:
        Mô hình PyTorch đã khởi tạo.

    Raises:
        ValueError: Nếu ``model.name`` không được hỗ trợ.
    """
    model_cfg = config.get("model", config)
    model_name = str(model_cfg.get("name", "transformer")).lower()

    if model_name == "transformer":
        return Transformer.from_config(
            config=model_cfg,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            pad_idx=pad_idx,
        )

    raise ValueError(
        f"Mô hình '{model_name}' chưa được hỗ trợ hoặc chưa được cài đặt. "
        "Hiện tại hỗ trợ: 'transformer'."
    )


__all__ = ["Transformer", "build_model"]
