"""Factory khởi tạo các mô hình seq2seq (LSTM, LSTM + Attention, Transformer)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from src.models.lstm import CustomLSTM, CustomLSTMCell, LSTMDecoder, LSTMEncoder, LSTMSeq2Seq
from src.models.lstm_attention import (
    BahdanauAttention,
    LSTMAttentionDecoder,
    LSTMAttentionEncoder,
    LSTMAttentionSeq2Seq,
    LuongAttention,
)
from src.models.transformer import Transformer


def build_model(
    config: Mapping[str, Any],
    src_vocab_size: int,
    tgt_vocab_size: int,
    pad_idx: int = 0,
) -> nn.Module:
    """Khởi tạo mô hình seq2seq từ dictionary cấu hình YAML.

    Args:
        config: Dictionary cấu hình đầy đủ (chứa nhánh ``model``) hoặc chỉ nhánh ``model``.
        src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
        tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
        pad_idx: Index của special token ``<PAD>``.

    Returns:
        Thực thể ``nn.Module`` tương ứng với ``model.name``.

    Raises:
        ValueError: Nếu ``model.name`` không được hỗ trợ.
    """
    model_cfg = config.get("model", config)
    model_name = str(model_cfg.get("name", "")).lower().strip()

    if model_name == "lstm":
        return LSTMSeq2Seq.from_config(
            config,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            pad_idx=pad_idx,
        )
    if model_name in ("lstm_attn", "lstm_attention", "lstm+attention"):
        return LSTMAttentionSeq2Seq.from_config(
            config,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            pad_idx=pad_idx,
        )
    if model_name == "transformer":
        return Transformer.from_config(
            config,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            pad_idx=pad_idx,
        )

    raise ValueError(
        f"Tên mô hình không hợp lệ: '{model_name}'. "
        "Chọn 'lstm', 'lstm_attn' hoặc 'transformer'."
    )


__all__ = [
    "BahdanauAttention",
    "CustomLSTM",
    "CustomLSTMCell",
    "LSTMDecoder",
    "LSTMEncoder",
    "LSTMSeq2Seq",
    "LSTMAttentionDecoder",
    "LSTMAttentionEncoder",
    "LSTMAttentionSeq2Seq",
    "LuongAttention",
    "Transformer",
    "build_model",
]
