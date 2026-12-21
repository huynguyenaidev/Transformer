"""Module Token Embedding và Positional Encoding cho kiến trúc Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class TokenEmbedding(nn.Module):
    """Ánh xạ token ID sang dense vector và nhân hệ số ``sqrt(d_model)``.

    Theo bài báo *Attention Is All You Need*, việc nhân với ``sqrt(d_model)`` giúp
    cân bằng độ lớn giữa Token Embedding và Positional Encoding khi cộng lại.
    """

    def __init__(self, vocab_size: int, d_model: int, pad_idx: int = 0) -> None:
        """Khởi tạo TokenEmbedding.

        Args:
            vocab_size: Kích thước của vocabulary.
            d_model: Số chiều biểu diễn (embedding dimension) của mô hình.
            pad_idx: Index của special token ``<PAD>``.

        Raises:
            ValueError: Nếu ``vocab_size <= 0`` hoặc ``d_model <= 0``.
        """
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size phải > 0, nhận được {vocab_size}.")
        if d_model <= 0:
            raise ValueError(f"d_model phải > 0, nhận được {d_model}.")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Chuyển tensor token ID thành tensor embedding đã scale.

        Args:
            token_ids: Tensor chỉ số token kiểu ``torch.long``,
                shape ``(batch_size, seq_len)``.

        Returns:
            Tensor embedding đã nhân ``sqrt(d_model)``,
            shape ``(batch_size, seq_len, d_model)``.
        """
        return self.embedding(token_ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """Mã hóa vị trí cố định bằng hàm sin/cos (Sinusoidal Positional Encoding).

    Lưu bảng encoding dưới dạng buffer không huấn luyện để tự động chuyển device
    cùng mô hình. Hỗ trợ cả trường hợp ``d_model`` là số lẻ.
    """

    pe: Tensor

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        """Khởi tạo SinusoidalPositionalEncoding.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            max_seq_len: Độ dài chuỗi tối đa được hỗ trợ trước.

        Raises:
            ValueError: Nếu ``d_model <= 0`` hoặc ``max_seq_len <= 0``.
        """
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model phải > 0, nhận được {d_model}.")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len phải > 0, nhận được {max_seq_len}.")

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        pe = torch.zeros(max_seq_len, d_model, dtype=torch.float)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        # Cắt div_term để tránh lệch kích thước nếu d_model là số lẻ
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        """Cộng Sinusoidal Positional Encoding vào tensor embedding đầu vào.

        Args:
            x: Tensor embedding đầu vào, shape ``(batch_size, seq_len, d_model)``.

        Returns:
            Tensor sau khi cộng positional encoding,
            shape ``(batch_size, seq_len, d_model)``.

        Raises:
            ValueError: Nếu ``seq_len > max_seq_len``.
        """
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Độ dài chuỗi ({seq_len}) vượt quá max_seq_len ({self.max_seq_len})."
            )
        return x + self.pe[:, :seq_len, :].to(dtype=x.dtype)


class LearnedPositionalEncoding(nn.Module):
    """Mã hóa vị trí học được (Learned Positional Encoding) bằng Embedding layer."""

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        """Khởi tạo LearnedPositionalEncoding.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            max_seq_len: Độ dài chuỗi tối đa được hỗ trợ.

        Raises:
            ValueError: Nếu ``d_model <= 0`` hoặc ``max_seq_len <= 0``.
        """
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model phải > 0, nhận được {d_model}.")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len phải > 0, nhận được {max_seq_len}.")

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Cộng Learned Positional Encoding vào tensor embedding đầu vào.

        Args:
            x: Tensor embedding đầu vào, shape ``(batch_size, seq_len, d_model)``.

        Returns:
            Tensor sau khi cộng positional encoding,
            shape ``(batch_size, seq_len, d_model)``.

        Raises:
            ValueError: Nếu ``seq_len > max_seq_len``.
        """
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Độ dài chuỗi ({seq_len}) vượt quá max_seq_len ({self.max_seq_len})."
            )
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        return x + self.position_embedding(positions).to(dtype=x.dtype)


class TransformerEmbedding(nn.Module):
    """Lớp kết hợp Token Embedding, Positional Encoding và Dropout.

    Hỗ trợ ba chế độ ``pe_type`` để phục vụ ablation study:
    ``"sinusoidal"``, ``"learned"`` và ``"none"`` (không dùng Positional Encoding).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
        pe_type: str = "sinusoidal",
    ) -> None:
        """Khởi tạo TransformerEmbedding.

        Args:
            vocab_size: Kích thước của vocabulary.
            d_model: Số chiều biểu diễn của mô hình.
            max_seq_len: Độ dài chuỗi tối đa được hỗ trợ.
            dropout: Xác suất Dropout áp dụng sau khi cộng Positional Encoding.
            pad_idx: Index của special token ``<PAD>``.
            pe_type: Loại Positional Encoding (``"sinusoidal"``, ``"learned"``,
                hoặc ``"none"``).

        Raises:
            ValueError: Nếu ``pe_type`` không hợp lệ.
        """
        super().__init__()
        self.pe_type = pe_type.lower()
        self.token_embedding = TokenEmbedding(vocab_size, d_model, pad_idx=pad_idx)

        if self.pe_type == "sinusoidal":
            self.positional_encoding: nn.Module | None = SinusoidalPositionalEncoding(
                d_model=d_model,
                max_seq_len=max_seq_len,
            )
        elif self.pe_type == "learned":
            self.positional_encoding = LearnedPositionalEncoding(
                d_model=d_model,
                max_seq_len=max_seq_len,
            )
        elif self.pe_type == "none":
            self.positional_encoding = None
        else:
            raise ValueError(
                f"pe_type không hợp lệ: '{pe_type}'. Chọn 'sinusoidal', 'learned' hoặc 'none'."
            )

        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Biến đổi chuỗi token ID thành biểu diễn đầu vào cho Encoder/Decoder.

        Args:
            token_ids: Tensor chỉ số token kiểu ``torch.long``,
                shape ``(batch_size, seq_len)``.

        Returns:
            Tensor đầu ra sau Token Embedding, Positional Encoding và Dropout,
            shape ``(batch_size, seq_len, d_model)``.
        """
        x = self.token_embedding(token_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x)
        return self.dropout(x)
