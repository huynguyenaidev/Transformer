"""Module Scaled Dot-Product Attention và Multi-Head Attention cho Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> tuple[Tensor, Tensor]:
    """Tính toán Scaled Dot-Product Attention.

    Công thức: ``Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V``.

    Args:
        query: Tensor Query, shape ``(batch_size, num_heads, query_len, d_k)``.
        key: Tensor Key, shape ``(batch_size, num_heads, key_len, d_k)``.
        value: Tensor Value, shape ``(batch_size, num_heads, key_len, d_v)``.
        mask: Tensor Mask tùy chọn broadcast được về
            ``(batch_size, num_heads, query_len, key_len)``. Giá trị ``0`` hoặc
            ``False`` biểu thị vị trí bị che (masked out).
        dropout: Layer Dropout tùy chọn áp dụng lên attention weights trước khi
            nhân với Value.

    Returns:
        Bộ ``(context, attention_weights)`` gồm:
            - ``context``: Tensor đầu ra,
              shape ``(batch_size, num_heads, query_len, d_v)``.
            - ``attention_weights``: Ma trận trọng số attention sau softmax
              (chưa áp dụng dropout để thuận tiện vẽ heatmap),
              shape ``(batch_size, num_heads, query_len, key_len)``.
    """
    d_k = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Dùng -1e4 cho float16 để tránh tràn số (overflow), -1e9 cho float32/bfloat16
        mask_value = -1e4 if scores.dtype == torch.float16 else -1e9
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, mask_value)
        else:
            scores = scores.masked_fill(mask == 0, mask_value)

    # Tính softmax ở float32 để ổn định số học khi bật AMP (float16/bfloat16)
    attention_weights = torch.softmax(scores.float(), dim=-1).to(value.dtype)
    weights_for_context = dropout(attention_weights) if dropout is not None else attention_weights
    context = torch.matmul(weights_for_context, value)
    return context, attention_weights


class MultiHeadAttention(nn.Module):
    """Cơ chế Multi-Head Attention cho cả Self-Attention và Cross-Attention.

    Hỗ trợ tùy chọn ``return_attention=True`` để trích xuất attention weights
    phục vụ trực quan hóa heatmap trong báo cáo.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = False,
    ) -> None:
        """Khởi tạo MultiHeadAttention.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads (phải là ước số của ``d_model``).
            dropout: Xác suất Dropout áp dụng lên attention weights.
            bias: Có dùng tham số bias trong các phép chiếu tuyến tính Q, K, V, O không.

        Raises:
            ValueError: Nếu ``d_model`` không chia hết cho ``num_heads`` hoặc
                ``num_heads <= 0``.
        """
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads phải > 0, nhận được {num_heads}.")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) phải chia hết cho num_heads ({num_heads})."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: Tensor) -> Tensor:
        """Tách chiều ``d_model`` thành ``(num_heads, d_k)``.

        Args:
            tensor: Tensor đầu vào, shape ``(batch_size, seq_len, d_model)``.

        Returns:
            Tensor đã tách heads, shape ``(batch_size, num_heads, seq_len, d_k)``.
        """
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, tensor: Tensor) -> Tensor:
        """Gộp lại các attention heads thành ``d_model``.

        Args:
            tensor: Tensor nhiều heads, shape ``(batch_size, num_heads, seq_len, d_k)``.

        Returns:
            Tensor đã gộp heads, shape ``(batch_size, seq_len, d_model)``.
        """
        batch_size, _, seq_len, _ = tensor.shape
        return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Lan truyền xuôi qua Multi-Head Attention.

        Args:
            query: Tensor Query, shape ``(batch_size, query_len, d_model)``.
            key: Tensor Key, shape ``(batch_size, key_len, d_model)``.
            value: Tensor Value, shape ``(batch_size, key_len, d_model)``.
            mask: Tensor Mask tùy chọn broadcast được về
                ``(batch_size, num_heads, query_len, key_len)``.
            return_attention: Nếu ``True``, trả thêm tensor attention weights.

        Returns:
            Nếu ``return_attention=False``:
                Tensor đầu ra, shape ``(batch_size, query_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(output, attention_weights)`` trong đó:
                    - ``output``: shape ``(batch_size, query_len, d_model)``.
                    - ``attention_weights``:
                      shape ``(batch_size, num_heads, query_len, key_len)``.
        """
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        context, attention_weights = scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            mask=mask,
            dropout=self.dropout,
        )
        output = self.w_o(self._combine_heads(context))

        if return_attention:
            return output, attention_weights
        return output
