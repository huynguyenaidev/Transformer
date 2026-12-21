"""Các lớp thành phần (FFN, EncoderLayer, DecoderLayer) và hàm tạo Mask cho Transformer."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor

from src.models.transformer.attention import MultiHeadAttention


def create_padding_mask(seq: Tensor, pad_idx: int = 0) -> Tensor:
    """Tạo Padding Mask đánh dấu các token hợp lệ (khác ``<PAD>``).

    Args:
        seq: Tensor chỉ số token, shape ``(batch_size, seq_len)``.
        pad_idx: Index của special token ``<PAD>``.

    Returns:
        Boolean tensor có shape ``(batch_size, 1, 1, seq_len)``, trong đó
        ``True`` là vị trí hợp lệ và ``False`` là vị trí padding.
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len: int, device: torch.device | None = None) -> Tensor:
    """Tạo Causal (look-ahead) Mask ngăn Decoder nhìn thấy token tương lai.

    Args:
        seq_len: Độ dài chuỗi target.
        device: Thiết bị (CPU/CUDA) để khởi tạo tensor mask.

    Returns:
        Boolean tensor tam giác dưới có shape ``(1, 1, seq_len, seq_len)``,
        trong đó ``True`` cho phép attend và ``False`` chặn vị trí tương lai.
    """
    mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def create_tgt_mask(tgt: Tensor, pad_idx: int = 0) -> Tensor:
    """Tạo Target Mask kết hợp giữa Padding Mask và Causal Mask.

    Args:
        tgt: Tensor chỉ số token target, shape ``(batch_size, tgt_len)``.
        pad_idx: Index của special token ``<PAD>``.

    Returns:
        Boolean tensor có shape ``(batch_size, 1, tgt_len, tgt_len)``,
        trong đó ``True`` là vị trí được phép attend.
    """
    pad_mask = create_padding_mask(tgt, pad_idx=pad_idx)
    causal_mask = create_causal_mask(tgt.shape[1], device=tgt.device)
    return pad_mask & causal_mask


class PositionwiseFeedForward(nn.Module):
    """Mạng Position-wise Feed-Forward (FFN) áp dụng độc lập lên từng vị trí token."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        """Khởi tạo PositionwiseFeedForward.

        Args:
            d_model: Số chiều biểu diễn đầu vào và đầu ra.
            d_ff: Số chiều lớp ẩn (hidden dimension) của FFN.
            dropout: Xác suất Dropout giữa hai tầng tuyến tính.
            activation: Hàm kích hoạt (``"relu"`` hoặc ``"gelu"``).

        Raises:
            ValueError: Nếu ``activation`` không được hỗ trợ.
        """
        super().__init__()
        act_name = activation.lower()
        if act_name == "relu":
            self.activation: nn.Module = nn.ReLU()
        elif act_name == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(
                f"activation không hợp lệ: '{activation}'. Chọn 'relu' hoặc 'gelu'."
            )

        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Lan truyền xuôi qua mạng FFN.

        Args:
            x: Tensor đầu vào, shape ``(batch_size, seq_len, d_model)``.

        Returns:
            Tensor đầu ra, shape ``(batch_size, seq_len, d_model)``.
        """
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class SublayerConnection(nn.Module):
    """Residual Connection kết hợp Layer Normalization cho Pre-Norm hoặc Post-Norm."""

    def __init__(self, d_model: int, dropout: float = 0.1, pre_norm: bool = True) -> None:
        """Khởi tạo SublayerConnection.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            dropout: Xác suất Dropout áp dụng lên đầu ra sublayer.
            pre_norm: Nếu ``True`` dùng Pre-Norm (``x + drop(sublayer(norm(x)))``),
                ngược lại dùng Post-Norm (``norm(x + drop(sublayer(x)))``).
        """
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(
        self,
        x: Tensor,
        sublayer: Callable[[Tensor], Tensor | tuple[Tensor, Tensor]],
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Áp dụng sublayer cùng Residual Connection và Layer Normalization.

        Args:
            x: Tensor đầu vào, shape ``(batch_size, seq_len, d_model)``.
            sublayer: Hàm nhận tensor ``(batch_size, seq_len, d_model)`` và trả về
                tensor cùng shape (hoặc tuple ``(output, attn_weights)``).

        Returns:
            Tensor đầu ra có shape ``(batch_size, seq_len, d_model)``, hoặc bộ
            ``(output, attn_weights)`` nếu ``sublayer`` trả về tuple.
        """
        result = sublayer(self.norm(x)) if self.pre_norm else sublayer(x)
        if isinstance(result, tuple):
            sub_out, attn_weights = result
            combined = x + self.dropout(sub_out)
            out = combined if self.pre_norm else self.norm(combined)
            return out, attn_weights

        combined = x + self.dropout(result)
        return combined if self.pre_norm else self.norm(combined)


class EncoderLayer(nn.Module):
    """Một lớp Encoder của Transformer gồm Self-Attention và FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        activation: str = "relu",
    ) -> None:
        """Khởi tạo EncoderLayer.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads.
            d_ff: Số chiều lớp ẩn của Position-wise FFN.
            dropout: Xác suất Dropout.
            pre_norm: Chọn Pre-Norm (``True``) hay Post-Norm (``False``).
            activation: Hàm kích hoạt cho FFN (``"relu"`` hoặc ``"gelu"``).
        """
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(
            d_model,
            d_ff,
            dropout=dropout,
            activation=activation,
        )
        self.self_attn_sublayer = SublayerConnection(d_model, dropout=dropout, pre_norm=pre_norm)
        self.ffn_sublayer = SublayerConnection(d_model, dropout=dropout, pre_norm=pre_norm)

    def forward(
        self,
        x: Tensor,
        src_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Lan truyền xuôi qua một lớp Encoder.

        Args:
            x: Tensor đầu vào, shape ``(batch_size, src_len, d_model)``.
            src_mask: Source padding mask, shape broadcast được về
                ``(batch_size, num_heads, src_len, src_len)``.
            return_attention: Nếu ``True``, trả thêm self-attention weights.

        Returns:
            Nếu ``return_attention=False``:
                Tensor đầu ra, shape ``(batch_size, src_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(output, self_attn_weights)`` trong đó:
                    - ``output``: shape ``(batch_size, src_len, d_model)``.
                    - ``self_attn_weights``:
                      shape ``(batch_size, num_heads, src_len, src_len)``.
        """
        if return_attention:
            x, self_attn = self.self_attn_sublayer(
                x,
                lambda h: self.self_attention(h, h, h, mask=src_mask, return_attention=True),
            )
            x = self.ffn_sublayer(x, self.feed_forward)
            return x, self_attn

        x = self.self_attn_sublayer(
            x,
            lambda h: self.self_attention(h, h, h, mask=src_mask, return_attention=False),
        )
        return self.ffn_sublayer(x, self.feed_forward)


class DecoderLayer(nn.Module):
    """Một lớp Decoder của Transformer gồm Masked Self-Attention, Cross-Attention và FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        activation: str = "relu",
    ) -> None:
        """Khởi tạo DecoderLayer.

        Args:
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads.
            d_ff: Số chiều lớp ẩn của Position-wise FFN.
            dropout: Xác suất Dropout.
            pre_norm: Chọn Pre-Norm (``True``) hay Post-Norm (``False``).
            activation: Hàm kích hoạt cho FFN (``"relu"`` hoặc ``"gelu"``).
        """
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(
            d_model,
            d_ff,
            dropout=dropout,
            activation=activation,
        )
        self.self_attn_sublayer = SublayerConnection(d_model, dropout=dropout, pre_norm=pre_norm)
        self.cross_attn_sublayer = SublayerConnection(d_model, dropout=dropout, pre_norm=pre_norm)
        self.ffn_sublayer = SublayerConnection(d_model, dropout=dropout, pre_norm=pre_norm)

    def forward(
        self,
        x: Tensor,
        encoder_output: Tensor,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Lan truyền xuôi qua một lớp Decoder.

        Args:
            x: Tensor đầu vào của Decoder, shape ``(batch_size, tgt_len, d_model)``.
            encoder_output: Tensor đầu ra của Encoder,
                shape ``(batch_size, src_len, d_model)``.
            src_mask: Source padding mask cho Cross-Attention, shape broadcast được về
                ``(batch_size, num_heads, tgt_len, src_len)``.
            tgt_mask: Target mask (padding + causal) cho Self-Attention, shape broadcast
                được về ``(batch_size, num_heads, tgt_len, tgt_len)``.
            return_attention: Nếu ``True``, trả thêm dict chứa cả self và cross attention.

        Returns:
            Nếu ``return_attention=False``:
                Tensor đầu ra, shape ``(batch_size, tgt_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(output, attn_dict)`` trong đó:
                    - ``output``: shape ``(batch_size, tgt_len, d_model)``.
                    - ``attn_dict["self"]``:
                      shape ``(batch_size, num_heads, tgt_len, tgt_len)``.
                    - ``attn_dict["cross"]``:
                      shape ``(batch_size, num_heads, tgt_len, src_len)``.
        """
        if return_attention:
            x, self_attn = self.self_attn_sublayer(
                x,
                lambda h: self.self_attention(h, h, h, mask=tgt_mask, return_attention=True),
            )
            x, cross_attn = self.cross_attn_sublayer(
                x,
                lambda h: self.cross_attention(
                    h, encoder_output, encoder_output, mask=src_mask, return_attention=True
                ),
            )
            x = self.ffn_sublayer(x, self.feed_forward)
            return x, {"self": self_attn, "cross": cross_attn}

        x = self.self_attn_sublayer(
            x,
            lambda h: self.self_attention(h, h, h, mask=tgt_mask, return_attention=False),
        )
        x = self.cross_attn_sublayer(
            x,
            lambda h: self.cross_attention(
                h, encoder_output, encoder_output, mask=src_mask, return_attention=False
            ),
        )
        return self.ffn_sublayer(x, self.feed_forward)
