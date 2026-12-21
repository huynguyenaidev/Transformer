"""Kiến trúc Encoder-Decoder Transformer hoàn chỉnh cho bài toán dịch máy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.transformer.embeddings import TransformerEmbedding
from src.models.transformer.layers import (
    DecoderLayer,
    EncoderLayer,
    create_padding_mask,
    create_tgt_mask,
)


class TransformerEncoder(nn.Module):
    """Khối Encoder gồm ``num_layers`` lớp ``EncoderLayer`` xếp chồng."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        activation: str = "relu",
    ) -> None:
        """Khởi tạo TransformerEncoder.

        Args:
            num_layers: Số lớp Encoder xếp chồng.
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads.
            d_ff: Số chiều lớp ẩn của Position-wise FFN.
            dropout: Xác suất Dropout.
            pre_norm: Chọn Pre-Norm (``True``) hay Post-Norm (``False``).
            activation: Hàm kích hoạt cho FFN (``"relu"`` hoặc ``"gelu"``).

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    pre_norm=pre_norm,
                    activation=activation,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model) if pre_norm else None

    def forward(
        self,
        x: Tensor,
        src_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Lan truyền xuôi qua toàn bộ stack Encoder.

        Args:
            x: Tensor embedding đầu vào của source,
                shape ``(batch_size, src_len, d_model)``.
            src_mask: Source padding mask, shape broadcast được về
                ``(batch_size, num_heads, src_len, src_len)``.
            return_attention: Nếu ``True``, trả thêm danh sách attention weights của từng lớp.

        Returns:
            Nếu ``return_attention=False``:
                Tensor biểu diễn Encoder, shape ``(batch_size, src_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(encoder_output, attn_list)`` trong đó mỗi phần tử của ``attn_list``
                có shape ``(batch_size, num_heads, src_len, src_len)``.
        """
        attn_list: list[Tensor] = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, src_mask=src_mask, return_attention=True)
                attn_list.append(attn)
            else:
                x = layer(x, src_mask=src_mask, return_attention=False)

        if self.final_norm is not None:
            x = self.final_norm(x)

        if return_attention:
            return x, attn_list
        return x


class TransformerDecoder(nn.Module):
    """Khối Decoder gồm ``num_layers`` lớp ``DecoderLayer`` xếp chồng."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        activation: str = "relu",
    ) -> None:
        """Khởi tạo TransformerDecoder.

        Args:
            num_layers: Số lớp Decoder xếp chồng.
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads.
            d_ff: Số chiều lớp ẩn của Position-wise FFN.
            dropout: Xác suất Dropout.
            pre_norm: Chọn Pre-Norm (``True``) hay Post-Norm (``False``).
            activation: Hàm kích hoạt cho FFN (``"relu"`` hoặc ``"gelu"``).

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    pre_norm=pre_norm,
                    activation=activation,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model) if pre_norm else None

    def forward(
        self,
        x: Tensor,
        encoder_output: Tensor,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[dict[str, Tensor]]]:
        """Lan truyền xuôi qua toàn bộ stack Decoder.

        Args:
            x: Tensor embedding đầu vào của target,
                shape ``(batch_size, tgt_len, d_model)``.
            encoder_output: Tensor đầu ra của Encoder,
                shape ``(batch_size, src_len, d_model)``.
            src_mask: Source padding mask cho Cross-Attention, shape broadcast được về
                ``(batch_size, num_heads, tgt_len, src_len)``.
            tgt_mask: Target mask (padding + causal) cho Self-Attention, shape broadcast
                được về ``(batch_size, num_heads, tgt_len, tgt_len)``.
            return_attention: Nếu ``True``, trả thêm danh sách attention dicts của từng lớp.

        Returns:
            Nếu ``return_attention=False``:
                Tensor biểu diễn Decoder, shape ``(batch_size, tgt_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(decoder_output, attn_list)`` trong đó mỗi phần tử chứa khóa
                ``"self"`` (shape ``(batch_size, num_heads, tgt_len, tgt_len)``) và
                ``"cross"`` (shape ``(batch_size, num_heads, tgt_len, src_len)``).
        """
        attn_list: list[dict[str, Tensor]] = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(
                    x,
                    encoder_output=encoder_output,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask,
                    return_attention=True,
                )
                attn_list.append(attn)
            else:
                x = layer(
                    x,
                    encoder_output=encoder_output,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask,
                    return_attention=False,
                )

        if self.final_norm is not None:
            x = self.final_norm(x)

        if return_attention:
            return x, attn_list
        return x


class Transformer(nn.Module):
    """Mô hình Sequence-to-Sequence Transformer hoàn chỉnh.

    Hỗ trợ các tùy chọn phục vụ ablation study và báo cáo:
    - ``pe_type``: ``"sinusoidal"``, ``"learned"`` hoặc ``"none"``.
    - ``pre_norm``: ``True`` (Pre-Norm) hoặc ``False`` (Post-Norm).
    - ``return_attention=True``: trích xuất đầy đủ attention weights để vẽ heatmap.
    - ``tie_embeddings``: chia sẻ trọng số giữa target embedding và projection layer.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 1024,
        max_seq_len: int = 64,
        dropout: float = 0.15,
        pad_idx: int = 0,
        pe_type: str = "sinusoidal",
        pre_norm: bool = True,
        activation: str = "relu",
        tie_embeddings: bool = False,
    ) -> None:
        """Khởi tạo mô hình Transformer.

        Args:
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn (source).
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích (target).
            d_model: Số chiều biểu diễn của mô hình.
            num_heads: Số lượng attention heads.
            num_encoder_layers: Số lớp Encoder.
            num_decoder_layers: Số lớp Decoder.
            d_ff: Số chiều lớp ẩn của Position-wise FFN.
            max_seq_len: Độ dài chuỗi tối đa.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            pe_type: Loại Positional Encoding (``"sinusoidal"``, ``"learned"``, ``"none"``).
            pre_norm: Dùng Pre-Norm (``True``) hay Post-Norm (``False``).
            activation: Hàm kích hoạt cho FFN (``"relu"`` hoặc ``"gelu"``).
            tie_embeddings: Có chia sẻ trọng số giữa target embedding và output projection không.
        """
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.pre_norm = pre_norm
        self.pe_type = pe_type

        self.src_embedding = TransformerEmbedding(
            vocab_size=src_vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
            pad_idx=pad_idx,
            pe_type=pe_type,
        )
        self.tgt_embedding = TransformerEmbedding(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
            pad_idx=pad_idx,
            pe_type=pe_type,
        )
        self.encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            pre_norm=pre_norm,
            activation=activation,
        )
        self.decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            pre_norm=pre_norm,
            activation=activation,
        )
        self.projection = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()
        if tie_embeddings:
            self.projection.weight = self.tgt_embedding.token_embedding.embedding.weight

    def _init_weights(self) -> None:
        """Khởi tạo trọng số theo chuẩn Xavier Uniform và chuẩn hóa Embedding."""
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

        std = self.d_model**-0.5
        nn.init.normal_(self.src_embedding.token_embedding.embedding.weight, mean=0.0, std=std)
        nn.init.normal_(self.tgt_embedding.token_embedding.embedding.weight, mean=0.0, std=std)

        with torch.no_grad():
            self.src_embedding.token_embedding.embedding.weight[self.pad_idx].fill_(0.0)
            self.tgt_embedding.token_embedding.embedding.weight[self.pad_idx].fill_(0.0)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        src_vocab_size: int,
        tgt_vocab_size: int,
        pad_idx: int = 0,
    ) -> Transformer:
        """Khởi tạo Transformer từ dictionary cấu hình (đọc từ ``configs/transformer.yaml``).

        Args:
            config: Dictionary cấu hình đầy đủ (có khóa ``"model"``) hoặc chỉ riêng
                nhánh ``model``.
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            pad_idx: Index của special token ``<PAD>``.

        Returns:
            Thực thể ``Transformer`` đã khởi tạo.
        """
        model_cfg = config.get("model", config)
        return cls(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=int(model_cfg.get("d_model", 256)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            num_encoder_layers=int(model_cfg.get("num_encoder_layers", 3)),
            num_decoder_layers=int(model_cfg.get("num_decoder_layers", 3)),
            d_ff=int(model_cfg.get("d_ff", 1024)),
            max_seq_len=int(model_cfg.get("max_seq_len", 64)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            pad_idx=pad_idx,
            pe_type=str(model_cfg.get("pe_type", "sinusoidal")),
            pre_norm=bool(model_cfg.get("pre_norm", True)),
            activation=str(model_cfg.get("activation", "relu")),
            tie_embeddings=bool(model_cfg.get("tie_embeddings", False)),
        )

    def encode(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Mã hóa chuỗi ngôn ngữ nguồn (source).

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            src_mask: Source padding mask tùy chọn, shape broadcast được về
                ``(batch_size, num_heads, src_len, src_len)``. Nếu ``None`` sẽ tự tạo.
            return_attention: Nếu ``True``, trả thêm danh sách self-attention của Encoder.

        Returns:
            Nếu ``return_attention=False``:
                Tensor đầu ra Encoder, shape ``(batch_size, src_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(encoder_output, encoder_attentions)``.
        """
        if src_mask is None:
            src_mask = create_padding_mask(src, pad_idx=self.pad_idx)
        src_emb = self.src_embedding(src)
        return self.encoder(src_emb, src_mask=src_mask, return_attention=return_attention)

    def decode(
        self,
        tgt: Tensor,
        encoder_output: Tensor,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[dict[str, Tensor]]]:
        """Giải mã chuỗi ngôn ngữ đích (target) dựa trên đầu ra của Encoder.

        Args:
            tgt: Tensor chỉ số token đích, shape ``(batch_size, tgt_len)``.
            encoder_output: Tensor đầu ra Encoder,
                shape ``(batch_size, src_len, d_model)``.
            src_mask: Source padding mask, shape broadcast được về
                ``(batch_size, num_heads, tgt_len, src_len)``.
            tgt_mask: Target mask (padding + causal). Nếu ``None`` sẽ tự tạo.
            return_attention: Nếu ``True``, trả thêm danh sách self & cross attention của Decoder.

        Returns:
            Nếu ``return_attention=False``:
                Tensor đầu ra Decoder, shape ``(batch_size, tgt_len, d_model)``.
            Nếu ``return_attention=True``:
                Bộ ``(decoder_output, decoder_attentions)``.
        """
        if tgt_mask is None:
            tgt_mask = create_tgt_mask(tgt, pad_idx=self.pad_idx)
        tgt_emb = self.tgt_embedding(tgt)
        return self.decoder(
            tgt_emb,
            encoder_output=encoder_output,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            return_attention=return_attention,
        )

    def project(self, decoder_output: Tensor) -> Tensor:
        """Chiếu biểu diễn Decoder sang logits trên không gian target vocabulary.

        Args:
            decoder_output: Tensor đầu ra Decoder,
                shape ``(batch_size, tgt_len, d_model)``.

        Returns:
            Tensor logits, shape ``(batch_size, tgt_len, tgt_vocab_size)``.
        """
        return self.projection(decoder_output)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        """Lan truyền xuôi toàn bộ mô hình Transformer.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            tgt: Tensor chỉ số token đích đầu vào (thường đã bỏ token cuối),
                shape ``(batch_size, tgt_len)``.
            src_mask: Source padding mask tùy chọn. Nếu ``None`` sẽ tự tạo.
            tgt_mask: Target mask (padding + causal) tùy chọn. Nếu ``None`` sẽ tự tạo.
            return_attention: Nếu ``True``, trả thêm dict chứa attention weights của
                cả Encoder và Decoder.

        Returns:
            Nếu ``return_attention=False``:
                Tensor logits dự đoán, shape ``(batch_size, tgt_len, tgt_vocab_size)``.
            Nếu ``return_attention=True``:
                Bộ ``(logits, attention_dict)`` với:
                    - ``logits``: shape ``(batch_size, tgt_len, tgt_vocab_size)``.
                    - ``attention_dict["encoder"]``: danh sách tensor shape
                      ``(batch_size, num_heads, src_len, src_len)``.
                    - ``attention_dict["decoder"]``: danh sách dict có khóa ``"self"``
                      (shape ``(batch_size, num_heads, tgt_len, tgt_len)``) và ``"cross"``
                      (shape ``(batch_size, num_heads, tgt_len, src_len)``).
        """
        if src_mask is None:
            src_mask = create_padding_mask(src, pad_idx=self.pad_idx)
        if tgt_mask is None:
            tgt_mask = create_tgt_mask(tgt, pad_idx=self.pad_idx)

        if return_attention:
            encoder_output, enc_attn = self.encode(src, src_mask=src_mask, return_attention=True)
            decoder_output, dec_attn = self.decode(
                tgt,
                encoder_output=encoder_output,
                src_mask=src_mask,
                tgt_mask=tgt_mask,
                return_attention=True,
            )
            logits = self.project(decoder_output)
            return logits, {"encoder": enc_attn, "decoder": dec_attn}

        encoder_output = self.encode(src, src_mask=src_mask, return_attention=False)
        decoder_output = self.decode(
            tgt,
            encoder_output=encoder_output,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            return_attention=False,
        )
        return self.project(decoder_output)
