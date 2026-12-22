"""Mô hình Sequence-to-Sequence LSTM thuần (Baseline không có Attention)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMEncoder(nn.Module):
    """Encoder dùng LSTM nhiều lớp với ``pack_padded_sequence`` để bỏ qua ``<PAD>``.

    Toàn bộ câu nguồn được nén thành cặp trạng thái ẩn cuối ``(hidden, cell)``
    để truyền sang Decoder (kiến trúc Sutskever et al., 2014).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        bidirectional: bool = False,
    ) -> None:
        """Khởi tạo LSTMEncoder.

        Args:
            vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            embed_dim: Số chiều vector embedding của từ.
            hidden_dim: Số chiều trạng thái ẩn của mỗi chiều LSTM.
            num_layers: Số tầng LSTM xếp chồng.
            dropout: Xác suất Dropout cho embedding và giữa các tầng LSTM.
            pad_idx: Index của special token ``<PAD>``.
            bidirectional: Có dùng LSTM hai chiều ở Encoder hay không.

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.pad_idx = pad_idx
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # Nếu Encoder hai chiều, chiếu trạng thái 2*hidden_dim về hidden_dim của Decoder
        if bidirectional:
            self.bridge_h = nn.Linear(hidden_dim * 2, hidden_dim)
            self.bridge_c = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.bridge_h = None
            self.bridge_c = None

    def _merge_bidirectional_state(
        self,
        state: Tensor,
        bridge: nn.Linear,
    ) -> Tensor:
        """Gộp trạng thái chiều xuôi và ngược từ ``(2 * L, B, H)`` thành ``(L, B, H)``."""
        batch_size = state.shape[1]
        state = state.view(self.num_layers, 2, batch_size, self.hidden_dim)
        merged = torch.cat([state[:, 0], state[:, 1]], dim=-1)
        return torch.tanh(bridge(merged))

    def forward(self, src: Tensor) -> tuple[Tensor, Tensor]:
        """Mã hóa câu nguồn thành bộ trạng thái ẩn cuối ``(hidden, cell)``.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.

        Returns:
            Bộ ``(hidden, cell)``, mỗi tensor có shape
            ``(num_layers, batch_size, hidden_dim)``.
        """
        lengths = (src != self.pad_idx).sum(dim=1).clamp(min=1).cpu()
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(
            emb,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, cell) = self.lstm(packed)

        if self.bridge_h is not None and self.bridge_c is not None:
            hidden = self._merge_bidirectional_state(hidden, self.bridge_h)
            cell = self._merge_bidirectional_state(cell, self.bridge_c)

        return hidden, cell


class LSTMDecoder(nn.Module):
    """Decoder LSTM nhận context vector ``(hidden, cell)`` từ Encoder."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        """Khởi tạo LSTMDecoder.

        Args:
            vocab_size: Kích thước vocabulary ngôn ngữ đích.
            embed_dim: Số chiều vector embedding của từ.
            hidden_dim: Số chiều trạng thái ẩn của LSTM Decoder.
            num_layers: Số tầng LSTM xếp chồng (bằng số tầng Encoder).
            dropout: Xác suất Dropout cho embedding, giữa các tầng và đầu ra Decoder.
            pad_idx: Index của special token ``<PAD>``.

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(
        self,
        tgt: Tensor,
        hidden: Tensor,
        cell: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Giải mã chuỗi đích theo chế độ Teacher Forcing trên toàn chuỗi.

        Args:
            tgt: Tensor chỉ số token đích đầu vào, shape ``(batch_size, tgt_len)``.
            hidden: Hidden state khởi tạo từ Encoder,
                shape ``(num_layers, batch_size, hidden_dim)``.
            cell: Cell state khởi tạo từ Encoder,
                shape ``(num_layers, batch_size, hidden_dim)``.

        Returns:
            Bộ ``(output, (new_hidden, new_cell))`` với ``output`` có shape
            ``(batch_size, tgt_len, hidden_dim)``.
        """
        emb = self.dropout(self.embedding(tgt))
        output, state = self.lstm(emb, (hidden, cell))
        return self.dropout(output), state


class LSTMSeq2Seq(nn.Module):
    """Mô hình Sequence-to-Sequence LSTM thuần hoàn chỉnh.

    Hỗ trợ đầy đủ giao diện ``encode`` / ``decode`` / ``project`` và ``forward(src, tgt)``
    để dùng chung ``Trainer`` và ``Evaluator`` (Greedy / Beam Search) với Transformer.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        bidirectional: bool = False,
        tie_embeddings: bool = False,
    ) -> None:
        """Khởi tạo mô hình LSTMSeq2Seq.

        Args:
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            embed_dim: Số chiều token embedding.
            hidden_dim: Số chiều trạng thái ẩn LSTM.
            num_layers: Số tầng LSTM cho cả Encoder và Decoder.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            bidirectional: Có dùng Encoder hai chiều hay không.
            tie_embeddings: Có chia sẻ trọng số giữa target embedding và projection
                (chỉ áp dụng khi ``embed_dim == hidden_dim``).

        Raises:
            ValueError: Nếu ``tie_embeddings=True`` nhưng ``embed_dim != hidden_dim``.
        """
        super().__init__()
        if tie_embeddings and embed_dim != hidden_dim:
            raise ValueError(
                f"tie_embeddings=True yêu cầu embed_dim == hidden_dim, "
                f"nhận được {embed_dim} != {hidden_dim}."
            )

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.encoder = LSTMEncoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            bidirectional=bidirectional,
        )
        self.decoder = LSTMDecoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )
        self.projection = nn.Linear(hidden_dim, tgt_vocab_size)

        self._init_weights()
        if tie_embeddings:
            self.projection.weight = self.decoder.embedding.weight

    def _init_weights(self) -> None:
        """Khởi tạo trọng số đồng nhất cho Embedding, LSTM và Linear."""
        for name, param in self.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        with torch.no_grad():
            self.encoder.embedding.weight[self.pad_idx].fill_(0.0)
            self.decoder.embedding.weight[self.pad_idx].fill_(0.0)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        src_vocab_size: int,
        tgt_vocab_size: int,
        pad_idx: int = 0,
    ) -> LSTMSeq2Seq:
        """Khởi tạo ``LSTMSeq2Seq`` từ dictionary cấu hình (``configs/lstm.yaml``).

        Args:
            config: Dictionary cấu hình đầy đủ hoặc chỉ riêng nhánh ``model``.
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            pad_idx: Index của special token ``<PAD>``.

        Returns:
            Thực thể ``LSTMSeq2Seq`` đã khởi tạo.
        """
        model_cfg = config.get("model", config)
        return cls(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            embed_dim=int(model_cfg.get("embed_dim", 256)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.3)),
            pad_idx=pad_idx,
            bidirectional=bool(model_cfg.get("bidirectional", False)),
            tie_embeddings=bool(model_cfg.get("tie_embeddings", False)),
        )

    def encode(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Mã hóa câu nguồn thành ``(hidden, cell)``.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            src_mask: Tham số giữ chỗ để đồng nhất interface với ``Evaluator``
                (Encoder tự tính độ dài thực qua ``pad_idx``).

        Returns:
            Bộ ``(hidden, cell)`` từ Encoder.
        """
        _ = src_mask
        return self.encoder(src)

    def decode(
        self,
        tgt: Tensor,
        encoder_output: tuple[Tensor, Tensor],
        src_mask: Tensor | None = None,
    ) -> Tensor:
        """Giải mã chuỗi đích dựa trên ``(hidden, cell)`` của Encoder.

        Args:
            tgt: Tensor chỉ số token đích, shape ``(batch_size, tgt_len)``.
            encoder_output: Bộ ``(hidden, cell)`` trả về từ ``encode``.
            src_mask: Tham số giữ chỗ để đồng nhất interface với ``Evaluator``.

        Returns:
            Tensor biểu diễn Decoder, shape ``(batch_size, tgt_len, hidden_dim)``.
        """
        _ = src_mask
        hidden, cell = encoder_output
        dec_out, _ = self.decoder(tgt, hidden, cell)
        return dec_out

    def project(self, decoder_output: Tensor) -> Tensor:
        """Chiếu biểu diễn Decoder sang logits trên không gian target vocabulary.

        Args:
            decoder_output: Tensor đầu ra Decoder,
                shape ``(batch_size, tgt_len, hidden_dim)``.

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
    ) -> Tensor:
        """Lan truyền xuôi toàn bộ mô hình LSTM Seq2Seq.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            tgt: Tensor chỉ số token đích đầu vào (đã bỏ token cuối),
                shape ``(batch_size, tgt_len)``.
            src_mask: Không dùng (giữ tương thích chữ ký chung).
            tgt_mask: Không dùng (giữ tương thích chữ ký chung).

        Returns:
            Tensor logits dự đoán, shape ``(batch_size, tgt_len, tgt_vocab_size)``.
        """
        _ = src_mask, tgt_mask
        state = self.encode(src)
        dec_out = self.decode(tgt, state)
        return self.project(dec_out)


__all__ = [
    "LSTMDecoder",
    "LSTMEncoder",
    "LSTMSeq2Seq",
]
