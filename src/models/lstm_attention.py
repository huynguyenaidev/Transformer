"""Mô hình Sequence-to-Sequence LSTM + Attention (hỗ trợ Luong & Bahdanau)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.lstm import CustomLSTM


def _normalize_src_mask(src_mask: Tensor, src_len: int) -> Tensor:
    """Chuẩn hóa ``src_mask`` về dạng boolean 2D ``(batch_size, src_len)``.

    ``Evaluator`` truyền mask dạng 4D ``(B, 1, 1, src_len)`` (giống Transformer),
    trong khi gọi trực tiếp có thể truyền 2D ``(B, src_len)``. Hàm này xử lý
    đồng nhất cả hai trường hợp.

    Args:
        src_mask: Tensor mask nguồn có shape ``(batch_size, src_len)`` hoặc
            ``(batch_size, 1, 1, src_len)``.
        src_len: Độ dài chuỗi nguồn kỳ vọng để kiểm tra tính khớp kích thước.

    Returns:
        Boolean tensor shape ``(batch_size, src_len)``.

    Raises:
        ValueError: Nếu chiều dài mask sau chuẩn hóa không bằng ``src_len``.
    """
    mask = src_mask.bool()
    if mask.ndim > 2:
        mask = mask.reshape(mask.shape[0], -1)
    if mask.shape[1] != src_len:
        raise ValueError(
            f"src_mask có chiều dài {mask.shape[1]} không khớp src_len={src_len}."
        )
    return mask


class LuongAttention(nn.Module):
    """Global Luong Attention (Luong et al., 2015) với 3 hàm tính điểm.

    Hỗ trợ (có chia hệ số ``1 / sqrt(d)`` cho ``dot`` và ``general`` để ổn định softmax):
    - ``"dot"``: ``(h_t^T h_s) / sqrt(d)`` (yêu cầu ``dec_hidden_dim == enc_output_dim``)
    - ``"general"``: ``(h_t^T W_a h_s) / sqrt(d)``
    - ``"concat"``: ``v_a^T tanh(W_q h_t + W_k h_s)``
    """

    def __init__(
        self,
        enc_output_dim: int,
        dec_hidden_dim: int,
        method: str = "general",
        attn_dim: int | None = None,
    ) -> None:
        """Khởi tạo LuongAttention.

        Args:
            enc_output_dim: Số chiều đầu ra mỗi bước của Encoder.
            dec_hidden_dim: Số chiều hidden state của Decoder.
            method: Hàm tính điểm attention (``"dot"``, ``"general"`` hoặc ``"concat"``).
            attn_dim: Số chiều không gian ẩn cho ``method="concat"`` (mặc định ``dec_hidden_dim``).

        Raises:
            ValueError: Nếu ``method`` không hợp lệ hoặc ``dot`` bị lệch chiều.
        """
        super().__init__()
        self.method = method.lower()
        if self.method not in ("dot", "general", "concat"):
            raise ValueError(
                f"Luong method phải là 'dot', 'general' hoặc 'concat', nhận được '{method}'."
            )
        if self.method == "dot" and enc_output_dim != dec_hidden_dim:
            raise ValueError(
                f"method='dot' yêu cầu enc_output_dim == dec_hidden_dim, "
                f"nhận được {enc_output_dim} != {dec_hidden_dim}."
            )

        self.W_a: nn.Linear | None = None
        self.W_q: nn.Linear | None = None
        self.W_k: nn.Linear | None = None
        self.v_a: nn.Linear | None = None

        if self.method == "general":
            self.W_a = nn.Linear(enc_output_dim, dec_hidden_dim, bias=False)
        elif self.method == "concat":
            proj_dim = attn_dim or dec_hidden_dim
            self.W_q = nn.Linear(dec_hidden_dim, proj_dim, bias=False)
            self.W_k = nn.Linear(enc_output_dim, proj_dim, bias=False)
            self.v_a = nn.Linear(proj_dim, 1, bias=False)

    def forward(
        self,
        query: Tensor,
        keys: Tensor,
        src_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Tính context vector và trọng số attention.

        Args:
            query: Hidden state của Decoder, shape ``(batch_size, tgt_len, dec_hidden_dim)``
                hoặc ``(batch_size, dec_hidden_dim)``.
            keys: Toàn bộ hidden states của Encoder,
                shape ``(batch_size, src_len, enc_output_dim)``.
            src_mask: Mask boolean shape ``(batch_size, src_len)`` (``True`` ở token hợp lệ).

        Returns:
            Bộ ``(context, attn_weights)`` với:
                - ``context``: shape ``(batch_size, tgt_len, enc_output_dim)``
                - ``attn_weights``: shape ``(batch_size, tgt_len, src_len)``
        """
        single_step = query.ndim == 2
        if single_step:
            query = query.unsqueeze(1)

        if self.method == "dot":
            scores = torch.bmm(query, keys.transpose(1, 2)) / math.sqrt(query.shape[-1])
        elif self.method == "general":
            assert self.W_a is not None
            projected_keys = self.W_a(keys)
            scores = torch.bmm(query, projected_keys.transpose(1, 2)) / math.sqrt(query.shape[-1])
        else:
            assert self.W_q is not None and self.W_k is not None and self.v_a is not None
            # Cộng broadcast (B, T, 1, D) + (B, 1, S, D) để tiết kiệm VRAM hơn cat
            energy = torch.tanh(self.W_q(query).unsqueeze(2) + self.W_k(keys).unsqueeze(1))
            scores = self.v_a(energy).squeeze(-1)

        if src_mask is not None:
            mask = _normalize_src_mask(src_mask, src_len=keys.shape[1])
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

        # Tính softmax ở float32 để ổn định số học khi bật AMP (float16/bfloat16)
        attn_weights = F.softmax(scores.float(), dim=-1).to(keys.dtype)
        context = torch.bmm(attn_weights, keys)

        if single_step:
            return context.squeeze(1), attn_weights.squeeze(1)
        return context, attn_weights


class BahdanauAttention(nn.Module):
    """Additive Attention (Bahdanau et al., 2015).

    Công thức: ``score(s_{t-1}, h_i) = v_a^T tanh(W_s s_{t-1} + W_h h_i)``.
    """

    def __init__(
        self,
        enc_output_dim: int,
        dec_hidden_dim: int,
        attn_dim: int | None = None,
    ) -> None:
        """Khởi tạo BahdanauAttention.

        Args:
            enc_output_dim: Số chiều đầu ra mỗi bước của Encoder.
            dec_hidden_dim: Số chiều hidden state của Decoder.
            attn_dim: Số chiều không gian căn gióng trung gian (mặc định ``dec_hidden_dim``).
        """
        super().__init__()
        proj_dim = attn_dim or dec_hidden_dim
        self.W_s = nn.Linear(dec_hidden_dim, proj_dim, bias=False)
        self.W_h = nn.Linear(enc_output_dim, proj_dim, bias=False)
        self.v_a = nn.Linear(proj_dim, 1, bias=False)

    def forward(
        self,
        query: Tensor,
        keys: Tensor,
        src_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Tính context vector và trọng số attention theo công thức cộng tính.

        Args:
            query: Hidden state của Decoder, shape ``(batch_size, dec_hidden_dim)``
                hoặc ``(batch_size, tgt_len, dec_hidden_dim)``.
            keys: Đầu ra Encoder, shape ``(batch_size, src_len, enc_output_dim)``.
            src_mask: Mask boolean shape ``(batch_size, src_len)``.

        Returns:
            Bộ ``(context, attn_weights)`` với:
                - ``context``: shape ``(batch_size, tgt_len, enc_output_dim)``
                  (hoặc ``(batch_size, enc_output_dim)`` nếu ``query`` là 2D).
                - ``attn_weights``: shape ``(batch_size, tgt_len, src_len)``
                  (hoặc ``(batch_size, src_len)`` nếu ``query`` là 2D).
        """
        single_step = query.ndim == 2
        if single_step:
            query = query.unsqueeze(1)

        energy = torch.tanh(self.W_s(query).unsqueeze(2) + self.W_h(keys).unsqueeze(1))
        scores = self.v_a(energy).squeeze(-1)

        if src_mask is not None:
            mask = _normalize_src_mask(src_mask, src_len=keys.shape[1])
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

        attn_weights = F.softmax(scores.float(), dim=-1).to(keys.dtype)
        context = torch.bmm(attn_weights, keys)

        if single_step:
            return context.squeeze(1), attn_weights.squeeze(1)
        return context, attn_weights


class LSTMAttentionEncoder(nn.Module):
    """Encoder LSTM (mặc định hai chiều) trả về đầy đủ chuỗi hidden states để tính Attention."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        enc_hidden_dim: int,
        dec_hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        bidirectional: bool = True,
    ) -> None:
        """Khởi tạo LSTMAttentionEncoder.

        Args:
            vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            embed_dim: Số chiều token embedding.
            enc_hidden_dim: Số chiều mỗi hướng LSTM của Encoder.
            dec_hidden_dim: Số chiều hidden state của Decoder (dùng cho bridge projection).
            num_layers: Số tầng LSTM xếp chồng.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            bidirectional: Dùng Bi-LSTM (``True``) hay LSTM một chiều (``False``).

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.pad_idx = pad_idx
        self.num_layers = num_layers
        self.enc_hidden_dim = enc_hidden_dim
        self.bidirectional = bidirectional
        self.output_dim = enc_hidden_dim * (2 if bidirectional else 1)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = CustomLSTM(
            input_size=embed_dim,
            hidden_size=enc_hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

        # Chiếu trạng thái cuối của Encoder sang kích thước khởi tạo của Decoder
        if self.output_dim != dec_hidden_dim:
            self.bridge_h: nn.Linear | None = nn.Linear(self.output_dim, dec_hidden_dim)
            self.bridge_c: nn.Linear | None = nn.Linear(self.output_dim, dec_hidden_dim)
        else:
            self.bridge_h = None
            self.bridge_c = None

    def _project_state(self, state: Tensor, bridge: nn.Linear | None) -> Tensor:
        """Gộp hướng xuôi/ngược (nếu có) và chiếu về ``(num_layers, batch_size, dec_hidden_dim)``.

        Args:
            state: Tensor trạng thái từ Encoder LSTM, shape
                ``(num_layers * num_directions, batch_size, enc_hidden_dim)``.
            bridge: Layer ``nn.Linear`` chiếu từ ``output_dim`` về ``dec_hidden_dim``
                (``None`` nếu hai kích thước đã bằng nhau).

        Returns:
            Tensor trạng thái khởi tạo cho Decoder,
            shape ``(num_layers, batch_size, dec_hidden_dim)``.
        """
        batch_size = state.shape[1]
        if self.bidirectional:
            state = state.view(self.num_layers, 2, batch_size, self.enc_hidden_dim)
            state = torch.cat([state[:, 0], state[:, 1]], dim=-1)
        if bridge is not None:
            state = torch.tanh(bridge(state))
        return state

    def forward(self, src: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Mã hóa toàn bộ chuỗi nguồn.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.

        Returns:
            Bộ ``(encoder_outputs, (hidden, cell))`` với:
                - ``encoder_outputs``: shape ``(batch_size, src_len, output_dim)``
                - ``hidden``, ``cell``: shape ``(num_layers, batch_size, dec_hidden_dim)``
        """
        src_mask = src != self.pad_idx
        emb = self.dropout(self.embedding(src))
        encoder_outputs, (hidden, cell) = self.lstm(emb, mask=src_mask)

        hidden = self._project_state(hidden, self.bridge_h)
        cell = self._project_state(cell, self.bridge_c)
        return encoder_outputs, (hidden, cell)


class LSTMAttentionDecoder(nn.Module):
    """Decoder LSTM kết hợp Luong Attention (vector hóa) hoặc Bahdanau Attention."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        enc_output_dim: int,
        dec_hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        attention_type: str = "luong",
        luong_method: str = "general",
        attn_dim: int | None = None,
        input_feeding: bool = False,
    ) -> None:
        """Khởi tạo LSTMAttentionDecoder.

        Args:
            vocab_size: Kích thước vocabulary ngôn ngữ đích.
            embed_dim: Số chiều token embedding.
            enc_output_dim: Số chiều đầu ra của Encoder.
            dec_hidden_dim: Số chiều hidden state của Decoder.
            num_layers: Số tầng LSTM xếp chồng.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            attention_type: Loại attention (``"luong"`` hoặc ``"bahdanau"``).
            luong_method: Hàm tính điểm khi dùng Luong (``"dot"``, ``"general"``, ``"concat"``).
            attn_dim: Số chiều không gian attention trung gian.
            input_feeding: Có nối vector attentional ``h_tilde_{t-1}`` vào đầu vào
                tầng LSTM đầu tiên của Decoder hay không (Luong et al., 2015, Sec. 3.3).
                Chỉ áp dụng cho ``attention_type="luong"`` (nhánh ``"bahdanau"`` vốn đã
                nối ``context_t`` vào đầu vào LSTM).

        Raises:
            ValueError: Nếu ``attention_type`` hoặc ``num_layers`` không hợp lệ.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.attention_type = attention_type.lower()
        if self.attention_type not in ("luong", "bahdanau"):
            raise ValueError(
                f"attention_type phải là 'luong' hoặc 'bahdanau', nhận được '{attention_type}'."
            )

        self.dec_hidden_dim = dec_hidden_dim
        self.input_feeding = bool(input_feeding) if self.attention_type == "luong" else False

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)

        if self.attention_type == "luong":
            # Khi bật input-feeding, chỉ tầng LSTM thứ nhất nhận [emb_t; h_tilde_{t-1}]
            lstm_input_dim = embed_dim + dec_hidden_dim if self.input_feeding else embed_dim
            self.lstm = CustomLSTM(
                input_size=lstm_input_dim,
                hidden_size=dec_hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=False,
            )
            self.attention: nn.Module = LuongAttention(
                enc_output_dim=enc_output_dim,
                dec_hidden_dim=dec_hidden_dim,
                method=luong_method,
                attn_dim=attn_dim,
            )
            # Attentional vector: h_tilde = tanh(W_c [context; h_t])
            self.attn_combine = nn.Linear(enc_output_dim + dec_hidden_dim, dec_hidden_dim)
        else:
            # Bahdanau nối [embedding_t; context_t] đưa vào LSTM từng bước
            self.lstm = CustomLSTM(
                input_size=embed_dim + enc_output_dim,
                hidden_size=dec_hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=False,
            )
            self.attention = BahdanauAttention(
                enc_output_dim=enc_output_dim,
                dec_hidden_dim=dec_hidden_dim,
                attn_dim=attn_dim,
            )
            self.attn_combine = nn.Linear(enc_output_dim + dec_hidden_dim, dec_hidden_dim)

    def forward(
        self,
        tgt: Tensor,
        encoder_outputs: Tensor,
        hidden: Tensor,
        cell: Tensor,
        src_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]] | tuple[Tensor, tuple[Tensor, Tensor], Tensor]:
        """Giải mã chuỗi đích có kết hợp Attention lên ``encoder_outputs``.

        Args:
            tgt: Tensor chỉ số token đích đầu vào, shape ``(batch_size, tgt_len)``.
            encoder_outputs: Đầu ra Encoder, shape ``(batch_size, src_len, enc_output_dim)``.
            hidden: Hidden state khởi tạo, shape ``(num_layers, batch_size, dec_hidden_dim)``.
            cell: Cell state khởi tạo, shape ``(num_layers, batch_size, dec_hidden_dim)``.
            src_mask: Source padding mask (``True`` ở token hợp lệ).
            return_attention: Nếu ``True``, trả thêm tensor ``attn_weights``
                có shape ``(batch_size, tgt_len, src_len)``.

        Returns:
            ``(dec_output, (hidden, cell))`` hoặc ``(dec_output, (hidden, cell), attn_weights)``.
        """
        emb = self.dropout(self.embedding(tgt))

        if self.attention_type == "luong":
            if not self.input_feeding:
                lstm_out, (new_hidden, new_cell) = self.lstm(emb, hx=(hidden, cell))
                context, attn_weights = self.attention(lstm_out, encoder_outputs, src_mask=src_mask)
                combined = torch.tanh(self.attn_combine(torch.cat([context, lstm_out], dim=-1)))
                dec_output = self.dropout(combined)
            else:
                batch_size, tgt_len = tgt.shape
                step_outputs: list[Tensor] = []
                step_attns: list[Tensor] = []
                cur_hidden, cur_cell = hidden, cell
                h_tilde = emb.new_zeros((batch_size, self.dec_hidden_dim))

                for t in range(tgt_len):
                    emb_t = emb[:, t, :]
                    lstm_in = torch.cat([emb_t, h_tilde.to(emb_t.dtype)], dim=-1).unsqueeze(1)
                    out_t, (cur_hidden, cur_cell) = self.lstm(lstm_in, hx=(cur_hidden, cur_cell))
                    out_t = out_t.squeeze(1)
                    context_t, attn_t = self.attention(
                        out_t,
                        encoder_outputs,
                        src_mask=src_mask,
                    )
                    h_tilde = torch.tanh(
                        self.attn_combine(torch.cat([context_t, out_t], dim=-1))
                    )
                    h_tilde = self.dropout(h_tilde)
                    step_outputs.append(h_tilde)
                    step_attns.append(attn_t)

                dec_output = torch.stack(step_outputs, dim=1)
                attn_weights = torch.stack(step_attns, dim=1)
                new_hidden, new_cell = cur_hidden, cur_cell
        else:
            tgt_len = tgt.shape[1]
            step_outputs: list[Tensor] = []
            step_attns: list[Tensor] = []
            cur_hidden, cur_cell = hidden, cell

            for t in range(tgt_len):
                # Dùng trạng thái ẩn tầng trên cùng ở bước t-1 làm query cho Bahdanau
                context_t, attn_t = self.attention(
                    cur_hidden[-1],
                    encoder_outputs,
                    src_mask=src_mask,
                )
                lstm_in = torch.cat([emb[:, t, :], context_t], dim=-1).unsqueeze(1)
                out_t, (cur_hidden, cur_cell) = self.lstm(lstm_in, hx=(cur_hidden, cur_cell))
                out_t = out_t.squeeze(1)
                combined_t = torch.tanh(
                    self.attn_combine(torch.cat([context_t, out_t], dim=-1))
                )
                step_outputs.append(combined_t)
                step_attns.append(attn_t)

            dec_output = self.dropout(torch.stack(step_outputs, dim=1))
            attn_weights = torch.stack(step_attns, dim=1)
            new_hidden, new_cell = cur_hidden, cur_cell

        if return_attention:
            return dec_output, (new_hidden, new_cell), attn_weights
        return dec_output, (new_hidden, new_cell)


class LSTMAttentionSeq2Seq(nn.Module):
    """Mô hình Sequence-to-Sequence LSTM + Attention hoàn chỉnh.

    Hỗ trợ:
    - ``attention_type``: ``"luong"`` (mặc định, vector hóa nhanh) hoặc ``"bahdanau"``.
    - ``return_attention=True`` trong ``forward`` để ``Evaluator.translate_with_attention``
      trích xuất trực tiếp ma trận attention shape ``(batch_size, tgt_len, src_len)``.
    - Giao diện ``encode`` / ``decode`` / ``project`` tương thích ``Evaluator``.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 256,
        enc_hidden_dim: int = 256,
        dec_hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        bidirectional: bool = True,
        attention_type: str = "luong",
        luong_method: str = "general",
        attn_dim: int | None = None,
        tie_embeddings: bool = False,
        input_feeding: bool = False,
    ) -> None:
        """Khởi tạo mô hình LSTMAttentionSeq2Seq.

        Args:
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            embed_dim: Số chiều token embedding.
            enc_hidden_dim: Số chiều ẩn mỗi hướng của Encoder LSTM.
            dec_hidden_dim: Số chiều ẩn của Decoder LSTM.
            num_layers: Số tầng LSTM cho cả Encoder và Decoder.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            bidirectional: Dùng Encoder hai chiều (``True``) hay một chiều (``False``).
            attention_type: ``"luong"`` hoặc ``"bahdanau"``.
            luong_method: ``"dot"``, ``"general"`` hoặc ``"concat"``.
            attn_dim: Số chiều tầng ẩn trung gian của Attention.
            tie_embeddings: Chia sẻ trọng số giữa target embedding và projection
                (chỉ áp dụng khi ``embed_dim == dec_hidden_dim``).
            input_feeding: Có bật Input-feeding (Luong et al., 2015, Sec. 3.3) cho
                nhánh ``attention_type="luong"`` hay không.

        Raises:
            ValueError: Nếu ``tie_embeddings=True`` nhưng ``embed_dim != dec_hidden_dim``.
        """
        super().__init__()
        if tie_embeddings and embed_dim != dec_hidden_dim:
            raise ValueError(
                f"tie_embeddings=True yêu cầu embed_dim == dec_hidden_dim, "
                f"nhận được {embed_dim} != {dec_hidden_dim}."
            )

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.embed_dim = embed_dim
        self.enc_hidden_dim = enc_hidden_dim
        self.dec_hidden_dim = dec_hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        self.attention_type = attention_type.lower()
        self.input_feeding = bool(input_feeding) if self.attention_type == "luong" else False

        self.encoder = LSTMAttentionEncoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            enc_hidden_dim=enc_hidden_dim,
            dec_hidden_dim=dec_hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            bidirectional=bidirectional,
        )
        self.decoder = LSTMAttentionDecoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            enc_output_dim=self.encoder.output_dim,
            dec_hidden_dim=dec_hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            attention_type=attention_type,
            luong_method=luong_method,
            attn_dim=attn_dim,
            input_feeding=input_feeding,
        )
        self.projection = nn.Linear(dec_hidden_dim, tgt_vocab_size)

        self._init_weights()
        if tie_embeddings:
            self.projection.weight = self.decoder.embedding.weight

    def _init_weights(self) -> None:
        """Khởi tạo trọng số theo chuẩn Seq2Seq/Luong (uniform [-0.1, 0.1]).

        Tránh dùng ``xavier_uniform_`` trên Embedding lớn + LSTM nhiều tầng vì làm
        phương sai đầu ra bị co nhỏ, khiến gradient của tầng Attention tiệm cận 0.
        """
        for name, param in self.named_parameters():
            if param.dim() > 1:
                nn.init.uniform_(param, -0.1, 0.1)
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
    ) -> LSTMAttentionSeq2Seq:
        """Khởi tạo ``LSTMAttentionSeq2Seq`` từ dictionary cấu hình (``configs/lstm_attn.yaml``).

        Args:
            config: Dictionary cấu hình đầy đủ hoặc chỉ riêng nhánh ``model``.
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            pad_idx: Index của special token ``<PAD>``.

        Returns:
            Thực thể ``LSTMAttentionSeq2Seq`` đã khởi tạo.
        """
        model_cfg = config.get("model", config)
        hidden_fallback = int(model_cfg.get("hidden_dim", 256))
        attn_dim_raw = model_cfg.get("attn_dim")
        return cls(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            embed_dim=int(model_cfg.get("embed_dim", 256)),
            enc_hidden_dim=int(model_cfg.get("enc_hidden_dim", hidden_fallback)),
            dec_hidden_dim=int(model_cfg.get("dec_hidden_dim", hidden_fallback)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.3)),
            pad_idx=pad_idx,
            bidirectional=bool(model_cfg.get("bidirectional", True)),
            attention_type=str(model_cfg.get("attention_type", "luong")),
            luong_method=str(model_cfg.get("luong_method", "general")),
            attn_dim=int(attn_dim_raw) if attn_dim_raw is not None else None,
            tie_embeddings=bool(model_cfg.get("tie_embeddings", False)),
            input_feeding=bool(model_cfg.get("input_feeding", False)),
        )

    def encode(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Mã hóa câu nguồn thành ``(encoder_outputs, (hidden, cell))``.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            src_mask: Tham số tùy chọn (giữ tương thích interface ``Evaluator``).

        Returns:
            Bộ ``(encoder_outputs, (hidden, cell))``.
        """
        _ = src_mask
        return self.encoder(src)

    def decode(
        self,
        tgt: Tensor,
        encoder_output: tuple[Tensor, tuple[Tensor, Tensor]],
        src_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Giải mã chuỗi đích dựa trên đầu ra Encoder và attention mask.

        Args:
            tgt: Tensor chỉ số token đích, shape ``(batch_size, tgt_len)``.
            encoder_output: Bộ ``(encoder_outputs, (hidden, cell))`` từ ``encode``.
            src_mask: Mask nguồn shape ``(B, src_len)`` hoặc ``(B, 1, 1, src_len)``.
            return_attention: Có trả thêm ``attn_weights`` hay không.

        Returns:
            ``dec_output`` shape ``(B, tgt_len, dec_hidden_dim)`` hoặc
            ``(dec_output, attn_weights)``.
        """
        enc_outputs, (hidden, cell) = encoder_output
        if return_attention:
            dec_out, _, attn_weights = self.decoder(
                tgt,
                encoder_outputs=enc_outputs,
                hidden=hidden,
                cell=cell,
                src_mask=src_mask,
                return_attention=True,
            )
            return dec_out, attn_weights

        dec_out, _ = self.decoder(
            tgt,
            encoder_outputs=enc_outputs,
            hidden=hidden,
            cell=cell,
            src_mask=src_mask,
            return_attention=False,
        )
        return dec_out

    def project(self, decoder_output: Tensor) -> Tensor:
        """Chiếu biểu diễn Decoder sang logits trên không gian target vocabulary.

        Args:
            decoder_output: Tensor đầu ra Decoder,
                shape ``(batch_size, tgt_len, dec_hidden_dim)``.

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
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Lan truyền xuôi toàn bộ mô hình LSTM + Attention.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            tgt: Tensor chỉ số token đích đầu vào (đã bỏ token cuối),
                shape ``(batch_size, tgt_len)``.
            src_mask: Mask padding nguồn tùy chọn (tự tạo theo ``pad_idx`` nếu ``None``).
            tgt_mask: Không dùng (giữ tương thích chữ ký chung).
            return_attention: Nếu ``True``, trả về ``(logits, attn_weights)`` với
                ``attn_weights`` có shape ``(batch_size, tgt_len, src_len)``.

        Returns:
            Tensor ``logits`` shape ``(batch_size, tgt_len, tgt_vocab_size)`` hoặc
            bộ ``(logits, attn_weights)`` khi ``return_attention=True``.
        """
        _ = tgt_mask
        if src_mask is None:
            src_mask = src != self.pad_idx

        enc_state = self.encode(src, src_mask=src_mask)
        if return_attention:
            dec_out, attn_weights = self.decode(
                tgt,
                encoder_output=enc_state,
                src_mask=src_mask,
                return_attention=True,
            )
            return self.project(dec_out), attn_weights

        dec_out = self.decode(
            tgt,
            encoder_output=enc_state,
            src_mask=src_mask,
            return_attention=False,
        )
        return self.project(dec_out)


__all__ = [
    "BahdanauAttention",
    "LSTMAttentionDecoder",
    "LSTMAttentionEncoder",
    "LSTMAttentionSeq2Seq",
    "LuongAttention",
]
