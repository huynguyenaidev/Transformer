"""Mô hình Sequence-to-Sequence LSTM thuần tự cài đặt from scratch bằng nn.Linear."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


class CustomLSTMCell(nn.Module):
    """Một ô LSTM chuẩn tự cài đặt từ 4 cổng (input, forget, cell, output).

    Công thức tại bước thời gian ``t``:
        ``[i_t, f_t, g_t, o_t] = W_ih x_t + b + W_hh h_{t-1}``
        ``c_t = sigmoid(f_t) * c_{t-1} + sigmoid(i_t) * tanh(g_t)``
        ``h_t = sigmoid(o_t) * tanh(c_t)``
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        """Khởi tạo CustomLSTMCell.

        Args:
            input_size: Số chiều vector đầu vào tại mỗi bước thời gian.
            hidden_size: Số chiều trạng thái ẩn ``h`` và trạng thái ô ``c``.
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward_projected(
        self,
        x_proj_t: Tensor,
        state: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Tính một bước LSTM khi đã chiếu sẵn ``x2h(x)`` cho toàn chuỗi.

        Args:
            x_proj_t: Tensor ``x2h(x_t)``, shape ``(batch_size, 4 * hidden_size)``.
            state: Bộ ``(h_prev, c_prev)``, mỗi tensor shape ``(batch_size, hidden_size)``.

        Returns:
            Bộ ``(h_next, c_next)`` ở bước ``t``.
        """
        h_prev, c_prev = state
        gates = x_proj_t + self.h2h(h_prev)
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)

        i_t = torch.sigmoid(i_gate)
        f_t = torch.sigmoid(f_gate)
        g_t = torch.tanh(g_gate)
        o_t = torch.sigmoid(o_gate)

        c_next = f_t * c_prev + i_t * g_t
        h_next = o_t * torch.tanh(c_next)
        return h_next, c_next

    def forward(
        self,
        x_t: Tensor,
        state: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Tính một bước LSTM trực tiếp từ vector đầu vào ``x_t``.

        Args:
            x_t: Tensor đầu vào tại bước thời gian ``t``,
                shape ``(batch_size, input_size)``.
            state: Bộ ``(h_prev, c_prev)``, mỗi tensor có shape
                ``(batch_size, hidden_size)``.

        Returns:
            Bộ ``(h_next, c_next)`` ở bước ``t``, mỗi tensor có shape
            ``(batch_size, hidden_size)``.
        """
        return self.forward_projected(self.x2h(x_t), state)


class CustomLSTM(nn.Module):
    """LSTM nhiều tầng (hỗ trợ 1 chiều / 2 chiều và mask ``<PAD>``) viết from scratch.

    Tối ưu tốc độ bằng cách gộp phép nhân ``x2h(x)`` trên toàn chuỗi trước khi
    lặp qua trục thời gian, vẫn giữ nguyên 100% logic cổng và hồi tiếp viết tay.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ) -> None:
        """Khởi tạo CustomLSTM.

        Args:
            input_size: Số chiều đặc trưng đầu vào.
            hidden_size: Số chiều trạng thái ẩn mỗi hướng.
            num_layers: Số tầng LSTM xếp chồng.
            dropout: Xác suất Dropout giữa các tầng (chỉ áp dụng khi ``num_layers > 1``).
            bidirectional: Có chạy thêm chiều ngược hay không.

        Raises:
            ValueError: Nếu ``num_layers <= 0``.
        """
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers phải > 0, nhận được {num_layers}.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout) if (num_layers > 1 and dropout > 0.0) else None

        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList() if bidirectional else None

        for layer_idx in range(num_layers):
            layer_in = input_size if layer_idx == 0 else hidden_size * self.num_directions
            self.fwd_cells.append(CustomLSTMCell(layer_in, hidden_size))
            if self.bwd_cells is not None:
                self.bwd_cells.append(CustomLSTMCell(layer_in, hidden_size))

    def _run_direction(
        self,
        cell: CustomLSTMCell,
        x_seq: Tensor,
        h_init: Tensor,
        c_init: Tensor,
        mask: Tensor | None,
        reverse: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Chạy một hướng LSTM qua toàn bộ ``seq_len`` bước thời gian.

        Args:
            cell: Thực thể ``CustomLSTMCell`` cho tầng và hướng hiện tại.
            x_seq: Tensor chuỗi đầu vào, shape ``(batch_size, seq_len, input_size)``.
            h_init: Hidden state khởi tạo, shape ``(batch_size, hidden_size)``.
            c_init: Cell state khởi tạo, shape ``(batch_size, hidden_size)``.
            mask: Mask boolean tùy chọn, shape ``(batch_size, seq_len)``
                (``True`` ở token hợp lệ, ``False`` ở ``<PAD>``).
            reverse: Nếu ``True``, duyệt ngược từ ``seq_len - 1`` về ``0``.

        Returns:
            Bộ ``(out_seq, (h_final, c_final))`` với:
                - ``out_seq``: shape ``(batch_size, seq_len, hidden_size)``.
                - ``h_final``, ``c_final``: shape ``(batch_size, hidden_size)``.
        """
        seq_len = x_seq.shape[1]
        # Chiếu x2h cho cả chuỗi trong 1 phép nhân ma trận duy nhất
        x_proj = cell.x2h(x_seq)

        # Đồng bộ dtype với x_proj để chạy an toàn với AMP (bfloat16 / float16)
        h = h_init.to(x_proj.dtype)
        c = c_init.to(x_proj.dtype)

        time_steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
        outputs: list[Tensor] = []

        for t in time_steps:
            h_next, c_next = cell.forward_projected(x_proj[:, t, :], (h, c))
            if mask is not None:
                valid_t = mask[:, t].unsqueeze(-1)
                h = torch.where(valid_t, h_next, h)
                c = torch.where(valid_t, c_next, c)
            else:
                h, c = h_next, c_next
            outputs.append(h)

        if reverse:
            outputs.reverse()

        out_seq = torch.stack(outputs, dim=1)
        return out_seq, (h, c)

    def forward(
        self,
        x: Tensor,
        hx: tuple[Tensor, Tensor] | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Lan truyền xuôi qua tất cả các tầng và hướng của CustomLSTM.

        Args:
            x: Tensor đầu vào, shape ``(batch_size, seq_len, input_size)``.
            hx: Bộ ``(h_0, c_0)`` khởi tạo tùy chọn, mỗi tensor có shape
                ``(num_layers * num_directions, batch_size, hidden_size)``.
            mask: Mask boolean shape ``(batch_size, seq_len)`` (``True`` ở token thật,
                ``False`` ở ``<PAD>``) để bỏ qua các bước padding.

        Returns:
            Bộ ``(output, (h_n, c_n))`` tương thích chuẩn ``nn.LSTM``:
                - ``output``: shape ``(batch_size, seq_len, hidden_size * num_directions)``
                - ``h_n``, ``c_n``: shape ``(num_layers * num_directions, batch_size, hidden_size)``
        """
        batch_size = x.shape[0]
        if hx is None:
            total_states = self.num_layers * self.num_directions
            h_0 = x.new_zeros((total_states, batch_size, self.hidden_size))
            c_0 = x.new_zeros((total_states, batch_size, self.hidden_size))
        else:
            h_0, c_0 = hx

        layer_input = x
        h_n_list: list[Tensor] = []
        c_n_list: list[Tensor] = []

        for layer_idx in range(self.num_layers):
            fwd_idx = layer_idx * self.num_directions
            fwd_out, (h_fwd, c_fwd) = self._run_direction(
                self.fwd_cells[layer_idx],
                layer_input,
                h_0[fwd_idx],
                c_0[fwd_idx],
                mask=mask,
                reverse=False,
            )
            h_n_list.append(h_fwd)
            c_n_list.append(c_fwd)

            if self.bwd_cells is not None:
                bwd_idx = fwd_idx + 1
                bwd_out, (h_bwd, c_bwd) = self._run_direction(
                    self.bwd_cells[layer_idx],
                    layer_input,
                    h_0[bwd_idx],
                    c_0[bwd_idx],
                    mask=mask,
                    reverse=True,
                )
                h_n_list.append(h_bwd)
                c_n_list.append(c_bwd)
                layer_out = torch.cat([fwd_out, bwd_out], dim=-1)
            else:
                layer_out = fwd_out

            if mask is not None:
                layer_out = layer_out * mask.unsqueeze(-1).to(layer_out.dtype)

            if self.dropout is not None and layer_idx < self.num_layers - 1:
                layer_input = self.dropout(layer_out)
            else:
                layer_input = layer_out

        h_n = torch.stack(h_n_list, dim=0)
        c_n = torch.stack(c_n_list, dim=0)
        return layer_out, (h_n, c_n)


def _reverse_content_tokens(src: Tensor, pad_idx: int) -> Tensor:
    """Đảo ngược thứ tự các token nội dung giữa ``<SOS>`` và ``<EOS>``.

    Chuyển ``[<SOS>, w_1, ..., w_n, <EOS>, <PAD>...]`` thành
    ``[<SOS>, w_n, ..., w_1, <EOS>, <PAD>...]`` theo kiểu Sutskever et al. (2014),
    giữ nguyên vị trí ``<SOS>``, ``<EOS>`` và vùng ``<PAD>`` ở cuối câu.

    Args:
        src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
        pad_idx: Index của special token ``<PAD>``.

    Returns:
        Tensor cùng shape và dtype với ``src`` đã đảo thứ tự content tokens.
    """
    batch_size, seq_len = src.shape
    if seq_len <= 3:
        return src

    lengths = (src != pad_idx).sum(dim=1, keepdim=True)
    pos = torch.arange(seq_len, device=src.device).unsqueeze(0)
    is_content = (pos >= 1) & (pos < lengths - 1)
    rev_idx = torch.where(is_content, lengths - 1 - pos, pos)
    return torch.gather(src, dim=1, index=rev_idx.expand(batch_size, seq_len))


class LSTMEncoder(nn.Module):
    """Encoder dùng CustomLSTM nhiều lớp có masking ``<PAD>``.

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
        reverse_src: bool = False,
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
            reverse_src: Có đảo ngược thứ tự các token nội dung đầu vào (theo
                Sutskever et al., 2014) hay không. Chỉ áp dụng khi ``bidirectional=False``.
        """
        super().__init__()
        self.pad_idx = pad_idx
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.reverse_src = reverse_src

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = CustomLSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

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
        """Gộp trạng thái chiều xuôi và ngược từ ``(2 * num_layers, B, H)`` thành ``(num_layers, B, H)``.

        Args:
            state: Tensor trạng thái (``hidden`` hoặc ``cell``) từ Bi-LSTM,
                shape ``(2 * num_layers, batch_size, hidden_dim)``.
            bridge: Layer ``nn.Linear`` chiếu từ ``2 * hidden_dim`` về ``hidden_dim``.

        Returns:
            Tensor trạng thái sau khi gộp và áp dụng ``tanh``,
            shape ``(num_layers, batch_size, hidden_dim)``.
        """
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
        if self.reverse_src and not self.bidirectional:
            src = _reverse_content_tokens(src, pad_idx=self.pad_idx)
        src_mask = src != self.pad_idx
        emb = self.dropout(self.embedding(src))
        _, (hidden, cell) = self.lstm(emb, mask=src_mask)

        if self.bridge_h is not None and self.bridge_c is not None:
            hidden = self._merge_bidirectional_state(hidden, self.bridge_h)
            cell = self._merge_bidirectional_state(cell, self.bridge_c)

        return hidden, cell


class LSTMDecoder(nn.Module):
    """Decoder dùng CustomLSTM nhận context vector ``(hidden, cell)`` từ Encoder."""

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
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = CustomLSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=False,
        )

    def forward(
        self,
        tgt: Tensor,
        hidden: Tensor,
        cell: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Giải mã chuỗi đích theo chế độ Teacher Forcing.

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
        output, state = self.lstm(emb, hx=(hidden, cell))
        return self.dropout(output), state


class LSTMSeq2Seq(nn.Module):
    """Mô hình Sequence-to-Sequence LSTM thuần tự cài đặt from scratch.

    Hỗ trợ đầy đủ giao diện ``encode`` / ``decode`` / ``project`` và ``forward(src, tgt)``
    để dùng chung ``Trainer`` và ``Evaluator`` (Greedy / Beam Search).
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
        reverse_src: bool = False,
    ) -> None:
        """Khởi tạo mô hình LSTMSeq2Seq.

        Args:
            src_vocab_size: Kích thước vocabulary ngôn ngữ nguồn.
            tgt_vocab_size: Kích thước vocabulary ngôn ngữ đích.
            embed_dim: Số chiều token embedding.
            hidden_dim: Số chiều hidden state của Encoder và Decoder LSTM.
            num_layers: Số tầng LSTM xếp chồng.
            dropout: Xác suất Dropout.
            pad_idx: Index của special token ``<PAD>``.
            bidirectional: Có dùng LSTM hai chiều ở Encoder hay không.
            tie_embeddings: Có chia sẻ trọng số giữa target embedding và
                output projection hay không (yêu cầu ``embed_dim == hidden_dim``).
            reverse_src: Có đảo ngược thứ tự content tokens câu nguồn ở Encoder hay không
                (theo Sutskever et al., 2014; chỉ áp dụng khi ``bidirectional=False``).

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
        self.reverse_src = reverse_src

        self.encoder = LSTMEncoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            bidirectional=bidirectional,
            reverse_src=reverse_src,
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
        """Khởi tạo trọng số đồng nhất theo chuẩn Seq2Seq (uniform [-0.1, 0.1])."""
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
    ) -> LSTMSeq2Seq:
        """Khởi tạo ``LSTMSeq2Seq`` từ dictionary cấu hình (``configs/lstm.yaml``).

        Args:
            config: Dictionary cấu hình đầy đủ (có khóa ``"model"``) hoặc chỉ nhánh ``model``.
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
            reverse_src=bool(model_cfg.get("reverse_src", False)),
        )

    def encode(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Mã hóa câu nguồn thành ``(hidden, cell)``.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            src_mask: Tham số tùy chọn (giữ tương thích interface ``Evaluator``).

        Returns:
            Bộ ``(hidden, cell)``, mỗi tensor có shape
            ``(num_layers, batch_size, hidden_dim)``.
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
            encoder_output: Bộ ``(hidden, cell)`` từ ``encode``, mỗi tensor có shape
                ``(num_layers, batch_size, hidden_dim)``.
            src_mask: Tham số tùy chọn (giữ tương thích interface ``Evaluator``).

        Returns:
            Tensor biểu diễn đầu ra Decoder, shape ``(batch_size, tgt_len, hidden_dim)``.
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
    "CustomLSTM",
    "CustomLSTMCell",
    "LSTMDecoder",
    "LSTMEncoder",
    "LSTMSeq2Seq",
]
