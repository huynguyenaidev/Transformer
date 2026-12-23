"""Đánh giá mô hình seq2seq trên tập test với Greedy/Beam Search và đo tốc độ inference."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from src.data.vocab import Vocabulary
from src.evaluation.metrics import (
    compute_bleu_by_length_bucket,
    compute_corpus_bleu,
    compute_perplexity,
    compute_token_accuracy,
    count_parameters,
)


def _has_enc_dec_api(model: nn.Module) -> bool:
    """Kiểm tra mô hình có giao diện ``encode`` / ``decode`` / ``project`` hay không.

    Args:
        model: Mô hình PyTorch cần kiểm tra.

    Returns:
        ``True`` nếu có đủ ba phương thức trên.
    """
    return (
        hasattr(model, "encode")
        and hasattr(model, "decode")
        and hasattr(model, "project")
    )


@torch.no_grad()
def greedy_decode(
    model: nn.Module,
    src: Tensor,
    sos_idx: int = 1,
    eos_idx: int = 2,
    pad_idx: int = 0,
    max_len: int = 64,
) -> Tensor:
    """Giải mã tham lam (Greedy Decoding) theo từng batch.

    Tự động tái sử dụng ``encoder_output`` nếu mô hình có giao diện
    ``encode`` / ``decode`` / ``project`` (như ``Transformer``), hoặc fallback
    sang ``model(src, ys)`` cho mọi mô hình seq2seq tổng quát.

    Args:
        model: Mô hình seq2seq ở chế độ ``eval()``.
        src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
        sos_idx: Index của special token ``<SOS>``.
        eos_idx: Index của special token ``<EOS>``.
        pad_idx: Index của special token ``<PAD>``.
        max_len: Độ dài chuỗi đích tối đa (bao gồm ``<SOS>``).

    Returns:
        Tensor chỉ số token dự đoán, shape ``(batch_size, out_len)``
        với ``out_len <= max_len``.
    """
    device = src.device
    batch_size = src.shape[0]
    ys = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    use_enc_dec = _has_enc_dec_api(model)
    encoder_output: Tensor | None = None
    src_mask: Tensor | None = None
    if use_enc_dec:
        src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
        encoder_output = model.encode(src, src_mask=src_mask)

    for _ in range(max_len - 1):
        if use_enc_dec and encoder_output is not None:
            dec_out = model.decode(ys, encoder_output=encoder_output, src_mask=src_mask)
            logits = model.project(dec_out[:, -1:, :]).squeeze(1)
        else:
            logits = model(src, ys)[:, -1, :]

        next_token = logits.argmax(dim=-1)
        next_token = torch.where(finished, torch.full_like(next_token, pad_idx), next_token)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        finished = finished | (next_token == eos_idx)

        if bool(finished.all()):
            break

    return ys


@torch.no_grad()
def beam_search_decode_single(
    model: nn.Module,
    src_single: Tensor,
    sos_idx: int = 1,
    eos_idx: int = 2,
    pad_idx: int = 0,
    max_len: int = 64,
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> Tensor:
    """Giải mã Beam Search cho một câu nguồn duy nhất.

    Args:
        model: Mô hình seq2seq ở chế độ ``eval()``.
        src_single: Tensor chỉ số token của một câu nguồn, shape ``(1, src_len)``.
        sos_idx: Index của special token ``<SOS>``.
        eos_idx: Index của special token ``<EOS>``.
        pad_idx: Index của special token ``<PAD>``.
        max_len: Độ dài chuỗi đích tối đa (bao gồm ``<SOS>``).
        beam_size: Số lượng giả thuyết (beams) giữ lại tại mỗi bước.
        length_penalty: Hệ số điều chỉnh độ dài theo công thức Google NMT
            ``((5 + len) / 6) ** length_penalty``.

    Returns:
        Tensor chuỗi token tốt nhất, shape ``(1, out_len)``.
    """
    if beam_size <= 1:
        return greedy_decode(
            model,
            src_single,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_len=max_len,
        )

    device = src_single.device
    use_enc_dec = _has_enc_dec_api(model)
    encoder_output: Tensor | None = None
    src_mask: Tensor | None = None
    if use_enc_dec:
        src_mask = (src_single != pad_idx).unsqueeze(1).unsqueeze(2)
        encoder_output = model.encode(src_single, src_mask=src_mask)

    # Mỗi phần tử là (log_prob, token_ids, is_finished)
    beams: list[tuple[float, list[int], bool]] = [(0.0, [sos_idx], False)]

    for _ in range(max_len - 1):
        candidates: list[tuple[float, list[int], bool]] = []
        all_finished = True

        for score, seq, done in beams:
            if done:
                candidates.append((score, seq, True))
                continue

            all_finished = False
            ys = torch.tensor([seq], dtype=torch.long, device=device)
            if use_enc_dec and encoder_output is not None:
                dec_out = model.decode(ys, encoder_output=encoder_output, src_mask=src_mask)
                logits = model.project(dec_out[:, -1:, :]).squeeze(1)
            else:
                logits = model(src_single, ys)[:, -1, :]

            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
            topk_logp, topk_ids = torch.topk(log_probs, k=min(beam_size, log_probs.shape[0]))

            for lp, idx in zip(topk_logp.tolist(), topk_ids.tolist(), strict=True):
                new_seq = seq + [idx]
                new_done = idx == eos_idx
                candidates.append((score + lp, new_seq, new_done))

        if all_finished:
            break

        def _normalized_score(item: tuple[float, list[int], bool]) -> float:
            """Tính điểm log-probability chuẩn hóa theo độ dài (Google NMT length penalty).

            Args:
                item: Bộ ``(log_prob, token_ids, is_finished)`` của một giả thuyết beam.

            Returns:
                Điểm đã chuẩn hóa theo công thức ``log_prob / (((5 + len) / 6) ** length_penalty)``.
            """
            lp, seq, _ = item
            penalty = ((5.0 + len(seq)) / 6.0) ** length_penalty
            return lp / penalty

        candidates.sort(key=_normalized_score, reverse=True)
        beams = candidates[:beam_size]

    best_seq = beams[0][1]
    return torch.tensor([best_seq], dtype=torch.long, device=device)


class Evaluator:
    """Đánh giá toàn diện mô hình seq2seq trên tập validation/test.

    Tính test loss, perplexity, token accuracy, corpus BLEU-1..4,
    BLEU theo độ dài câu nguồn, tốc độ inference và số tham số mô hình.
    """

    def __init__(
        self,
        model: nn.Module,
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        device: torch.device | str = "cuda",
        use_amp: bool = False,
        amp_dtype: str = "bfloat16",
    ) -> None:
        """Khởi tạo Evaluator.

        Args:
            model: Mô hình seq2seq PyTorch cần đánh giá.
            src_vocab: Vocabulary ngôn ngữ nguồn.
            tgt_vocab: Vocabulary ngôn ngữ đích.
            device: Thiết bị chạy đánh giá (``"cuda"`` hoặc ``"cpu"``).
            use_amp: Có bật AMP khi tính loss hay không.
            amp_dtype: Kiểu dữ liệu AMP (``"bfloat16"`` hoặc ``"float16"``).
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.pad_idx = tgt_vocab.pad_idx
        self.sos_idx = tgt_vocab.sos_idx
        self.eos_idx = tgt_vocab.eos_idx
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)

    @torch.no_grad()
    def evaluate_loss_and_acc(
        self,
        dataloader: DataLoader[tuple[Tensor, Tensor]],
    ) -> dict[str, float]:
        """Tính loss, perplexity và token accuracy theo teacher forcing.

        Args:
            dataloader: DataLoader sinh các batch ``(src, tgt)`` có shape lần lượt
                ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.

        Returns:
            Dictionary chứa ``loss``, ``perplexity`` và ``token_accuracy``.
        """
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_tokens = 0
        num_batches = len(dataloader)
        if num_batches == 0:
            return {"loss": 0.0, "perplexity": 1.0, "token_accuracy": 0.0}

        for src, tgt in dataloader:
            src = src.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)
            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits: Tensor = self.model(src, tgt_in)
                loss = self.criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))

            correct, count = compute_token_accuracy(logits, tgt_out, pad_idx=self.pad_idx)
            total_loss += float(loss.item()) * count
            total_correct += correct
            total_tokens += count

        avg_loss = (total_loss / total_tokens) if total_tokens > 0 else 0.0
        acc = (total_correct / total_tokens * 100.0) if total_tokens > 0 else 0.0
        return {
            "loss": round(avg_loss, 6),
            "perplexity": round(compute_perplexity(avg_loss), 4),
            "token_accuracy": round(acc, 2),
        }

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader[tuple[Tensor, Tensor]],
        max_decode_len: int = 64,
        beam_size: int = 1,
        length_penalty: float = 0.6,
        max_samples_to_return: int = 10,
        raw_references: Sequence[Sequence[str]] | None = None,
        raw_sources: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Chạy đánh giá đầy đủ (loss, BLEU, tốc độ inference, length buckets).

        Sử dụng câu tham chiếu gốc (không bị thay thế từ OOV bằng ``<UNK>``) để tính
        corpus BLEU chuẩn xác. Nếu không truyền ``raw_references``/``raw_sources``,
        hàm sẽ tự động trích xuất từ ``dataloader.dataset`` khi dataset có thuộc tính
        ``tgt_sentences``/``src_sentences`` và tokenizer tương ứng.

        Args:
            dataloader: DataLoader tập test/validation (cần giữ ``shuffle=False``),
                sinh các batch ``(src, tgt)`` có shape lần lượt
                ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.
            max_decode_len: Độ dài câu dịch tối đa khi giải mã.
            beam_size: Kích thước beam (``1`` = Greedy Search, ``> 1`` = Beam Search).
            length_penalty: Hệ số điều chỉnh độ dài cho Beam Search.
            max_samples_to_return: Số cặp câu mẫu ``(src, ref, hyp)`` trả về để kiểm tra.
            raw_references: Danh sách câu tham chiếu gốc đã tách token (không có ``<UNK>``).
            raw_sources: Danh sách câu nguồn gốc đã tách token (không có ``<UNK>``).

        Returns:
            Dictionary tổng hợp toàn bộ kết quả đánh giá, predictions mẫu và
            ``bleu_by_length``.

        Raises:
            ValueError: Nếu độ dài ``raw_references`` hoặc ``raw_sources`` không khớp
                với kích thước tập dữ liệu.
        """
        self.model.eval()
        loss_metrics = self.evaluate_loss_and_acc(dataloader)
        param_counts = count_parameters(self.model)

        dataset: Any = dataloader.dataset
        resolved_refs: list[list[str]] | None = None
        if raw_references is not None:
            resolved_refs = [list(tokens) for tokens in raw_references]
        elif hasattr(dataset, "tgt_sentences") and hasattr(dataset, "tgt_tokenizer"):
            resolved_refs = [dataset.tgt_tokenizer(s) for s in dataset.tgt_sentences]

        resolved_srcs: list[list[str]] | None = None
        if raw_sources is not None:
            resolved_srcs = [list(tokens) for tokens in raw_sources]
        elif hasattr(dataset, "src_sentences") and hasattr(dataset, "src_tokenizer"):
            resolved_srcs = [dataset.src_tokenizer(s) for s in dataset.src_sentences]

        dataset_len = len(dataset) if hasattr(dataset, "__len__") else None
        if resolved_refs is not None and dataset_len is not None and len(resolved_refs) != dataset_len:
            raise ValueError(
                f"raw_references có {len(resolved_refs)} câu nhưng dataset có {dataset_len} câu."
            )
        if resolved_srcs is not None and dataset_len is not None and len(resolved_srcs) != dataset_len:
            raise ValueError(
                f"raw_sources có {len(resolved_srcs)} câu nhưng dataset có {dataset_len} câu."
            )

        references: list[list[str]] = []
        hypotheses: list[list[str]] = []
        src_lengths: list[int] = []
        sample_predictions: list[dict[str, str]] = []
        sample_idx = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        for src, tgt in dataloader:
            src = src.to(self.device, non_blocking=True)

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                if beam_size <= 1:
                    pred_ids = greedy_decode(
                        self.model,
                        src,
                        sos_idx=self.sos_idx,
                        eos_idx=self.eos_idx,
                        pad_idx=self.pad_idx,
                        max_len=max_decode_len,
                    )
                    pred_rows = pred_ids.cpu().tolist()
                else:
                    pred_rows = []
                    for i in range(src.shape[0]):
                        row = beam_search_decode_single(
                            self.model,
                            src[i : i + 1],
                            sos_idx=self.sos_idx,
                            eos_idx=self.eos_idx,
                            pad_idx=self.pad_idx,
                            max_len=max_decode_len,
                            beam_size=beam_size,
                            length_penalty=length_penalty,
                        )
                        pred_rows.append(row.squeeze(0).cpu().tolist())

            src_rows = src.cpu().tolist()
            tgt_rows = tgt.tolist()

            for s_ids, r_ids, h_ids in zip(src_rows, tgt_rows, pred_rows, strict=True):
                src_tokens = (
                    resolved_srcs[sample_idx]
                    if resolved_srcs is not None
                    else self.src_vocab.decode(s_ids, skip_special=True, stop_at_eos=True)
                )
                ref_tokens = (
                    resolved_refs[sample_idx]
                    if resolved_refs is not None
                    else self.tgt_vocab.decode(r_ids, skip_special=True, stop_at_eos=True)
                )
                hyp_tokens = self.tgt_vocab.decode(h_ids, skip_special=True, stop_at_eos=True)
                sample_idx += 1

                src_lengths.append(len(src_tokens))
                references.append(ref_tokens)
                hypotheses.append(hyp_tokens)

                if len(sample_predictions) < max_samples_to_return:
                    sample_predictions.append(
                        {
                            "src": " ".join(src_tokens),
                            "ref": " ".join(ref_tokens),
                            "hyp": " ".join(hyp_tokens),
                        }
                    )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        decode_time = time.perf_counter() - t_start
        num_samples = len(references)
        sents_per_sec = num_samples / max(decode_time, 1e-9)
        ms_per_sent = (decode_time / max(num_samples, 1)) * 1000.0

        bleu_metrics = compute_corpus_bleu(references, hypotheses, max_n=4)
        bleu_by_length = compute_bleu_by_length_bucket(src_lengths, references, hypotheses)

        return {
            **param_counts,
            **loss_metrics,
            **bleu_metrics,
            "decode_strategy": "greedy" if beam_size <= 1 else f"beam_{beam_size}",
            "num_samples": num_samples,
            "inference_time_s": round(decode_time, 2),
            "sentences_per_sec": round(sents_per_sec, 2),
            "ms_per_sentence": round(ms_per_sent, 2),
            "bleu_by_length": bleu_by_length,
            "sample_predictions": sample_predictions,
        }

    @torch.no_grad()
    def translate_with_attention(
        self,
        src_sentence: str,
        src_tokenizer: Any,
        max_decode_len: int = 64,
    ) -> dict[str, Any]:
        """Dịch một câu và trích xuất attention weights (nếu mô hình hỗ trợ).

        Args:
            src_sentence: Câu nguồn dạng văn bản.
            src_tokenizer: Hàm tách token cho ngôn ngữ nguồn.
            max_decode_len: Độ dài giải mã tối đa.

        Returns:
            Dictionary chứa ``src_tokens``, ``pred_tokens``, ``translation`` và
            ``attention`` (dict hoặc tensor tùy mô hình, ``None`` nếu không hỗ trợ).
        """
        self.model.eval()
        tokens = src_tokenizer(src_sentence)
        src_ids = [self.src_vocab.sos_idx] + self.src_vocab.encode(tokens) + [self.src_vocab.eos_idx]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            pred_ids = greedy_decode(
                self.model,
                src_tensor,
                sos_idx=self.sos_idx,
                eos_idx=self.eos_idx,
                pad_idx=self.pad_idx,
                max_len=max_decode_len,
            )

            attention: Any = None
            if pred_ids.shape[1] > 1:
                tgt_in = pred_ids[:, :-1]
                try:
                    _, attention = self.model(src_tensor, tgt_in, return_attention=True)
                except TypeError:
                    attention = None

        src_tok_full = self.src_vocab.decode(src_ids, skip_special=False, stop_at_eos=False)
        pred_tok_full = self.tgt_vocab.decode(
            pred_ids.squeeze(0).cpu().tolist(),
            skip_special=False,
            stop_at_eos=True,
        )
        pred_tok_clean = self.tgt_vocab.decode(
            pred_ids.squeeze(0).cpu().tolist(),
            skip_special=True,
            stop_at_eos=True,
        )
        return {
            "src_tokens": src_tok_full,
            "pred_tokens": pred_tok_full,
            "translation": " ".join(pred_tok_clean),
            "attention": attention,
        }
