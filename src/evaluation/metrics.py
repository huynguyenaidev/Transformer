"""Các độ đo đánh giá (BLEU, Token Accuracy, Perplexity) cho bài toán dịch máy."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import torch
from torch import Tensor


def _extract_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    """Trích xuất tần suất n-gram từ một chuỗi token.

    Args:
        tokens: Danh sách token đầu vào.
        n: Bậc của n-gram (``>= 1``).

    Returns:
        ``Counter`` ánh xạ từng n-gram tuple sang số lần xuất hiện.
    """
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
    smoothing: bool = True,
) -> dict[str, float]:
    """Tính Corpus-level BLEU (BLEU-1..max_n) theo công thức Papineni et al. (2002).

    Trả về điểm theo thang ``0..100`` kèm ``brevity_penalty`` và ``length_ratio``.

    Args:
        references: Danh sách câu tham chiếu đã tách token (mỗi phần tử là ``list[str]``).
        hypotheses: Danh sách câu dự đoán đã tách token (cùng độ dài với ``references``).
        max_n: Bậc n-gram tối đa (mặc định ``4`` cho BLEU-4).
        smoothing: Nếu ``True``, áp dụng add-1 smoothing nhẹ cho các bậc n-gram có
            số khớp bằng 0 để tránh điểm BLEU bị sập về 0 trên tập nhỏ.

    Returns:
        Dictionary chứa ``BLEU-1``..``BLEU-{max_n}``, ``brevity_penalty``,
        ``length_ratio``, ``hyp_len`` và ``ref_len``.

    Raises:
        ValueError: Nếu ``references`` và ``hypotheses`` khác độ dài hoặc ``max_n < 1``.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            "Số câu references và hypotheses phải bằng nhau: "
            f"{len(references)} != {len(hypotheses)}"
        )
    if max_n < 1:
        raise ValueError(f"max_n phải >= 1, nhận được {max_n}.")

    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_len += len(ref)
        hyp_len += len(hyp)

        for n in range(1, max_n + 1):
            ref_ngrams = _extract_ngrams(ref, n)
            hyp_ngrams = _extract_ngrams(hyp, n)
            total_counts[n - 1] += sum(hyp_ngrams.values())
            for ngram, count in hyp_ngrams.items():
                clipped_counts[n - 1] += min(count, ref_ngrams.get(ngram, 0))

    if hyp_len == 0:
        bp = 0.0
        length_ratio = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
        length_ratio = hyp_len / max(ref_len, 1)
    else:
        bp = math.exp(1.0 - ref_len / hyp_len)
        length_ratio = hyp_len / max(ref_len, 1)

    precisions: list[float] = []
    for n in range(max_n):
        total = total_counts[n]
        clipped = clipped_counts[n]
        if total == 0:
            precisions.append(0.0)
        elif clipped == 0:
            precisions.append((1.0 / (total + 1.0)) if smoothing else 0.0)
        else:
            precisions.append(clipped / total)

    results: dict[str, float] = {
        "brevity_penalty": round(bp, 4),
        "length_ratio": round(length_ratio, 4),
        "hyp_len": float(hyp_len),
        "ref_len": float(ref_len),
    }

    for k in range(1, max_n + 1):
        sub_p = precisions[:k]
        if any(p <= 0.0 for p in sub_p):
            score = 0.0
        else:
            log_avg = sum(math.log(p) for p in sub_p) / k
            score = bp * math.exp(log_avg) * 100.0
        results[f"BLEU-{k}"] = round(score, 2)

    return results


def compute_bleu_by_length_bucket(
    src_lengths: Sequence[int],
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
    buckets: Sequence[tuple[int, int]] = ((1, 10), (11, 15), (16, 20), (21, 25), (26, 100)),
) -> list[dict[str, float | int | str]]:
    """Tính BLEU-4 theo từng khoảng độ dài câu nguồn (source length buckets).

    Phục vụ phân tích hiện tượng suy giảm hiệu năng ở câu dài giữa LSTM và Transformer.

    Args:
        src_lengths: Danh sách độ dài token của từng câu nguồn.
        references: Danh sách câu tham chiếu đã tách token.
        hypotheses: Danh sách câu dự đoán đã tách token.
        buckets: Danh sách các khoảng ``(min_len, max_len)`` bao gồm cả hai đầu.

    Returns:
        Danh sách dictionary, mỗi phần tử chứa ``bucket``, ``count``, ``BLEU-4``
        và ``BLEU-1``.

    Raises:
        ValueError: Nếu độ dài ba danh sách không khớp nhau.
    """
    if not (len(src_lengths) == len(references) == len(hypotheses)):
        raise ValueError("src_lengths, references và hypotheses phải có cùng độ dài.")

    output: list[dict[str, float | int | str]] = []
    for low, high in buckets:
        indices = [i for i, length in enumerate(src_lengths) if low <= length <= high]
        if not indices:
            continue
        sub_refs = [references[i] for i in indices]
        sub_hyps = [hypotheses[i] for i in indices]
        bleu = compute_corpus_bleu(sub_refs, sub_hyps, max_n=4)
        output.append(
            {
                "bucket": f"{low}-{high}",
                "count": len(indices),
                "BLEU-1": bleu["BLEU-1"],
                "BLEU-4": bleu["BLEU-4"],
            }
        )
    return output


def compute_token_accuracy(
    logits: Tensor,
    targets: Tensor,
    pad_idx: int = 0,
) -> tuple[int, int]:
    """Đếm số token dự đoán đúng và tổng số token hợp lệ (bỏ qua ``<PAD>``).

    Args:
        logits: Tensor logits đầu ra của mô hình,
            shape ``(batch_size, tgt_len, tgt_vocab_size)``.
        targets: Tensor chỉ số token đích chuẩn,
            shape ``(batch_size, tgt_len)``.
        pad_idx: Index của special token ``<PAD>`` bị loại khỏi thống kê.

    Returns:
        Bộ ``(num_correct, num_total)``.
    """
    preds = logits.argmax(dim=-1)
    valid_mask = targets != pad_idx
    num_correct = int(((preds == targets) & valid_mask).sum().item())
    num_total = int(valid_mask.sum().item())
    return num_correct, num_total


def compute_perplexity(loss: float) -> float:
    """Tính perplexity từ giá trị cross-entropy loss (có chặn tràn số).

    Args:
        loss: Giá trị cross-entropy loss.

    Returns:
        Giá trị perplexity tương ứng.
    """
    return math.exp(min(loss, 20.0))


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Đếm tổng số tham số và số tham số huấn luyện được của mô hình.

    Args:
        model: Mô hình PyTorch cần thống kê.

    Returns:
        Dictionary chứa ``total_params`` và ``trainable_params``.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
