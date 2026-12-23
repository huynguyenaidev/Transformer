"""Hàm vẽ biểu đồ loss curve, so sánh mô hình, BLEU theo độ dài và Attention Heatmap."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

# Dùng backend Agg để chạy an toàn trên terminal/headless server
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor


_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lstm": "LSTM",
    "lstm_attn": "LSTM + Attention",
    "lstm_attention": "LSTM + Attention",
    "transformer": "Transformer",
}


def format_model_name(name: str) -> str:
    """Chuyển tên mã mô hình (snake_case) sang tên hiển thị đẹp cho biểu đồ.

    Args:
        name: Tên định danh mô hình (ví dụ ``"lstm_attn"``).

    Returns:
        Tên hiển thị chuẩn cho báo cáo (ví dụ ``"LSTM + Attention"``).
    """
    return _MODEL_DISPLAY_NAMES.get(name.lower(), name)


def _ensure_parent_dir(save_path: str | Path) -> Path:
    """Đảm bảo thư mục cha của ``save_path`` tồn tại trước khi lưu ảnh.

    Args:
        save_path: Đường dẫn file ảnh đầu ra.

    Returns:
        Đối tượng ``Path`` của file đầu ra.
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_loss_curves(
    histories: Mapping[str, Sequence[Mapping[str, Any]]],
    save_path: str | Path = "report/Graphics/loss_curves.png",
    title: str = "Train & Validation Loss",
) -> Path:
    """Vẽ đường cong train_loss và val_loss cho một hoặc nhiều mô hình.

    Args:
        histories: Dictionary ánh xạ tên mô hình sang danh sách record theo epoch
            (mỗi record chứa ``epoch``, ``train_loss``, ``val_loss``).
        save_path: Đường dẫn lưu ảnh biểu đồ.
        title: Tiêu đề biểu đồ.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    out_path = _ensure_parent_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, records in histories.items():
        epochs = [r["epoch"] for r in records]
        train_loss = [r["train_loss"] for r in records]
        val_loss = [r["val_loss"] for r in records]
        label = format_model_name(name)
        axes[0].plot(epochs, train_loss, marker="o", markersize=3.5, linewidth=1.8, label=label)
        axes[1].plot(epochs, val_loss, marker="o", markersize=3.5, linewidth=1.8, label=label)

    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    summaries: Mapping[str, Mapping[str, Any]],
    save_path: str | Path = "report/Graphics/model_comparison.png",
    metric_keys: Sequence[tuple[str, str]] = (
        ("BLEU-4", "BLEU-4 (cao hơn tốt hơn)"),
        ("avg_epoch_time_s", "Thời gian train / epoch (s)"),
        ("sentences_per_sec", "Tốc độ inference (câu/s)"),
    ),
) -> Path:
    """Vẽ biểu đồ cột so sánh nhiều chỉ số giữa các mô hình.

    Args:
        summaries: Dictionary ánh xạ tên mô hình sang dict kết quả tổng hợp.
        save_path: Đường dẫn lưu ảnh biểu đồ.
        metric_keys: Danh sách cặp ``(key, label)`` cần vẽ.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    out_path = _ensure_parent_dir(save_path)
    model_names = list(summaries.keys())
    display_names = [format_model_name(m) for m in model_names]
    n_metrics = len(metric_keys)
    fig, axes = plt.subplots(1, n_metrics, figsize=(4.8 * n_metrics, 4.6))
    if n_metrics == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 0.8, max(len(model_names), 1)))
    for ax, (key, label) in zip(axes, metric_keys, strict=True):
        values = [float(summaries[m].get(key, 0.0)) for m in model_names]
        max_val = max(values) if values else 1.0
        bars = ax.bar(display_names, values, color=colors, edgecolor="black", linewidth=0.7)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, max_val * 1.15 if max_val > 0 else 1.0)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=10, labelsize=9.5)
        for bar, val in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_val * 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="medium",
            )

    fig.suptitle("So sánh hiệu năng các mô hình", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_bleu_by_length(
    results_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    save_path: str | Path = "report/Graphics/bleu_by_length.png",
) -> Path:
    """Vẽ biểu đồ BLEU-4 theo từng khoảng độ dài câu nguồn.

    Args:
        results_by_model: Dictionary ánh xạ tên mô hình sang danh sách
            ``bleu_by_length`` trả về từ ``compute_bleu_by_length_bucket``.
        save_path: Đường dẫn lưu ảnh biểu đồ.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    out_path = _ensure_parent_dir(save_path)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))

    x_labels: list[str] = []
    for name, buckets in results_by_model.items():
        if not x_labels:
            x_labels = [
                f"{b['bucket']}\n(n={b['count']})" if "count" in b else str(b["bucket"])
                for b in buckets
            ]
        scores = [float(b["BLEU-4"]) for b in buckets]
        ax.plot(
            range(len(scores)),
            scores,
            marker="o",
            markersize=6,
            linewidth=2.2,
            label=format_model_name(name),
        )

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_title("BLEU-4 theo độ dài câu nguồn (EN)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Khoảng số token câu nguồn (kèm số lượng câu n)", fontsize=10.5)
    ax.set_ylabel("BLEU-4", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_attention_heatmap(
    attention: Tensor | np.ndarray,
    src_tokens: Sequence[str],
    tgt_tokens: Sequence[str],
    save_path: str | Path = "report/Graphics/attention_heatmap.png",
    title: str = "Attention Heatmap",
    head_idx: int | None = None,
    vmax: float | None = None,
    xlabel: str = "Source / Key tokens",
    ylabel: str = "Target / Query tokens",
) -> Path:
    """Vẽ Attention Heatmap cho một head cụ thể hoặc trung bình qua tất cả heads.

    Args:
        attention: Ma trận attention weights có shape ``(tgt_len, src_len)`` hoặc
            ``(num_heads, tgt_len, src_len)``.
        src_tokens: Danh sách token trên trục X (key/source).
        tgt_tokens: Danh sách token trên trục Y (query/target).
        save_path: Đường dẫn lưu ảnh biểu đồ.
        title: Tiêu đề biểu đồ.
        head_idx: Nếu truyền chỉ số head (khi ``attention`` là 3D) sẽ vẽ riêng head đó;
            nếu ``None`` sẽ lấy trung bình trên chiều heads.
        vmax: Giá trị trần cho thang màu. Nếu ``None``, tự động co giãn theo
            giá trị lớn nhất của ma trận để tăng độ tương phản.
        xlabel: Nhãn trục X (mặc định ``"Source / Key tokens"``).
        ylabel: Nhãn trục Y (mặc định ``"Target / Query tokens"``).

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.

    Raises:
        ValueError: Nếu ``attention`` không có 2 hoặc 3 chiều.
    """
    weights = attention.detach().cpu().numpy() if isinstance(attention, Tensor) else np.asarray(attention)
    if weights.ndim == 3:
        matrix = weights[head_idx] if head_idx is not None else weights.mean(axis=0)
    elif weights.ndim == 2:
        matrix = weights
    else:
        raise ValueError(f"attention phải có 2 hoặc 3 chiều, nhận được shape {weights.shape}.")

    # Cắt ma trận cho khớp số token thực tế
    matrix = matrix[: len(tgt_tokens), : len(src_tokens)]
    out_path = _ensure_parent_dir(save_path)
    effective_vmax = float(vmax) if vmax is not None else max(float(matrix.max()), 1e-6)

    fig_w = max(6.5, len(src_tokens) * 0.58)
    fig_h = max(4.8, len(tgt_tokens) * 0.50)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0.0, vmax=effective_vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens, fontsize=9.5)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path
