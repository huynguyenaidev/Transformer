"""Phân tích chuyên sâu kiến trúc Transformer: Attention Heatmap, Positional Encoding và Ablation Study.

Ví dụ:
    # Vẽ Attention Heatmaps và Positional Encoding từ checkpoint đã train
    python scripts/analyze_transformer.py --config configs/transformer.yaml

    # Chạy thêm Ablation Study (PE, Pre-Norm vs Post-Norm, Single-Head vs Multi-Head)
    python scripts/analyze_transformer.py --config configs/transformer.yaml --run-ablation
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

# Tắt cảnh báo mặc định FP fusion của Triton 3.9 (phải đặt trước khi import torch)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import build_optimizer, load_yaml_config  # noqa: E402
from src.data import (  # noqa: E402
    TranslationDataset,
    create_translation_dataloader,
    prepare_multi30k_data,
    tokenize_text,
)
from src.evaluation import Evaluator  # noqa: E402
from src.evaluation.visualize import plot_attention_heatmap, plot_loss_curves  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models.transformer.embeddings import SinusoidalPositionalEncoding  # noqa: E402
from src.training import EarlyStopping, Trainer, build_scheduler  # noqa: E402
from src.utils import ExperimentLogger, load_checkpoint, set_seed  # noqa: E402

ABLATION_PRESETS: dict[str, dict[str, Any]] = {
    "pe_learned": {"pe_type": "learned"},
    "pe_none": {"pe_type": "none"},
    "post_norm": {"pre_norm": False},
    "heads_1": {"num_heads": 1},
    "layers_2": {"num_encoder_layers": 2, "num_decoder_layers": 2},
}

ABLATION_DISPLAY_NAMES: dict[str, str] = {
    "baseline": "Baseline\n(Sinusoidal, Pre-Norm, 8H)",
    "pe_learned": "Learned PE",
    "pe_none": "No PE",
    "post_norm": "Post-Norm",
    "heads_1": "1 Head",
    "layers_2": "2 Layers",
}


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script phân tích Transformer.

    Returns:
        Đối tượng ``argparse.Namespace`` chứa các tham số đã parse.
    """
    parser = argparse.ArgumentParser(
        description="Phân tích chuyên sâu Transformer (Attention, Positional Encoding, Ablation)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/transformer.yaml",
        help="Đường dẫn file config YAML của Transformer baseline.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn checkpoint đã train (mặc định: <output_dir>/best.pt).",
    )
    parser.add_argument(
        "--graphics-dir",
        type=str,
        default="report/Graphics",
        help="Thư mục lưu biểu đồ PNG cho báo cáo.",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        default=None,
        help="Câu tiếng Anh tùy chỉnh để vẽ Attention Heatmap (mặc định lấy từ tập test).",
    )
    parser.add_argument(
        "--sample-idx",
        type=int,
        default=0,
        help="Chỉ số câu trong tập test Multi30k dùng vẽ heatmap khi không truyền --sentence.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy ('cuda' hoặc 'cpu'). Mặc định tự chọn CUDA nếu có.",
    )
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Chạy thêm thí nghiệm Ablation Study cho các biến thể Transformer.",
    )
    parser.add_argument(
        "--reeval-ablation",
        action="store_true",
        help="Đánh giá lại các checkpoint ablation đã train sẵn trong outputs/ablation/ mà không train lại.",
    )
    parser.add_argument(
        "--ablation-variants",
        nargs="+",
        default=["pe_learned", "pe_none", "post_norm", "heads_1"],
        choices=list(ABLATION_PRESETS.keys()),
        help="Danh sách biến thể ablation cần chạy.",
    )
    parser.add_argument(
        "--ablation-epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch tối đa khi chạy ablation (mặc định lấy từ config).",
    )
    parser.add_argument(
        "--ablation-beam-size",
        type=int,
        default=None,
        help="Ghi đè beam_size khi đánh giá ablation (mặc định lấy từ config).",
    )
    return parser.parse_args()


def plot_positional_encoding_analysis(
    d_model: int = 256,
    max_seq_len: int = 64,
    save_path: str | Path = "report/Graphics/transformer_positional_encoding.png",
) -> Path:
    """Vẽ ma trận Sinusoidal Positional Encoding và Cosine Similarity giữa các vị trí.

    Args:
        d_model: Số chiều biểu diễn của mô hình Transformer.
        max_seq_len: Độ dài chuỗi tối đa cần trực quan hóa.
        save_path: Đường dẫn lưu ảnh PNG đầu ra.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    pe_module = SinusoidalPositionalEncoding(d_model=d_model, max_seq_len=max_seq_len)
    pe_matrix: Tensor = pe_module.pe.squeeze(0).detach().cpu()  # (max_seq_len, d_model)
    pe_norm = F.normalize(pe_matrix, p=2, dim=-1)
    sim_matrix = torch.matmul(pe_norm, pe_norm.T).numpy()  # (max_seq_len, max_seq_len)

    # Nhóm riêng các chiều sin (chẵn) sang nửa trái và cos (lẻ) sang nửa phải để tránh sọc kẻ moiré
    sin_part = pe_matrix[:, 0::2]
    cos_part = pe_matrix[:, 1::2]
    pe_grouped = torch.cat([sin_part, cos_part], dim=-1).numpy()
    split_x = sin_part.shape[1]

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))

    im0 = axes[0].imshow(pe_grouped, cmap="RdBu", aspect="auto", vmin=-1.0, vmax=1.0)
    axes[0].axvline(split_x - 0.5, color="black", linestyle="--", linewidth=1.2)
    axes[0].text(
        split_x * 0.5,
        1.015,
        "sin (chiều chẵn)",
        transform=axes[0].get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].text(
        split_x + cos_part.shape[1] * 0.5,
        1.015,
        "cos (chiều lẻ)",
        transform=axes[0].get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(f"Sinusoidal Positional Encoding (L={max_seq_len}, d={d_model})", pad=26)
    axes[0].set_xlabel("Chỉ số chiều đã nhóm (sin | cos)")
    axes[0].set_ylabel("Vị trí token (pos)")

    im1 = axes[1].imshow(sim_matrix, cmap="viridis", aspect="equal", vmin=-0.2, vmax=1.0)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title("Cosine Similarity giữa các vector vị trí", pad=26)
    axes[1].set_xlabel("Vị trí j")
    axes[1].set_ylabel("Vị trí i")

    fig.suptitle("Phân tích Sinusoidal Positional Encoding", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multihead_attention_grid(
    attention: Tensor,
    src_tokens: Sequence[str],
    tgt_tokens: Sequence[str],
    save_path: str | Path = "report/Graphics/transformer_multihead_attention.png",
    title: str = "Transformer Decoder Cross-Attention theo từng Head",
) -> Path:
    """Vẽ lưới heatmap cho tất cả các attention heads trong một tầng Multi-Head Attention.

    Args:
        attention: Tensor trọng số attention của một tầng,
            shape ``(num_heads, tgt_len, src_len)``.
        src_tokens: Danh sách token trên trục X (key/source).
        tgt_tokens: Danh sách token trên trục Y (query/target).
        save_path: Đường dẫn lưu ảnh PNG đầu ra.
        title: Tiêu đề chung của biểu đồ.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    weights = attention.detach().cpu().float().numpy()
    num_heads = weights.shape[0]
    # Bố cục 2 cột (4x2 cho 8 heads) giúp chữ nhãn đủ lớn khi chèn vào báo cáo A4
    ncols = 2 if num_heads > 1 else 1
    nrows = int(np.ceil(num_heads / ncols))

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.0 * ncols, 3.8 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    last_im: Any = None
    for head_idx in range(nrows * ncols):
        row, col = divmod(head_idx, ncols)
        ax = axes[row][col]
        if head_idx >= num_heads:
            ax.axis("off")
            continue

        mat = weights[head_idx, : len(tgt_tokens), : len(src_tokens)]
        last_im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title(f"Head {head_idx + 1}", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(src_tokens)))
        ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(tgt_tokens)))
        ax.set_yticklabels(tgt_tokens, fontsize=8.5)

    if last_im is not None:
        fig.colorbar(last_im, ax=axes, fraction=0.025, pad=0.02, label="Attention Weight")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def visualize_transformer_attentions(
    config: Mapping[str, Any],
    checkpoint_path: Path,
    graphics_dir: Path,
    device: torch.device,
    sentence: str | None = None,
    sample_idx: int = 0,
) -> dict[str, Any]:
    """Trích xuất và vẽ các biểu đồ Attention Heatmap từ checkpoint Transformer.

    Sinh 3 ảnh trong ``graphics_dir``:
    - ``transformer_cross_attention.png`` (Decoder Cross-Attention trung bình các heads)
    - ``transformer_encoder_self_attention.png`` (Encoder Self-Attention trung bình các heads)
    - ``transformer_multihead_attention.png`` (lưới các heads của Decoder Cross-Attention)

    Args:
        config: Dictionary cấu hình Transformer đọc từ YAML.
        checkpoint_path: Đường dẫn tới file ``best.pt`` của Transformer.
        graphics_dir: Thư mục lưu các file PNG.
        device: Thiết bị suy luận (CPU/CUDA).
        sentence: Câu nguồn tùy chọn. Nếu ``None``, lấy câu tại ``sample_idx`` của tập test.
        sample_idx: Chỉ số câu mẫu trong tập test Multi30k.

    Returns:
        Dictionary chứa câu nguồn, bản dịch và đường dẫn các biểu đồ đã xuất.
    """
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    src_lowercase = bool(data_cfg.get("src_lowercase", True))
    tgt_lowercase = bool(data_cfg.get("tgt_lowercase", False))
    src_tokenizer = partial(tokenize_text, lowercase=src_lowercase)

    prepared = prepare_multi30k_data(
        raw_dir=data_cfg.get("raw_dir", "data/raw"),
        processed_dir=data_cfg.get("processed_dir", "data/processed"),
        src_lang=str(data_cfg.get("src_lang", "en")),
        tgt_lang=str(data_cfg.get("tgt_lang", "de")),
        min_freq=int(data_cfg.get("min_freq", 2)),
        max_src_vocab_size=data_cfg.get("max_src_vocab_size", None),
        max_tgt_vocab_size=data_cfg.get("max_tgt_vocab_size", None),
        max_train_len=data_cfg.get("max_train_len", None),
        src_lowercase=src_lowercase,
        tgt_lowercase=tgt_lowercase,
        save_vocabs=False,
        overwrite_vocabs=False,
    )

    pad_idx = prepared.tgt_vocab.pad_idx
    model = build_model(
        config=config,
        src_vocab_size=len(prepared.src_vocab),
        tgt_vocab_size=len(prepared.tgt_vocab),
        pad_idx=pad_idx,
    )
    load_checkpoint(checkpoint_path, model, map_location=device)

    evaluator = Evaluator(
        model=model,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        device=device,
        use_amp=bool(train_cfg.get("amp", False)),
        amp_dtype=str(train_cfg.get("amp_dtype", "bfloat16")),
    )

    src_text = sentence if sentence is not None else prepared.test_src[sample_idx]
    ref_text = None if sentence is not None else prepared.test_tgt[sample_idx]
    max_decode_len = int(eval_cfg.get("max_decode_len", 64))

    result = evaluator.translate_with_attention(
        src_sentence=src_text,
        src_tokenizer=src_tokenizer,
        max_decode_len=max_decode_len,
    )

    src_tokens: list[str] = result["src_tokens"]
    pred_tokens: list[str] = result["pred_tokens"]
    attn_dict: dict[str, Any] = result["attention"]

    # Lấy lớp cuối cùng của Encoder Self-Attention và Decoder Cross-Attention
    # Shape mỗi tensor sau squeeze(0): (num_heads, query_len, key_len)
    enc_last_attn: Tensor = attn_dict["encoder"][-1].squeeze(0).float()
    dec_last_cross: Tensor = attn_dict["decoder"][-1]["cross"].squeeze(0).float()

    # Lưu ý: tgt_in = pred_ids[:, :-1] nên số hàng của dec_last_cross khớp với pred_tokens[1:]
    # (mỗi hàng i tương ứng bước dự đoán token tại vị trí i+1 từ prefix <= i)
    tgt_labels = pred_tokens[1:] if len(pred_tokens) > 1 else pred_tokens

    cross_path = plot_attention_heatmap(
        attention=dec_last_cross,
        src_tokens=src_tokens,
        tgt_tokens=tgt_labels,
        save_path=graphics_dir / "transformer_cross_attention.png",
        title="Transformer Decoder Cross-Attention (Layer cuối, trung bình các heads)",
        head_idx=None,
    )
    enc_path = plot_attention_heatmap(
        attention=enc_last_attn,
        src_tokens=src_tokens,
        tgt_tokens=src_tokens,
        save_path=graphics_dir / "transformer_encoder_self_attention.png",
        title="Transformer Encoder Self-Attention (Layer cuối, trung bình các heads)",
        head_idx=None,
        xlabel="Source / Key tokens",
        ylabel="Source / Query tokens",
    )
    multihead_path = plot_multihead_attention_grid(
        attention=dec_last_cross,
        src_tokens=src_tokens,
        tgt_tokens=tgt_labels,
        save_path=graphics_dir / "transformer_multihead_attention.png",
        title="Transformer Decoder Cross-Attention (Layer cuối — từng Head)",
    )

    return {
        "src": src_text,
        "ref": ref_text,
        "translation": result["translation"],
        "cross_attention_fig": str(cross_path),
        "encoder_self_attention_fig": str(enc_path),
        "multihead_attention_fig": str(multihead_path),
    }


def plot_ablation_comparison(
    rows: Sequence[Mapping[str, Any]],
    save_path: str | Path = "report/Graphics/transformer_ablation.png",
) -> Path:
    """Vẽ biểu đồ cột so sánh BLEU-4 và Perplexity giữa các biến thể Ablation.

    Args:
        rows: Danh sách kết quả ablation (mỗi phần tử có ``variant``, ``BLEU-4``, ``perplexity``).
        save_path: Đường dẫn lưu file ảnh PNG.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu.
    """
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [
        ABLATION_DISPLAY_NAMES.get(str(r["variant"]), str(r["variant"]))
        for r in rows
    ]
    # Rút gọn nhãn baseline trên trục X cho cân đối với các cột khác
    short_labels = ["Baseline" if str(r["variant"]) == "baseline" else lbl for r, lbl in zip(rows, labels, strict=True)]
    bleu4 = [float(r["BLEU-4"]) for r in rows]
    ppls = [float(r["perplexity"]) for r in rows]
    colors = plt.cm.Set2(np.linspace(0, 0.85, max(len(short_labels), 1)))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    max_bleu = max(bleu4) if bleu4 else 1.0
    bars0 = axes[0].bar(short_labels, bleu4, color=colors, edgecolor="black", linewidth=0.7)
    axes[0].set_title("Test BLEU-4 (cao hơn tốt hơn)", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0.0, max_bleu * 1.15)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", rotation=12, labelsize=9.5)
    for bar, val in zip(bars0, bleu4, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_bleu * 0.018,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="medium",
        )

    max_ppl = max(ppls) if ppls else 1.0
    bars1 = axes[1].bar(short_labels, ppls, color=colors, edgecolor="black", linewidth=0.7)
    axes[1].set_title("Test Perplexity (thấp hơn tốt hơn)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0.0, max_ppl * 1.15)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", rotation=12, labelsize=9.5)
    for bar, val in zip(bars1, ppls, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_ppl * 0.018,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="medium",
        )

    fig.suptitle("Transformer Ablation Study (Multi30k EN -> DE)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_loss_curves(
    base_output_dir: Path,
    variants: Sequence[str],
    save_path: str | Path = "report/Graphics/transformer_ablation_loss_curves.png",
) -> Path | None:
    """Vẽ đường cong Train & Validation Loss cho Baseline và các biến thể Ablation.

    Đọc ``history.json`` từ ``base_output_dir`` và ``outputs/ablation/<variant>/``
    (bỏ qua các biến thể chưa có file lịch sử huấn luyện).

    Args:
        base_output_dir: Thư mục output của Transformer baseline (ví dụ: ``outputs/transformer``).
        variants: Danh sách tên biến thể ablation cần vẽ.
        save_path: Đường dẫn lưu ảnh PNG đầu ra.

    Returns:
        Đường dẫn ``Path`` tới file ảnh đã lưu, hoặc ``None`` nếu không có lịch sử hợp lệ.
    """
    histories: dict[str, list[dict[str, Any]]] = {}

    base_hist_path = base_output_dir / "history.json"
    if base_hist_path.is_file():
        histories["Baseline (Sinusoidal, Pre-Norm, 8H)"] = json.loads(
            base_hist_path.read_text(encoding="utf-8")
        )

    for variant_name in variants:
        var_hist_path = Path("outputs/ablation") / variant_name / "history.json"
        if var_hist_path.is_file():
            label = ABLATION_DISPLAY_NAMES.get(variant_name, variant_name).replace("\n", " ")
            histories[label] = json.loads(var_hist_path.read_text(encoding="utf-8"))

    if not histories:
        return None

    return plot_loss_curves(
        histories=histories,
        save_path=save_path,
        title="Train & Validation Loss — Transformer Ablation Study",
    )


def run_ablation_study(
    base_config: Mapping[str, Any],
    variants: Sequence[str],
    device: torch.device,
    graphics_dir: Path,
    epochs_override: int | None = None,
    beam_size_override: int | None = None,
    reeval_only: bool = False,
) -> list[dict[str, Any]]:
    """Huấn luyện (hoặc đánh giá lại) các biến thể Transformer cho Ablation Study.

    Tự động tái sử dụng kết quả baseline từ ``outputs/transformer/eval_test.json``
    nếu đã có, và lưu từng biến thể vào ``outputs/ablation/<variant>/``.

    Args:
        base_config: Dictionary cấu hình gốc của Transformer.
        variants: Danh sách tên biến thể nằm trong ``ABLATION_PRESETS``.
        device: Thiết bị chạy huấn luyện và đánh giá.
        graphics_dir: Thư mục lưu biểu đồ tổng hợp ablation.
        epochs_override: Ghi đè số epoch tối đa nếu khác ``None``.
        beam_size_override: Ghi đè ``beam_size`` khi đánh giá nếu khác ``None``.
        reeval_only: Nếu ``True``, chỉ nạp ``best.pt`` và ``summary.json`` đã có
            để chạy đánh giá lại trên tập test mà không huấn luyện lại.

    Returns:
        Danh sách các hàng kết quả (bao gồm baseline và các biến thể).
    """
    data_cfg = base_config.get("data", {})
    loader_cfg = base_config.get("dataloader", {})
    exp_cfg = base_config.get("experiment", {})
    train_cfg = base_config.get("training", {})
    eval_cfg = base_config.get("evaluation", {})

    src_lowercase = bool(data_cfg.get("src_lowercase", True))
    tgt_lowercase = bool(data_cfg.get("tgt_lowercase", False))
    src_tokenizer = partial(tokenize_text, lowercase=src_lowercase)
    tgt_tokenizer = partial(tokenize_text, lowercase=tgt_lowercase)

    prepared = prepare_multi30k_data(
        raw_dir=data_cfg.get("raw_dir", "data/raw"),
        processed_dir=data_cfg.get("processed_dir", "data/processed"),
        src_lang=str(data_cfg.get("src_lang", "en")),
        tgt_lang=str(data_cfg.get("tgt_lang", "de")),
        min_freq=int(data_cfg.get("min_freq", 2)),
        max_src_vocab_size=data_cfg.get("max_src_vocab_size", None),
        max_tgt_vocab_size=data_cfg.get("max_tgt_vocab_size", None),
        max_train_len=data_cfg.get("max_train_len", None),
        src_lowercase=src_lowercase,
        tgt_lowercase=tgt_lowercase,
        save_vocabs=False,
        overwrite_vocabs=False,
    )

    max_seq_len = data_cfg.get("max_seq_len", None)
    max_seq_len_int = int(max_seq_len) if max_seq_len is not None else None
    pad_idx = prepared.tgt_vocab.pad_idx

    train_dataset = TranslationDataset(
        prepared.train_src,
        prepared.train_tgt,
        prepared.src_vocab,
        prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=max_seq_len_int,
    )
    val_dataset = TranslationDataset(
        prepared.val_src,
        prepared.val_tgt,
        prepared.src_vocab,
        prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=max_seq_len_int,
    )
    test_dataset = TranslationDataset(
        prepared.test_src,
        prepared.test_tgt,
        prepared.src_vocab,
        prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=max_seq_len_int,
    )

    batch_size = int(loader_cfg.get("batch_size", 64))
    num_workers = int(loader_cfg.get("num_workers", 0))
    pin_memory = loader_cfg.get("pin_memory", None)

    val_loader = create_translation_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pad_idx=pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = create_translation_dataloader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pad_idx=pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    rows: list[dict[str, Any]] = []
    base_out_dir = Path(exp_cfg.get("output_dir", "outputs/transformer"))
    base_eval_path = base_out_dir / "eval_test.json"
    base_summary_path = base_out_dir / "summary.json"
    if base_eval_path.is_file() and base_summary_path.is_file():
        base_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
        base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "variant": "baseline",
                "changes": "sinusoidal, pre_norm, 8 heads, 3 layers",
                "trainable_params": base_eval["trainable_params"],
                "best_epoch": base_summary["best_epoch"],
                "best_val_loss": base_summary["best_val_loss"],
                "test_loss": base_eval["loss"],
                "perplexity": base_eval["perplexity"],
                "token_accuracy": base_eval["token_accuracy"],
                "BLEU-4": base_eval["BLEU-4"],
                "avg_epoch_time_s": base_summary["avg_epoch_time_s"],
            }
        )

    seed = int(exp_cfg.get("seed", 42))
    epochs = int(epochs_override or train_cfg.get("epochs", 30))
    beam_size = int(
        beam_size_override if beam_size_override is not None else eval_cfg.get("beam_size", 4)
    )
    max_decode_len = int(eval_cfg.get("max_decode_len", 64))
    length_penalty = float(eval_cfg.get("length_penalty", 0.6))

    raw_test_sources = [src_tokenizer(s) for s in prepared.test_src]
    raw_test_references = [tgt_tokenizer(s) for s in prepared.test_tgt]

    for variant_name in variants:
        overrides = ABLATION_PRESETS[variant_name]
        var_cfg = copy.deepcopy(dict(base_config))
        var_cfg["model"].update(overrides)
        var_out_dir = Path("outputs/ablation") / variant_name
        var_cfg["experiment"]["name"] = f"transformer_{variant_name}"
        var_cfg["experiment"]["output_dir"] = str(var_out_dir)

        mode_label = "Re-evaluating" if reeval_only else "Training & evaluating"
        print(f"\n=== Ablation variant ({mode_label}): {variant_name} ({overrides}) ===")
        set_seed(seed)

        model = build_model(
            config=var_cfg,
            src_vocab_size=len(prepared.src_vocab),
            tgt_vocab_size=len(prepared.tgt_vocab),
            pad_idx=pad_idx,
        )

        if reeval_only:
            summary_path = var_out_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            train_loader = create_translation_dataloader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                pad_idx=pad_idx,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            optimizer = build_optimizer(model, var_cfg.get("optimizer", {}))
            d_model = int(var_cfg["model"].get("d_model", 256))
            scheduler, step_per_batch = build_scheduler(
                optimizer=optimizer,
                scheduler_cfg=var_cfg.get("scheduler", None),
                d_model=d_model,
                total_epochs=epochs,
            )
            patience = int(train_cfg.get("early_stopping_patience", 6))
            early_stopping = EarlyStopping(patience=patience, mode="min") if patience > 0 else None

            logger = ExperimentLogger(output_dir=var_out_dir, use_tensorboard=False)
            logger.log_config(var_cfg)
            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                device=device,
                pad_idx=pad_idx,
                output_dir=var_out_dir,
                scheduler=scheduler,
                step_scheduler_per_batch=step_per_batch,
                early_stopping=early_stopping,
                logger=logger,
                label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
                grad_clip=float(train_cfg.get("grad_clip", 1.0)),
                accum_steps=int(train_cfg.get("accum_steps", 1)),
                use_amp=bool(train_cfg.get("amp", True)),
                amp_dtype=str(train_cfg.get("amp_dtype", "bfloat16")),
            )
            try:
                summary = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=True)
            finally:
                logger.close()

        load_checkpoint(var_out_dir / "best.pt", model, map_location=device)
        evaluator = Evaluator(
            model=model,
            src_vocab=prepared.src_vocab,
            tgt_vocab=prepared.tgt_vocab,
            device=device,
            use_amp=bool(train_cfg.get("amp", False)),
            amp_dtype=str(train_cfg.get("amp_dtype", "bfloat16")),
        )
        eval_res = evaluator.evaluate(
            test_loader,
            max_decode_len=max_decode_len,
            beam_size=beam_size,
            length_penalty=length_penalty,
            max_samples_to_return=5,
            raw_references=raw_test_references,
            raw_sources=raw_test_sources,
        )
        (var_out_dir / "eval_test.json").write_text(
            json.dumps(eval_res, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        row = {
            "variant": variant_name,
            "changes": ", ".join(f"{k}={v}" for k, v in overrides.items()),
            "trainable_params": eval_res["trainable_params"],
            "best_epoch": summary["best_epoch"],
            "best_val_loss": summary["best_val_loss"],
            "test_loss": eval_res["loss"],
            "perplexity": eval_res["perplexity"],
            "token_accuracy": eval_res["token_accuracy"],
            "BLEU-4": eval_res["BLEU-4"],
            "avg_epoch_time_s": summary["avg_epoch_time_s"],
        }
        rows.append(row)
        print(
            f"-> {variant_name}: BLEU-4={row['BLEU-4']} | PPL={row['perplexity']} | "
            f"TokAcc={row['token_accuracy']}% | best_epoch={row['best_epoch']}"
        )

    csv_path = Path("outputs/ablation_transformer.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = plot_ablation_comparison(
        rows,
        save_path=graphics_dir / "transformer_ablation.png",
    )
    loss_fig_path = plot_ablation_loss_curves(
        base_output_dir=base_out_dir,
        variants=variants,
        save_path=graphics_dir / "transformer_ablation_loss_curves.png",
    )
    print(f"\nĐã xuất bảng ablation: {csv_path}")
    print(f"Đã xuất biểu đồ ablation: {fig_path}")
    if loss_fig_path is not None:
        print(f"Đã xuất biểu đồ loss ablation: {loss_fig_path}")
    return rows


def main() -> None:
    """Điều phối vẽ Positional Encoding, Attention Heatmaps và tùy chọn Ablation Study."""
    args = parse_args()
    config = load_yaml_config(args.config)

    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    output_dir = Path(exp_cfg.get("output_dir", "outputs/transformer"))
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (output_dir / "best.pt")
    graphics_dir = Path(args.graphics_dir)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    set_seed(int(exp_cfg.get("seed", 42)))

    # 1. Trực quan hóa Sinusoidal Positional Encoding
    pe_fig = plot_positional_encoding_analysis(
        d_model=int(model_cfg.get("d_model", 256)),
        max_seq_len=int(model_cfg.get("max_seq_len", 64)),
        save_path=graphics_dir / "transformer_positional_encoding.png",
    )
    print(f"Đã xuất biểu đồ Positional Encoding: {pe_fig}")

    # 2. Trực quan hóa Attention Heatmaps từ checkpoint tốt nhất
    if checkpoint_path.is_file():
        attn_info = visualize_transformer_attentions(
            config=config,
            checkpoint_path=checkpoint_path,
            graphics_dir=graphics_dir,
            device=device,
            sentence=args.sentence,
            sample_idx=args.sample_idx,
        )
        print(f"Câu mẫu (SRC): {attn_info['src']}")
        if attn_info["ref"] is not None:
            print(f"Tham chiếu (REF): {attn_info['ref']}")
        print(f"Bản dịch (HYP): {attn_info['translation']}")
        print(f"Đã xuất Cross-Attention heatmap: {attn_info['cross_attention_fig']}")
        print(f"Đã xuất Encoder Self-Attention heatmap: {attn_info['encoder_self_attention_fig']}")
        print(f"Đã xuất Multi-Head grid heatmap: {attn_info['multihead_attention_fig']}")
    else:
        print(f"[Cảnh báo] Không tìm thấy checkpoint '{checkpoint_path}', bỏ qua bước vẽ Attention.")

    # 3. Chạy Ablation Study (hoặc đánh giá lại checkpoint ablation), hoặc vẽ lại từ CSV đã có
    ablation_csv = Path("outputs/ablation_transformer.csv")
    if args.run_ablation or args.reeval_ablation:
        run_ablation_study(
            base_config=config,
            variants=args.ablation_variants,
            device=device,
            graphics_dir=graphics_dir,
            epochs_override=args.ablation_epochs,
            beam_size_override=args.ablation_beam_size,
            reeval_only=args.reeval_ablation and not args.run_ablation,
        )
    elif ablation_csv.is_file():
        with ablation_csv.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))
        if existing_rows:
            abl_fig = plot_ablation_comparison(
                existing_rows,
                save_path=graphics_dir / "transformer_ablation.png",
            )
            print(f"Đã vẽ lại biểu đồ ablation từ '{ablation_csv}': {abl_fig}")
            existing_variants = [
                str(r["variant"]) for r in existing_rows if str(r["variant"]) != "baseline"
            ]
            abl_loss_fig = plot_ablation_loss_curves(
                base_output_dir=output_dir,
                variants=existing_variants,
                save_path=graphics_dir / "transformer_ablation_loss_curves.png",
            )
            if abl_loss_fig is not None:
                print(f"Đã xuất biểu đồ loss ablation: {abl_loss_fig}")


if __name__ == "__main__":
    main()
