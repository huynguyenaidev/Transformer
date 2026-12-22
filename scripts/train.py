"""Entry-point huấn luyện dùng chung cho LSTM, LSTM + Attention và Transformer.

Ví dụ:
    python scripts/train.py --config configs/transformer.yaml
    python scripts/train.py --config configs/transformer.yaml --resume outputs/transformer/last.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

# Tắt cảnh báo mặc định FP fusion của Triton 3.9 (phải đặt trước khi import torch)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    TranslationDataset,
    create_translation_dataloader,
    prepare_multi30k_data,
    tokenize_text,
)
from src.evaluation.metrics import count_parameters  # noqa: E402
from src.models import build_model  # noqa: E402
from src.training import EarlyStopping, Trainer, build_scheduler  # noqa: E402
from src.utils import ExperimentLogger, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script huấn luyện.

    Returns:
        Đối tượng ``argparse.Namespace`` chứa các tham số đã parse.
    """
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình seq2seq (Multi30k: EN -> DE) từ file config YAML."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Đường dẫn tới file cấu hình YAML (ví dụ: configs/transformer.yaml).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy ('cuda' hoặc 'cpu'). Mặc định tự động chọn 'cuda' nếu có.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn file checkpoint (ví dụ: outputs/transformer/last.pt) để train tiếp.",
    )
    parser.add_argument(
        "--overwrite-vocabs",
        action="store_true",
        help="Xây dựng lại và ghi đè src_vocab.json / tgt_vocab.json trong processed_dir.",
    )
    parser.add_argument(
        "--use-tensorboard",
        action="store_true",
        help="Bật ghi log TensorBoard (nếu gói tensorboard đã được cài đặt).",
    )
    return parser.parse_args()


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Đọc file cấu hình YAML.

    Args:
        path: Đường dẫn file YAML.

    Returns:
        Dictionary cấu hình thí nghiệm.

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
        ValueError: Nếu nội dung file YAML không phải là mapping.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file config: {cfg_path}")

    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"File config '{cfg_path}' phải có cấu trúc dictionary/mapping.")
    return data


def build_optimizer(
    model: nn.Module,
    optimizer_cfg: Mapping[str, Any],
) -> torch.optim.Optimizer:
    """Khởi tạo optimizer từ dictionary cấu hình.

    Args:
        model: Mô hình PyTorch cần tối ưu.
        optimizer_cfg: Dictionary nhánh ``optimizer`` trong file YAML.

    Returns:
        Thực thể ``torch.optim.Optimizer``.

    Raises:
        ValueError: Nếu tên optimizer không được hỗ trợ.
    """
    name = str(optimizer_cfg.get("name", "adam")).lower()
    lr = float(optimizer_cfg.get("lr", 1e-3))
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))

    if name == "adam":
        raw_betas = optimizer_cfg.get("betas", [0.9, 0.999])
        betas = (float(raw_betas[0]), float(raw_betas[1]))
        eps = float(optimizer_cfg.get("eps", 1e-8))
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    if name == "adamw":
        raw_betas = optimizer_cfg.get("betas", [0.9, 0.999])
        betas = (float(raw_betas[0]), float(raw_betas[1]))
        eps = float(optimizer_cfg.get("eps", 1e-8))
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    if name == "sgd":
        momentum = float(optimizer_cfg.get("momentum", 0.9))
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Optimizer không hợp lệ: '{name}'. Chọn 'adam', 'adamw' hoặc 'sgd'."
    )


def main() -> None:
    """Hàm chính điều phối quá trình nạp dữ liệu, khởi tạo mô hình và huấn luyện."""
    args = parse_args()
    config = load_yaml_config(args.config)

    exp_cfg = config.get("experiment", {})
    data_cfg = config.get("data", {})
    loader_cfg = config.get("dataloader", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    opt_cfg = config.get("optimizer", {})
    sched_cfg = config.get("scheduler", None)

    seed = int(exp_cfg.get("seed", 42))
    output_dir = Path(exp_cfg.get("output_dir", "outputs/run"))
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    set_seed(seed)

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
        save_vocabs=True,
        overwrite_vocabs=args.overwrite_vocabs,
    )

    max_seq_len = data_cfg.get("max_seq_len", None)
    max_seq_len_int = int(max_seq_len) if max_seq_len is not None else None
    pad_idx = prepared.tgt_vocab.pad_idx

    train_dataset = TranslationDataset(
        src_sentences=prepared.train_src,
        tgt_sentences=prepared.train_tgt,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=max_seq_len_int,
    )
    val_dataset = TranslationDataset(
        src_sentences=prepared.val_src,
        tgt_sentences=prepared.val_tgt,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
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

    train_loader = create_translation_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pad_idx=pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = create_translation_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pad_idx=pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        config=config,
        src_vocab_size=len(prepared.src_vocab),
        tgt_vocab_size=len(prepared.tgt_vocab),
        pad_idx=pad_idx,
    )
    params = count_parameters(model)

    optimizer = build_optimizer(model, opt_cfg)
    epochs = int(train_cfg.get("epochs", 30))
    d_model = int(model_cfg["d_model"]) if "d_model" in model_cfg else None
    scheduler, step_per_batch = build_scheduler(
        optimizer=optimizer,
        scheduler_cfg=sched_cfg,
        d_model=d_model,
        total_epochs=epochs,
    )

    patience = int(train_cfg.get("early_stopping_patience", 0))
    early_stopping = EarlyStopping(patience=patience, mode="min") if patience > 0 else None

    logger = ExperimentLogger(
        output_dir=output_dir,
        use_tensorboard=args.use_tensorboard,
    )
    logger.log_config(
        {
            **config,
            "_runtime": {
                "device": str(device),
                "src_vocab_size": len(prepared.src_vocab),
                "tgt_vocab_size": len(prepared.tgt_vocab),
                "train_size": len(train_dataset),
                "val_size": len(val_dataset),
                **params,
            },
        }
    )

    print(
        f"Experiment: {exp_cfg.get('name', output_dir.name)} | "
        f"model={model_cfg.get('name', 'transformer')} | device={device} | "
        f"params={params['trainable_params']:,}"
    )
    print(
        f"Data: train={len(train_dataset)} | val={len(val_dataset)} | "
        f"src_vocab={len(prepared.src_vocab)} | tgt_vocab={len(prepared.tgt_vocab)}"
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        pad_idx=pad_idx,
        output_dir=output_dir,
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
        summary = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            verbose=True,
            resume_from=args.resume,
        )
        print(
            f"Hoàn tất huấn luyện | best_epoch={summary['best_epoch']} | "
            f"best_val_loss={summary['best_val_loss']:.4f} | "
            f"total_time={summary['total_time_s']:.1f}s | "
            f"peak_vram={summary['peak_vram_mb']:.1f} MB"
        )
        print(f"Best checkpoint: {summary['best_checkpoint']}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
