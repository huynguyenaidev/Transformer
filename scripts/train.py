"""Entry-point huấn luyện dùng chung cho LSTM, LSTM + Attention và Transformer."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import TranslationDataset, create_translation_dataloader
from src.data.preprocessing import prepare_multi30k_data
from src.data.vocab import tokenize_text
from src.models import build_model
from src.training.early_stopping import EarlyStopping
from src.training.scheduler import build_scheduler
from src.training.trainer import Trainer
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import ExperimentLogger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình seq2seq Multi30k.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Đường dẫn tới file YAML cấu hình (ví dụ: configs/lstm.yaml).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch tối đa trong file config (tiện cho chạy thử nhanh).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy ('cuda' hoặc 'cpu'). Mặc định tự chọn cuda nếu khả dụng.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn checkpoint (.pt) để tiếp tục huấn luyện.",
    )
    parser.add_argument(
        "--overwrite-vocabs",
        action="store_true",
        help="Xây dựng và ghi đè lại vocabulary trong data/processed/.",
    )
    return parser.parse_args()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Đọc file cấu hình YAML."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"File cấu hình không hợp lệ: {path}")
    return cfg


def build_optimizer(
    model: torch.nn.Module,
    opt_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Khởi tạo optimizer từ nhánh ``optimizer`` trong file YAML."""
    name = str(opt_cfg.get("name", "adam")).lower()
    lr = float(opt_cfg.get("lr", 1e-3))
    betas = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.999]))
    eps = float(opt_cfg.get("eps", 1e-8))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(betas[0], betas[1]),
            eps=eps,
            weight_decay=weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(betas[0], betas[1]),
            eps=eps,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Optimizer không được hỗ trợ: '{name}'. Chọn 'adam' hoặc 'adamw'.")


def main() -> None:
    """Chạy toàn bộ quy trình chuẩn bị dữ liệu và huấn luyện mô hình."""
    args = parse_args()
    cfg = load_config(args.config)

    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    loader_cfg = cfg.get("dataloader", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    opt_cfg = cfg.get("optimizer", {})
    sched_cfg = cfg.get("scheduler", {})

    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    output_dir = Path(exp_cfg.get("output_dir", f"outputs/{model_cfg.get('name', 'run')}"))
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 30))

    print(f"=== Experiment: {exp_cfg.get('name', model_cfg.get('name'))} | Device: {device} ===")

    src_lowercase = bool(data_cfg.get("src_lowercase", True))
    tgt_lowercase = bool(data_cfg.get("tgt_lowercase", False))
    prepared = prepare_multi30k_data(
        raw_dir=data_cfg.get("raw_dir", "data/raw"),
        processed_dir=data_cfg.get("processed_dir", "data/processed"),
        src_lang=str(data_cfg.get("src_lang", "en")),
        tgt_lang=str(data_cfg.get("tgt_lang", "de")),
        min_freq=int(data_cfg.get("min_freq", 2)),
        max_src_vocab_size=data_cfg.get("max_src_vocab_size"),
        max_tgt_vocab_size=data_cfg.get("max_tgt_vocab_size"),
        max_train_len=data_cfg.get("max_train_len"),
        src_lowercase=src_lowercase,
        tgt_lowercase=tgt_lowercase,
        save_vocabs=True,
        overwrite_vocabs=args.overwrite_vocabs,
    )

    src_tokenizer = partial(tokenize_text, lowercase=src_lowercase)
    tgt_tokenizer = partial(tokenize_text, lowercase=tgt_lowercase)
    max_seq_len = data_cfg.get("max_seq_len")

    train_dataset = TranslationDataset(
        prepared.train_src,
        prepared.train_tgt,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=int(max_seq_len) if max_seq_len is not None else None,
    )
    val_dataset = TranslationDataset(
        prepared.val_src,
        prepared.val_tgt,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=int(max_seq_len) if max_seq_len is not None else None,
    )

    batch_size = int(loader_cfg.get("batch_size", 64))
    num_workers = int(loader_cfg.get("num_workers", 0))
    pin_memory = loader_cfg.get("pin_memory")

    train_loader = create_translation_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pad_idx=prepared.tgt_vocab.pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = create_translation_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pad_idx=prepared.tgt_vocab.pad_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        cfg,
        src_vocab_size=len(prepared.src_vocab),
        tgt_vocab_size=len(prepared.tgt_vocab),
        pad_idx=prepared.tgt_vocab.pad_idx,
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Data: train={len(train_dataset)}, val={len(val_dataset)} | "
        f"Vocab: src={len(prepared.src_vocab)}, tgt={len(prepared.tgt_vocab)} | "
        f"Params={trainable_params:,}"
    )

    optimizer = build_optimizer(model, opt_cfg)
    scheduler, step_per_batch = build_scheduler(
        optimizer,
        sched_cfg,
        d_model=model_cfg.get("d_model"),
        total_epochs=epochs,
    )

    if args.resume:
        load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        print(f"Đã nạp checkpoint từ {args.resume}")

    patience = train_cfg.get("early_stopping_patience")
    early_stopping = (
        EarlyStopping(patience=int(patience), mode="min")
        if patience is not None and int(patience) > 0
        else None
    )

    logger = ExperimentLogger(output_dir=output_dir)
    logger.log_config(cfg)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        pad_idx=prepared.tgt_vocab.pad_idx,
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
        summary = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=True)
    finally:
        logger.close()

    print(
        f"Hoàn tất! Best epoch={summary['best_epoch']} | "
        f"best_val_loss={summary['best_val_loss']:.4f} | "
        f"avg_epoch_time={summary['avg_epoch_time_s']}s | "
        f"checkpoint={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
