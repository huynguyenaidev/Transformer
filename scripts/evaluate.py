"""Entry-point đánh giá dùng chung cho LSTM, LSTM + Attention và Transformer.

Ví dụ:
    python scripts/evaluate.py --config configs/transformer.yaml
    python scripts/evaluate.py --config configs/transformer.yaml --split test --beam-size 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any

# Tắt cảnh báo mặc định FP fusion của Triton 3.9 (phải đặt trước khi import torch)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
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
from src.evaluation import Evaluator  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import load_checkpoint, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script đánh giá.

    Returns:
        Đối tượng ``argparse.Namespace`` chứa các tham số đã parse.
    """
    parser = argparse.ArgumentParser(
        description="Đánh giá mô hình seq2seq (Multi30k: EN -> DE) từ checkpoint."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Đường dẫn tới file cấu hình YAML (ví dụ: configs/transformer.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn file checkpoint cần đánh giá. Mặc định dùng <output_dir>/best.pt.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("test", "val", "train"),
        default="test",
        help="Tập dữ liệu cần đánh giá (mặc định: 'test').",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Ghi đè beam_size từ config (1 = Greedy Search, >1 = Beam Search).",
    )
    parser.add_argument(
        "--max-decode-len",
        type=int,
        default=None,
        help="Ghi đè max_decode_len từ config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Ghi đè batch_size từ config khi chạy đánh giá.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy ('cuda' hoặc 'cpu'). Mặc định tự động chọn 'cuda' nếu có.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn lưu file JSON kết quả. Mặc định: <output_dir>/eval_<split>.json.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Số lượng cặp câu mẫu (src, ref, hyp) lưu và hiển thị.",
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


def main() -> None:
    """Hàm chính nạp checkpoint, chạy đánh giá và xuất kết quả JSON."""
    args = parse_args()
    config = load_yaml_config(args.config)

    exp_cfg = config.get("experiment", {})
    data_cfg = config.get("data", {})
    loader_cfg = config.get("dataloader", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    output_dir = Path(exp_cfg.get("output_dir", "outputs/run"))
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (output_dir / "best.pt")
    output_path = Path(args.output) if args.output else (output_dir / f"eval_{args.split}.json")
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    set_seed(int(exp_cfg.get("seed", 42)))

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

    if args.split == "test":
        src_sentences, tgt_sentences = prepared.test_src, prepared.test_tgt
    elif args.split == "val":
        src_sentences, tgt_sentences = prepared.val_src, prepared.val_tgt
    else:
        src_sentences, tgt_sentences = prepared.train_src, prepared.train_tgt

    max_seq_len = data_cfg.get("max_seq_len", None)
    max_seq_len_int = int(max_seq_len) if max_seq_len is not None else None
    pad_idx = prepared.tgt_vocab.pad_idx

    dataset = TranslationDataset(
        src_sentences=src_sentences,
        tgt_sentences=tgt_sentences,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=max_seq_len_int,
    )

    batch_size = int(args.batch_size or loader_cfg.get("batch_size", 64))
    dataloader = create_translation_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pad_idx=pad_idx,
        num_workers=int(loader_cfg.get("num_workers", 0)),
        pin_memory=loader_cfg.get("pin_memory", None),
    )

    model = build_model(
        config=config,
        src_vocab_size=len(prepared.src_vocab),
        tgt_vocab_size=len(prepared.tgt_vocab),
        pad_idx=pad_idx,
    )
    payload = load_checkpoint(checkpoint_path, model, map_location=device)

    beam_size = int(
        args.beam_size if args.beam_size is not None else eval_cfg.get("beam_size", 1)
    )
    max_decode_len = int(
        args.max_decode_len
        if args.max_decode_len is not None
        else eval_cfg.get("max_decode_len", 64)
    )
    length_penalty = float(eval_cfg.get("length_penalty", 0.6))

    evaluator = Evaluator(
        model=model,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        device=device,
        use_amp=bool(train_cfg.get("amp", False)),
        amp_dtype=str(train_cfg.get("amp_dtype", "bfloat16")),
    )

    print(
        f"Evaluating '{exp_cfg.get('name', output_dir.name)}' "
        f"({model_cfg.get('name', 'transformer')}) | split={args.split} | "
        f"samples={len(dataset)} | beam_size={beam_size} | device={device}"
    )
    results = evaluator.evaluate(
        dataloader=dataloader,
        max_decode_len=max_decode_len,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_samples_to_return=args.num_samples,
    )

    full_results: dict[str, Any] = {
        "experiment": exp_cfg.get("name", output_dir.name),
        "model_name": model_cfg.get("name", "transformer"),
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(payload.get("epoch", 0)),
        "device": str(device),
        **results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(full_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Params: {full_results['trainable_params']:,} | "
        f"Loss: {full_results['loss']:.4f} | PPL: {full_results['perplexity']:.2f} | "
        f"TokAcc: {full_results['token_accuracy']:.2f}%"
    )
    print(
        f"BLEU-1: {full_results['BLEU-1']:.2f} | BLEU-2: {full_results['BLEU-2']:.2f} | "
        f"BLEU-3: {full_results['BLEU-3']:.2f} | BLEU-4: {full_results['BLEU-4']:.2f} | "
        f"BP: {full_results['brevity_penalty']:.4f}"
    )
    print(
        f"Inference: {full_results['inference_time_s']:.2f}s "
        f"({full_results['sentences_per_sec']:.2f} sent/s, "
        f"{full_results['ms_per_sentence']:.2f} ms/sent)"
    )

    if full_results["sample_predictions"]:
        print("\nMột số bản dịch mẫu:")
        for idx, sample in enumerate(full_results["sample_predictions"][:3], start=1):
            print(f"  [{idx}] SRC: {sample['src']}")
            print(f"      REF: {sample['ref']}")
            print(f"      HYP: {sample['hyp']}")

    print(f"\nĐã lưu kết quả đánh giá tại: {output_path}")


if __name__ == "__main__":
    main()
