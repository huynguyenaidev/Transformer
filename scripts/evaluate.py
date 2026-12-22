"""Entry-point đánh giá mô hình trên tập test/val và xuất attention heatmap."""

from __future__ import annotations

import argparse
import json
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
from src.evaluation.evaluator import Evaluator
from src.evaluation.visualize import plot_attention_heatmap
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Đánh giá mô hình seq2seq Multi30k.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Đường dẫn tới file YAML cấu hình (ví dụ: configs/lstm.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn file checkpoint (.pt). Mặc định lấy <output_dir>/best.pt.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("test", "val"),
        default="test",
        help="Tập dữ liệu đánh giá ('test' hoặc 'val').",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Ghi đè beam_size trong file config (1 = Greedy, >1 = Beam Search).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy ('cuda' hoặc 'cpu').",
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


def main() -> None:
    """Nạp checkpoint, chạy đánh giá BLEU/tốc độ và lưu kết quả JSON."""
    args = parse_args()
    cfg = load_config(args.config)

    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    loader_cfg = cfg.get("dataloader", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})

    set_seed(int(exp_cfg.get("seed", 42)))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    exp_name = str(exp_cfg.get("name", model_cfg.get("name", "run")))
    output_dir = Path(exp_cfg.get("output_dir", f"outputs/{exp_name}"))
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (output_dir / "best.pt")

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
        overwrite_vocabs=False,
    )

    src_tokenizer = partial(tokenize_text, lowercase=src_lowercase)
    tgt_tokenizer = partial(tokenize_text, lowercase=tgt_lowercase)

    if args.split == "test":
        eval_src, eval_tgt = prepared.test_src, prepared.test_tgt
    else:
        eval_src, eval_tgt = prepared.val_src, prepared.val_tgt

    eval_dataset = TranslationDataset(
        eval_src,
        eval_tgt,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        sos_idx=prepared.tgt_vocab.sos_idx,
        eos_idx=prepared.tgt_vocab.eos_idx,
        unk_idx=prepared.tgt_vocab.unk_idx,
        max_len=None,
    )
    eval_loader = create_translation_dataloader(
        eval_dataset,
        batch_size=int(loader_cfg.get("batch_size", 64)),
        shuffle=False,
        pad_idx=prepared.tgt_vocab.pad_idx,
        num_workers=int(loader_cfg.get("num_workers", 0)),
        pin_memory=loader_cfg.get("pin_memory"),
    )

    model = build_model(
        cfg,
        src_vocab_size=len(prepared.src_vocab),
        tgt_vocab_size=len(prepared.tgt_vocab),
        pad_idx=prepared.tgt_vocab.pad_idx,
    )
    payload = load_checkpoint(ckpt_path, model=model, map_location=device)
    print(
        f"Đã nạp checkpoint: {ckpt_path} "
        f"(epoch={payload.get('epoch')}, best_val_loss={payload.get('best_metric')})"
    )

    evaluator = Evaluator(
        model=model,
        src_vocab=prepared.src_vocab,
        tgt_vocab=prepared.tgt_vocab,
        device=device,
        use_amp=bool(train_cfg.get("amp", False)),
        amp_dtype=str(train_cfg.get("amp_dtype", "bfloat16")),
    )

    max_decode_len = int(eval_cfg.get("max_decode_len", 64))
    beam_size = int(args.beam_size if args.beam_size is not None else eval_cfg.get("beam_size", 4))

    results = evaluator.evaluate(
        eval_loader,
        max_decode_len=max_decode_len,
        beam_size=beam_size,
    )

    out_json = output_dir / f"eval_{args.split}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n=== Kết quả {exp_name} ({args.split}, {results['decode_strategy']}) ===\n"
        f"Loss={results['loss']:.4f} | PPL={results['perplexity']:.2f} | "
        f"Acc={results['token_accuracy']:.2f}%\n"
        f"BLEU-1={results['BLEU-1']:.2f} | BLEU-2={results['BLEU-2']:.2f} | "
        f"BLEU-3={results['BLEU-3']:.2f} | BLEU-4={results['BLEU-4']:.2f}\n"
        f"Params={results['trainable_params']:,} | Speed={results['sentences_per_sec']:.2f} sents/s "
        f"({results['ms_per_sentence']:.2f} ms/sent)"
    )

    print("\n--- Một số câu dịch mẫu ---")
    for idx, sample in enumerate(results["sample_predictions"][:3], start=1):
        print(f"[{idx}] SRC: {sample['src']}")
        print(f"    REF: {sample['ref']}")
        print(f"    HYP: {sample['hyp']}")

    # Xuất attention heatmap nếu mô hình hỗ trợ (ví dụ lstm_attn)
    if bool(eval_cfg.get("save_attention", False)) and eval_src:
        sample_idx = min(2, len(eval_src) - 1)
        att_out = evaluator.translate_with_attention(
            eval_src[sample_idx],
            src_tokenizer=src_tokenizer,
            max_decode_len=max_decode_len,
        )
        attn = att_out.get("attention")
        if isinstance(attn, torch.Tensor) and len(att_out["pred_tokens"]) > 1:
            heatmap_matrix = attn[0] if attn.ndim == 3 else attn
            heatmap_path = Path("report/Graphics") / f"{exp_name}_attention_heatmap.png"
            plot_attention_heatmap(
                attention=heatmap_matrix,
                src_tokens=att_out["src_tokens"],
                tgt_tokens=att_out["pred_tokens"][1:],
                save_path=heatmap_path,
                title=f"Attention Heatmap ({exp_name})",
            )
            print(f"\nĐã lưu attention heatmap tại: {heatmap_path}")

    print(f"\nĐã lưu toàn bộ kết quả đánh giá tại: {out_json}")


if __name__ == "__main__":
    main()
