"""Tổng hợp kết quả và vẽ biểu đồ so sánh các mô hình đã train/evaluate."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.visualize import (
    format_model_name,
    plot_bleu_by_length,
    plot_loss_curves,
    plot_model_comparison,
)


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script tổng hợp so sánh.

    Returns:
        Đối tượng ``argparse.Namespace`` chứa các tham số đã parse.
    """
    parser = argparse.ArgumentParser(description="So sánh kết quả các mô hình đã train.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/lstm.yaml",
            "configs/lstm_attn.yaml",
            "configs/transformer.yaml",
        ],
        help="Danh sách file config của các mô hình cần so sánh.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("test", "val"),
        default="test",
        help="Tập dữ liệu đánh giá cần tổng hợp ('test' hoặc 'val').",
    )
    parser.add_argument(
        "--graphics-dir",
        type=str,
        default="report/Graphics",
        help="Thư mục lưu biểu đồ PNG.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> Any:
    """Đọc nội dung file JSON và báo lỗi rõ ràng nếu thiếu file.

    Args:
        path: Đường dẫn file JSON cần đọc.

    Returns:
        Dữ liệu đã parse từ file JSON.

    Raises:
        FileNotFoundError: Nếu file không tồn tại.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Thiếu file kết quả '{path}'. Hãy chạy train.py và evaluate.py trước."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Đọc kết quả từ outputs/ và xuất CSV + 3 biểu đồ so sánh."""
    args = parse_args()
    graphics_dir = Path(args.graphics_dir)

    histories: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    length_results: dict[str, list[dict[str, Any]]] = {}
    csv_rows: list[dict[str, Any]] = []

    for cfg_path_str in args.configs:
        cfg_path = Path(cfg_path_str)
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        exp_cfg = cfg.get("experiment", {})
        model_cfg = cfg.get("model", {})
        name = str(exp_cfg.get("name", model_cfg.get("name", cfg_path.stem)))
        out_dir = Path(exp_cfg.get("output_dir", f"outputs/{name}"))

        history = _read_json(out_dir / "history.json")
        train_summary = _read_json(out_dir / "summary.json")
        eval_res = _read_json(out_dir / f"eval_{args.split}.json")

        histories[name] = history
        merged = {**train_summary, **eval_res}
        summaries[name] = merged
        if "bleu_by_length" in eval_res:
            length_results[name] = eval_res["bleu_by_length"]

        csv_rows.append(
            {
                "model": name,
                "trainable_params": eval_res.get("trainable_params"),
                "best_epoch": train_summary.get("best_epoch"),
                "best_val_loss": train_summary.get("best_val_loss"),
                "avg_epoch_time_s": train_summary.get("avg_epoch_time_s"),
                "peak_vram_mb": train_summary.get("peak_vram_mb"),
                f"{args.split}_loss": eval_res.get("loss"),
                "perplexity": eval_res.get("perplexity"),
                "token_accuracy": eval_res.get("token_accuracy"),
                "BLEU-1": eval_res.get("BLEU-1"),
                "BLEU-2": eval_res.get("BLEU-2"),
                "BLEU-3": eval_res.get("BLEU-3"),
                "BLEU-4": eval_res.get("BLEU-4"),
                "sentences_per_sec": eval_res.get("sentences_per_sec"),
                "ms_per_sentence": eval_res.get("ms_per_sentence"),
            }
        )

    csv_path = Path("outputs") / f"comparison_{args.split}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    title_models = " vs ".join(format_model_name(k) for k in summaries)
    loss_fig = plot_loss_curves(
        histories,
        save_path=graphics_dir / "loss_curves.png",
        title=f"Train & Validation Loss ({title_models})",
    )
    comp_fig = plot_model_comparison(
        summaries,
        save_path=graphics_dir / "model_comparison.png",
    )
    if length_results:
        len_fig = plot_bleu_by_length(
            length_results,
            save_path=graphics_dir / "bleu_by_length.png",
        )
    else:
        len_fig = None

    print(f"=== Bảng so sánh ({args.split}) ===")
    for row in csv_rows:
        params = row["trainable_params"]
        params_str = f"{params:,}" if isinstance(params, int) else str(params)
        print(
            f"- {row['model']:12s} | BLEU-4={row['BLEU-4']} | PPL={row['perplexity']} | "
            f"Params={params_str} | EpochTime={row['avg_epoch_time_s']}s | "
            f"Speed={row['sentences_per_sec']} sents/s"
        )
    print(f"\nĐã xuất CSV: {csv_path}")
    print(f"Đã xuất biểu đồ loss: {loss_fig}")
    print(f"Đã xuất biểu đồ so sánh: {comp_fig}")
    if len_fig is not None:
        print(f"Đã xuất biểu đồ BLEU theo độ dài: {len_fig}")


if __name__ == "__main__":
    main()
