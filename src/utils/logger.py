"""Tiện ích ghi log thí nghiệm ra CSV, JSON và tùy chọn TensorBoard."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """Quản lý việc ghi log chỉ số huấn luyện ra CSV, JSON và TensorBoard.

    Nếu gói ``tensorboard`` chưa được cài đặt và ``use_tensorboard=True``,
    logger sẽ tự động bỏ qua phần TensorBoard nhưng vẫn ghi đầy đủ CSV và JSON.
    """

    def __init__(
        self,
        output_dir: str | Path,
        csv_filename: str = "metrics.csv",
        json_filename: str = "history.json",
        use_tensorboard: bool = False,
    ) -> None:
        """Khởi tạo ExperimentLogger.

        Args:
            output_dir: Thư mục lưu các file log của một run (ví dụ: ``outputs/transformer``).
            csv_filename: Tên file CSV lưu metrics theo từng epoch.
            json_filename: Tên file JSON lưu toàn bộ lịch sử huấn luyện.
            use_tensorboard: Có bật ghi log cho TensorBoard hay không.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.output_dir / csv_filename
        self.json_path = self.output_dir / json_filename
        self.history: list[dict[str, Any]] = []
        self._fieldnames: list[str] | None = None

        self._tb_writer: Any = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
            except ImportError:
                self._tb_writer = None

    def log_config(self, config: dict[str, Any], filename: str = "config.json") -> Path:
        """Lưu cấu hình hyperparameters của thí nghiệm dưới dạng JSON.

        Args:
            config: Dictionary chứa cấu hình của thí nghiệm.
            filename: Tên file JSON đầu ra trong ``output_dir``.

        Returns:
            Đường dẫn file JSON đã lưu.
        """
        config_path = self.output_dir / filename
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return config_path

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Ghi nhận một bản ghi metrics (thường là cuối mỗi epoch).

        Args:
            metrics: Dictionary ánh xạ tên metric sang giá trị số hoặc chuỗi.
            step: Chỉ số bước/epoch dùng cho TensorBoard (mặc định dùng ``metrics["epoch"]``
                hoặc độ dài lịch sử hiện tại).
        """
        record = dict(metrics)
        self.history.append(record)

        # Cập nhật header CSV nếu lần đầu ghi hoặc có khóa mới xuất hiện
        if self._fieldnames is None:
            self._fieldnames = list(record.keys())
            self._rewrite_csv()
        else:
            new_keys = [k for k in record if k not in self._fieldnames]
            if new_keys:
                self._fieldnames.extend(new_keys)
                self._rewrite_csv()
            else:
                with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                    writer.writerow(record)

        self.json_path.write_text(
            json.dumps(self.history, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        if self._tb_writer is not None:
            tb_step = step if step is not None else int(record.get("epoch", len(self.history)))
            for key, value in record.items():
                if key == "epoch":
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self._tb_writer.add_scalar(key, value, tb_step)

    def _rewrite_csv(self) -> None:
        """Ghi lại toàn bộ file CSV khi khởi tạo hoặc khi tập cột thay đổi."""
        if self._fieldnames is None:
            return
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def save_summary(self, summary: dict[str, Any], filename: str = "summary.json") -> Path:
        """Lưu kết quả tổng hợp cuối run (best epoch, params, test BLEU...).

        Args:
            summary: Dictionary chứa các thông số tổng hợp.
            filename: Tên file JSON đầu ra trong ``output_dir``.

        Returns:
            Đường dẫn file summary JSON đã lưu.
        """
        summary_path = self.output_dir / filename
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return summary_path

    def close(self) -> None:
        """Đóng TensorBoard writer nếu đang mở."""
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None
