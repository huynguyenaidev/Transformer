"""Vòng lặp huấn luyện và đánh giá validation dùng chung cho cả 3 mô hình seq2seq."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_perplexity
from src.training.early_stopping import EarlyStopping
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logger import ExperimentLogger


class Trainer:
    """Quản lý vòng lặp train/val dùng chung cho LSTM, LSTM + Attention và Transformer.

    Giả định mọi mô hình đều nhận đầu vào ``model(src, tgt_in)`` với:
        - ``src``: shape ``(batch_size, src_len)``
        - ``tgt_in``: shape ``(batch_size, tgt_len - 1)`` (đã bỏ token cuối)
    và trả về ``logits`` có shape ``(batch_size, tgt_len - 1, tgt_vocab_size)``.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device | str = "cuda",
        pad_idx: int = 0,
        output_dir: str | Path = "outputs/run",
        scheduler: Any | None = None,
        step_scheduler_per_batch: bool = False,
        early_stopping: EarlyStopping | None = None,
        logger: ExperimentLogger | None = None,
        label_smoothing: float = 0.0,
        grad_clip: float = 1.0,
        accum_steps: int = 1,
        use_amp: bool = True,
        amp_dtype: str = "bfloat16",
    ) -> None:
        """Khởi tạo Trainer.

        Args:
            model: Mô hình seq2seq PyTorch cần huấn luyện.
            optimizer: Optimizer dùng để cập nhật trọng số.
            device: Thiết bị huấn luyện (``"cuda"`` hoặc ``"cpu"``).
            pad_idx: Index của special token ``<PAD>`` bị bỏ qua khi tính loss.
            output_dir: Thư mục lưu checkpoint ``best.pt`` và ``last.pt``.
            scheduler: Learning rate scheduler tùy chọn.
            step_scheduler_per_batch: Nếu ``True``, gọi ``scheduler.step()`` sau mỗi
                optimizer step (dùng cho ``NoamScheduler``).
            early_stopping: Đối tượng ``EarlyStopping`` tùy chọn.
            logger: Đối tượng ``ExperimentLogger`` tùy chọn.
            label_smoothing: Hệ số label smoothing cho ``CrossEntropyLoss``.
            grad_clip: Ngưỡng clip gradient norm (đặt ``<= 0`` để tắt).
            accum_steps: Số batch tích lũy gradient trước mỗi optimizer step.
            use_amp: Có bật Automatic Mixed Precision khi chạy trên CUDA hay không.
            amp_dtype: Kiểu dữ liệu AMP (``"bfloat16"`` hoặc ``"float16"``).

        Raises:
            ValueError: Nếu ``accum_steps < 1`` hoặc ``amp_dtype`` không hợp lệ.
        """
        if accum_steps < 1:
            raise ValueError(f"accum_steps phải >= 1, nhận được {accum_steps}.")
        if amp_dtype not in ("bfloat16", "float16"):
            raise ValueError(
                f"amp_dtype không hợp lệ: '{amp_dtype}'. Chọn 'bfloat16' hoặc 'float16'."
            )

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.pad_idx = pad_idx
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_ckpt_path = self.output_dir / "best.pt"
        self.last_ckpt_path = self.output_dir / "last.pt"

        self.scheduler = scheduler
        self.step_scheduler_per_batch = step_scheduler_per_batch
        self.early_stopping = early_stopping
        self.logger = logger
        self.grad_clip = grad_clip
        self.accum_steps = accum_steps

        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.use_amp and self.amp_dtype == torch.float16),
        )
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=label_smoothing,
        )
        # Dùng label_smoothing=0.0 khi validate để khớp với Evaluator.evaluate_loss_and_acc
        self.val_criterion = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=0.0,
        )

    def _compute_loss(
        self,
        src: Tensor,
        tgt: Tensor,
        criterion: nn.Module | None = None,
    ) -> Tensor:
        """Tính Cross-Entropy loss cho một batch cặp câu song song.

        Args:
            src: Tensor chỉ số token nguồn, shape ``(batch_size, src_len)``.
            tgt: Tensor chỉ số token đích (gồm ``<SOS>`` và ``<EOS>``),
                shape ``(batch_size, tgt_len)``.
            criterion: Hàm loss tùy chọn. Mặc định dùng ``self.criterion``.

        Returns:
            Scalar loss tensor.
        """
        loss_fn = criterion if criterion is not None else self.criterion
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            logits: Tensor = self.model(src, tgt_in)
            vocab_size = logits.shape[-1]
            loss = loss_fn(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))
        return loss

    def _optimizer_step(self) -> None:
        """Thực hiện cập nhật scheduler (nếu per-batch), unscale, clip và optimizer step."""
        # Cập nhật lr trước khi step để tránh optimizer dùng lr khởi tạo (ví dụ: 1.0 với Noam)
        if self.scheduler is not None and self.step_scheduler_per_batch:
            self.scheduler.step()

        if self.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

    def train_epoch(self, train_loader: DataLoader[tuple[Tensor, Tensor]]) -> float:
        """Huấn luyện mô hình qua một epoch trên tập train.

        Args:
            train_loader: DataLoader sinh các batch ``(src, tgt)`` có shape lần lượt
                ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.

        Returns:
            Giá trị train loss trung bình của epoch.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_tokens = 0
        num_batches = len(train_loader)
        if num_batches == 0:
            return 0.0

        for batch_idx, (src, tgt) in enumerate(train_loader, start=1):
            src = src.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)

            loss = self._compute_loss(src, tgt)
            valid_tokens = int((tgt[:, 1:] != self.pad_idx).sum().item())
            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens

            # Chuẩn hóa loss theo số batch thực tế trong cửa sổ accumulation cuối
            remainder = num_batches % self.accum_steps
            is_last_window = remainder != 0 and batch_idx > (num_batches - remainder)
            divisor = remainder if is_last_window else self.accum_steps

            self.scaler.scale(loss / divisor).backward()

            if batch_idx % self.accum_steps == 0 or batch_idx == num_batches:
                self._optimizer_step()

        return (total_loss / total_tokens) if total_tokens > 0 else 0.0

    @torch.no_grad()
    def validate(self, val_loader: DataLoader[tuple[Tensor, Tensor]]) -> float:
        """Đánh giá loss trung bình trên tập validation.

        Args:
            val_loader: DataLoader sinh các batch ``(src, tgt)`` có shape lần lượt
                ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.

        Returns:
            Giá trị validation loss trung bình.
        """
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        num_batches = len(val_loader)
        if num_batches == 0:
            return 0.0

        for src, tgt in val_loader:
            src = src.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)
            loss = self._compute_loss(src, tgt, criterion=self.val_criterion)
            valid_tokens = int((tgt[:, 1:] != self.pad_idx).sum().item())
            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens

        return (total_loss / total_tokens) if total_tokens > 0 else 0.0

    def _current_lr(self) -> float:
        """Lấy learning rate hiện tại của param group đầu tiên.

        Returns:
            Giá trị learning rate hiện tại.
        """
        return float(self.optimizer.param_groups[0]["lr"])

    def fit(
        self,
        train_loader: DataLoader[tuple[Tensor, Tensor]],
        val_loader: DataLoader[tuple[Tensor, Tensor]],
        epochs: int,
        verbose: bool = True,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Chạy toàn bộ quá trình huấn luyện qua ``epochs`` epochs.

        Args:
            train_loader: DataLoader tập huấn luyện, sinh các batch ``(src, tgt)`` có
                shape lần lượt ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.
            val_loader: DataLoader tập validation, sinh các batch ``(src, tgt)`` có
                shape lần lượt ``(batch_size, src_len)`` và ``(batch_size, tgt_len)``.
            epochs: Số lượng epoch tối đa.
            verbose: Có in log tiến độ sau mỗi epoch ra terminal hay không.
            resume_from: Đường dẫn checkpoint (ví dụ: ``last.pt``) để tiếp tục
                huấn luyện. Nếu ``None`` sẽ huấn luyện từ đầu.

        Returns:
            Dictionary tổng hợp kết quả (``best_epoch``, ``best_val_loss``,
            ``epochs_trained``, ``total_time_s``, ``trainable_params``, ``peak_vram_mb``).
        """
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        best_val_loss = float("inf")
        best_epoch = 0
        start_epoch = 1
        epochs_trained = 0

        if resume_from is not None:
            payload = load_checkpoint(
                resume_from,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=self.device,
            )
            start_epoch = int(payload.get("epoch", 0)) + 1
            epochs_trained = start_epoch - 1
            if payload.get("best_metric") is not None:
                best_val_loss = float(payload["best_metric"])
            extra = payload.get("extra") or {}
            if "best_epoch" in extra:
                best_epoch = int(extra["best_epoch"])
            if self.early_stopping is not None and "early_stopping_state" in extra:
                self.early_stopping.load_state_dict(extra["early_stopping_state"])
            if verbose:
                print(
                    f"Tiếp tục huấn luyện từ checkpoint '{resume_from}' "
                    f"(epoch tiếp theo={start_epoch}, best_val_loss={best_val_loss:.4f})."
                )

        start_time = time.perf_counter()

        for epoch in range(start_epoch, epochs + 1):
            ep_start = time.perf_counter()
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            ep_time = time.perf_counter() - ep_start
            epochs_trained = epoch

            if self.scheduler is not None and not self.step_scheduler_per_batch:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_epoch = epoch

            should_stop = (
                self.early_stopping.step(val_loss)
                if self.early_stopping is not None
                else False
            )

            ckpt_extra: dict[str, Any] = {"best_epoch": best_epoch}
            if self.early_stopping is not None:
                ckpt_extra["early_stopping_state"] = self.early_stopping.state_dict()

            if is_best:
                save_checkpoint(
                    self.best_ckpt_path,
                    self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    best_metric=best_val_loss,
                    extra=ckpt_extra,
                )

            save_checkpoint(
                self.last_ckpt_path,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                best_metric=best_val_loss,
                extra=ckpt_extra,
            )

            lr = self._current_lr()
            metrics: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_ppl": round(compute_perplexity(train_loss), 4),
                "val_ppl": round(compute_perplexity(val_loss), 4),
                "lr": lr,
                "epoch_time_s": round(ep_time, 3),
                "best_val_loss": round(best_val_loss, 6),
            }
            if self.logger is not None:
                self.logger.log_metrics(metrics, step=epoch)

            if verbose:
                mark = " *" if is_best else ""
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"lr={lr:.2e} | time={ep_time:.1f}s{mark}"
                )

            if should_stop:
                if verbose:
                    print(
                        f"Early stopping tại epoch {epoch} "
                        f"(best epoch={best_epoch}, best_val_loss={best_val_loss:.4f})."
                    )
                break

        total_time = time.perf_counter() - start_time
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2)
            if self.device.type == "cuda"
            else 0.0
        )

        summary: dict[str, Any] = {
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "epochs_trained": epochs_trained,
            "total_time_s": round(total_time, 2),
            "avg_epoch_time_s": round(total_time / max(epochs_trained, 1), 2),
            "trainable_params": trainable_params,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "best_checkpoint": str(self.best_ckpt_path),
        }
        if self.logger is not None:
            self.logger.save_summary(summary)

        return summary
