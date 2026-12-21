"""PyTorch Dataset và DataLoader cho bài toán dịch máy song song Multi30k."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

Tokenizer = Callable[[str], list[str]]
VocabLike = Mapping[str, int]


def _default_tokenize(text: str) -> list[str]:
    """Tách câu thành danh sách token cơ bản theo khoảng trắng.

    Args:
        text: Câu văn bản đầu vào.

    Returns:
        Danh sách token đã được chuyển sang chữ thường (lowercase).
    """
    return text.strip().lower().split()


def read_parallel_sentences(
    src_path: str | Path,
    tgt_path: str | Path,
) -> tuple[list[str], list[str]]:
    """Đọc cặp file văn bản song song theo từng dòng (encoding UTF-8).

    Args:
        src_path: Đường dẫn tới file ngôn ngữ nguồn (source).
        tgt_path: Đường dẫn tới file ngôn ngữ đích (target).

    Returns:
        Bộ ``(src_sentences, tgt_sentences)`` gồm hai danh sách câu cùng độ dài.

    Raises:
        FileNotFoundError: Nếu một trong hai file không tồn tại.
        ValueError: Nếu số dòng giữa file source và target không khớp nhau.
    """
    src_file = Path(src_path)
    tgt_file = Path(tgt_path)

    if not src_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file source: {src_file}")
    if not tgt_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file target: {tgt_file}")

    src_sentences = src_file.read_text(encoding="utf-8").splitlines()
    tgt_sentences = tgt_file.read_text(encoding="utf-8").splitlines()

    if len(src_sentences) != len(tgt_sentences):
        raise ValueError(
            "Số dòng không khớp giữa source và target: "
            f"{len(src_sentences)} != {len(tgt_sentences)}"
        )

    return src_sentences, tgt_sentences


class TranslationDataset(Dataset[tuple[Tensor, Tensor]]):
    """Dataset cho bài toán sequence-to-sequence translation (Multi30k).

    Mỗi phần tử trả về là một cặp tensor chỉ số token đã được thêm special tokens
    ``<SOS>`` ở đầu và ``<EOS>`` ở cuối, sẵn sàng cho LSTM, LSTM + Attention
    và Transformer.
    """

    def __init__(
        self,
        src_sentences: Sequence[str],
        tgt_sentences: Sequence[str],
        src_vocab: VocabLike,
        tgt_vocab: VocabLike,
        src_tokenizer: Tokenizer | None = None,
        tgt_tokenizer: Tokenizer | None = None,
        sos_idx: int = 1,
        eos_idx: int = 2,
        unk_idx: int = 3,
        max_len: int | None = None,
    ) -> None:
        """Khởi tạo TranslationDataset.

        Args:
            src_sentences: Danh sách câu ngôn ngữ nguồn (source).
            tgt_sentences: Danh sách câu ngôn ngữ đích (target).
            src_vocab: Từ điển ánh xạ token sang index cho ngôn ngữ nguồn.
            tgt_vocab: Từ điển ánh xạ token sang index cho ngôn ngữ đích.
            src_tokenizer: Hàm tokenize cho source. Mặc định dùng whitespace tokenizer.
            tgt_tokenizer: Hàm tokenize cho target. Mặc định dùng whitespace tokenizer.
            sos_idx: Index của special token ``<SOS>``.
            eos_idx: Index của special token ``<EOS>``.
            unk_idx: Index của special token ``<UNK>``.
            max_len: Độ dài tối đa của câu (bao gồm ``<SOS>`` và ``<EOS>``).
                Nếu ``None`` thì giữ nguyên độ dài.

        Raises:
            ValueError: Nếu ``src_sentences`` và ``tgt_sentences`` khác độ dài,
                hoặc ``max_len`` nhỏ hơn 2.
        """
        if len(src_sentences) != len(tgt_sentences):
            raise ValueError(
                "Số lượng câu source và target phải bằng nhau: "
                f"{len(src_sentences)} != {len(tgt_sentences)}"
            )
        if max_len is not None and max_len < 2:
            raise ValueError("max_len phải >= 2 để đủ chỗ cho <SOS> và <EOS>.")

        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.src_tokenizer: Tokenizer = src_tokenizer or _default_tokenize
        self.tgt_tokenizer: Tokenizer = tgt_tokenizer or _default_tokenize
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.unk_idx = unk_idx
        self.max_len = max_len

    def _encode(
        self,
        sentence: str,
        tokenizer: Tokenizer,
        vocab: VocabLike,
    ) -> Tensor:
        """Chuyển một câu văn bản thành tensor index có ``<SOS>`` và ``<EOS>``.

        Args:
            sentence: Câu văn bản cần mã hóa.
            tokenizer: Hàm tách token.
            vocab: Từ điển ánh xạ token sang index.

        Returns:
            Tensor kiểu ``torch.long`` có shape ``(seq_len,)``.
        """
        tokens = tokenizer(sentence)
        if self.max_len is not None:
            tokens = tokens[: self.max_len - 2]

        token_ids = [self.sos_idx]
        token_ids.extend(vocab.get(token, self.unk_idx) for token in tokens)
        token_ids.append(self.eos_idx)

        return torch.tensor(token_ids, dtype=torch.long)

    def __len__(self) -> int:
        """Trả về tổng số cặp câu trong dataset.

        Returns:
            Số lượng mẫu dữ liệu.
        """
        return len(self.src_sentences)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Lấy một cặp tensor ``(src_tensor, tgt_tensor)`` tại vị trí ``index``.

        Args:
            index: Chỉ số mẫu cần truy xuất.

        Returns:
            Bộ ``(src_tensor, tgt_tensor)`` trong đó:
                - ``src_tensor``: Tensor kiểu ``torch.long``, shape ``(src_len,)``.
                - ``tgt_tensor``: Tensor kiểu ``torch.long``, shape ``(tgt_len,)``.
        """
        src_tensor = self._encode(
            self.src_sentences[index],
            self.src_tokenizer,
            self.src_vocab,
        )
        tgt_tensor = self._encode(
            self.tgt_sentences[index],
            self.tgt_tokenizer,
            self.tgt_vocab,
        )
        return src_tensor, tgt_tensor


def collate_translation_batch(
    batch: Sequence[tuple[Tensor, Tensor]],
    pad_idx: int = 0,
) -> tuple[Tensor, Tensor]:
    """Gom và padding một batch các cặp câu có độ dài khác nhau.

    Args:
        batch: Danh sách ``batch_size`` phần tử, mỗi phần tử là một cặp
            ``(src_tensor, tgt_tensor)`` với shape lần lượt là
            ``(src_len_i,)`` và ``(tgt_len_i,)``.
        pad_idx: Index của special token ``<PAD>`` dùng để đệm.

    Returns:
        Bộ ``(src_batch, tgt_batch)`` kiểu ``torch.long`` với:
            - ``src_batch``: shape ``(batch_size, max_src_len)``.
            - ``tgt_batch``: shape ``(batch_size, max_tgt_len)``.
    """
    src_list, tgt_list = zip(*batch, strict=True)
    src_batch = pad_sequence(src_list, batch_first=True, padding_value=pad_idx)
    tgt_batch = pad_sequence(tgt_list, batch_first=True, padding_value=pad_idx)
    return src_batch, tgt_batch


def create_translation_dataloader(
    dataset: TranslationDataset,
    batch_size: int = 64,
    shuffle: bool = False,
    pad_idx: int = 0,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Khởi tạo DataLoader dùng chung cho cả 3 mô hình seq2seq.

    Tự động bật ``pin_memory`` khi có CUDA (nếu ``pin_memory=None``) và tự động
    tắt khi chạy trên CPU để tránh warning không cần thiết.

    Args:
        dataset: Thực thể ``TranslationDataset`` đầu vào.
        batch_size: Kích thước mỗi mini-batch.
        shuffle: Có xáo trộn dữ liệu mỗi epoch hay không (nên bật cho train).
        pad_idx: Index của special token ``<PAD>`` dùng trong ``collate_fn``.
        num_workers: Số tiến trình con nạp dữ liệu song song.
        pin_memory: Có ghim bộ nhớ để tăng tốc copy sang GPU hay không.
            Nếu ``None``, tự động bật khi ``torch.cuda.is_available()``; nếu ``True``
            nhưng không có CUDA sẽ tự động chuyển về ``False``.
        persistent_workers: Có giữ các worker sống xuyên suốt các epoch hay không.
            Chỉ áp dụng khi ``num_workers > 0`` (mặc định ``True`` khi ``num_workers > 0``).

    Returns:
        ``DataLoader`` sinh ra các batch ``(src_batch, tgt_batch)`` có shape
        lần lượt là ``(batch_size, max_src_len)`` và ``(batch_size, max_tgt_len)``.
    """
    cuda_available = torch.cuda.is_available()
    effective_pin_memory = cuda_available if pin_memory is None else (pin_memory and cuda_available)
    effective_persistent = (
        (num_workers > 0)
        if persistent_workers is None
        else (persistent_workers and num_workers > 0)
    )

    collate_fn = partial(collate_translation_batch, pad_idx=pad_idx)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=effective_persistent,
        collate_fn=collate_fn,
    )
