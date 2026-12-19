"""Tiền xử lý dữ liệu cho bài toán dịch máy song song Multi30k.

Bao gồm các bước: làm sạch văn bản (text cleaning), lọc cặp câu bất thường
và chuẩn bị toàn bộ pipeline từ ``data/raw/`` sang ``data/processed/`` không gây
data leakage.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from src.data.dataset import read_parallel_sentences
from src.data.vocab import (
    Tokenizer,
    Vocabulary,
    build_translation_vocabs,
    tokenize_text,
)

_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class PreparedMulti30kData:
    """Chứa dữ liệu song song đã làm sạch và cặp vocabulary cho Multi30k.

    Attributes:
        train_src: Danh sách câu source của tập train.
        train_tgt: Danh sách câu target của tập train.
        val_src: Danh sách câu source của tập validation.
        val_tgt: Danh sách câu target của tập validation.
        test_src: Danh sách câu source của tập test.
        test_tgt: Danh sách câu target của tập test.
        src_vocab: Vocabulary của ngôn ngữ nguồn (xây dựng chỉ từ tập train).
        tgt_vocab: Vocabulary của ngôn ngữ đích (xây dựng chỉ từ tập train).
    """

    train_src: list[str]
    train_tgt: list[str]
    val_src: list[str]
    val_tgt: list[str]
    test_src: list[str]
    test_tgt: list[str]
    src_vocab: Vocabulary
    tgt_vocab: Vocabulary


def clean_sentence(text: str, lowercase: bool = True) -> str:
    """Làm sạch một câu văn bản thô.

    Thực hiện chuẩn hóa Unicode về dạng ``NFC`` (đảm bảo các ký tự tiếng Đức như
    ``ä``, ``ö``, ``ü``, ``ß`` đồng nhất), gộp nhiều khoảng trắng liên tiếp thành
    một khoảng trắng duy nhất và tùy chọn chuyển về chữ thường (lowercase).

    Args:
        text: Câu văn bản đầu vào.
        lowercase: Có chuyển văn bản sang chữ thường hay không.

    Returns:
        Câu văn bản đã được làm sạch.
    """
    normalized = unicodedata.normalize("NFC", text)
    collapsed = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return collapsed.lower() if lowercase else collapsed


def clean_parallel_corpus(
    src_sentences: Sequence[str],
    tgt_sentences: Sequence[str],
    src_lowercase: bool = True,
    tgt_lowercase: bool = False,
    min_len: int = 1,
    max_len: int | None = None,
    src_tokenizer: Tokenizer | None = None,
    tgt_tokenizer: Tokenizer | None = None,
) -> tuple[list[str], list[str]]:
    """Làm sạch và lọc các cặp câu song song không hợp lệ.

    Args:
        src_sentences: Danh sách câu ngôn ngữ nguồn (source).
        tgt_sentences: Danh sách câu ngôn ngữ đích (target).
        src_lowercase: Có chuyển văn bản nguồn sang chữ thường hay không.
        tgt_lowercase: Có chuyển văn bản đích sang chữ thường hay không
            (mặc định ``False`` để giữ quy tắc viết hoa danh từ tiếng Đức).
        min_len: Số token tối thiểu cho mỗi phía của cặp câu (phải ``>= 1``).
        max_len: Số token tối đa cho mỗi phía của cặp câu. Nếu ``None`` thì
            không giới hạn độ dài tối đa.
        src_tokenizer: Hàm tách token dùng để đếm độ dài câu nguồn. Mặc định
            dùng ``tokenize_text`` với cờ ``src_lowercase``.
        tgt_tokenizer: Hàm tách token dùng để đếm độ dài câu đích. Mặc định
            dùng ``tokenize_text`` với cờ ``tgt_lowercase``.

    Returns:
        Bộ ``(cleaned_src, cleaned_tgt)`` gồm hai danh sách câu đã làm sạch và
        giữ nguyên sự căn chỉnh song song.

    Raises:
        ValueError: Nếu ``src_sentences`` và ``tgt_sentences`` khác độ dài,
            hoặc ``min_len < 1``, hoặc ``max_len < min_len``.
    """
    if len(src_sentences) != len(tgt_sentences):
        raise ValueError(
            "Số lượng câu source và target phải bằng nhau: "
            f"{len(src_sentences)} != {len(tgt_sentences)}"
        )
    if min_len < 1:
        raise ValueError("min_len phải >= 1.")
    if max_len is not None and max_len < min_len:
        raise ValueError("max_len phải >= min_len.")

    src_tok_fn: Tokenizer = src_tokenizer or partial(tokenize_text, lowercase=src_lowercase)
    tgt_tok_fn: Tokenizer = tgt_tokenizer or partial(tokenize_text, lowercase=tgt_lowercase)
    cleaned_src: list[str] = []
    cleaned_tgt: list[str] = []

    for src, tgt in zip(src_sentences, tgt_sentences, strict=True):
        src_clean = clean_sentence(src, lowercase=src_lowercase)
        tgt_clean = clean_sentence(tgt, lowercase=tgt_lowercase)

        src_len = len(src_tok_fn(src_clean))
        tgt_len = len(tgt_tok_fn(tgt_clean))

        if src_len < min_len or tgt_len < min_len:
            continue
        if max_len is not None and (src_len > max_len or tgt_len > max_len):
            continue

        cleaned_src.append(src_clean)
        cleaned_tgt.append(tgt_clean)

    return cleaned_src, cleaned_tgt


def prepare_multi30k_data(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    src_lang: str = "en",
    tgt_lang: str = "de",
    min_freq: int = 2,
    max_src_vocab_size: int | None = None,
    max_tgt_vocab_size: int | None = None,
    max_train_len: int | None = None,
    src_lowercase: bool = True,
    tgt_lowercase: bool = False,
    save_vocabs: bool = True,
    overwrite_vocabs: bool = False,
) -> PreparedMulti30kData:
    """Nạp, làm sạch dữ liệu Multi30k và xây dựng (hoặc nạp lại) vocabulary.

    Chỉ lọc độ dài câu trên tập train; tập validation và test chỉ được làm sạch
    văn bản để giữ nguyên benchmark đánh giá chuẩn. Vocabulary được xây dựng duy
    nhất từ tập train để tránh data leakage.

    Args:
        raw_dir: Thư mục chứa dữ liệu gốc Multi30k (``train``, ``val``,
            ``test_2016_flickr``).
        processed_dir: Thư mục lưu ``src_vocab.json`` và ``tgt_vocab.json``.
        src_lang: Mã ngôn ngữ nguồn (mặc định ``"en"``).
        tgt_lang: Mã ngôn ngữ đích (mặc định ``"de"``).
        min_freq: Ngưỡng tần suất tối thiểu để giữ token trong vocabulary.
        max_src_vocab_size: Kích thước tối đa của source vocabulary.
        max_tgt_vocab_size: Kích thước tối đa của target vocabulary.
        max_train_len: Số token tối đa cho mỗi câu ở tập train (``None`` nếu không lọc).
        src_lowercase: Có chuyển văn bản nguồn sang chữ thường hay không.
        tgt_lowercase: Có chuyển văn bản đích sang chữ thường hay không
            (mặc định ``False`` để giữ quy tắc viết hoa danh từ tiếng Đức).
        save_vocabs: Có lưu vocabulary xuống ``processed_dir`` sau khi build hay không.
        overwrite_vocabs: Có ghi đè vocabulary đã lưu trong ``processed_dir`` hay không.

    Returns:
        Thực thể ``PreparedMulti30kData`` sẵn sàng đưa vào ``TranslationDataset``.
    """
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    src_tokenizer = partial(tokenize_text, lowercase=src_lowercase)
    tgt_tokenizer = partial(tokenize_text, lowercase=tgt_lowercase)

    train_src_raw, train_tgt_raw = read_parallel_sentences(
        raw_path / f"train.{src_lang}",
        raw_path / f"train.{tgt_lang}",
    )
    val_src_raw, val_tgt_raw = read_parallel_sentences(
        raw_path / f"val.{src_lang}",
        raw_path / f"val.{tgt_lang}",
    )
    test_src_raw, test_tgt_raw = read_parallel_sentences(
        raw_path / f"test_2016_flickr.{src_lang}",
        raw_path / f"test_2016_flickr.{tgt_lang}",
    )

    train_src, train_tgt = clean_parallel_corpus(
        train_src_raw,
        train_tgt_raw,
        src_lowercase=src_lowercase,
        tgt_lowercase=tgt_lowercase,
        min_len=1,
        max_len=max_train_len,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
    )
    val_src = [clean_sentence(s, lowercase=src_lowercase) for s in val_src_raw]
    val_tgt = [clean_sentence(s, lowercase=tgt_lowercase) for s in val_tgt_raw]
    test_src = [clean_sentence(s, lowercase=src_lowercase) for s in test_src_raw]
    test_tgt = [clean_sentence(s, lowercase=tgt_lowercase) for s in test_tgt_raw]

    src_vocab_path = processed_path / "src_vocab.json"
    tgt_vocab_path = processed_path / "tgt_vocab.json"

    if not overwrite_vocabs and src_vocab_path.is_file() and tgt_vocab_path.is_file():
        src_vocab = Vocabulary.load(src_vocab_path)
        tgt_vocab = Vocabulary.load(tgt_vocab_path)
    else:
        src_vocab, tgt_vocab = build_translation_vocabs(
            train_src,
            train_tgt,
            src_tokenizer=src_tokenizer,
            tgt_tokenizer=tgt_tokenizer,
            min_freq=min_freq,
            max_src_size=max_src_vocab_size,
            max_tgt_size=max_tgt_vocab_size,
        )
        if save_vocabs:
            src_vocab.save(src_vocab_path)
            tgt_vocab.save(tgt_vocab_path)

    return PreparedMulti30kData(
        train_src=train_src,
        train_tgt=train_tgt,
        val_src=val_src,
        val_tgt=val_tgt,
        test_src=test_src,
        test_tgt=test_tgt,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
    )
