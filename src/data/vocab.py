"""Tokenizer và Vocabulary cho bài toán dịch máy song song Multi30k."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

Tokenizer = Callable[[str], list[str]]


def tokenize_text(text: str, lowercase: bool = True) -> list[str]:
    """Tách câu thành danh sách token (từ và dấu câu) hỗ trợ Unicode.

    Phù hợp cho cả tiếng Anh và tiếng Đức (giữ nguyên các ký tự như ``ä``,
    ``ö``, ``ü``, ``ß``) mà không cần tải model ngoài như spaCy.

    Args:
        text: Câu văn bản đầu vào.
        lowercase: Có chuyển văn bản sang chữ thường (lowercase) trước khi tách hay không.

    Returns:
        Danh sách token đã được tách.
    """
    normalized = text.strip().lower() if lowercase else text.strip()
    return _TOKEN_PATTERN.findall(normalized)


class Vocabulary(Mapping[str, int]):
    """Từ điển ánh xạ hai chiều giữa token (``str``) và index (``int``).

    Cài đặt interface ``Mapping[str, int]`` để tương thích trực tiếp với tham số
    ``src_vocab`` và ``tgt_vocab`` trong ``TranslationDataset``.
    """

    def __init__(self, idx_to_token: Sequence[str] | None = None) -> None:
        """Khởi tạo Vocabulary.

        Args:
            idx_to_token: Danh sách token theo đúng thứ tự index. Nếu ``None``,
                chỉ khởi tạo với 4 special tokens mặc định:
                ``<PAD>=0``, ``<SOS>=1``, ``<EOS>=2``, ``<UNK>=3``.

        Raises:
            ValueError: Nếu ``idx_to_token`` thiếu special tokens mặc định
                hoặc chứa token bị trùng lặp.
        """
        tokens = list(SPECIAL_TOKENS) if idx_to_token is None else list(idx_to_token)

        missing = [token for token in SPECIAL_TOKENS if token not in tokens]
        if missing:
            raise ValueError(f"Vocabulary thiếu special tokens bắt buộc: {missing}")
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary không được chứa token trùng lặp.")

        self.idx_to_token: list[str] = tokens
        self.token_to_idx: dict[str, int] = {
            token: idx for idx, token in enumerate(self.idx_to_token)
        }

        self.pad_idx: int = self.token_to_idx[PAD_TOKEN]
        self.sos_idx: int = self.token_to_idx[SOS_TOKEN]
        self.eos_idx: int = self.token_to_idx[EOS_TOKEN]
        self.unk_idx: int = self.token_to_idx[UNK_TOKEN]

    @classmethod
    def build(
        cls,
        sentences: Sequence[str],
        tokenizer: Tokenizer | None = None,
        min_freq: int = 2,
        max_size: int | None = None,
    ) -> Vocabulary:
        """Xây dựng Vocabulary từ tập câu huấn luyện (training corpus).

        Các token có tần suất ``>= min_freq`` sẽ được giữ lại và sắp xếp giảm dần
        theo tần suất (nếu bằng nhau thì sắp xếp theo thứ tự bảng chữ cái).

        Args:
            sentences: Danh sách câu văn bản dùng để thống kê tần suất.
            tokenizer: Hàm tách token. Mặc định sử dụng ``tokenize_text``.
            min_freq: Ngưỡng tần suất tối thiểu để giữ lại token.
            max_size: Kích thước tối đa của vocabulary (bao gồm special tokens).
                Nếu ``None`` thì không giới hạn.

        Returns:
            Thực thể ``Vocabulary`` đã được xây dựng.

        Raises:
            ValueError: Nếu ``min_freq < 1`` hoặc ``max_size < len(SPECIAL_TOKENS)``.
        """
        if min_freq < 1:
            raise ValueError("min_freq phải >= 1.")
        if max_size is not None and max_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"max_size phải >= {len(SPECIAL_TOKENS)} để chứa đủ special tokens."
            )

        tokenize_fn: Tokenizer = tokenizer or tokenize_text
        counter: Counter[str] = Counter()
        for sentence in sentences:
            counter.update(tokenize_fn(sentence))

        # Loại bỏ special tokens nếu tình cờ xuất hiện trong dữ liệu thô
        for special in SPECIAL_TOKENS:
            counter.pop(special, None)

        candidates = [
            (token, freq) for token, freq in counter.items() if freq >= min_freq
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))

        idx_to_token = list(SPECIAL_TOKENS)
        if max_size is not None:
            limit = max_size - len(SPECIAL_TOKENS)
            candidates = candidates[:limit]

        idx_to_token.extend(token for token, _ in candidates)
        return cls(idx_to_token)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        """Chuyển danh sách token thành danh sách index.

        Args:
            tokens: Danh sách token đầu vào.

        Returns:
            Danh sách index tương ứng; token ngoài vocabulary sẽ ánh xạ sang ``unk_idx``.
        """
        return [self.token_to_idx.get(token, self.unk_idx) for token in tokens]

    def decode(
        self,
        indices: Sequence[int],
        skip_special: bool = True,
        stop_at_eos: bool = True,
    ) -> list[str]:
        """Chuyển danh sách index thành danh sách token.

        Args:
            indices: Danh sách index đầu vào.
            skip_special: Có bỏ qua các special tokens (``<PAD>``, ``<SOS>``, ``<EOS>``)
                khi giải mã hay không.
            stop_at_eos: Có dừng lại ngay khi gặp token ``<EOS>`` hay không.

        Returns:
            Danh sách token đã giải mã.
        """
        tokens: list[str] = []
        skip_set = {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN}

        for idx in indices:
            if idx < 0 or idx >= len(self.idx_to_token):
                token = UNK_TOKEN
            else:
                token = self.idx_to_token[idx]

            if stop_at_eos and token == EOS_TOKEN:
                break
            if skip_special and token in skip_set:
                continue
            tokens.append(token)

        return tokens

    def save(self, path: str | Path) -> None:
        """Lưu vocabulary xuống file JSON (encoding UTF-8).

        Args:
            path: Đường dẫn file đầu ra (ví dụ: ``data/processed/src_vocab.json``).
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"idx_to_token": self.idx_to_token}
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        """Nạp vocabulary từ file JSON đã lưu.

        Args:
            path: Đường dẫn file vocabulary JSON.

        Returns:
            Thực thể ``Vocabulary`` được khôi phục.

        Raises:
            FileNotFoundError: Nếu file không tồn tại.
            ValueError: Nếu định dạng JSON không chứa khóa ``idx_to_token``.
        """
        vocab_path = Path(path)
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file vocabulary: {vocab_path}")

        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        if "idx_to_token" not in payload or not isinstance(payload["idx_to_token"], list):
            raise ValueError("File vocabulary JSON thiếu danh sách 'idx_to_token' hợp lệ.")

        return cls(payload["idx_to_token"])

    def __getitem__(self, token: str) -> int:
        """Lấy index của token; trả về ``unk_idx`` nếu không tồn tại.

        Args:
            token: Token cần tra cứu.

        Returns:
            Index tương ứng trong vocabulary.
        """
        return self.token_to_idx.get(token, self.unk_idx)

    def get(self, token: str, default: int | None = None) -> int:  # type: ignore[override]
        """Tra cứu index của token với giá trị mặc định.

        Args:
            token: Token cần tra cứu.
            default: Giá trị trả về nếu token không có trong vocabulary.
                Mặc định trả về ``self.unk_idx``.

        Returns:
            Index của token hoặc giá trị mặc định.
        """
        fallback = self.unk_idx if default is None else default
        return self.token_to_idx.get(token, fallback)

    def __contains__(self, token: object) -> bool:
        """Kiểm tra token có tồn tại trong vocabulary hay không.

        Args:
            token: Đối tượng cần kiểm tra.

        Returns:
            ``True`` nếu token nằm trong vocabulary, ngược lại ``False``.
        """
        return token in self.token_to_idx

    def __len__(self) -> int:
        """Trả về tổng số token trong vocabulary (bao gồm special tokens).

        Returns:
            Kích thước vocabulary.
        """
        return len(self.idx_to_token)

    def __iter__(self) -> Iterator[str]:
        """Duyệt qua toàn bộ token trong vocabulary theo thứ tự index.

        Returns:
            Iterator của các token.
        """
        return iter(self.idx_to_token)

    def __repr__(self) -> str:
        """Biểu diễn ngắn gọn của Vocabulary cho mục đích debug.

        Returns:
            Chuỗi mô tả kích thước vocabulary.
        """
        return f"Vocabulary(size={len(self)})"


def build_translation_vocabs(
    src_sentences: Sequence[str],
    tgt_sentences: Sequence[str],
    src_tokenizer: Tokenizer | None = None,
    tgt_tokenizer: Tokenizer | None = None,
    min_freq: int = 2,
    max_src_size: int | None = None,
    max_tgt_size: int | None = None,
) -> tuple[Vocabulary, Vocabulary]:
    """Xây dựng đồng thời cặp vocabulary cho ngôn ngữ nguồn và đích.

    Args:
        src_sentences: Danh sách câu huấn luyện ngôn ngữ nguồn (source).
        tgt_sentences: Danh sách câu huấn luyện ngôn ngữ đích (target).
        src_tokenizer: Hàm tokenize cho source. Mặc định dùng ``tokenize_text``.
        tgt_tokenizer: Hàm tokenize cho target. Mặc định dùng ``tokenize_text``.
        min_freq: Ngưỡng tần suất tối thiểu để giữ lại token.
        max_src_size: Kích thước tối đa của source vocabulary.
        max_tgt_size: Kích thước tối đa của target vocabulary.

    Returns:
        Bộ ``(src_vocab, tgt_vocab)``.
    """
    src_vocab = Vocabulary.build(
        src_sentences,
        tokenizer=src_tokenizer,
        min_freq=min_freq,
        max_size=max_src_size,
    )
    tgt_vocab = Vocabulary.build(
        tgt_sentences,
        tokenizer=tgt_tokenizer,
        min_freq=min_freq,
        max_size=max_tgt_size,
    )
    return src_vocab, tgt_vocab
