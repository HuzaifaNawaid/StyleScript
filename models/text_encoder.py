"""Text parsing for inference and ordered character embeddings for the Generator.

Load the shared configuration with `data.loader.load_config`. For inference,
use `parse_text` to retain line breaks and `encode_word` for each word. During
training, pass the batched IAM IDs and masks directly to `TextEncoder(cfg)`.
"""

import re

import torch
from torch import nn


def _validate_word(word: str, max_len: int) -> None:
    if not isinstance(word, str):
        raise TypeError(f"Expected a word as a string, got {type(word).__name__}.")
    if not word:
        raise ValueError("Word '' is empty. Enter at least one lowercase letter a–z.")
    if re.fullmatch(r"[a-z]+", word) is None:
        raise ValueError(f"Invalid word {word!r}. Use only lowercase English letters a–z.")
    if len(word) > max_len:
        raise ValueError(f"Word {word!r} has {len(word)} letters. Maximum length is {max_len}.")


def parse_text(text: str, cfg: dict) -> list[list[str]]:
    """Return valid words grouped into one list per input line.

    ASCII spaces separate words. Repeated and edge spaces are ignored.
    LF and CRLF each mark one line break, including leading, trailing, and
    consecutive breaks. Empty lines are returned as empty lists. Empty or
    invalid text raises ValueError, naming the offending word when present.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text as a string, got {type(text).__name__}.")
    lines = [
        [word for word in line.split(" ") if word]
        for line in text.replace("\r\n", "\n").split("\n")
    ]
    if not any(lines):
        raise ValueError("Text is empty. Enter at least one word.")
    max_len = cfg["max_len"]
    for line in lines:
        for word in line:
            _validate_word(word, max_len)
    return lines


def encode_word(word: str, cfg: dict) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Return (ids, length, mask) for one validated word using the IAM convention.

    IDs are an int64 vector of size `max_len` with a=1 through z=26 and right
    padding of 0. The length is a Python int. The boolean mask has the same
    shape as the IDs and is True at the letter positions. Invalid words raise
    ValueError.
    """
    max_len = cfg["max_len"]
    _validate_word(word, max_len)
    length = len(word)
    letter_ids = [ord(letter) - ord("a") + 1 for letter in word]
    ids = torch.tensor(letter_ids + [0] * (max_len - length), dtype=torch.long)
    return ids, length, ids.ne(0)


class TextEncoder(nn.Module):
    """Embed batched text while retaining the order of all character positions."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.max_len = cfg["max_len"]
        self.embedding = nn.Embedding(27, cfg["emb_dim"], padding_idx=0, dtype=torch.float32)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Map int64 IDs and a boolean mask [B, max_len] to [B, max_len, emb_dim].

        The shared config uses max_len=10 and emb_dim=32. Masked positions
        return zero vectors. Keep both input tensors on the encoder's device.
        """
        if ids.ndim != 2 or ids.shape[1] != self.max_len or mask.shape != ids.shape:
            raise ValueError(f"Expected IDs and mask with matching shape [B, {self.max_len}].")
        if ids.dtype != torch.long or mask.dtype != torch.bool:
            raise TypeError("Expected int64 IDs and a boolean mask.")
        return self.embedding(ids).masked_fill(~mask.unsqueeze(-1), 0.0)
