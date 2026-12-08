"""Token counting utilities with optional tiktoken support and documented fallback."""

from __future__ import annotations

import re
from typing import Any, List, Tuple

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

try:
    import tiktoken  # type: ignore

    _TIKTOKEN_ENC: Any = tiktoken.get_encoding("cl100k_base")
except Exception:
    _TIKTOKEN_ENC = None


class TokenCounter:
    """Counts tokens using tiktoken when available, or a deterministic regex fallback."""

    def __init__(self, prefer_tiktoken: bool = True) -> None:
        self._use_tiktoken = bool(prefer_tiktoken and _TIKTOKEN_ENC is not None)
        self.method_name = "tiktoken_cl100k_base" if self._use_tiktoken else "regex_word_punct_fallback"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._use_tiktoken and _TIKTOKEN_ENC is not None:
            return len(_TIKTOKEN_ENC.encode(text))
        return len(_TOKEN_RE.findall(text))

    def encode_spans(self, text: str) -> List[Tuple[int, int]]:
        """Return character spans for each token in fallback mode (used by chunker)."""
        return [m.span() for m in _TOKEN_RE.finditer(text)]

    def tokenize_words(self, text: str) -> List[str]:
        if not text:
            return []
        return _TOKEN_RE.findall(text)
