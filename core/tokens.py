from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

try:
    import tiktoken
except ImportError:  # pragma: no cover - fallback when tiktoken isn't installed
    tiktoken = None  # type: ignore[assignment]

_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=8)
def _get_encoding(encoding_name: str):
    if tiktoken is None:
        return None
    return tiktoken.get_encoding(encoding_name)


class TokenCounter:
    """Accurate BPE token counter backed by tiktoken with a deterministic fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding = _get_encoding(encoding_name)

    @property
    def backend(self) -> str:
        return f"tiktoken:{self.encoding_name}" if self._encoding is not None else "regex-fallback"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        # Deterministic subword-ish approximation when tiktoken is unavailable
        pieces = _FALLBACK_TOKEN_RE.findall(text)
        return max(1, sum(max(1, (len(p) + 3) // 4) for p in pieces))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text cleanly to at most max_tokens."""
        if max_tokens <= 0 or not text:
            return ""
        if self.count(text) <= max_tokens:
            return text
        if self._encoding is not None:
            tokens = self._encoding.encode(text)[:max_tokens]
            return self._encoding.decode(tokens).rstrip() + "…"
        # Binary search on characters for exact fallback cap
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.count(text[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"


@dataclass
class TokenBudget:
    """Hard per-request token allocation across prompt sections."""

    max_total_context: int = 1200
    max_graph_tokens: int = 450
    max_evidence_tokens: int = 600
    max_memory_tokens: int = 150
    counter: TokenCounter = field(default_factory=TokenCounter)

    def fit_lines(self, lines: list[str], budget: int) -> list[str]:
        """Keep as many complete lines as fit inside the given token budget."""
        kept: list[str] = []
        used = 0
        for line in lines:
            cost = self.counter.count(line) + 1  # +1 for newline
            if used + cost > budget:
                break
            kept.append(line)
            used += cost
        return kept

_DEFAULT_COUNTER = TokenCounter()

def estimate_tokens(text: str) -> int:
    return _DEFAULT_COUNTER.count(text)