from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """Fast token estimate for demos (≈4 chars/token). Good enough for comparisons."""
    if not text:
        return 0
    # Prefer whitespace-aware estimate; floor at 1 for non-empty
    approx = max(1, (len(text) + 3) // 4)
    return approx
