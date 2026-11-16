from collections.abc import Iterator
from typing import Protocol

from core.models.api import LLMUsage


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]: ...

    def stream_complete(self, system: str, user: str) -> Iterator[str | LLMUsage]:
        """Yield text deltas, then a final LLMUsage."""
        ...
