from __future__ import annotations

import functools
import os
import sys
from collections.abc import Callable
from typing import Any, TypeVar, cast

from dotenv import load_dotenv

F = TypeVar("F", bound=Callable[..., Any])


def _is_pytest() -> bool:
    """Return True when running inside a pytest process."""
    return ("pytest" in sys.modules) or bool(os.getenv("PYTEST_CURRENT_TEST"))


if not _is_pytest():
    load_dotenv()


def tracing_enabled() -> bool:
    """Return True only when LangSmith tracing is explicitly enabled outside pytest."""
    if _is_pytest():
        return False
    enabled = (
        os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    )
    if enabled:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    return enabled


try:
    from langsmith import traceable as _ls_traceable  # type: ignore[import-untyped]
except ImportError:
    _ls_traceable = None


def traced(name: str, run_type: str = "chain") -> Callable[[F], F]:
    """Optional LangSmith @traceable decorator checked at call time."""

    def decorator(fn: F) -> F:
        traced_fn: Callable[..., Any] | None = None

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal traced_fn
            if _ls_traceable is None or not tracing_enabled():
                return fn(*args, **kwargs)
            if traced_fn is None:
                traced_fn = _ls_traceable(name=name, run_type=run_type)(fn)
            return traced_fn(*args, **kwargs)

        return cast(F, wrapper)

    return decorator
