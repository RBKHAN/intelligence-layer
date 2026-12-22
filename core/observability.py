from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

from dotenv import load_dotenv
import sys

load_dotenv()

F = TypeVar("F", bound=Callable[..., Any])

def tracing_enabled() -> bool:
    if "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST"):
        return False
    enabled = (
        os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    )
    if enabled:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    return enabled

def tracing_enabled() -> bool:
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
    """Optional LangSmith @traceable decorator that no-ops when disabled or uninstalled."""
    if _ls_traceable is None or not tracing_enabled():
        def noop(fn: F) -> F:
            return fn
        return noop
    return _ls_traceable(name=name, run_type=run_type)
