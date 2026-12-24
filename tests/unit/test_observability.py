from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest

from core import observability


def test_tracing_enabled_is_false_during_pytest_even_with_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")

    assert observability._is_pytest() is True
    assert observability.tracing_enabled() is False


def test_traced_skips_langsmith_and_runs_function_directly_during_pytest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")

    def _boom_traceable(*args: Any, **kwargs: Any) -> Callable[..., Any]:
        raise AssertionError("langsmith.traceable must not be called during pytest")

    monkeypatch.setattr(observability, "_ls_traceable", _boom_traceable)

    @observability.traced("unit_test_op", run_type="chain")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5


def test_tracing_enabled_true_outside_pytest_and_delegates_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(observability, "_is_pytest", lambda: False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)

    assert observability.tracing_enabled() is True
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"

    trace_calls: list[tuple[str, str]] = []

    def _fake_traceable(*, name: str, run_type: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            def _inner(*args: Any, **kwargs: Any) -> Any:
                trace_calls.append((name, run_type))
                return fn(*args, **kwargs)

            return _inner

        return _wrap

    monkeypatch.setattr(observability, "_ls_traceable", _fake_traceable)

    @observability.traced("live_op", run_type="llm")
    def greet(who: str) -> str:
        return f"hi {who}"

    assert greet("world") == "hi world"
    assert trace_calls == [("live_op", "llm")]
