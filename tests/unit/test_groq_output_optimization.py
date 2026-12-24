from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

import app.deps as deps
from core.clients.groq_llm import GroqLLMClient, _supports_reasoning_effort
from core.config import Settings
from core.models.api import AskRequest
from core.models.graph import EvidenceChunk, GraphNode
from core.ontology.loader import OntologyRegistry
from core.optimization.router import FAST_MODEL, FRONTIER_MODEL, QueryRouter
from core.services.ask_service import AskService
from tests.unit.test_ask_service import FakeEmbedder, FakeGraph, FakeLLM, FakeVectors


def _make_fake_response(
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 40,
    completion_tokens: int = 20,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _patch_fake_groq(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[SimpleNamespace],
) -> list[dict[str, Any]]:
    recorded_kwargs: list[dict[str, Any]] = []
    queue = list(responses)

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            recorded_kwargs.append(kwargs)
            return queue.pop(0)

    class _FakeGroqSDK:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr("core.clients.groq_llm.Groq", _FakeGroqSDK)
    return recorded_kwargs


def test_router_assigns_dynamic_max_tokens_and_reasoning_effort() -> None:
    router = QueryRouter()

    graph_only = router.route("Which workflows failed recently?")
    assert graph_only.mode == "graph_only"
    assert graph_only.model_name == FAST_MODEL
    assert graph_only.max_tokens == 768
    assert graph_only.reasoning_effort == "low"

    fast_hybrid = router.route("What changed in auth.py?")
    assert fast_hybrid.mode == "hybrid_rag"
    assert fast_hybrid.model_name == FAST_MODEL
    assert fast_hybrid.max_tokens == 1024
    assert fast_hybrid.reasoning_effort == "low"

    complex_hybrid = router.route(
        "Explain the root cause of the OAuth failure across PR #42 and auth.py"
    )
    assert complex_hybrid.mode == "hybrid_rag"
    assert complex_hybrid.model_name == FRONTIER_MODEL
    assert complex_hybrid.max_tokens == 2048
    assert complex_hybrid.reasoning_effort == "medium"

    chitchat = router.route("hello")
    assert chitchat.mode == "chitchat"
    assert chitchat.max_tokens == 512
    assert chitchat.reasoning_effort == "low"

    task = router.route("sync now")
    assert task.mode == "agent_task"
    assert task.max_tokens == 512
    assert task.reasoning_effort == "low"


def test_groq_client_reasoning_effort_gating_by_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _supports_reasoning_effort("openai/gpt-oss-20b") is True
    assert _supports_reasoning_effort("openai/gpt-oss-120b") is True
    assert _supports_reasoning_effort("llama-3.3-70b-versatile") is False

    # Reasoning model receives reasoning_effort
    oss_calls = _patch_fake_groq(
        monkeypatch,
        [_make_fake_response("Grounded answer.")],
    )
    oss_client = GroqLLMClient(
        "gsk_test",
        "openai/gpt-oss-20b",
        max_tokens=768,
        reasoning_effort="low",
    )
    text, _usage = oss_client.complete("sys", "user")
    assert text == "Grounded answer."
    assert len(oss_calls) == 1
    assert oss_calls[0]["max_tokens"] == 768
    assert oss_calls[0]["reasoning_effort"] == "low"

    # Non-reasoning Llama model omits reasoning_effort even when provided
    llama_calls = _patch_fake_groq(
        monkeypatch,
        [_make_fake_response('{"entities": [], "relations": []}')],
    )
    llama_client = GroqLLMClient(
        "gsk_test",
        "llama-3.3-70b-versatile",
        max_tokens=2048,
        reasoning_effort="medium",
        response_format={"type": "json_object"},
    )
    text2, _usage2 = llama_client.complete("sys", "user")
    assert text2 == '{"entities": [], "relations": []}'
    assert len(llama_calls) == 1
    assert llama_calls[0]["max_tokens"] == 2048
    assert llama_calls[0]["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in llama_calls[0]


def test_groq_client_retries_once_on_empty_length_finish_reason(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = _patch_fake_groq(
        monkeypatch,
        [
            _make_fake_response(
                "",
                finish_reason="length",
                prompt_tokens=100,
                completion_tokens=1024,
            ),
            _make_fake_response(
                "Recovered non-empty answer after bumping token budget.",
                finish_reason="stop",
                prompt_tokens=100,
                completion_tokens=64,
            ),
        ],
    )
    client = GroqLLMClient(
        "gsk_test",
        "openai/gpt-oss-120b",
        max_tokens=1024,
        reasoning_effort="medium",
    )

    with caplog.at_level(logging.WARNING):
        text, usage = client.complete("system prompt", "user prompt")

    assert text == "Recovered non-empty answer after bumping token budget."
    assert usage.output_tokens == 64
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 1024
    assert calls[0]["reasoning_effort"] == "medium"
    assert calls[1]["max_tokens"] == 2048
    assert calls[1]["reasoning_effort"] == "low"
    assert any(
        "openai/gpt-oss-120b" in rec.message
        and "length" in rec.message
        and "1024" in rec.message
        for rec in caplog.records
    )


def test_get_document_sync_service_wires_extraction_model_and_json_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_settings = Settings(
        tenant_id="tenant-doc",
        groq_api_key="gsk_extraction_key",
    )
    captured_groq_init: list[dict[str, Any]] = []

    class _FakeGroqClient:
        def __init__(
            self,
            api_key: str,
            model: str,
            *,
            max_tokens: int = 1024,
            reasoning_effort: str | None = None,
            response_format: dict[str, str] | None = None,
        ) -> None:
            captured_groq_init.append(
                {
                    "api_key": api_key,
                    "model": model,
                    "max_tokens": max_tokens,
                    "reasoning_effort": reasoning_effort,
                    "response_format": response_format,
                }
            )

    monkeypatch.setattr(deps, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(deps, "GroqLLMClient", _FakeGroqClient)
    monkeypatch.setattr(deps, "get_graph_store", lambda: FakeGraph([]))
    monkeypatch.setattr(deps, "get_vector_store", lambda: FakeVectors([]))
    monkeypatch.setattr(deps, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(deps, "get_semantic_cache", lambda: None)

    service = deps.get_document_sync_service()

    assert service._extractor is not None
    assert len(captured_groq_init) == 1
    assert captured_groq_init[0] == {
        "api_key": "gsk_extraction_key",
        "model": "openai/gpt-oss-20b",
        "max_tokens": 2048,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }


def test_ask_service_passes_route_max_tokens_and_reasoning_effort_to_factory(
    ontology_registry: OntologyRegistry,
) -> None:
    factory_calls: list[dict[str, Any]] = []

    def factory(
        api_key: str | None = None,
        model: str | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> FakeLLM:
        factory_calls.append(
            {
                "api_key": api_key,
                "model": model,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            }
        )
        return FakeLLM()

    node = GraphNode(
        entity_type="Repository",
        entity_id="acme/payments",
        properties={"full_name": "acme/payments", "name": "payments"},
    )
    chunk = EvidenceChunk(
        chunk_id="c1",
        entity_type="Repository",
        entity_id="acme/payments",
        text="Auth timeout fixed in PR #42.",
        score=0.9,
    )
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([node]),
        vectors=FakeVectors([chunk]),
        embedder=FakeEmbedder(),
        llm_factory=factory,
        router=QueryRouter(),
    )

    service.ask(
        AskRequest(
            use_case="github",
            query="Explain the root cause of timeout in acme/payments",
        )
    )

    assert len(factory_calls) == 1
    assert factory_calls[0]["model"] == FRONTIER_MODEL
    assert factory_calls[0]["max_tokens"] == 2048
    assert factory_calls[0]["reasoning_effort"] == "medium"
