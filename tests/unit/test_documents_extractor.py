from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest

from core.models.api import LLMUsage
from core.tokens import estimate_tokens
from packs.documents.extractor import (
    DynamicGraphExtractor,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
)


class _FakeLLMClient:
    def __init__(
        self,
        response: str = "",
        *,
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        self.calls.append((system, user))
        if self._error is not None:
            raise self._error
        return self._response, LLMUsage(model="fake-model", prompt_tokens=10, completion_tokens=10)

    def stream_complete(self, system: str, user: str) -> Iterator[str | LLMUsage]:
        text, usage = self.complete(system, user)
        yield text
        yield usage


def test_extract_valid_json_entities_and_relations() -> None:
    payload = {
        "entities": [
            {"category": "Organization", "name": "Acme Corp", "summary": "Enterprise SaaS vendor."},
            {"category": "Product", "name": "GraphEngine", "summary": "Knowledge graph platform."},
        ],
        "relations": [
            {"source": "Acme Corp", "target": "GraphEngine", "relation": "BUILDS"},
            {"source": "", "target": "GraphEngine", "relation": "INVALID_EMPTY_SOURCE"},
            {"source": "Acme Corp", "target": "   ", "relation": "INVALID_EMPTY_TARGET"},
            {"source": "Acme Corp", "target": "GraphEngine", "relation": ""},
        ],
    }
    llm = _FakeLLMClient(json.dumps(payload))
    extractor = DynamicGraphExtractor(llm=llm)

    result = extractor.extract("overview.md", "Acme Corp builds GraphEngine.")

    assert isinstance(result, ExtractionResult)
    assert result.entities == [
        ExtractedEntity(category="Organization", name="Acme Corp", summary="Enterprise SaaS vendor."),
        ExtractedEntity(category="Product", name="GraphEngine", summary="Knowledge graph platform."),
    ]
    assert result.relations == [
        ExtractedRelation(source="Acme Corp", target="GraphEngine", relation="BUILDS"),
    ]
    assert len(llm.calls) == 1
    assert "STRICT JSON ONLY" in llm.calls[0][0]


def test_extract_strips_markdown_code_fences() -> None:
    fenced = (
        "```json\n"
        '{"entities": [{"category": "Person", "name": "Alice Smith", "summary": "Lead architect"}], '
        '"relations": [{"source": "Alice Smith", "target": "Neo4j", "relation": "USES"}]}\n'
        "```"
    )
    llm = _FakeLLMClient(fenced)
    extractor = DynamicGraphExtractor(llm=llm)

    result = extractor.extract("team.txt", "Alice Smith uses Neo4j.")

    assert len(result.entities) == 1
    assert result.entities[0].name == "Alice Smith"
    assert len(result.relations) == 1
    assert result.relations[0].relation == "USES"


def test_extract_malformed_json_returns_empty_result(caplog: pytest.LogCaptureFixture) -> None:
    llm = _FakeLLMClient("Sure! Here are the entities: {not valid json")
    extractor = DynamicGraphExtractor(llm=llm)

    with caplog.at_level(logging.WARNING):
        result = extractor.extract("broken.txt", "Some document text.")

    assert result == ExtractionResult()
    assert any("Malformed JSON" in rec.message for rec in caplog.records)


def test_extract_llm_exception_returns_empty_result(caplog: pytest.LogCaptureFixture) -> None:
    llm = _FakeLLMClient(error=RuntimeError("Groq rate limit exceeded"))
    extractor = DynamicGraphExtractor(llm=llm)

    with caplog.at_level(logging.WARNING):
        result = extractor.extract("rate_limited.pdf", "Quarterly revenue highlights.")

    assert result == ExtractionResult()
    assert any("LLM extraction failed" in rec.message for rec in caplog.records)


def test_extract_case_insensitive_entity_deduplication() -> None:
    payload = {
        "entities": [
            {"category": "System", "name": "Neo4j Aura", "summary": ""},
            {"category": "System", "name": "neo4j   aura", "summary": "Managed graph database."},
            {"category": "System", "name": "NEO4J AURA", "summary": "Duplicate summary ignored."},
            {"category": "System", "name": "Pinecone", "summary": "Vector index."},
        ],
        "relations": [
            {"source": "neo4j aura", "target": "pinecone", "relation": "PAIRED_WITH"},
            {"source": "Neo4j Aura", "target": "Pinecone", "relation": "paired_with"},
        ],
    }
    llm = _FakeLLMClient(json.dumps(payload))
    extractor = DynamicGraphExtractor(llm=llm)

    result = extractor.extract("stack.md", "Neo4j Aura is paired with Pinecone.")

    assert len(result.entities) == 2
    assert result.entities[0] == ExtractedEntity(
        category="System",
        name="Neo4j Aura",
        summary="Managed graph database.",
    )
    assert result.entities[1].name == "Pinecone"
    assert result.relations == [
        ExtractedRelation(source="Neo4j Aura", target="Pinecone", relation="PAIRED_WITH"),
    ]


def test_extract_truncates_input_to_max_input_tokens() -> None:
    long_text = " ".join(f"TokenWord{i} describes architectural decision number {i}." for i in range(400))
    assert estimate_tokens(long_text) > 500

    llm = _FakeLLMClient('{"entities": [], "relations": []}')
    max_tokens = 120
    extractor = DynamicGraphExtractor(llm=llm, max_input_tokens=max_tokens)

    result = extractor.extract("long_spec.md", long_text)

    assert result == ExtractionResult()
    assert len(llm.calls) == 1
    _system, user_prompt = llm.calls[0]
    marker = "Document Content:\n"
    assert marker in user_prompt
    sent_body = user_prompt.split(marker, maxsplit=1)[1]
    assert sent_body
    assert len(sent_body) < len(long_text)
    assert estimate_tokens(sent_body) <= max_tokens
