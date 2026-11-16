from __future__ import annotations

from typing import Any

from core.models.api import AskRequest, LLMUsage
from core.models.graph import EvidenceChunk, GraphEdge, GraphNode
from core.ontology.loader import OntologyRegistry
from core.services.ask_service import AskService


class FakeGraph:
    def __init__(self, nodes: list[GraphNode]) -> None:
        self._nodes = nodes

    def upsert_nodes(self, tenant_id: str, nodes: list[GraphNode]) -> int:
        return 0

    def upsert_edges(self, tenant_id: str, edges: list[GraphEdge]) -> int:
        return 0

    def find_entities(
        self,
        tenant_id: str,
        entity_type: str,
        *,
        name_contains: str | None = None,
        properties: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[GraphNode]:
        results = [n for n in self._nodes if n.entity_type == entity_type]
        if properties:
            for key, value in properties.items():
                results = [
                    n
                    for n in results
                    if n.properties.get(key) == value or (key == "entity_id" and n.entity_id == value)
                ]
        if name_contains:
            q = name_contains.lower()
            results = [
                n
                for n in results
                if q in n.entity_id.lower()
                or q in str(n.properties.get("full_name", "")).lower()
                or q in str(n.properties.get("name", "")).lower()
                or q in str(n.properties.get("title", "")).lower()
            ]
        return results[:limit]

    def expand(
        self,
        tenant_id: str,
        entity_type: str,
        entity_id: str,
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> tuple[list[GraphNode], list[GraphEdge], list[str]]:
        node = next(
            (n for n in self._nodes if n.entity_type == entity_type and n.entity_id == entity_id),
            None,
        )
        if not node:
            return [], [], []
        return [node], [], [f"{entity_type}:{entity_id}"]


class FakeVectors:
    def __init__(self, chunks: list[EvidenceChunk]) -> None:
        self._chunks = chunks

    def upsert(self, tenant_id: str, chunks: list[EvidenceChunk], embeddings: list[list[float]]) -> int:
        return 0

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]:
        return self._chunks[:top_k]


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class FakeLLM:
    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        answer = "platform team owns acme/payments per CODEOWNERS."
        return answer, LLMUsage(input_tokens=120, output_tokens=15, total_tokens=135)

    def stream_complete(self, system: str, user: str):
        text, usage = self.complete(system, user)
        yield text
        yield usage


def test_ask_returns_citations(ontology_registry: OntologyRegistry) -> None:
    nodes = [
        GraphNode(
            entity_type="Repository",
            entity_id="acme/payments",
            properties={"full_name": "acme/payments", "name": "payments"},
        )
    ]
    chunks = [
        EvidenceChunk(
            chunk_id="t1:Repository:acme/payments:100",
            entity_type="Repository",
            entity_id="acme/payments",
            text="CODEOWNERS: * @acme/platform",
            url="https://github.com/acme/payments",
            repo="acme/payments",
            title="CODEOWNERS",
        )
    ]
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph(nodes),
        vectors=FakeVectors(chunks),
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
    )
    response = service.ask(AskRequest(use_case="github", query="Who owns acme/payments?"))
    assert "platform" in response.answer.lower()
    assert response.citations
    assert response.confidence > 0
    assert response.tokens is not None
    assert response.tokens.query_tokens > 0
    assert response.tokens.context_tokens > 0
    assert response.tokens.input_tokens == 120
    assert response.tokens.output_tokens == 15
    assert response.tokens.total_tokens == 135
    assert response.tokens.optimization is not None
    assert response.tokens.optimization.optimized_context_tokens == response.tokens.context_tokens
    assert (
        response.tokens.optimization.naive_context_tokens
        >= response.tokens.optimization.optimized_context_tokens
    )
    assert response.tokens.optimization.tokens_saved >= 0


def test_hello_skips_retrieval(ontology_registry: OntologyRegistry) -> None:
    class BoomGraph(FakeGraph):
        def find_entities(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("retrieval should be skipped for hello")

        def expand(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("retrieval should be skipped for hello")

    class BoomVectors(FakeVectors):
        def query(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("retrieval should be skipped for hello")

    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=BoomGraph([]),
        vectors=BoomVectors([]),
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
    )
    response = service.ask(AskRequest(use_case="github", query="hello"))
    assert "GitHub" in response.answer or "synced" in response.answer.lower()
    assert response.citations == []
    assert response.tokens is not None
    assert response.tokens.context_tokens == 0
    assert response.tokens.source == "no-retrieval"


def test_ask_uses_llm_factory_with_request_key(ontology_registry: OntologyRegistry) -> None:
    seen: dict[str, str | None] = {"key": None}

    def factory(api_key: str | None) -> FakeLLM:
        seen["key"] = api_key
        return FakeLLM()

    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([]),
        vectors=FakeVectors(
            [
                EvidenceChunk(
                    chunk_id="c1",
                    entity_type="Repository",
                    entity_id="acme/payments",
                    text="payments repo",
                )
            ]
        ),
        embedder=FakeEmbedder(),
        llm_factory=factory,
    )
    service.ask(
        AskRequest(use_case="github", query="what is payments?", groq_api_key="gsk_test_key")
    )
    assert seen["key"] == "gsk_test_key"
