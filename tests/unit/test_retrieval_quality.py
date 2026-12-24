from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from core.models.api import AskRequest, LLMUsage
from core.models.graph import EvidenceChunk, GraphNode
from core.ontology.loader import OntologyRegistry
from core.optimization.router import QueryRouter
from core.services.ask_service import AskService
from tests.unit.test_ask_service import FakeEmbedder, FakeGraph


class _TrackingVectors:
    def __init__(self, chunks: list[EvidenceChunk]) -> None:
        self._chunks = chunks
        self.top_k_calls: list[int] = []

    def upsert(
        self,
        tenant_id: str,
        chunks: list[EvidenceChunk],
        embeddings: list[list[float]],
    ) -> int:
        return 0

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]:
        self.top_k_calls.append(top_k)
        pool = self._chunks
        if entity_ids:
            allowed = set(entity_ids)
            pool = [c for c in pool if c.entity_id in allowed]
        return pool[:top_k]


class _CountingLLM:
    def __init__(self, reply: str = "Grounded answer.") -> None:
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        self.calls.append((system, user))
        return self._reply, LLMUsage(input_tokens=50, output_tokens=15, total_tokens=65)

    def stream_complete(self, system: str, user: str):
        text, usage = self.complete(system, user)
        yield text
        yield usage


def test_vector_min_score_drops_low_similarity_noise_and_skips_llm(
    ontology_registry: OntologyRegistry,
) -> None:
    low_chunks = [
        EvidenceChunk(
            chunk_id="t1:doc:noise1:c0",
            entity_type="Document",
            entity_id="doc:unrelated.pdf",
            title="unrelated.pdf",
            text="[File: unrelated.pdf | Page: 1]\nUnrelated low-similarity noise.",
            score=0.18,
        ),
        EvidenceChunk(
            chunk_id="t1:doc:noise2:c0",
            entity_type="Document",
            entity_id="doc:other.pdf",
            title="other.pdf",
            text="[File: other.pdf | Page: 2]\nAnother low-similarity hit.",
            score=0.29,
        ),
    ]

    # Multidirectional path
    llm_multi = _CountingLLM()
    service_multi = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([]),
        vectors=_TrackingVectors(low_chunks),
        embedder=FakeEmbedder(),
        llm=llm_multi,
        router=QueryRouter(),
        vector_min_score=0.35,
    )
    resp_multi = service_multi.ask(
        AskRequest(use_case="documents", query="What is the Martian tax policy in MarsTax.pdf?")
    )
    assert "## Couldn't find enough context" in resp_multi.answer
    assert "Sync Documents Folder" in resp_multi.answer
    assert resp_multi.citations == []
    assert len(llm_multi.calls) == 0

    # Classic path
    llm_classic = _CountingLLM()
    service_classic = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([]),
        vectors=_TrackingVectors(low_chunks),
        embedder=FakeEmbedder(),
        llm=llm_classic,
        vector_min_score=0.35,
    )
    resp_classic = service_classic.ask(
        AskRequest(use_case="documents", query="What is the Martian tax policy in MarsTax.pdf?")
    )
    assert "## Couldn't find enough context" in resp_classic.answer
    assert "Sync Documents Folder" in resp_classic.answer
    assert resp_classic.citations == []
    assert len(llm_classic.calls) == 0


def test_vector_min_score_keeps_relevant_hits(
    ontology_registry: OntologyRegistry,
) -> None:
    mixed_chunks = [
        EvidenceChunk(
            chunk_id="t1:doc:relevant:c0",
            entity_type="Document",
            entity_id="doc:policy.pdf",
            title="policy.pdf",
            text="[File: policy.pdf | Page: 3]\nRefunds are issued within 14 business days.",
            score=0.81,
        ),
        EvidenceChunk(
            chunk_id="t1:doc:borderline:c0",
            entity_type="Document",
            entity_id="doc:policy.pdf",
            title="policy.pdf",
            text="[File: policy.pdf | Page: 4]\nBoundary match at exact threshold.",
            score=0.35,
        ),
        EvidenceChunk(
            chunk_id="t1:doc:noise:c0",
            entity_type="Document",
            entity_id="doc:noise.pdf",
            title="noise.pdf",
            text="[File: noise.pdf | Page: 1]\nShould be dropped.",
            score=0.22,
        ),
    ]
    llm = _CountingLLM(reply="Refunds take 14 business days (policy.pdf, p. 3).")
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([]),
        vectors=_TrackingVectors(mixed_chunks),
        embedder=FakeEmbedder(),
        llm=llm,
        router=QueryRouter(),
        vector_min_score=0.35,
    )

    resp = service.ask(
        AskRequest(use_case="documents", query="What does policy.pdf say about refunds?")
    )

    assert len(llm.calls) == 1
    assert [c.title for c in resp.citations] == ["policy.pdf (p. 3)", "policy.pdf (p. 4)"]
    assert all("noise.pdf" not in (c.title or "") for c in resp.citations)


def test_balanced_multidoc_retrieval_prevents_single_pdf_dominance(
    ontology_registry: OntologyRegistry,
) -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="ar-1",
            entity_type="Document",
            entity_id="doc:AdaptiveRetrieval.pdf",
            title="AdaptiveRetrieval.pdf",
            text="[File: AdaptiveRetrieval.pdf | Page: 1]\nAdaptive chunk 1.",
            score=0.95,
        ),
        EvidenceChunk(
            chunk_id="ar-2",
            entity_type="Document",
            entity_id="doc:AdaptiveRetrieval.pdf",
            title="AdaptiveRetrieval.pdf",
            text="[File: AdaptiveRetrieval.pdf | Page: 2]\nAdaptive chunk 2.",
            score=0.93,
        ),
        EvidenceChunk(
            chunk_id="ar-3",
            entity_type="Document",
            entity_id="doc:AdaptiveRetrieval.pdf",
            title="AdaptiveRetrieval.pdf",
            text="[File: AdaptiveRetrieval.pdf | Page: 3]\nAdaptive chunk 3.",
            score=0.91,
        ),
        EvidenceChunk(
            chunk_id="ar-4",
            entity_type="Document",
            entity_id="doc:AdaptiveRetrieval.pdf",
            title="AdaptiveRetrieval.pdf",
            text="[File: AdaptiveRetrieval.pdf | Page: 4]\nAdaptive chunk 4.",
            score=0.90,
        ),
        EvidenceChunk(
            chunk_id="ag-1",
            entity_type="Document",
            entity_id="doc:Agentic-RAG Paper.pdf",
            title="Agentic-RAG Paper.pdf",
            text="[File: Agentic-RAG Paper.pdf | Page: 2]\nAgentic chunk 1.",
            score=0.80,
        ),
        EvidenceChunk(
            chunk_id="ag-2",
            entity_type="Document",
            entity_id="doc:Agentic-RAG Paper.pdf",
            title="Agentic-RAG Paper.pdf",
            text="[File: Agentic-RAG Paper.pdf | Page: 5]\nAgentic chunk 2.",
            score=0.78,
        ),
    ]
    nodes = [
        GraphNode(
            entity_type="Document",
            entity_id="doc:AdaptiveRetrieval.pdf",
            properties={"path": "AdaptiveRetrieval.pdf", "title": "AdaptiveRetrieval.pdf"},
        )
    ]
    vectors = _TrackingVectors(chunks)
    llm = _CountingLLM(reply="Comparison of AdaptiveRetrieval.pdf and Agentic-RAG Paper.pdf.")
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph(nodes),
        vectors=vectors,
        embedder=FakeEmbedder(),
        llm=llm,
        router=QueryRouter(),
        vector_min_score=0.35,
    )

    resp = service.ask(
        AskRequest(
            use_case="documents",
            query="Compare AdaptiveRetrieval.pdf and Agentic-RAG Paper.pdf",
        )
    )

    assert len(llm.calls) == 1
    # Wider candidate pool was requested (>= 12 for top_k=4)
    assert any(k >= 12 for k in vectors.top_k_calls)

    adaptive_citations = [
        c for c in resp.citations if c.entity_id == "doc:AdaptiveRetrieval.pdf"
    ]
    agentic_citations = [
        c for c in resp.citations if c.entity_id == "doc:Agentic-RAG Paper.pdf"
    ]
    assert len(adaptive_citations) == 2
    assert len(agentic_citations) == 2
    assert len(resp.citations) == 4


def test_ui_app_js_includes_snippet_cleanup_helper() -> None:
    client = TestClient(app)
    resp = client.get("/static/app.js")

    assert resp.status_code == 200
    js = resp.text
    assert "function cleanSnippetText" in js
    assert "/<[^>]+>/g" in js
    assert ".textContent" in js
    assert ".innerHTML" not in js
