from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from core.models.api import LLMUsage
from core.models.graph import EvidenceChunk, GraphEdge, GraphNode
from core.optimization.cache import SemanticCache
from packs.documents.extractor import DynamicGraphExtractor
from packs.documents.sync import DocumentSyncService


class _FakeGraphStore:
    def __init__(self) -> None:
        self.nodes: dict[tuple[str, str, str], GraphNode] = {}
        self.edges: dict[tuple[str, str, str, str, str, str, str], GraphEdge] = {}
        self.node_batches: list[tuple[str, list[GraphNode]]] = []
        self.edge_batches: list[tuple[str, list[GraphEdge]]] = []

    def upsert_nodes(self, tenant_id: str, nodes: list[GraphNode]) -> int:
        self.node_batches.append((tenant_id, list(nodes)))
        for node in nodes:
            self.nodes[(tenant_id, node.entity_type, node.entity_id)] = node
        return len(nodes)

    def upsert_edges(self, tenant_id: str, edges: list[GraphEdge]) -> int:
        self.edge_batches.append((tenant_id, list(edges)))
        for edge in edges:
            rel_prop = str(edge.properties.get("relation", ""))
            key = (
                tenant_id,
                edge.relation_type,
                edge.from_type,
                edge.from_id,
                edge.to_type,
                edge.to_id,
                rel_prop,
            )
            self.edges[key] = edge
        return len(edges)

    def find_entities(
        self,
        tenant_id: str,
        entity_type: str,
        *,
        name_contains: str | None = None,
        properties: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[GraphNode]:
        return []

    def expand(
        self,
        tenant_id: str,
        entity_type: str,
        entity_id: str,
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> tuple[list[GraphNode], list[GraphEdge], list[str]]:
        return [], [], []


class _FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: dict[tuple[str, str], EvidenceChunk] = {}
        self.upsert_calls: list[tuple[str, list[EvidenceChunk], list[list[float]]]] = []

    def upsert(
        self,
        tenant_id: str,
        chunks: list[EvidenceChunk],
        embeddings: list[list[float]],
    ) -> int:
        assert len(chunks) == len(embeddings)
        self.upsert_calls.append((tenant_id, list(chunks), list(embeddings)))
        for chunk in chunks:
            self.chunks[(tenant_id, chunk.chunk_id)] = chunk
        return len(chunks)

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]:
        return []


class _FakeEmbedder:
    def __init__(self) -> None:
        self.embed_calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [[float(len(t)), 1.0, 0.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.0]


class _FakeLLMClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        self.calls.append((system, user))
        return json.dumps(self._payload), LLMUsage(model="fake", prompt_tokens=10, completion_tokens=10)

    def stream_complete(self, system: str, user: str) -> Iterator[str | LLMUsage]:
        text, usage = self.complete(system, user)
        yield text
        yield usage


class _SpySemanticCache(SemanticCache):
    def __init__(self) -> None:
        super().__init__()
        self.invalidated_tenants: list[str] = []

    def invalidate_tenant(self, tenant_id: str) -> int:
        self.invalidated_tenants.append(tenant_id)
        return super().invalidate_tenant(tenant_id)


def test_sync_folder_extract_graph_true_writes_nodes_edges_and_chunks(tmp_path: Path) -> None:
    (tmp_path / "design.md").write_text(
        "# Design\nAcme Corp uses Neo4j Aura for graph storage.",
        encoding="utf-8",
    )
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01")

    llm = _FakeLLMClient(
        {
            "entities": [
                {"category": "Organization", "name": "Acme Corp", "summary": "Enterprise platform."},
                {"category": "Database", "name": "Neo4j Aura", "summary": "Cloud graph DB."},
            ],
            "relations": [
                {"source": "Acme Corp", "target": "Neo4j Aura", "relation": "USES"},
            ],
        }
    )
    graph = _FakeGraphStore()
    vectors = _FakeVectorStore()
    embedder = _FakeEmbedder()
    cache = _SpySemanticCache()
    extractor = DynamicGraphExtractor(llm=llm)

    service = DocumentSyncService(
        tenant_id="tenant-a",
        graph=graph,
        vectors=vectors,
        embedder=embedder,
        extractor=extractor,
        cache=cache,
    )

    stats = service.sync_folder(tmp_path, extract_graph=True)

    assert stats["files_processed"] == 1
    assert stats["files_skipped"] == 1
    assert stats["nodes_written"] == 3  # 1 Document + 2 Entity
    assert stats["edges_written"] == 3  # 2 MENTIONS + 1 RELATES_TO
    assert stats["chunks_upserted"] >= 1

    # Verify strict safe Neo4j labels and edge types only
    node_types = {n.entity_type for n in graph.nodes.values()}
    edge_types = {e.relation_type for e in graph.edges.values()}
    assert node_types == {"Document", "Entity"}
    assert edge_types == {"MENTIONS", "RELATES_TO"}

    doc_node = graph.nodes[("tenant-a", "Document", "doc:design.md")]
    assert doc_node.properties["source_pack"] == "documents"
    assert doc_node.properties["path"] == "design.md"

    acme_node = graph.nodes[("tenant-a", "Entity", "ent:acme-corp")]
    assert acme_node.properties["category"] == "Organization"
    assert acme_node.properties["source_pack"] == "documents"

    neo_node = graph.nodes[("tenant-a", "Entity", "ent:neo4j-aura")]
    assert neo_node.properties["category"] == "Database"

    relates_edges = [e for e in graph.edges.values() if e.relation_type == "RELATES_TO"]
    assert len(relates_edges) == 1
    assert relates_edges[0].from_type == "Entity"
    assert relates_edges[0].from_id == "ent:acme-corp"
    assert relates_edges[0].to_type == "Entity"
    assert relates_edges[0].to_id == "ent:neo4j-aura"
    assert relates_edges[0].properties["relation"] == "USES"

    mentions_edges = [e for e in graph.edges.values() if e.relation_type == "MENTIONS"]
    assert {(e.from_id, e.to_id) for e in mentions_edges} == {
        ("doc:design.md", "ent:acme-corp"),
        ("doc:design.md", "ent:neo4j-aura"),
    }

    # Verify vector chunks
    assert len(embedder.embed_calls) == 1
    stored_chunks = list(vectors.chunks.values())
    assert len(stored_chunks) == stats["chunks_upserted"]
    assert all(c.entity_type == "Document" for c in stored_chunks)
    assert all(c.entity_id == "doc:design.md" for c in stored_chunks)
    assert cache.invalidated_tenants == ["tenant-a"]


def test_sync_folder_extract_graph_false_skips_llm_and_writes_docs_only(tmp_path: Path) -> None:
    (tmp_path / "memo.txt").write_text("Quarterly engineering sync notes.", encoding="utf-8")

    llm = _FakeLLMClient(
        {
            "entities": [{"category": "Concept", "name": "Should Not Run", "summary": ""}],
            "relations": [],
        }
    )
    graph = _FakeGraphStore()
    vectors = _FakeVectorStore()
    embedder = _FakeEmbedder()
    extractor = DynamicGraphExtractor(llm=llm)

    service = DocumentSyncService(
        tenant_id="tenant-b",
        graph=graph,
        vectors=vectors,
        embedder=embedder,
        extractor=extractor,
        cache=None,
    )

    stats = service.sync_folder(tmp_path, extract_graph=False)

    assert len(llm.calls) == 0
    assert stats == {
        "files_processed": 1,
        "files_skipped": 0,
        "nodes_written": 1,
        "edges_written": 0,
        "chunks_upserted": 1,
    }
    assert list(graph.nodes.keys()) == [("tenant-b", "Document", "doc:memo.txt")]
    assert len(graph.edges) == 0
    assert len(vectors.chunks) == 1


def test_sync_folder_idempotent_deterministic_ids_and_cache_invalidation(tmp_path: Path) -> None:
    sub = tmp_path / "specs"
    sub.mkdir()
    (sub / "api.txt").write_text("FastAPI powers the Intelligence Layer API.", encoding="utf-8")

    llm = _FakeLLMClient(
        {
            "entities": [
                {"category": "Framework", "name": "FastAPI", "summary": "Python web framework."},
                {"category": "System", "name": "Intelligence Layer", "summary": "GraphRAG backend."},
            ],
            "relations": [
                {"source": "FastAPI", "target": "Intelligence Layer", "relation": "POWERS"},
            ],
        }
    )
    graph = _FakeGraphStore()
    vectors = _FakeVectorStore()
    embedder = _FakeEmbedder()
    cache = _SpySemanticCache()
    cache.set("tenant-c", "what powers the api?", {"answer": "cached"}, tokens_used=100)

    service = DocumentSyncService(
        tenant_id="tenant-c",
        graph=graph,
        vectors=vectors,
        embedder=embedder,
        extractor=DynamicGraphExtractor(llm=llm),
        cache=cache,
    )

    stats_1 = service.sync_folder(tmp_path, extract_graph=True)
    node_ids_1 = [n.entity_id for n in graph.node_batches[0][1]]
    chunk_ids_1 = [c.chunk_id for c in vectors.upsert_calls[0][1]]

    # Cache entry should have been cleared on first sync
    assert not cache.get("tenant-c", "what powers the api?").hit

    stats_2 = service.sync_folder(tmp_path, extract_graph=True)
    node_ids_2 = [n.entity_id for n in graph.node_batches[1][1]]
    chunk_ids_2 = [c.chunk_id for c in vectors.upsert_calls[1][1]]

    assert stats_1 == stats_2
    assert node_ids_1 == node_ids_2
    assert chunk_ids_1 == chunk_ids_2
    # Upserting twice should not grow unique node, edge, or chunk counts
    assert len(graph.nodes) == stats_1["nodes_written"]
    assert len(graph.edges) == stats_1["edges_written"]
    assert len(vectors.chunks) == stats_1["chunks_upserted"]
    # Cache invalidated once per sync
    assert cache.invalidated_tenants == ["tenant-c", "tenant-c"]
    assert cache.get_sync_version("tenant-c") == 2
