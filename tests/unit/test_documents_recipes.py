from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.models.graph import GraphEdge, GraphNode
from packs.documents.recipes import link_document_entities


@dataclass(frozen=True)
class _FindCall:
    tenant_id: str
    entity_type: str
    name_contains: str | None
    properties: dict[str, Any] | None
    limit: int


class _FakeGraphStore:
    def __init__(self, nodes: list[GraphNode] | None = None) -> None:
        self._nodes = list(nodes or [])
        self.calls: list[_FindCall] = []

    def upsert_nodes(self, tenant_id: str, nodes: list[GraphNode]) -> int:
        return len(nodes)

    def upsert_edges(self, tenant_id: str, edges: list[GraphEdge]) -> int:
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
        self.calls.append(
            _FindCall(
                tenant_id=tenant_id,
                entity_type=entity_type,
                name_contains=name_contains,
                properties=properties,
                limit=limit,
            )
        )
        matches: list[GraphNode] = []
        q = (name_contains or "").lower()
        for node in self._nodes:
            if node.entity_type != entity_type:
                continue
            if name_contains is not None:
                haystack = " ".join(
                    str(v)
                    for v in (
                        node.entity_id,
                        node.properties.get("name", ""),
                        node.properties.get("path", ""),
                        node.properties.get("title", ""),
                        node.properties.get("slug", ""),
                    )
                ).lower()
                if q not in haystack:
                    continue
            matches.append(node)
            if len(matches) >= limit:
                break
        return matches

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


def test_explicit_filename_matching_hits_document() -> None:
    pdf_node = GraphNode(
        entity_type="Document",
        entity_id="doc:reports/q4_results.pdf",
        properties={"path": "reports/q4_results.pdf", "title": "q4_results.pdf"},
    )
    docx_node = GraphNode(
        entity_type="Document",
        entity_id="doc:specs/onboarding.docx",
        properties={"path": "specs/onboarding.docx", "title": "onboarding.docx"},
    )
    md_node = GraphNode(
        entity_type="Document",
        entity_id="doc:architecture.md",
        properties={"path": "architecture.md", "title": "architecture.md"},
    )
    graph = _FakeGraphStore([pdf_node, docx_node, md_node])

    linked = link_document_entities(
        "t1",
        "Compare reports/q4_results.pdf with onboarding.docx and architecture.md",
        graph,
    )

    assert [n.entity_id for n in linked[:3]] == [
        "doc:reports/q4_results.pdf",
        "doc:specs/onboarding.docx",
        "doc:architecture.md",
    ]
    # First three calls must be Document lookups for the explicit filenames
    doc_calls = graph.calls[:3]
    assert [(c.entity_type, c.name_contains, c.limit) for c in doc_calls] == [
        ("Document", "reports/q4_results.pdf", 5),
        ("Document", "onboarding.docx", 5),
        ("Document", "architecture.md", 5),
    ]


def test_quoted_and_capitalized_phrases_hit_entity() -> None:
    acme = GraphNode(
        entity_type="Entity",
        entity_id="ent:acme-corp",
        properties={"name": "Acme Corp", "category": "Organization"},
    )
    sarah = GraphNode(
        entity_type="Entity",
        entity_id="ent:sarah-johnson",
        properties={"name": "Sarah Johnson", "category": "Person"},
    )
    project = GraphNode(
        entity_type="Entity",
        entity_id="ent:apollo-zero",
        properties={"name": "apollo zero", "category": "Project"},
    )
    graph = _FakeGraphStore([acme, sarah, project])

    linked = link_document_entities(
        "t1",
        'Explain Sarah Johnson role at Acme Corp and "apollo zero" deliverables',
        graph,
    )

    assert [n.entity_id for n in linked] == [
        "ent:apollo-zero",
        "ent:sarah-johnson",
        "ent:acme-corp",
    ]
    entity_phrase_calls = [
        (c.entity_type, c.name_contains, c.limit) for c in graph.calls[:3]
    ]
    assert entity_phrase_calls == [
        ("Entity", "apollo zero", 5),
        ("Entity", "Sarah Johnson", 5),
        ("Entity", "Acme Corp", 5),
    ]


def test_stopword_filtering_and_twelve_token_cap() -> None:
    graph = _FakeGraphStore([])

    # First verify stopwords alone trigger zero token queries (not a listing query either)
    link_document_entities(
        "t1",
        "explain tell about document page section summary summarize",
        graph,
    )
    assert graph.calls == []

    # Verify stopwords are excluded and tokens are capped at 12 unique values
    many_tokens = " ".join(f"alpha{i:02d}" for i in range(1, 20))
    query = f"please explain documents pdfs pages {many_tokens} alpha01 alpha02"
    link_document_entities("t1", query, graph)

    queried_tokens: list[str] = []
    for call in graph.calls:
        assert call.name_contains is not None
        if call.name_contains not in queried_tokens:
            queried_tokens.append(call.name_contains)

    assert len(queried_tokens) == 12
    assert queried_tokens == [f"alpha{i:02d}" for i in range(1, 13)]
    for forbidden in ("please", "explain", "documents", "pdfs", "pages"):
        assert forbidden not in queried_tokens
    # Each of the 12 tokens searches both Entity and Document with limit=5
    assert len(graph.calls) == 24
    assert all(c.limit == 5 for c in graph.calls)


def test_deduplication_and_max_results_cap() -> None:
    # Same node returned by filename lookup, phrase lookup, and token lookup
    shared_doc = GraphNode(
        entity_type="Document",
        entity_id="doc:roadmap.md",
        properties={"path": "roadmap.md", "title": "roadmap.md"},
    )
    entities = [
        GraphNode(
            entity_type="Entity",
            entity_id=f"ent:alpha-{i}",
            properties={"name": f"Alpha {i}"},
        )
        for i in range(10)
    ]
    graph = _FakeGraphStore([shared_doc, *entities])

    # Deduplication check: roadmap.md appears only once
    deduped = link_document_entities("t1", "roadmap.md roadmap", graph)
    assert [n.entity_id for n in deduped] == ["doc:roadmap.md"]

    # max_results cap check: stops at exact cap
    graph.calls.clear()
    capped = link_document_entities("t1", "roadmap.md alpha", graph, max_results=3)
    assert len(capped) == 3
    assert capped[0].entity_id == "doc:roadmap.md"
    assert len({(n.entity_type, n.entity_id) for n in capped}) == 3


def test_broad_listing_fallback_triggers_only_when_appropriate() -> None:
    docs = [
        GraphNode(
            entity_type="Document",
            entity_id=f"doc:file_{i}.pdf",
            properties={"path": f"file_{i}.pdf", "title": f"file_{i}.pdf"},
        )
        for i in range(5)
    ]
    graph = _FakeGraphStore(docs)

    for listing_query in (
        "list all documents",
        "what files do we have?",
        "show uploaded pdfs",
        "summarize all documents",
    ):
        graph.calls.clear()
        linked = link_document_entities("t1", listing_query, graph, max_results=4)
        assert len(linked) == 4
        assert all(n.entity_type == "Document" for n in linked)
        assert graph.calls[-1].entity_type == "Document"
        assert graph.calls[-1].name_contains is None
        assert graph.calls[-1].limit == 4

    # Unrelated specific query with zero matches must NOT trigger broad fallback
    graph.calls.clear()
    unrelated = link_document_entities("t1", "Who invented quantum teleportation?", graph)
    assert unrelated == []
    assert all(c.name_contains is not None for c in graph.calls)


def test_blank_or_whitespace_query_returns_empty_without_graph_calls() -> None:
    graph = _FakeGraphStore(
        [
            GraphNode(
                entity_type="Document",
                entity_id="doc:any.txt",
                properties={"path": "any.txt"},
            )
        ]
    )

    assert link_document_entities("t1", "", graph) == []
    assert link_document_entities("t1", "   \n\t  ", graph) == []
    assert graph.calls == []
