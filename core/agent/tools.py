from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    ok: bool
    summary: str
    data: dict[str, Any]


class AgentToolkit:
    """Multidirectional toolkit wrapping GraphStore, VectorStore, and SyncService.

    Supports both direct invocation and optional LangChain StructuredTool export.
    """

    def __init__(
        self,
        *,
        tenant_id: str,
        graph_search_fn: Callable[[str], dict[str, Any]],
        vector_search_fn: Callable[[str, list[str] | None], list[Any]],
        graph_expand_ids_fn: Callable[[list[str]], dict[str, Any]] | None = None,
        sync_fn: Callable[[list[str] | None], dict[str, Any]] | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self._graph_search_fn = graph_search_fn
        self._vector_search_fn = vector_search_fn
        self._graph_expand_ids_fn = graph_expand_ids_fn
        self._sync_fn = sync_fn

    def search_graph(self, query: str) -> ToolExecutionResult:
        """Forward direction: link entities in Neo4j and expand neighborhood."""
        res = self._graph_search_fn(query)
        nodes = res.get("nodes", [])
        return ToolExecutionResult(
            tool_name="search_graph",
            ok=True,
            summary=f"Found {len(nodes)} graph nodes for query.",
            data=res,
        )

    def search_evidence_and_backlink(
        self,
        query: str,
        entity_ids: list[str] | None = None,
    ) -> ToolExecutionResult:
        """Bidirectional retrieval:
        1. Vector search (scoped to entity_ids if provided, else tenant-wide).
        2. If entity_ids was empty (Graph -> Vector missed), perform Vector -> Graph reverse expansion!
        """
        chunks = self._vector_search_fn(query, entity_ids)
        if not chunks and entity_ids:
            chunks = self._vector_search_fn(query, None)

        reverse_graph: dict[str, Any] = {"nodes": [], "paths": []}
        if chunks and not entity_ids and self._graph_expand_ids_fn is not None:
            discovered_ids = list(
                {
                    eid
                    for c in chunks
                    if (
                        eid := (
                            c.get("entity_id")
                            if isinstance(c, dict)
                            else getattr(c, "entity_id", None)
                        )
                    )
                }
            )
            if discovered_ids:
                reverse_graph = self._graph_expand_ids_fn(discovered_ids)

        return ToolExecutionResult(
            tool_name="search_evidence_and_backlink",
            ok=True,
            summary=(
                f"Retrieved {len(chunks)} evidence chunks"
                + (
                    f" and reverse-expanded {len(reverse_graph.get('nodes', []))} graph nodes."
                    if reverse_graph.get("nodes")
                    else "."
                )
            ),
            data={"chunks": chunks, "reverse_graph": reverse_graph},
        )

    def trigger_repo_sync(self, repos: list[str] | None = None) -> ToolExecutionResult:
        """Write/action task: trigger a live GitHub sync and invalidate stale cache."""
        if self._sync_fn is None:
            return ToolExecutionResult(
                tool_name="trigger_repo_sync",
                ok=False,
                summary="Sync tool is not configured in this environment.",
                data={},
            )
        result = self._sync_fn(repos)
        return ToolExecutionResult(
            tool_name="trigger_repo_sync",
            ok=True,
            summary=(
                f"Synced {result.get('repos_synced', 0)} repo(s): "
                f"{result.get('nodes_upserted', 0)} nodes, "
                f"{result.get('chunks_upserted', 0)} chunks updated."
            ),
            data=result,
        )

    def as_langchain_tools(self) -> list[Any]:
        """Export compact LangChain tools when langchain-core is installed."""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(
                func=lambda query: self.search_graph(query).summary,
                name="search_graph",
                description="Search the Neo4j knowledge graph for repos, commits, PRs, workflows, and owners.",
            ),
            StructuredTool.from_function(
                func=lambda query: self.search_evidence_and_backlink(query).summary,
                name="search_evidence",
                description="Search vector evidence chunks and reverse-link matching entities in the graph.",
            ),
            StructuredTool.from_function(
                func=lambda repos=None: self.trigger_repo_sync(repos).summary,
                name="trigger_repo_sync",
                description="Trigger a fresh GitHub sync into Neo4j and Pinecone and clear stale cache.",
            ),
        ]
