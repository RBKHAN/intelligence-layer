from typing import Any, Protocol

from core.models.graph import GraphEdge, GraphNode


class GraphStore(Protocol):
    def upsert_nodes(self, tenant_id: str, nodes: list[GraphNode]) -> int: ...

    def upsert_edges(self, tenant_id: str, edges: list[GraphEdge]) -> int: ...

    def find_entities(
        self,
        tenant_id: str,
        entity_type: str,
        *,
        name_contains: str | None = None,
        properties: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[GraphNode]: ...

    def expand(
        self,
        tenant_id: str,
        entity_type: str,
        entity_id: str,
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> tuple[list[GraphNode], list[GraphEdge], list[str]]: ...
