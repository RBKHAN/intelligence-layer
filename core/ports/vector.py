from typing import Protocol

from core.models.graph import EvidenceChunk


class VectorStore(Protocol):
    def upsert(
        self,
        tenant_id: str,
        chunks: list[EvidenceChunk],
        embeddings: list[list[float]],
    ) -> int: ...

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]: ...
