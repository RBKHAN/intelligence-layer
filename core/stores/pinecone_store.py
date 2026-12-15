from __future__ import annotations

import logging
import time
from typing import Any

from pinecone import Pinecone, ServerlessSpec

from core.models.graph import EvidenceChunk

logger = logging.getLogger(__name__)

# Pinecone metadata value size is limited; keep evidence text bounded.
_MAX_TEXT_CHARS = 8_000


class PineconeVectorStore:
    """Cloud vector store implementing the VectorStore port."""

    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        dimension: int = 384,
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "cosine",
        create_if_missing: bool = True,
    ) -> None:
        if not api_key.strip():
            raise ValueError("PINECONE_API_KEY is required")
        if not index_name.strip():
            raise ValueError("PINECONE_INDEX is required")

        self._dimension = dimension
        self._pc = Pinecone(api_key=api_key.strip())
        self._index_name = index_name.strip()

        if create_if_missing:
            self._ensure_index(cloud=cloud, region=region, metric=metric)

        self._index = self._pc.Index(self._index_name)

    def _ensure_index(self, *, cloud: str, region: str, metric: str) -> None:
        listed = self._pc.list_indexes()
        if hasattr(listed, "names"):
            existing = set(listed.names())
        else:
            existing = {
                (idx["name"] if isinstance(idx, dict) else getattr(idx, "name", str(idx)))
                for idx in listed
            }
        if self._index_name in existing:
            return
        logger.info(
            "Creating Pinecone index %s (dim=%s, metric=%s, %s/%s)",
            self._index_name,
            self._dimension,
            metric,
            cloud,
            region,
        )
        self._pc.create_index(
            name=self._index_name,
            dimension=self._dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        # Wait until ready (serverless create is usually fast)
        for _ in range(60):
            desc = self._pc.describe_index(self._index_name)
            status = getattr(desc, "status", None)
            ready = False
            if isinstance(status, dict):
                ready = bool(status.get("ready"))
            else:
                ready = bool(getattr(status, "ready", False))
            if ready:
                return
            time.sleep(1)
        logger.warning("Pinecone index %s create timed out waiting for ready", self._index_name)

    def upsert(
        self,
        tenant_id: str,
        chunks: list[EvidenceChunk],
        embeddings: list[list[float]],
    ) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")

        vectors: list[dict[str, Any]] = []
        for chunk, values in zip(chunks, embeddings, strict=True):
            if len(values) != self._dimension:
                raise ValueError(
                    f"embedding dim {len(values)} != index dim {self._dimension} "
                    f"(chunk_id={chunk.chunk_id})"
                )
            text = (chunk.text or "")[:_MAX_TEXT_CHARS]
            vectors.append(
                {
                    "id": chunk.chunk_id,
                    "values": values,
                    "metadata": {
                        "tenant_id": tenant_id,
                        "entity_type": chunk.entity_type or "",
                        "entity_id": chunk.entity_id or "",
                        "url": chunk.url or "",
                        "repo": chunk.repo or "",
                        "title": chunk.title or "",
                        "text": text,
                    },
                }
            )

        # Pinecone recommends batches; keep under ~100 for free-tier safety
        batch_size = 100
        total = 0
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i : i + batch_size]
            self._index.upsert(vectors=batch, namespace=tenant_id)
            total += len(batch)
        return total

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]:
        filt: dict[str, Any] | None = None
        if entity_ids:
            filt = {"entity_id": {"$in": list(entity_ids)}}

        try:
            result = self._index.query(
                vector=embedding,
                top_k=top_k,
                namespace=tenant_id,
                filter=filt,
                include_metadata=True,
            )
        except Exception:
            logger.exception("Pinecone query with entity filter failed; retrying tenant-only")
            result = self._index.query(
                vector=embedding,
                top_k=top_k,
                namespace=tenant_id,
                include_metadata=True,
            )

        matches = getattr(result, "matches", None) or []
        chunks: list[EvidenceChunk] = []
        for match in matches:
            meta = getattr(match, "metadata", None) or {}
            raw_score = getattr(match, "score", None)
            chunks.append(
                EvidenceChunk(
                    chunk_id=str(getattr(match, "id", "")),
                    entity_type=str(meta.get("entity_type", "")),
                    entity_id=str(meta.get("entity_id", "")),
                    text=str(meta.get("text", "")),
                    url=meta.get("url") or None,
                    repo=meta.get("repo") or None,
                    title=meta.get("title") or None,
                    score=float(raw_score) if raw_score is not None else None,
                )
            )
        return chunks
