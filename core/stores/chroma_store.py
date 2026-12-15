from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from core.models.graph import EvidenceChunk


class ChromaVectorStore:
    def __init__(
        self,
        collection_name: str,
        *,
        mode: str = "http",
        host: str = "localhost",
        port: int = 8001,
        path: str = "./data/chroma",
    ) -> None:
        mode_norm = (mode or "http").strip().lower()
        if mode_norm == "persistent":
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=path)
        elif mode_norm == "http":
            self._client = chromadb.HttpClient(host=host, port=port)
        else:
            raise ValueError("CHROMA_MODE must be 'http' or 'persistent'")
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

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
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "tenant_id": tenant_id,
                "entity_type": c.entity_type,
                "entity_id": c.entity_id,
                "url": c.url or "",
                "repo": c.repo or "",
                "title": c.title or "",
            }
            for c in chunks
        ]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        tenant_id: str,
        embedding: list[float],
        *,
        entity_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[EvidenceChunk]:
        where: dict | None
        if entity_ids:
            where = {
                "$and": [
                    {"tenant_id": tenant_id},
                    {"entity_id": {"$in": entity_ids}},
                ]
            }
        else:
            where = {"tenant_id": tenant_id}

        try:
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where=where,
            )
        except Exception:
            # Fallback without entity filter if metadata filter fails / empty
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where={"tenant_id": tenant_id},
            )

        chunks: list[EvidenceChunk] = []
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for i, chunk_id in enumerate(ids):
            meta = metas[i] or {}
            score = max(0.0, 1.0 - float(dists[i])) if i < len(dists) and dists[i] is not None else None
            chunks.append(
                EvidenceChunk(
                    chunk_id=chunk_id,
                    entity_type=str(meta.get("entity_type", "")),
                    entity_id=str(meta.get("entity_id", "")),
                    text=docs[i] or "",
                    url=meta.get("url") or None,
                    repo=meta.get("repo") or None,
                    title=meta.get("title") or None,
                    score=score,
                )
            )
        return chunks
