from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

from core.models.graph import EvidenceChunk, GraphEdge, GraphNode
from core.observability import traced
from core.optimization.cache import SemanticCache
from core.ports.embedder import Embedder
from core.ports.graph import GraphStore
from core.ports.vector import VectorStore
from packs.documents.extractor import DynamicGraphExtractor
from packs.documents.loader import chunk_document, load_documents_from_folder

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def make_entity_slug(name: str) -> str:
    """Create a deterministic, ASCII-safe slug for an extracted entity name."""
    normalized = " ".join(name.strip().lower().split())
    slug = _SLUG_RE.sub("-", normalized).strip("-")
    if slug:
        return slug
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def make_entity_id(name: str) -> str:
    return f"ent:{make_entity_slug(name)}"


class DocumentSyncService:
    """Idempotently syncs a local documents folder into GraphStore and VectorStore."""

    def __init__(
        self,
        tenant_id: str,
        graph: GraphStore,
        vectors: VectorStore,
        embedder: Embedder,
        extractor: DynamicGraphExtractor | None = None,
        cache: SemanticCache | None = None,
    ) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        self._tenant_id = tenant_id.strip()
        self._graph = graph
        self._vectors = vectors
        self._embedder = embedder
        self._extractor = extractor
        self._cache = cache

    @traced("documents_sync_folder", run_type="chain")
    def sync_folder(
        self,
        folder_path: str | Path,
        extract_graph: bool = True,
        max_docs: int | None = None,
    ) -> dict[str, Any]:
        """Load, chunk, optionally extract entities/relations, and upsert a folder."""
        if max_docs is not None and max_docs <= 0:
            raise ValueError("max_docs must be a positive integer")

        docs, files_skipped = load_documents_from_folder(folder_path)
        if max_docs is not None and len(docs) > max_docs:
            files_skipped += len(docs) - max_docs
            docs = docs[:max_docs]

        nodes_by_key: dict[tuple[str, str], GraphNode] = {}
        edges_by_key: dict[tuple[str, str, str, str, str, str], GraphEdge] = {}
        evidence_chunks: list[EvidenceChunk] = []

        for doc in docs:
            doc_node = GraphNode(
                entity_type="Document",
                entity_id=doc.doc_id,
                properties={
                    "title": doc.file_name,
                    "name": Path(doc.rel_path).stem,
                    "path": doc.rel_path,
                    "extension": doc.extension,
                    "page_count": len(doc.pages),
                    "source_pack": "documents",
                },
            )
            nodes_by_key[("Document", doc.doc_id)] = doc_node

            if extract_graph and self._extractor is not None:
                extraction = self._extractor.extract(doc.rel_path, doc.text)

                for entity in extraction.entities:
                    slug = make_entity_slug(entity.name)
                    ent_id = f"ent:{slug}"
                    ent_key = ("Entity", ent_id)
                    existing = nodes_by_key.get(ent_key)
                    if existing is None:
                        nodes_by_key[ent_key] = GraphNode(
                            entity_type="Entity",
                            entity_id=ent_id,
                            properties={
                                "name": entity.name,
                                "slug": slug,
                                "category": entity.category,
                                "summary": entity.summary,
                                "source_pack": "documents",
                            },
                        )
                    elif not existing.properties.get("summary") and entity.summary:
                        updated_props = dict(existing.properties)
                        updated_props["summary"] = entity.summary
                        nodes_by_key[ent_key] = existing.model_copy(
                            update={"properties": updated_props}
                        )

                    mentions_key = ("MENTIONS", "Document", doc.doc_id, "Entity", ent_id, "")
                    edges_by_key[mentions_key] = GraphEdge(
                        relation_type="MENTIONS",
                        from_type="Document",
                        from_id=doc.doc_id,
                        to_type="Entity",
                        to_id=ent_id,
                        properties={"source_pack": "documents"},
                    )

                for rel in extraction.relations:
                    src_slug = make_entity_slug(rel.source)
                    dst_slug = make_entity_slug(rel.target)
                    src_id = f"ent:{src_slug}"
                    dst_id = f"ent:{dst_slug}"

                    # Ensure both endpoints exist as :Entity nodes before :RELATES_TO edge upsert
                    for ep_name, ep_slug, ep_id in (
                        (rel.source, src_slug, src_id),
                        (rel.target, dst_slug, dst_id),
                    ):
                        ep_key = ("Entity", ep_id)
                        if ep_key not in nodes_by_key:
                            nodes_by_key[ep_key] = GraphNode(
                                entity_type="Entity",
                                entity_id=ep_id,
                                properties={
                                    "name": ep_name,
                                    "slug": ep_slug,
                                    "category": "Concept",
                                    "summary": "",
                                    "source_pack": "documents",
                                },
                            )

                    rel_key = (
                        "RELATES_TO",
                        "Entity",
                        src_id,
                        "Entity",
                        dst_id,
                        rel.relation.strip().lower(),
                    )
                    edges_by_key[rel_key] = GraphEdge(
                        relation_type="RELATES_TO",
                        from_type="Entity",
                        from_id=src_id,
                        to_type="Entity",
                        to_id=dst_id,
                        properties={
                            "relation": rel.relation,
                            "source_pack": "documents",
                        },
                    )

            for chunk in chunk_document(doc):
                evidence_chunks.append(
                    EvidenceChunk(
                        chunk_id=f"{self._tenant_id}:{chunk.chunk_id}",
                        entity_type="Document",
                        entity_id=doc.doc_id,
                        text=chunk.text,
                        title=doc.rel_path,
                    )
                )

        nodes_list = list(nodes_by_key.values())
        edges_list = list(edges_by_key.values())

        nodes_written = (
            self._graph.upsert_nodes(self._tenant_id, nodes_list) if nodes_list else 0
        )
        edges_written = (
            self._graph.upsert_edges(self._tenant_id, edges_list) if edges_list else 0
        )

        chunks_upserted = 0
        if evidence_chunks:
            embeddings = self._embedder.embed([c.text for c in evidence_chunks])
            chunks_upserted = self._vectors.upsert(
                self._tenant_id,
                evidence_chunks,
                embeddings,
            )

        if self._cache is not None:
            self._cache.invalidate_tenant(self._tenant_id)

        logger.info(
            "Document sync complete tenant=%s files=%s skipped=%s nodes=%s edges=%s chunks=%s",
            self._tenant_id,
            len(docs),
            files_skipped,
            nodes_written,
            edges_written,
            chunks_upserted,
        )

        return {
            "files_processed": len(docs),
            "files_skipped": files_skipped,
            "nodes_written": nodes_written,
            "edges_written": edges_written,
            "chunks_upserted": chunks_upserted,
        }
