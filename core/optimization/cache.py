from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class CacheEntry:
    query: str
    query_hash: str
    embedding: np.ndarray | None
    payload: dict[str, Any]
    created_at: float
    expires_at: float
    sync_version: int
    tokens_saved_per_hit: int = 0


@dataclass
class CacheLookupResult:
    hit: bool
    tier: str | None = None  # "L1_EXACT" | "L2_SEMANTIC"
    similarity: float = 0.0
    payload: dict[str, Any] | None = None


class SemanticCache:
    """Two-tier (L1 Exact + L2 Cosine Semantic) TTL cache scoped by tenant & sync_version."""

    def __init__(
        self,
        *,
        embed_fn: Callable[[str], list[float]] | None = None,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 1800,
        max_entries_per_tenant: int = 500,
    ) -> None:
        self._embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_tenant = max_entries_per_tenant

        # tenant_id -> {query_hash: CacheEntry}
        self._store: dict[str, dict[str, CacheEntry]] = {}
        self._sync_versions: dict[str, int] = {}

        # Telemetry counters
        self._l1_hits = 0
        self._l2_hits = 0
        self._misses = 0
        self._tokens_saved = 0

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join((query or "").strip().lower().split())

    @classmethod
    def _hash_query(cls, query: str) -> str:
        return hashlib.sha256(cls._normalize(query).encode("utf-8")).hexdigest()

    @staticmethod
    def _to_unit_vector(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr

    def get_sync_version(self, tenant_id: str) -> int:
        return self._sync_versions.get(tenant_id, 0)

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Bump sync_version and clear cached entries for a tenant after /v1/sync."""
        new_version = self.get_sync_version(tenant_id) + 1
        self._sync_versions[tenant_id] = new_version
        self._store.pop(tenant_id, None)
        return new_version

    def _evict_expired(self, tenant_id: str, now: float) -> dict[str, CacheEntry]:
        bucket = self._store.get(tenant_id, {})
        current_ver = self.get_sync_version(tenant_id)
        expired_keys = [
            k
            for k, entry in bucket.items()
            if entry.expires_at <= now or entry.sync_version != current_ver
        ]
        for k in expired_keys:
            bucket.pop(k, None)
        return bucket

    def get(self, tenant_id: str, query: str) -> CacheLookupResult:
        now = time.monotonic()
        bucket = self._evict_expired(tenant_id, now)
        if not bucket:
            self._misses += 1
            return CacheLookupResult(hit=False)

        # L1: Exact normalized hash match (0ms, 0 embeddings)
        qhash = self._hash_query(query)
        exact = bucket.get(qhash)
        if exact is not None:
            self._l1_hits += 1
            self._tokens_saved += exact.tokens_saved_per_hit
            return CacheLookupResult(
                hit=True,
                tier="L1_EXACT",
                similarity=1.0,
                payload=exact.payload,
            )

        # L2: Cosine similarity over cached query embeddings
        if self._embed_fn is not None:
            q_vec = self._to_unit_vector(self._embed_fn(query))
            best_score = -1.0
            best_entry: CacheEntry | None = None
            for entry in bucket.values():
                if entry.embedding is None:
                    continue
                score = float(np.dot(q_vec, entry.embedding))
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_entry is not None and best_score >= self.similarity_threshold:
                self._l2_hits += 1
                self._tokens_saved += best_entry.tokens_saved_per_hit
                return CacheLookupResult(
                    hit=True,
                    tier="L2_SEMANTIC",
                    similarity=round(best_score, 4),
                    payload=best_entry.payload,
                )

        self._misses += 1
        return CacheLookupResult(hit=False)

    def set(
        self,
        tenant_id: str,
        query: str,
        payload: dict[str, Any],
        *,
        tokens_used: int = 0,
    ) -> None:
        now = time.monotonic()
        bucket = self._store.setdefault(tenant_id, {})
        self._evict_expired(tenant_id, now)

        # Evict oldest entry if tenant bucket is full
        if len(bucket) >= self.max_entries_per_tenant:
            oldest_key = min(bucket, key=lambda k: bucket[k].created_at)
            bucket.pop(oldest_key, None)

        qhash = self._hash_query(query)
        embedding = (
            self._to_unit_vector(self._embed_fn(query)) if self._embed_fn is not None else None
        )
        bucket[qhash] = CacheEntry(
            query=query,
            query_hash=qhash,
            embedding=embedding,
            payload=payload,
            created_at=now,
            expires_at=now + self.ttl_seconds,
            sync_version=self.get_sync_version(tenant_id),
            tokens_saved_per_hit=tokens_used,
        )

    def stats(self) -> dict[str, Any]:
        total_hits = self._l1_hits + self._l2_hits
        total = total_hits + self._misses
        hit_rate = round((total_hits / total) * 100, 1) if total else 0.0
        cached_items = sum(len(b) for b in self._store.values())
        return {
            "cached_items": cached_items,
            "l1_exact_hits": self._l1_hits,
            "l2_semantic_hits": self._l2_hits,
            "misses": self._misses,
            "hit_rate_pct": hit_rate,
            "estimated_tokens_saved": self._tokens_saved,
        }
