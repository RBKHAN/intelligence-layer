from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from core.tokens import TokenCounter


@dataclass(frozen=True)
class LongTermMemoryItem:
    memory_id: int
    tenant_id: str
    user_id: str
    fact: str
    category: str
    similarity: float = 1.0


class LongTermMemoryStore:
    """Cross-session semantic memory keyed by (tenant_id, user_id).

    Enforces selective top-k cosine recall within a strict token budget (never bulk-dumps).
    """

    def __init__(
        self,
        db_path: str | Path = "./data/long_term_memory.db",
        *,
        embed_fn: Callable[[str], list[float]] | None = None,
        max_memory_tokens: int = 150,
        counter: TokenCounter | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._embed_fn = embed_fn
        self.max_memory_tokens = max_memory_tokens
        self.counter = counter or TokenCounter()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS long_term_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                fact TEXT NOT NULL,
                category TEXT NOT NULL,
                embedding_json TEXT,
                updated_at REAL NOT NULL,
                UNIQUE(tenant_id, user_id, fact)
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ltm_tenant_user ON long_term_memories(tenant_id, user_id)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _unit(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr

    def save_fact(
        self,
        *,
        tenant_id: str,
        user_id: str,
        fact: str,
        category: str = "preference",
    ) -> None:
        clean_fact = " ".join((fact or "").strip().split())
        if not tenant_id or not user_id or not clean_fact:
            return
        emb_json = None
        if self._embed_fn is not None:
            emb_json = json.dumps(self._unit(self._embed_fn(clean_fact)).tolist())

        self._conn.execute(
            """
            INSERT INTO long_term_memories (tenant_id, user_id, fact, category, embedding_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, user_id, fact)
            DO UPDATE SET category = excluded.category,
                          embedding_json = excluded.embedding_json,
                          updated_at = excluded.updated_at
            """,
            (tenant_id, user_id, clean_fact, category, emb_json, time.time()),
        )
        self._conn.commit()

    def recall(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        top_k: int = 2,
        min_similarity: float = 0.72,
    ) -> list[LongTermMemoryItem]:
        if not tenant_id or not user_id:
            return []
        rows = self._conn.execute(
            """
            SELECT id, fact, category, embedding_json
            FROM long_term_memories
            WHERE tenant_id = ? AND user_id = ?
            ORDER BY updated_at DESC
            """,
            (tenant_id, user_id),
        ).fetchall()
        if not rows:
            return []

        if self._embed_fn is None:
            # Keyword fallback when no embedder is configured
            q_words = set(query.lower().split())
            scored: list[LongTermMemoryItem] = []
            for mid, fact, cat, _ in rows:
                overlap = len(q_words & set(fact.lower().split()))
                if overlap > 0:
                    scored.append(
                        LongTermMemoryItem(mid, tenant_id, user_id, fact, cat, similarity=1.0)
                    )
            return scored[:top_k]

        q_vec = self._unit(self._embed_fn(query))
        matches: list[LongTermMemoryItem] = []
        for mid, fact, cat, emb_json in rows:
            if not emb_json:
                continue
            vec = np.asarray(json.loads(emb_json), dtype=np.float32)
            sim = float(np.dot(q_vec, vec))
            if sim >= min_similarity:
                matches.append(
                    LongTermMemoryItem(
                        memory_id=mid,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        fact=fact,
                        category=cat,
                        similarity=round(sim, 4),
                    )
                )

        matches.sort(key=lambda m: m.similarity, reverse=True)
        return matches[:top_k]

    def format_recalled(self, items: list[LongTermMemoryItem]) -> str:
        if not items:
            return ""
        lines = [f"- [{m.category}] {m.fact}" for m in items]
        block = "Relevant user memory:\n" + "\n".join(lines)
        return self.counter.truncate(block, self.max_memory_tokens)
