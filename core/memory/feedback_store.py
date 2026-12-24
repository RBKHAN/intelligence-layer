from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

_VALID_RATINGS = frozenset({"up", "down"})


@dataclass(frozen=True)
class FeedbackRecord:
    """Single user feedback event persisted for a tenant/user interaction."""

    feedback_id: str
    tenant_id: str
    user_id: str
    query: str
    answer: str
    rating: str
    correction: str | None = None
    use_case: str | None = None
    route: str | None = None
    cache_invalidated: bool = False
    memory_saved: bool = False
    created_at: str = ""


@dataclass(frozen=True)
class FeedbackStats:
    """Aggregated feedback metrics scoped to a single tenant."""

    total: int
    thumbs_up: int
    thumbs_down: int
    corrections_count: int
    approval_rate: float


class SQLiteFeedbackStore:
    """SQLite-backed store for user thumbs-up/down feedback and corrections."""

    def __init__(self, db_path: str | Path = "./data/feedback.db") -> None:
        raw_path = str(db_path)
        self._is_memory = raw_path == ":memory:"
        self.db_path = Path(raw_path)
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if self._is_memory
            else None
        )
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._memory_conn is None:
                raise RuntimeError("SQLiteFeedbackStore memory connection is closed")
            yield self._memory_conn
            return

        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    feedback_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    rating TEXT NOT NULL,
                    correction TEXT NULL,
                    use_case TEXT NULL,
                    route TEXT NULL,
                    cache_invalidated INTEGER NOT NULL DEFAULT 0,
                    memory_saved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_tenant_created
                ON feedback_events(tenant_id, created_at)
                """
            )
            conn.commit()

    def close(self) -> None:
        """Close the persistent in-memory SQLite connection (no-op for file DBs)."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def record(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        answer: str,
        rating: str,
        correction: str | None = None,
        use_case: str | None = None,
        route: str | None = None,
        cache_invalidated: bool = False,
        memory_saved: bool = False,
    ) -> FeedbackRecord:
        """Validate and persist a feedback event, returning the saved FeedbackRecord."""
        clean_tenant = (tenant_id or "").strip()
        if not clean_tenant:
            raise ValueError("tenant_id must not be blank")

        clean_user = (user_id or "").strip()
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("query must not be blank")

        clean_answer = (answer or "").strip()
        clean_rating = (rating or "").strip().lower()
        if clean_rating not in _VALID_RATINGS:
            raise ValueError("rating must be 'up' or 'down'")

        clean_correction = (correction or "").strip() or None
        clean_use_case = (use_case or "").strip() or None
        clean_route = (route or "").strip() or None
        cache_flag = bool(cache_invalidated)
        memory_flag = bool(memory_saved)

        feedback_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO feedback_events (
                    feedback_id,
                    tenant_id,
                    user_id,
                    query,
                    answer,
                    rating,
                    correction,
                    use_case,
                    route,
                    cache_invalidated,
                    memory_saved,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    feedback_id,
                    clean_tenant,
                    clean_user,
                    clean_query,
                    clean_answer,
                    clean_rating,
                    clean_correction,
                    clean_use_case,
                    clean_route,
                    int(cache_flag),
                    int(memory_flag),
                    created_at,
                ),
            )
            conn.commit()

        return FeedbackRecord(
            feedback_id=feedback_id,
            tenant_id=clean_tenant,
            user_id=clean_user,
            query=clean_query,
            answer=clean_answer,
            rating=clean_rating,
            correction=clean_correction,
            use_case=clean_use_case,
            route=clean_route,
            cache_invalidated=cache_flag,
            memory_saved=memory_flag,
            created_at=created_at,
        )

    def list_recent(
        self,
        tenant_id: str,
        user_id: str | None = None,
        limit: int = 20,
    ) -> list[FeedbackRecord]:
        """List recent feedback events for a tenant (and optional user), newest first."""
        clean_tenant = (tenant_id or "").strip()
        if not clean_tenant:
            return []

        clamped_limit = max(1, min(int(limit), 200))

        with self._connection() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT
                        feedback_id, tenant_id, user_id, query, answer, rating,
                        correction, use_case, route, cache_invalidated, memory_saved, created_at
                    FROM feedback_events
                    WHERE tenant_id = ? AND user_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (clean_tenant, user_id.strip(), clamped_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        feedback_id, tenant_id, user_id, query, answer, rating,
                        correction, use_case, route, cache_invalidated, memory_saved, created_at
                    FROM feedback_events
                    WHERE tenant_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (clean_tenant, clamped_limit),
                ).fetchall()

        return [
            FeedbackRecord(
                feedback_id=row[0],
                tenant_id=row[1],
                user_id=row[2],
                query=row[3],
                answer=row[4],
                rating=row[5],
                correction=row[6],
                use_case=row[7],
                route=row[8],
                cache_invalidated=bool(row[9]),
                memory_saved=bool(row[10]),
                created_at=row[11],
            )
            for row in rows
        ]

    def get_stats(self, tenant_id: str) -> FeedbackStats:
        """Return aggregated feedback stats strictly scoped to ``tenant_id``."""
        clean_tenant = (tenant_id or "").strip()
        if not clean_tenant:
            return FeedbackStats(
                total=0,
                thumbs_up=0,
                thumbs_down=0,
                corrections_count=0,
                approval_rate=0.0,
            )

        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END), 0),
                    COALESCE(
                        SUM(CASE WHEN correction IS NOT NULL AND TRIM(correction) != '' THEN 1 ELSE 0 END),
                        0
                    )
                FROM feedback_events
                WHERE tenant_id = ?
                """,
                (clean_tenant,),
            ).fetchone()

        total = int(row[0]) if row else 0
        thumbs_up = int(row[1]) if row else 0
        thumbs_down = int(row[2]) if row else 0
        corrections_count = int(row[3]) if row else 0
        approval_rate = 0.0 if total == 0 else round(thumbs_up / total, 4)

        return FeedbackStats(
            total=total,
            thumbs_up=thumbs_up,
            thumbs_down=thumbs_down,
            corrections_count=corrections_count,
            approval_rate=approval_rate,
        )
