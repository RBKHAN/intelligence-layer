from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from core.memory.feedback_store import FeedbackRecord, FeedbackStats, SQLiteFeedbackStore


def test_record_up_down_correction_and_whitespace_normalization() -> None:
    store = SQLiteFeedbackStore(":memory:")
    try:
        up_rec = store.record(
            tenant_id="tenant-1",
            user_id="alice",
            query="  What changed in auth.py?  ",
            answer="  Timeout increased to 15s.  ",
            rating="UP",
            correction="   \t\n  ",
            use_case="github",
            route="hybrid_rag",
            cache_invalidated=False,
            memory_saved=False,
        )
        assert isinstance(up_rec, FeedbackRecord)
        assert up_rec.feedback_id
        assert up_rec.rating == "up"
        assert up_rec.query == "What changed in auth.py?"
        assert up_rec.answer == "Timeout increased to 15s."
        assert up_rec.correction is None
        assert up_rec.use_case == "github"
        assert up_rec.route == "hybrid_rag"
        assert up_rec.cache_invalidated is False
        assert up_rec.memory_saved is False
        # Must be valid ISO-8601 UTC timestamp
        parsed_ts = datetime.fromisoformat(up_rec.created_at)
        assert parsed_ts.tzinfo is not None

        down_rec = store.record(
            tenant_id="tenant-1",
            user_id="alice",
            query="What is the SLA in policy.pdf?",
            answer="SLA is 99%.",
            rating="down",
            correction="  SLA is actually 99.95% per page 3.  ",
            use_case="documents",
            route="hybrid_rag",
            cache_invalidated=True,
            memory_saved=True,
        )
        assert down_rec.rating == "down"
        assert down_rec.correction == "SLA is actually 99.95% per page 3."
        assert down_rec.cache_invalidated is True
        assert down_rec.memory_saved is True

        recent = store.list_recent("tenant-1")
        assert [r.feedback_id for r in recent] == [down_rec.feedback_id, up_rec.feedback_id]
    finally:
        store.close()


def test_record_validation_errors_on_invalid_rating_and_blank_query() -> None:
    store = SQLiteFeedbackStore(":memory:")
    try:
        with pytest.raises(ValueError, match="rating"):
            store.record(
                tenant_id="tenant-1",
                user_id="alice",
                query="Valid question?",
                answer="Valid answer.",
                rating="neutral",
            )

        with pytest.raises(ValueError, match="query"):
            store.record(
                tenant_id="tenant-1",
                user_id="alice",
                query="   \n\t  ",
                answer="Valid answer.",
                rating="up",
            )

        with pytest.raises(ValueError, match="tenant_id"):
            store.record(
                tenant_id="  ",
                user_id="alice",
                query="Valid question?",
                answer="Valid answer.",
                rating="up",
            )
    finally:
        store.close()


def test_tenant_and_user_isolation_and_limit_clamping() -> None:
    store = SQLiteFeedbackStore(":memory:")
    try:
        r1 = store.record("tenant-a", "alice", "Q1", "A1", "up")
        r2 = store.record("tenant-a", "bob", "Q2", "A2", "down", correction="Fix A2")
        r3 = store.record("tenant-b", "alice", "Q3", "A3", "up")

        # Tenant isolation in list_recent
        a_all = store.list_recent("tenant-a")
        assert [r.feedback_id for r in a_all] == [r2.feedback_id, r1.feedback_id]

        b_all = store.list_recent("tenant-b")
        assert [r.feedback_id for r in b_all] == [r3.feedback_id]

        # User isolation within tenant
        a_alice = store.list_recent("tenant-a", user_id="alice")
        assert [r.feedback_id for r in a_alice] == [r1.feedback_id]
        a_bob = store.list_recent("tenant-a", user_id="bob")
        assert [r.feedback_id for r in a_bob] == [r2.feedback_id]

        # Limit clamped to >= 1 and <= 200
        assert len(store.list_recent("tenant-a", limit=0)) == 1
        assert len(store.list_recent("tenant-a", limit=999)) == 2

        # Tenant isolation in get_stats
        stats_a = store.get_stats("tenant-a")
        assert stats_a == FeedbackStats(
            total=2,
            thumbs_up=1,
            thumbs_down=1,
            corrections_count=1,
            approval_rate=0.5,
        )
        stats_b = store.get_stats("tenant-b")
        assert stats_b == FeedbackStats(
            total=1,
            thumbs_up=1,
            thumbs_down=0,
            corrections_count=0,
            approval_rate=1.0,
        )
    finally:
        store.close()


def test_stats_on_empty_store_and_mixed_ratings() -> None:
    store = SQLiteFeedbackStore(":memory:")
    try:
        empty_stats = store.get_stats("tenant-empty")
        assert empty_stats == FeedbackStats(
            total=0,
            thumbs_up=0,
            thumbs_down=0,
            corrections_count=0,
            approval_rate=0.0,
        )

        store.record("tenant-mix", "u1", "Q1", "A1", "up")
        store.record("tenant-mix", "u2", "Q2", "A2", "up")
        store.record("tenant-mix", "u1", "Q3", "A3", "down", correction="Actual value is 42")

        mix_stats = store.get_stats("tenant-mix")
        assert mix_stats == FeedbackStats(
            total=3,
            thumbs_up=2,
            thumbs_down=1,
            corrections_count=1,
            approval_rate=0.6667,
        )
    finally:
        store.close()


def test_file_backed_sqlite_persistence_across_instances(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "dir" / "feedback.db"

    store_1 = SQLiteFeedbackStore(str(db_file))
    saved_1 = store_1.record(
        tenant_id="tenant-persist",
        user_id="dev-1",
        query="List synced documents",
        answer="contract.pdf",
        rating="up",
        use_case="documents",
        route="graph_only",
    )
    saved_2 = store_1.record(
        tenant_id="tenant-persist",
        user_id="dev-2",
        query="Who owns auth.py?",
        answer="Unknown",
        rating="down",
        correction="Platform team owns auth.py",
        use_case="github",
        route="graph_only",
        cache_invalidated=True,
        memory_saved=True,
    )
    store_1.close()

    assert db_file.exists()

    # Open a brand-new instance against the same SQLite file
    store_2 = SQLiteFeedbackStore(str(db_file))
    try:
        recent = store_2.list_recent("tenant-persist")
        assert [r.feedback_id for r in recent] == [saved_2.feedback_id, saved_1.feedback_id]
        assert recent[0].correction == "Platform team owns auth.py"
        assert recent[0].cache_invalidated is True
        assert recent[0].memory_saved is True
        assert recent[1].correction is None

        stats = store_2.get_stats("tenant-persist")
        assert stats == FeedbackStats(
            total=2,
            thumbs_up=1,
            thumbs_down=1,
            corrections_count=1,
            approval_rate=0.5,
        )
    finally:
        store_2.close()
