from pathlib import Path

from core.memory import LongTermMemoryStore


def test_selective_cosine_recall_and_user_tenant_isolation():
    vectors = {
        "user frequently works with repository acme/payments": [1.0, 0.0, 0.0],
        "user prefers concise bullet answers": [0.0, 1.0, 0.0],
        "payments repo status": [0.97, 0.24, 0.0],  # cosine ~0.97
    }
    ltm = LongTermMemoryStore(
        db_path=":memory:",
        embed_fn=lambda t: vectors.get(t.lower(), [0.0, 0.0, 1.0]),
        max_memory_tokens=100,
    )
    ltm.save_fact(tenant_id="t1", user_id="u1", fact="User frequently works with repository acme/payments")
    ltm.save_fact(tenant_id="t1", user_id="u1", fact="User prefers concise bullet answers")
    ltm.save_fact(tenant_id="t1", user_id="u2", fact="User frequently works with repository other/secret")
    ltm.save_fact(tenant_id="t2", user_id="u1", fact="User frequently works with repository acme/payments")

    recalled = ltm.recall(
        tenant_id="t1",
        user_id="u1",
        query="payments repo status",
        top_k=2,
        min_similarity=0.75,
    )
    assert len(recalled) == 1
    assert "acme/payments" in recalled[0].fact
    assert recalled[0].tenant_id == "t1"
    assert recalled[0].user_id == "u1"
    ltm.close()


def test_upsert_deduplication_and_keyword_fallback():
    ltm = LongTermMemoryStore(db_path=":memory:")  # embed_fn=None -> keyword fallback
    ltm.save_fact(tenant_id="t1", user_id="u1", fact="Works on acme/payments", category="repo_focus")
    ltm.save_fact(tenant_id="t1", user_id="u1", fact="Works on   acme/payments", category="repo_focus")

    recalled = ltm.recall(tenant_id="t1", user_id="u1", query="acme/payments")
    assert len(recalled) == 1
    assert recalled[0].category == "repo_focus"
    ltm.close()


def test_format_recalled_enforces_token_cap():
    ltm = LongTermMemoryStore(db_path=":memory:", max_memory_tokens=30)
    ltm.save_fact(tenant_id="t1", user_id="u1", fact="acme/payments " + ("details " * 80))

    items = ltm.recall(tenant_id="t1", user_id="u1", query="acme/payments")
    formatted = ltm.format_recalled(items)
    assert formatted.startswith("Relevant user memory:")
    assert ltm.counter.count(formatted) <= 32
    ltm.close()


def test_sqlite_file_persistence_across_instances(tmp_path: Path):
    db_file = tmp_path / "ltm_test.db"
    ltm1 = LongTermMemoryStore(db_path=db_file)
    ltm1.save_fact(tenant_id="t1", user_id="u1", fact="Prefers bullet summaries", category="preference")
    ltm1.close()

    ltm2 = LongTermMemoryStore(db_path=db_file)
    recalled = ltm2.recall(tenant_id="t1", user_id="u1", query="bullet summaries")
    assert len(recalled) == 1
    assert recalled[0].fact == "Prefers bullet summaries"
    ltm2.close()
