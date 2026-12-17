from pathlib import Path

from core.memory.short_term import ShortTermMemoryManager


def test_prunes_old_tool_dumps_and_enforces_token_budget():
    stm = ShortTermMemoryManager(
        db_path=":memory:",
        max_history_tokens=180,
        keep_recent_messages=4,
    )
    stm.add_message("s1", "user", "What failed in CI?")
    stm.add_message("s1", "tool", "HUGE_RAW_JSON_DUMP " * 200)
    stm.add_message("s1", "assistant", "Workflow build-ci failed on main.")
    stm.add_message("s1", "user", "Who owns that repo?")
    stm.add_message("s1", "assistant", "The platform team owns acme/payments.")

    history = stm.get_optimized_history("s1")
    assert "HUGE_RAW_JSON_DUMP" not in history
    assert stm.counter.count(history) <= 185
    stm.close()


def test_session_isolation_and_clear():
    stm = ShortTermMemoryManager(db_path=":memory:")
    stm.add_message("s1", "user", "Secret question for session 1")
    stm.add_message("s2", "user", "Normal question for session 2")

    assert "Secret question" not in stm.get_optimized_history("s2")
    stm.clear_session("s1")
    assert stm.get_raw_messages("s1") == []
    assert len(stm.get_raw_messages("s2")) == 1
    stm.close()


def test_older_turns_are_compressed_into_summary_header():
    stm = ShortTermMemoryManager(
        db_path=":memory:",
        max_history_tokens=220,
        keep_recent_messages=2,
    )
    for i in range(6):
        stm.add_message("s1", "user", f"Question {i} about acme/payments")
        stm.add_message("s1", "assistant", f"Answer {i} about workflow status")

    history = stm.get_optimized_history("s1")
    assert "Earlier context summary:" in history
    assert "Question 5" in history
    stm.close()


def test_sqlite_file_persistence_across_instances(tmp_path: Path):
    db_file = tmp_path / "stm_test.db"
    stm1 = ShortTermMemoryManager(db_path=db_file)
    stm1.add_message("persisted", "user", "Remember PR #42")
    stm1.close()

    stm2 = ShortTermMemoryManager(db_path=db_file)
    messages = stm2.get_raw_messages("persisted")
    assert len(messages) == 1
    assert messages[0].content == "Remember PR #42"
    stm2.close()
