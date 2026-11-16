from core.intent import chitchat_reply, needs_retrieval


def test_greetings_skip_retrieval() -> None:
    assert needs_retrieval("hello") is False
    assert needs_retrieval("Hi!") is False
    assert needs_retrieval("thanks") is False
    assert needs_retrieval("what can you do") is False


def test_github_questions_need_retrieval() -> None:
    assert needs_retrieval("what files exist in AI-Dietician-Server?") is True
    assert needs_retrieval("any commits in AliHaider1415/AI-Dietician-Server?") is True
    assert needs_retrieval("who owns the repo") is True


def test_chitchat_reply_is_friendly() -> None:
    text = chitchat_reply("hello")
    assert "GitHub" in text or "synced" in text.lower()
