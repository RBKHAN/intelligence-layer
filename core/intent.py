from __future__ import annotations

import re

# Queries that should not hit Neo4j / Chroma.
_CHITCHAT_RE = re.compile(
    r"""^\s*(
        hi+|hello+|hey+|yo+|sup|
        good\s*(morning|afternoon|evening)|
        howdy|
        thanks|thank\s*you|thx|
        ok|okay|cool|great|nice|
        bye|goodbye|see\s*ya|
        how\s*are\s*you|what'?s\s*up|
        who\s*are\s*you|what\s*are\s*you|
        what\s*can\s*you\s*do|help|about(\s*you)?
    )[\s!?.]*$""",
    re.IGNORECASE | re.VERBOSE,
)

_GITHUB_SIGNAL_RE = re.compile(
    r"""
    \b(
      repo|repository|repositories|
      commit|commits|pr|prs|pull\s*request|
      issue|issues|workflow|actions?|ci|cd|
      file|files|path|codeowners|branch|
      owner|owns|authored|merge[sd]?|
      dockerfile|package\.json|readme
    )\b
    |
    [A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+
    |
    \#[0-9]+
    |
    \b[0-9a-f]{7,40}\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def needs_retrieval(query: str) -> bool:
    """Return False for greetings / meta chat that should skip graph+vector retrieve."""
    text = (query or "").strip()
    if not text:
        return False
    if _CHITCHAT_RE.match(text):
        return False
    # Very short utterances without GitHub signals are treated as chitchat
    if len(text.split()) <= 3 and not text.endswith("?") and not _GITHUB_SIGNAL_RE.search(text):
        return False
    return True


def chitchat_reply(query: str) -> str:
    text = (query or "").strip().lower()
    if re.search(r"thank|thx", text):
        return (
            "You're welcome.\n\n"
            "Ask me about your synced GitHub repositories or synced documents anytime."
        )
    if re.search(r"bye|goodbye|see\s*ya", text):
        return "Goodbye — come back anytime with a GitHub or document question."
    if re.search(r"who\s*are\s*you|what\s*are\s*you|what\s*can\s*you\s*do|help|about", text):
        return (
            "## Intelligence Layer\n\n"
            "I answer questions about your **synced GitHub repositories and synced documents** "
            "using a knowledge graph + retrieved evidence "
            "(not by dumping whole repos or files into the model).\n\n"
            "Try asking:\n"
            "- What files exist in `owner/repo`?\n"
            "- Did any workflows fail?\n"
            "- List all synced documents or summarize `contract.pdf`.\n"
        )
    if re.search(r"how\s*are\s*you|what'?s\s*up", text):
        return (
            "Doing well — ready when you are.\n\n"
            "Ask about your synced GitHub repositories, commits, CI, or synced documents."
        )
    # default greeting
    return (
        "Hello — I can help with your **synced GitHub repositories and synced documents**.\n\n"
        "Ask about repos, commits, ownership, workflows, or uploaded PDFs, DOCX, Markdown, and text files. "
        "Casual chat like this skips retrieval so we don’t waste tokens."
    )
