from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from core.intent import needs_retrieval

RouteMode = Literal["chitchat", "graph_only", "hybrid_rag", "agent_task"]
ModelTier = Literal["none", "fast_8b", "frontier_70b"]

FAST_MODEL = "openai/gpt-oss-20b"
FRONTIER_MODEL = "openai/gpt-oss-120b"

SUPPORTED_USE_CASES = frozenset({"github", "documents", "auto"})

_DOC_EXT_RE = re.compile(r"(?<!\w)\.(?:pdf|docx|txt|md|csv)\b", re.IGNORECASE)
_DOC_SIGNAL_RE = re.compile(
    r"\b(?:documents?|docs?|pdfs?|docx|contracts?|polic(?:y|ies)|reports?|agreements?|clauses?|pages?|uploaded|folders?)\b",
    re.IGNORECASE,
)
_GH_REPO_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")
_GH_SIGNAL_RE = re.compile(
    r"\b(?:repos?|repository|repositories|prs?|pull\s+requests?|commits?|workflows?|github|branch(?:es)?|sha|pipelines?|actions?)\b",
    re.IGNORECASE,
)


def has_document_signal(query: str) -> bool:
    """Return True if the query contains document filenames or document-domain keywords."""
    text = (query or "").strip()
    if not text:
        return False
    return bool(_DOC_EXT_RE.search(text) or _DOC_SIGNAL_RE.search(text))


def select_pack(query: str, requested_use_case: str = "github") -> str:
    """Deterministically resolve the active pack ('github' or 'documents') with zero LLM calls."""
    normalized = (requested_use_case or "github").strip().lower()
    if normalized in {"github", "documents"}:
        return normalized
    if normalized != "auto":
        raise ValueError(
            f"Unsupported use_case '{requested_use_case}'. "
            "Supported values are 'github', 'documents', or 'auto'."
        )

    text = (query or "").strip()
    if not text:
        return "github"

    doc_score = len(_DOC_EXT_RE.findall(text)) + len(_DOC_SIGNAL_RE.findall(text))
    repo_matches = [
        match for match in _GH_REPO_RE.findall(text) if not _DOC_EXT_RE.search(match)
    ]
    gh_score = len(repo_matches) + len(_GH_SIGNAL_RE.findall(text))

    return "documents" if doc_score > gh_score else "github"

_TASK_RE = re.compile(
    r"\b(re-?sync|sync\s+repo|sync\s+now|refresh\s+data|run\s+sync|trigger\s+sync|update\s+index)\b",
    re.IGNORECASE,
)

_GRAPH_ONLY_RE = re.compile(
    r"\b("
    r"how\s+many|"
    r"count|"
    r"(?:list|show)\s+(?:all\s+|me\s+(?:the\s+|all\s+)?)?"
    r"(?:synced\s+|uploaded\s+|indexed\s+|available\s+)?"
    r"(?:files|paths|commits|repos?|branches|workflows|documents?|docs?|pdfs?)|"
    r"(?:what|which)\s+(?:files|documents?|docs?|pdfs?)\s+"
    r"(?:are\s+(?:synced|uploaded|indexed|available|stored)|do\s+we\s+have|exist)|"
    r"who\s+(authored|opened|owns)|"
    r"which\s+workflows?\s+failed|"
    r"latest\s+commits?"
    r")\b",
    re.IGNORECASE,
)

_COMPLEX_REASONING_RE = re.compile(
    r"\b(why|explain|compare|analyze|audit|root\s+cause|architecture|summarize|difference\s+between|debug)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    mode: RouteMode
    model_tier: ModelTier
    model_name: str | None
    reason: str
    max_tokens: int = 1024
    reasoning_effort: str | None = None

class QueryRouter:
    """Zero-token-first router for intent, retrieval direction, and LLM model tiering."""

    def __init__(
        self,
        *,
        fast_model: str = FAST_MODEL,
        frontier_model: str = FRONTIER_MODEL,
    ) -> None:
        self.fast_model = fast_model
        self.frontier_model = frontier_model

    def route(self, query: str) -> RouteDecision:
        text = (query or "").strip()
        if not text:
            return RouteDecision(
                mode="chitchat",
                model_tier="none",
                model_name=None,
                reason="Empty query — skip retrieval and LLM",
                max_tokens=512,
                reasoning_effort="low",
            )

        if _TASK_RE.search(text):
            return RouteDecision(
                mode="agent_task",
                model_tier="frontier_70b",
                model_name=self.frontier_model,
                reason="Action/task intent detected — route to agent tool execution",
                max_tokens=512,
                reasoning_effort="low",
            )

        if _GRAPH_ONLY_RE.search(text) and not _COMPLEX_REASONING_RE.search(text):
            return RouteDecision(
                mode="graph_only",
                model_tier="fast_8b",
                model_name=self.fast_model,
                reason="Structural graph lookup — skip vector search and use fast 8B tier",
                max_tokens=768,
                reasoning_effort="low",
            )

        if not needs_retrieval(text) and not has_document_signal(text):
            return RouteDecision(
                mode="chitchat",
                model_tier="none",
                model_name=None,
                reason="Greeting or meta query — skip retrieval and LLM",
                max_tokens=512,
                reasoning_effort="low",
            )

        if _COMPLEX_REASONING_RE.search(text) or len(text.split()) > 16:
            return RouteDecision(
                mode="hybrid_rag",
                model_tier="frontier_70b",
                model_name=self.frontier_model,
                reason="Multi-hop or analytical query — use bidirectional hybrid RAG + 70B tier",
                max_tokens=2048,
                reasoning_effort="medium",
            )

        return RouteDecision(
            mode="hybrid_rag",
            model_tier="fast_8b",
            model_name=self.fast_model,
            reason="Standard factual lookup — use bidirectional hybrid RAG + fast 8B tier",
            max_tokens=1024,
            reasoning_effort="low",
        )
