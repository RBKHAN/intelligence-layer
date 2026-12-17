from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from core.intent import needs_retrieval

RouteMode = Literal["chitchat", "graph_only", "hybrid_rag", "agent_task"]
ModelTier = Literal["none", "fast_8b", "frontier_70b"]

FAST_MODEL = "llama-3.1-8b-instant"
FRONTIER_MODEL = "llama-3.3-70b-versatile"

_TASK_RE = re.compile(
    r"\b(re-?sync|sync\s+repo|sync\s+now|refresh\s+data|run\s+sync|trigger\s+sync|update\s+index)\b",
    re.IGNORECASE,
)

_GRAPH_ONLY_RE = re.compile(
    r"\b(how\s+many|count|list\s+(all\s+)?(files|paths|commits|repos|branches|workflows)|"
    r"who\s+(authored|opened|owns)|which\s+workflows?\s+failed|latest\s+commits?)\b",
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
            )

        if _TASK_RE.search(text):
            return RouteDecision(
                mode="agent_task",
                model_tier="frontier_70b",
                model_name=self.frontier_model,
                reason="Action/task intent detected — route to agent tool execution",
            )

        if _GRAPH_ONLY_RE.search(text) and not _COMPLEX_REASONING_RE.search(text):
            return RouteDecision(
                mode="graph_only",
                model_tier="fast_8b",
                model_name=self.fast_model,
                reason="Structural graph lookup — skip vector search and use fast 8B tier",
            )

        if not needs_retrieval(text):
            return RouteDecision(
                mode="chitchat",
                model_tier="none",
                model_name=None,
                reason="Greeting or meta query — skip retrieval and LLM",
            )

        if _COMPLEX_REASONING_RE.search(text) or len(text.split()) > 16:
            return RouteDecision(
                mode="hybrid_rag",
                model_tier="frontier_70b",
                model_name=self.frontier_model,
                reason="Multi-hop or analytical query — use bidirectional hybrid RAG + 70B tier",
            )

        return RouteDecision(
            mode="hybrid_rag",
            model_tier="fast_8b",
            model_name=self.fast_model,
            reason="Standard factual lookup — use bidirectional hybrid RAG + fast 8B tier",
        )
