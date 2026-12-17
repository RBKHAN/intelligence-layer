from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from core.agent.tools import AgentToolkit
from core.memory.long_term import LongTermMemoryStore
from core.memory.short_term import ShortTermMemoryManager
from core.optimization.prompt_packer import EntityRecord, PromptPacker, ScoredEvidence
from core.optimization.router import QueryRouter, RouteDecision

_REPO_PATTERN = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")


class AgentState(TypedDict, total=False):
    tenant_id: str
    session_id: str
    user_id: str
    original_query: str
    active_query: str
    route: RouteDecision
    short_term_history: str
    long_term_memory: str
    linked: list[EntityRecord]
    neighborhood: list[EntityRecord]
    paths: list[str]
    evidence: list[ScoredEvidence]
    retry_count: int
    max_retries: int
    context_sufficient: bool
    packed_context: str
    naive_tokens: int
    optimized_tokens: int
    model_used: str | None
    tool_events: list[str]
    answer: str


@dataclass
class AgentRunResult:
    answer: str
    mode: str
    model_used: str | None
    retries_used: int
    tool_events: list[str] = field(default_factory=list)
    optimized_context_tokens: int = 0
    naive_context_tokens: int = 0
    tokens_saved: int = 0


class MultidirectionalAgent:
    """Token-aware cyclic agent supporting:
    - Route (chitchat | graph_only | hybrid_rag | agent_task)
    - Short-term + selective long-term memory
    - Bidirectional retrieval (Graph -> Vector AND Vector -> Graph reverse linking)
    - Bounded self-correction (max 1 query rewrite on weak context)
    - Deterministic 0-LLM fallback when no context exists
    """

    def __init__(
        self,
        *,
        toolkit: AgentToolkit,
        llm_call_fn: Callable[[str, str, str], str],  # (model_name, system, user) -> answer
        router: QueryRouter | None = None,
        packer: PromptPacker | None = None,
        short_term: ShortTermMemoryManager | None = None,
        long_term: LongTermMemoryStore | None = None,
        max_retries: int = 1,
        min_relevance_score: float = 0.35,
    ) -> None:
        self.toolkit = toolkit
        self.llm_call_fn = llm_call_fn
        self.router = router or QueryRouter()
        self.packer = packer or PromptPacker(min_evidence_score=min_relevance_score)
        self.short_term = short_term
        self.long_term = long_term
        self.max_retries = max_retries
        self.min_relevance_score = min_relevance_score

    # --- Graph Nodes ---

    def _node_route(self, state: AgentState) -> AgentState:
        decision = self.router.route(state["original_query"])
        return {
            **state,
            "route": decision,
            "active_query": state["original_query"],
            "retry_count": 0,
            "max_retries": self.max_retries,
            "tool_events": [],
        }

    def _node_recall_memory(self, state: AgentState) -> AgentState:
        st_history = ""
        if self.short_term and state.get("session_id"):
            st_history = self.short_term.get_optimized_history(state["session_id"])

        lt_block = ""
        if self.long_term and state.get("user_id"):
            items = self.long_term.recall(
                tenant_id=state["tenant_id"],
                user_id=state["user_id"],
                query=state["original_query"],
                top_k=2,
            )
            lt_block = self.long_term.format_recalled(items)

        return {
            **state,
            "short_term_history": st_history,
            "long_term_memory": lt_block,
        }

    def _node_execute_task(self, state: AgentState) -> AgentState:
        repos = _REPO_PATTERN.findall(state["original_query"]) or None
        res = self.toolkit.trigger_repo_sync(repos)
        events = [*state.get("tool_events", []), f"trigger_repo_sync -> {res.summary}"]
        return {
            **state,
            "tool_events": events,
            "model_used": None,
            "answer": f"## Sync Complete\n\n{res.summary}",
        }

    def _node_retrieve(self, state: AgentState) -> AgentState:
        query = state["active_query"]
        mode = state["route"].mode
        events = list(state.get("tool_events", []))

        # 1. Forward graph lookup
        graph_res = self.toolkit.search_graph(query)
        events.append(f"search_graph('{query}') -> {graph_res.summary}")
        linked = [EntityRecord(**n) if isinstance(n, dict) else n for n in graph_res.data.get("linked", [])]
        nodes = [EntityRecord(**n) if isinstance(n, dict) else n for n in graph_res.data.get("nodes", [])]
        paths = list(graph_res.data.get("paths", []))

        evidence: list[ScoredEvidence] = []
        if mode != "graph_only" or not nodes:
            entity_ids = list({n.entity_id for n in [*linked, *nodes]}) or None
            ev_res = self.toolkit.search_evidence_and_backlink(query, entity_ids=entity_ids)
            events.append(f"search_evidence_and_backlink -> {ev_res.summary}")
            for c in ev_res.data.get("chunks", []):
                evidence.append(ScoredEvidence(**c) if isinstance(c, dict) else c)
            # Merge any Vector -> Graph reverse-expanded entities
            rev = ev_res.data.get("reverse_graph") or {}
            for rn in rev.get("nodes", []):
                nodes.append(EntityRecord(**rn) if isinstance(rn, dict) else rn)
            paths.extend(rev.get("paths", []))

        return {
            **state,
            "linked": linked,
            "neighborhood": nodes,
            "paths": paths,
            "evidence": evidence,
            "tool_events": events,
        }

    def _node_grade_and_pack(self, state: AgentState) -> AgentState:
        packed = self.packer.pack(
            linked=state.get("linked", []),
            neighborhood=state.get("neighborhood", []),
            paths=state.get("paths", []),
            evidence=state.get("evidence", []),
        )
        good_evidence = [
            e for e in state.get("evidence", []) if e.score >= self.min_relevance_score
        ]
        sufficient = bool(state.get("neighborhood") or good_evidence)
        return {
            **state,
            "context_sufficient": sufficient,
            "packed_context": packed.optimized_context,
            "naive_tokens": packed.naive_tokens,
            "optimized_tokens": packed.optimized_tokens,
        }

    def _node_rewrite_query(self, state: AgentState) -> AgentState:
        # Lightweight deterministic query broadening using recalled memory/history (0 extra LLM tokens)
        memory_hint = ""
        repos_in_mem = _REPO_PATTERN.findall(
            f"{state.get('long_term_memory', '')} {state.get('short_term_history', '')}"
        )
        if repos_in_mem and repos_in_mem[0] not in state["active_query"]:
            memory_hint = f" {repos_in_mem[0]}"

        rewritten = f"{state['original_query']}{memory_hint}".strip()
        if rewritten == state["active_query"]:
            # Strip punctuation/filler to broaden matching
            rewritten = " ".join(w for w in re.findall(r"[A-Za-z0-9_./-]+", state["original_query"]) if len(w) > 2)

        events = [*state.get("tool_events", []), f"rewrite_query -> '{rewritten}'"]
        return {
            **state,
            "active_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "tool_events": events,
        }

    def _node_fallback(self, state: AgentState) -> AgentState:
        return {
            **state,
            "model_used": None,
            "answer": (
                "## Couldn't find enough context\n\n"
                "- **Why:** No matching graph entities or high-relevance evidence chunks were found even after query refinement.\n"
                "- **Try next:** Name a synced repo like `owner/repo` or ask me to `sync repo owner/repo`."
            ),
        }

    def _node_generate(self, state: AgentState) -> AgentState:
        model_name = state["route"].model_name or self.router.fast_model
        system = (
            "You are a concise, grounded engineering intelligence assistant. "
            "Answer ONLY using the provided context and relevant memory."
        )
        sections = [f"Question:\n{state['original_query']}"]
        if state.get("long_term_memory"):
            sections.append(state["long_term_memory"])
        if state.get("short_term_history"):
            sections.append(f"Recent conversation:\n{state['short_term_history']}")
        sections.append(state.get("packed_context", ""))

        user_prompt = "\n\n".join(sections)
        answer = self.llm_call_fn(model_name, system, user_prompt)
        return {
            **state,
            "model_used": model_name,
            "answer": answer,
        }

    def _node_persist_memory(self, state: AgentState) -> AgentState:
        if self.short_term and state.get("session_id"):
            self.short_term.add_message(state["session_id"], "user", state["original_query"])
            for ev in state.get("tool_events", []):
                self.short_term.add_message(state["session_id"], "tool", ev)
            self.short_term.add_message(state["session_id"], "assistant", state.get("answer", ""))

        # Extract durable repo focus automatically into long-term memory (0 LLM tokens)
        if self.long_term and state.get("user_id"):
            repos = _REPO_PATTERN.findall(state["original_query"])
            for repo in repos[:2]:
                self.long_term.save_fact(
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    fact=f"User frequently works with repository {repo}",
                    category="repo_focus",
                )
        return state

    # --- Conditional Edges ---

    def _after_grade(self, state: AgentState) -> Literal["generate", "rewrite", "fallback"]:
        if state.get("context_sufficient"):
            return "generate"
        if state.get("retry_count", 0) < state.get("max_retries", 1):
            return "rewrite"
        return "fallback"

    def build_langgraph(self, checkpointer: Any = None):
        """Compile as a native LangGraph StateGraph when langgraph is installed."""
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(AgentState)
        graph.add_node("route", self._node_route)
        graph.add_node("recall_memory", self._node_recall_memory)
        graph.add_node("execute_task", self._node_execute_task)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade_and_pack", self._node_grade_and_pack)
        graph.add_node("rewrite_query", self._node_rewrite_query)
        graph.add_node("fallback", self._node_fallback)
        graph.add_node("generate", self._node_generate)
        graph.add_node("persist_memory", self._node_persist_memory)

        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            lambda s: "end" if s["route"].mode == "chitchat" else "recall",
            {"end": END, "recall": "recall_memory"},
        )
        graph.add_conditional_edges(
            "recall_memory",
            lambda s: "task" if s["route"].mode == "agent_task" else "retrieve",
            {"task": "execute_task", "retrieve": "retrieve"},
        )
        graph.add_edge("execute_task", "persist_memory")
        graph.add_edge("retrieve", "grade_and_pack")
        graph.add_conditional_edges(
            "grade_and_pack",
            self._after_grade,
            {"generate": "generate", "rewrite": "rewrite_query", "fallback": "fallback"},
        )
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("generate", "persist_memory")
        graph.add_edge("fallback", "persist_memory")
        graph.add_edge("persist_memory", END)

        return graph.compile(checkpointer=checkpointer)

    def run(
        self,
        *,
        tenant_id: str,
        query: str,
        session_id: str = "",
        user_id: str = "",
    ) -> AgentRunResult:
        """Execute the exact same state machine deterministically (zero external dependency required)."""
        state: AgentState = {
            "tenant_id": tenant_id,
            "session_id": session_id,
            "user_id": user_id,
            "original_query": query,
        }
        state = self._node_route(state)
        if state["route"].mode == "chitchat":
            return AgentRunResult(
                answer="Hello! Ask me about your synced repositories, commits, workflows, or ask me to sync a repo.",
                mode="chitchat",
                model_used=None,
                retries_used=0,
            )

        state = self._node_recall_memory(state)
        if state["route"].mode == "agent_task":
            state = self._node_execute_task(state)
        else:
            while True:
                state = self._node_retrieve(state)
                state = self._node_grade_and_pack(state)
                next_step = self._after_grade(state)
                if next_step == "rewrite":
                    state = self._node_rewrite_query(state)
                    continue
                if next_step == "generate":
                    state = self._node_generate(state)
                else:
                    state = self._node_fallback(state)
                break

        state = self._node_persist_memory(state)
        opt = state.get("optimized_tokens", 0)
        naive = max(state.get("naive_tokens", 0), opt)
        return AgentRunResult(
            answer=state.get("answer", ""),
            mode=state["route"].mode,
            model_used=state.get("model_used"),
            retries_used=state.get("retry_count", 0),
            tool_events=state.get("tool_events", []),
            optimized_context_tokens=opt,
            naive_context_tokens=naive,
            tokens_saved=max(0, naive - opt),
        )
