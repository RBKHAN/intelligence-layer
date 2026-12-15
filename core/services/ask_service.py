from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from core.models.api import (
    AskRequest,
    AskResponse,
    Citation,
    LLMUsage,
    TokenBreakdown,
    TokenOptimization,
)
from core.optimization.cache import SemanticCache
from core.ports import llm
from core.security import SecurityGuardrail
from core.models.graph import EvidenceChunk, GraphNode
from core.ontology.loader import OntologyRegistry
from core.ports.embedder import Embedder
from core.ports.graph import GraphStore
from core.ports.llm import LLMClient
from core.ports.vector import VectorStore
from core.intent import chitchat_reply, needs_retrieval
from core.tokens import estimate_tokens
from packs.github.prompts import PromptBundle, build_ask_prompts
from packs.github.recipes import link_entities

LLMFactory = Callable[[str | None], LLMClient]


class AskService:
    def __init__(
        self,
        *,
        tenant_id: str,
        ontology_registry: OntologyRegistry,
        graph: GraphStore,
        vectors: VectorStore,
        embedder: Embedder,
        llm: LLMClient | None = None,
        cache: SemanticCache | None = None,
        guardrail: SecurityGuardrail | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        if llm is None and llm_factory is None:
            raise ValueError("AskService requires llm or llm_factory")
        self._tenant_id = tenant_id
        self._ontology_registry = ontology_registry
        self._graph = graph
        self._vectors = vectors
        self._embedder = embedder
        self._cache = cache
        self._guardrail = guardrail
        self._llm = llm
        self._llm_factory = llm_factory

    def ask(self, request: AskRequest) -> AskResponse:
        prepared = self._prepare(request)
        if prepared["empty"]:
            return prepared["response"]

        llm = self._resolve_llm(request.groq_api_key)
        bundle: PromptBundle = prepared["bundle"]
        evidence: list[EvidenceChunk] = prepared["evidence"]
        graph_paths: list[str] = prepared["graph_paths"]
        linked: list[GraphNode] = prepared["linked"]

        answer, provider_usage = llm.complete(bundle.system, bundle.user)
        if self._guardrail is not None:
            answer = self._guardrail.inspect_output(answer).sanitized_text
        tokens = self._build_token_breakdown(bundle, provider_usage)
        response = AskResponse(
            answer=answer,
            citations=self._citations_from_evidence(evidence),
            confidence=self._confidence(evidence, linked),
            graph_path=graph_paths[:10],
            tokens=tokens,
        )
        if self._cache is not None:
            self._cache.set(
                self._tenant_id,
                prepared["clean_query"],
                response.model_dump(),
                tokens_used=tokens.total_tokens,
            )
        return response

    def ask_stream(self, request: AskRequest) -> Iterator[dict[str, Any]]:
        """Yield SSE-friendly dict events: token | error | done."""
        try:
            prepared = self._prepare(request)
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "detail": str(exc)}
            return

        if prepared["empty"]:
            response: AskResponse = prepared["response"]
            yield {"type": "token", "text": response.answer}
            yield {
                "type": "done",
                "answer": response.answer,
                "citations": [c.model_dump() for c in response.citations],
                "confidence": response.confidence,
                "graph_path": response.graph_path,
                "tokens": response.tokens.model_dump() if response.tokens else None,
            }
            return

        try:
            llm = self._resolve_llm(request.groq_api_key)
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "detail": str(exc)}
            return

        bundle: PromptBundle = prepared["bundle"]
        evidence: list[EvidenceChunk] = prepared["evidence"]
        graph_paths: list[str] = prepared["graph_paths"]
        linked: list[GraphNode] = prepared["linked"]

        parts: list[str] = []
        provider_usage = LLMUsage()
        try:
            for event in llm.stream_complete(bundle.system, bundle.user):
                if isinstance(event, LLMUsage):
                    provider_usage = event
                    continue
                parts.append(event)
                yield {"type": "token", "text": event}
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "detail": str(exc)}
            return

        answer = "".join(parts)
        if self._guardrail is not None:
            answer = self._guardrail.inspect_output(answer).sanitized_text
        tokens = self._build_token_breakdown(bundle, provider_usage)
        citations = self._citations_from_evidence(evidence)
        confidence = self._confidence(evidence, linked)
        response = AskResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            graph_path=graph_paths[:10],
            tokens=tokens,
        )
        if self._cache is not None:
            self._cache.set(
                self._tenant_id,
                prepared["clean_query"],
                response.model_dump(),
                tokens_used=tokens.total_tokens,
            )
        yield {
            "type": "done",
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "confidence": response.confidence,
            "graph_path": response.graph_path,
            "tokens": tokens.model_dump(),
        }

    def _prepare(self, request: AskRequest) -> dict[str, Any]:
        if request.use_case != "github":
            raise ValueError(f"Unsupported use_case '{request.use_case}'. MVP supports 'github' only.")
        
        query = request.query
        if self._guardrail is not None:
            sec = self._guardrail.inspect_input(query)
            if not sec.allowed:
                blocked = AskResponse(
                    answer="## Request blocked\n\nYour query triggered a security guardrail and was not processed.",
                    confidence=0.0,
                )
                return {"empty": True, "response": blocked}
            query = sec.sanitized_text

        if self._cache is not None:
            cached = self._cache.get(self._tenant_id, query)
            if cached.hit and cached.payload:
                return {"empty": True, "response": AskResponse.model_validate(cached.payload)}
            
        # Greetings / meta chat: skip graph + vector retrieval entirely
        if not needs_retrieval(query):
            return {"empty": True, "response": self._chitchat_response(query)}

        self._ontology_registry.load(request.use_case)

        linked = link_entities(self._tenant_id, query, self._graph)
        graph_nodes: list[GraphNode] = []
        graph_paths: list[str] = []
        seen_nodes: set[tuple[str, str]] = set()

        for node in linked:
            nodes, _edges, paths = self._graph.expand(
                self._tenant_id,
                node.entity_type,
                node.entity_id,
                hops=1 if node.entity_type in {"Repository", "Path"} else 2,
                limit=25,
            )
            for n in nodes:
                key = (n.entity_type, n.entity_id)
                if key not in seen_nodes:
                    seen_nodes.add(key)
                    graph_nodes.append(n)
            graph_paths.extend(paths)

        entity_ids = list(
            {n.entity_id for n in graph_nodes} | {n.entity_id for n in linked}
        )
        query_embedding = self._embedder.embed_query(query)
        evidence = self._vectors.query(
            self._tenant_id,
            query_embedding,
            entity_ids=entity_ids or None,
            top_k=4,
        )
        if not evidence:
            evidence = self._vectors.query(
                self._tenant_id,
                query_embedding,
                entity_ids=None,
                top_k=4,
            )

        if not evidence and not graph_nodes:
            linked_n = len(linked)
            if linked_n == 0:
                why = (
                    "We couldn’t match your question to a synced GitHub repo, file, or commit."
                )
                checked = (
                    "No linked entities, no graph neighborhood, and no evidence snippets."
                )
                nxt = (
                    "Name a synced repo like `owner/repo`, or run sync for that repo and try again."
                )
            else:
                why = (
                    "We recognized something in your question, but found no related synced details."
                )
                checked = (
                    f"Linked {linked_n} entit{'y' if linked_n == 1 else 'ies'}, "
                    "but 0 neighborhood nodes and 0 evidence snippets."
                )
                nxt = (
                    "Re-sync that repository, then ask again about commits, files, or ownership."
                )
            reason = (
                "## Couldn't find enough context\n\n"
                f"- **Why:** {why}\n"
                f"- **What we checked:** {checked}\n"
                f"- **Try next:** {nxt}"
            )
            empty = AskResponse(
                answer=reason,
                citations=[],
                confidence=0.0,
                graph_path=[],
                tokens=TokenBreakdown(
                    query_tokens=estimate_tokens(query),
                    context_tokens=0,
                    system_tokens=0,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=estimate_tokens(query),
                    source="estimate",
                ),
            )
            return {"empty": True, "response": empty}

        bundle = build_ask_prompts(
            query,
            linked=linked,
            graph_nodes=graph_nodes,
            graph_paths=graph_paths,
            evidence=evidence,
        )
        return {
            "empty": False,
            "bundle": bundle,
            "clean_query": query,
            "evidence": evidence,
            "graph_paths": graph_paths,
            "linked": linked,
        }

    @staticmethod
    def _chitchat_response(query: str) -> AskResponse:
        answer = chitchat_reply(query)
        query_tokens = estimate_tokens(query)
        output_tokens = estimate_tokens(answer)
        return AskResponse(
            answer=answer,
            citations=[],
            confidence=1.0,
            graph_path=[],
            tokens=TokenBreakdown(
                query_tokens=query_tokens,
                context_tokens=0,
                system_tokens=0,
                input_tokens=query_tokens,
                output_tokens=output_tokens,
                total_tokens=query_tokens + output_tokens,
                source="no-retrieval",
                optimization=TokenOptimization(
                    optimized_context_tokens=0,
                    naive_context_tokens=0,
                    tokens_saved=0,
                    reduction_pct=100.0,
                    note="Skipped retrieval — greeting/meta query does not need GitHub context",
                ),
            ),
        )

    def _resolve_llm(self, groq_api_key: str | None) -> LLMClient:
        if self._llm_factory is not None:
            return self._llm_factory(groq_api_key)
        assert self._llm is not None
        if groq_api_key:
            raise ValueError("Per-request groq_api_key requires llm_factory wiring")
        return self._llm

    @staticmethod
    def _build_token_breakdown(bundle: PromptBundle, provider_usage: LLMUsage) -> TokenBreakdown:
        query_tokens = estimate_tokens(bundle.query)
        context_tokens = estimate_tokens(bundle.context)
        system_tokens = estimate_tokens(bundle.system)
        # Native is always an uncapped baseline ≥ optimized (never show optimized > native).
        naive_context_tokens = max(
            estimate_tokens(bundle.naive_context),
            context_tokens,
        )
        estimated_input = system_tokens + estimate_tokens(bundle.user)

        input_tokens = provider_usage.input_tokens or estimated_input
        if provider_usage.output_tokens:
            output_tokens = provider_usage.output_tokens
        elif provider_usage.total_tokens and provider_usage.input_tokens:
            output_tokens = max(0, provider_usage.total_tokens - provider_usage.input_tokens)
        else:
            output_tokens = 0

        total_tokens = provider_usage.total_tokens or (input_tokens + output_tokens)
        tokens_saved = max(0, naive_context_tokens - context_tokens)
        reduction_pct = (
            round((tokens_saved / naive_context_tokens) * 100, 1)
            if naive_context_tokens > 0
            else 0.0
        )
        source = "provider" if provider_usage.total_tokens else "estimate"
        if provider_usage.total_tokens and (query_tokens or context_tokens or system_tokens):
            source = "estimate+provider"

        return TokenBreakdown(
            query_tokens=query_tokens,
            context_tokens=context_tokens,
            system_tokens=system_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            source=source,
            optimization=TokenOptimization(
                optimized_context_tokens=context_tokens,
                naive_context_tokens=naive_context_tokens,
                tokens_saved=tokens_saved,
                reduction_pct=reduction_pct,
            ),
        )

    @staticmethod
    def _citations_from_evidence(evidence: list[EvidenceChunk]) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[str] = set()
        for chunk in evidence:
            key = chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    entity_type=chunk.entity_type,
                    entity_id=chunk.entity_id,
                    title=chunk.title,
                    url=chunk.url,
                    snippet=(chunk.text[:240] + "…") if len(chunk.text) > 240 else chunk.text,
                )
            )
        return citations

    @staticmethod
    def _confidence(evidence: list[EvidenceChunk], linked: list[GraphNode]) -> float:
        if not evidence:
            return 0.2 if linked else 0.0
        base = 0.45 + min(len(evidence), 4) * 0.05
        if linked:
            base += 0.15
        return round(min(base, 0.95), 2)
