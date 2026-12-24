from __future__ import annotations

from collections.abc import Callable, Iterator
import inspect
from pathlib import PurePosixPath
import re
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
from core.security import SecurityGuardrail
from core.models.graph import EvidenceChunk, GraphNode
from core.ontology.loader import OntologyRegistry
from core.ports.embedder import Embedder
from core.ports.graph import GraphStore
from core.ports.llm import LLMClient
from core.ports.vector import VectorStore
from core.intent import chitchat_reply, needs_retrieval
from core.tokens import estimate_tokens
from packs.documents.recipes import link_document_entities
from packs.github.prompts import PromptBundle, build_ask_prompts
from packs.github.recipes import link_entities

from core.agent import AgentToolkit, MultidirectionalAgent
from core.memory import LongTermMemoryStore, ShortTermMemoryManager
from core.optimization.prompt_packer import EntityRecord, ScoredEvidence
from core.optimization.router import (
    QueryRouter,
    RouteDecision,
    has_document_signal,
    select_pack,
)

from core.observability import traced


LLMFactory = Callable[[str | None], LLMClient]

_DOCUMENT_SYSTEM_PROMPT = (
    "You are a concise, grounded document intelligence assistant. "
    "Answer ONLY using facts present in the provided graph context and document excerpts. "
    "Cite only real filenames that appear in the context, adding the page number only when "
    "explicitly shown in a snippet (for example, (AdaptiveRetrieval.pdf, p. 4), or "
    "(AdaptiveRetrieval.pdf) when listing documents). "
    "Never emit internal node prefixes like Document:doc: or placeholder template labels. "
    "Avoid fabricating or extrapolating details not supported by the context; "
    "if the context is insufficient, clearly state what is missing."
)

_DOC_PAGE_HEADER_RE = re.compile(
    r"\[File:\s*([^|\]]+?)\s*\|\s*Page:\s*(\d+)(?:\s*\|[^\]]*)?\]",
    re.IGNORECASE,
)

_DOC_FILE_HEADER_RE = re.compile(
    r"\[File:\s*([^|\]]+?)\s*(?:\||\])",
    re.IGNORECASE,
)

_DOC_EXT_MATCH_RE = re.compile(
    r"\.(?:pdf|docx|txt|md|csv)(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)

_DOC_SEGMENT_BREAK_RE = re.compile(r'[,;:"\'()\[\]?!]+')

_DOC_FILENAME_STOP_PREFIXES = frozenset(
    {
        "a",
        "about",
        "an",
        "analyze",
        "and",
        "are",
        "between",
        "check",
        "compare",
        "difference",
        "differences",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "in",
        "is",
        "list",
        "of",
        "on",
        "or",
        "read",
        "show",
        "summarize",
        "the",
        "to",
        "versus",
        "vs",
        "what",
        "which",
        "with",
    }
)


def _extract_named_document_files(query: str) -> list[str]:
    """Extract distinct document filenames (including spaced names) mentioned in ``query``."""
    text = query or ""
    seen: set[str] = set()
    files: list[str] = []
    prev_end = 0

    for match in _DOC_EXT_MATCH_RE.finditer(text):
        ext = match.group(0)
        segment = text[prev_end : match.start()]
        prev_end = match.end()

        # Trim everything before the last hard delimiter (comma, quote, paren, etc.)
        tail = _DOC_SEGMENT_BREAK_RE.split(segment)[-1]
        if not tail or tail[-1].isspace():
            continue

        tokens = tail.replace("\\", "/").split()
        if not tokens:
            continue

        # Always keep the stem token attached to the extension, then walk left up to 4 words
        kept = [tokens[-1]]
        for tok in reversed(tokens[:-1]):
            if len(kept) >= 5:
                break
            cleaned_tok = tok.rstrip(".,;:").lower()
            if cleaned_tok in _DOC_FILENAME_STOP_PREFIXES:
                break
            kept.append(tok)
        kept.reverse()

        candidate = (" ".join(kept) + ext).strip()
        key = candidate.lower()
        if candidate and key not in seen:
            seen.add(key)
            files.append(candidate)

    return files


def _normalize_doc_name(value: str) -> str:
    cleaned = (value or "").strip().replace("\\", "/")
    if cleaned.lower().startswith("doc:"):
        cleaned = cleaned[4:]
    return cleaned.strip().lower()


def _chunk_file_candidates(chunk: EvidenceChunk) -> list[str]:
    candidates: list[str] = []
    meta = getattr(chunk, "metadata", None)
    if isinstance(meta, dict):
        for key in ("source", "file_name", "document", "title"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val)
    if chunk.title:
        candidates.append(chunk.title)
    if chunk.entity_id:
        candidates.append(chunk.entity_id)
    header_match = _DOC_FILE_HEADER_RE.search(chunk.text or "")
    if header_match:
        candidates.append(header_match.group(1))
    return candidates


def _match_chunk_to_named_file(chunk: EvidenceChunk, named_files: list[str]) -> str | None:
    chunk_norms = [_normalize_doc_name(c) for c in _chunk_file_candidates(chunk) if c]
    chunk_bases = [PurePosixPath(c).name for c in chunk_norms if c]
    for named in named_files:
        target = _normalize_doc_name(named)
        target_base = PurePosixPath(target).name
        for cand, cand_base in zip(chunk_norms, chunk_bases, strict=True):
            if (
                cand == target
                or cand_base == target_base
                or cand.endswith(f"/{target}")
                or target.endswith(f"/{cand}")
            ):
                return named
    return None


def _select_balanced_multidoc_chunks(
    chunks: list[EvidenceChunk],
    named_files: list[str],
    top_k: int,
) -> list[EvidenceChunk]:
    """Round-robin select chunks across named documents, then fill remaining slots by score."""
    if top_k <= 0 or not chunks:
        return []

    def _score_key(item: tuple[int, EvidenceChunk]) -> tuple[float, int]:
        idx, chunk = item
        score = float(chunk.score) if chunk.score is not None else 0.0
        return (-score, idx)

    deduped: list[EvidenceChunk] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        deduped.append(chunk)

    buckets: dict[str, list[EvidenceChunk]] = {name: [] for name in named_files}
    unmatched: list[EvidenceChunk] = []
    for chunk in deduped:
        matched = _match_chunk_to_named_file(chunk, named_files)
        if matched is not None:
            buckets[matched].append(chunk)
        else:
            unmatched.append(chunk)

    for name in named_files:
        buckets[name] = [
            c for _, c in sorted(enumerate(buckets[name]), key=_score_key)
        ]

    selected: list[EvidenceChunk] = []
    selected_ids: set[str] = set()
    cursors = {name: 0 for name in named_files}

    while len(selected) < top_k:
        progressed = False
        for name in named_files:
            bucket = buckets[name]
            idx = cursors[name]
            if idx < len(bucket):
                chunk = bucket[idx]
                cursors[name] = idx + 1
                if chunk.chunk_id not in selected_ids:
                    selected.append(chunk)
                    selected_ids.add(chunk.chunk_id)
                    progressed = True
                    if len(selected) >= top_k:
                        break
        if not progressed:
            break

    if len(selected) < top_k:
        remaining = [
            c
            for _, c in sorted(
                enumerate([c for c in deduped if c.chunk_id not in selected_ids]),
                key=_score_key,
            )
        ]
        for chunk in remaining:
            selected.append(chunk)
            if len(selected) >= top_k:
                break

    return selected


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
        router: QueryRouter | None = None,
        short_term: ShortTermMemoryManager | None = None,
        long_term: LongTermMemoryStore | None = None,
        sync_fn: Callable[[list[str] | None], dict[str, Any]] | None = None,
        vector_min_score: float = 0.0,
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
        self._router = router
        self._short_term = short_term
        self._long_term = long_term
        self._sync_fn = sync_fn
        self._vector_min_score = max(0.0, float(vector_min_score))

    @traced("ask_pipeline", run_type="chain")
    def ask(self, request: AskRequest) -> AskResponse:
        if self._router is not None:
            pack = select_pack(request.query, request.use_case)
            query = request.query
            if self._guardrail is not None:
                sec = self._guardrail.inspect_input(query)
                if not sec.allowed:
                    return AskResponse(
                        answer="## Request blocked\n\nYour query triggered a security guardrail and was not processed.",
                        confidence=0.0,
                    )
                query = sec.sanitized_text

            decision = self._router.route(query)
            cache_key = query if pack == "github" else f"{pack}:{query}"
            can_cache = (
                self._cache is not None
                and not request.session_id
                and decision.mode not in {"chitchat", "agent_task"}
            )
            if can_cache:
                cached = self._cache.get(self._tenant_id, cache_key)
                if cached.hit and cached.payload:
                    return AskResponse.model_validate(cached.payload)

            clean_req = request.model_copy(update={"query": query})
            response = self._ask_multidirectional(clean_req, pack=pack, decision=decision)
            if self._guardrail is not None:
                response.answer = self._guardrail.inspect_output(response.answer).sanitized_text
            if can_cache and response.tokens is not None:
                self._cache.set(
                    self._tenant_id,
                    cache_key,
                    response.model_dump(),
                    tokens_used=response.tokens.total_tokens,
                )
            return response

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
            citations=self._citations_from_evidence(
                evidence,
                graph_nodes=linked if prepared.get("pack") == "documents" else None,
            ),
            confidence=self._confidence(evidence, linked),
            graph_path=graph_paths[:10],
            tokens=tokens,
        )
        if self._cache is not None:
            self._cache.set(
                self._tenant_id,
                prepared["cache_key"],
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
        citations = self._citations_from_evidence(
            evidence,
            graph_nodes=linked if prepared.get("pack") == "documents" else None,
        )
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
                prepared["cache_key"],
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

    def _filter_vector_chunks(
        self,
        chunks: list[EvidenceChunk],
        *,
        pack: str,
    ) -> list[EvidenceChunk]:
        filtered = chunks
        if pack == "documents":
            doc_chunks = [
                c
                for c in filtered
                if c.entity_type == "Document" or c.entity_id.startswith("doc:")
            ]
            if doc_chunks or any(c.entity_type for c in filtered):
                filtered = doc_chunks
        if self._vector_min_score > 0.0:
            filtered = [
                c
                for c in filtered
                if c.score is None or float(c.score) >= self._vector_min_score
            ]
        return filtered

    def _raw_vector_query(
        self,
        embedding: list[float],
        *,
        entity_ids: list[str] | None,
        top_k: int,
        pack: str,
    ) -> list[EvidenceChunk]:
        kwargs: dict[str, Any] = {"entity_ids": entity_ids, "top_k": top_k}
        if pack == "documents":
            params = inspect.signature(self._vectors.query).parameters
            if "source_pack" in params:
                kwargs["source_pack"] = "documents"
        chunks = self._vectors.query(self._tenant_id, embedding, **kwargs)
        return self._filter_vector_chunks(chunks, pack=pack)

    def _query_vectors(
        self,
        embedding: list[float],
        *,
        entity_ids: list[str] | None,
        top_k: int,
        pack: str,
        query: str | None = None,
    ) -> list[EvidenceChunk]:
        named_files = (
            _extract_named_document_files(query or "")
            if pack == "documents" and query
            else []
        )
        if len(named_files) >= 2:
            pool_k = max(top_k * 3, len(named_files) * 4)
            candidates = self._raw_vector_query(
                embedding,
                entity_ids=entity_ids,
                top_k=pool_k,
                pack=pack,
            )
            matched_files = {
                matched
                for c in candidates
                if (matched := _match_chunk_to_named_file(c, named_files)) is not None
            }
            if entity_ids is not None and len(matched_files) < len(named_files):
                broad = self._raw_vector_query(
                    embedding,
                    entity_ids=None,
                    top_k=pool_k,
                    pack=pack,
                )
                seen_ids = {c.chunk_id for c in candidates}
                for chunk in broad:
                    if chunk.chunk_id not in seen_ids:
                        candidates.append(chunk)
                        seen_ids.add(chunk.chunk_id)
            return _select_balanced_multidoc_chunks(candidates, named_files, top_k)

        return self._raw_vector_query(
            embedding,
            entity_ids=entity_ids,
            top_k=top_k,
            pack=pack,
        )

    def _link_for_pack(self, pack: str, query: str) -> list[GraphNode]:
        if pack == "documents":
            return link_document_entities(self._tenant_id, query, self._graph)
        return link_entities(self._tenant_id, query, self._graph)

    def _prepare(self, request: AskRequest) -> dict[str, Any]:
        pack = select_pack(request.query, request.use_case)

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

        cache_key = query if pack == "github" else f"{pack}:{query}"
        if self._cache is not None:
            cached = self._cache.get(self._tenant_id, cache_key)
            if cached.hit and cached.payload:
                return {"empty": True, "response": AskResponse.model_validate(cached.payload)}

        # Greetings / meta chat: skip graph + vector retrieval entirely
        if not needs_retrieval(query) and not (pack == "documents" and has_document_signal(query)):
            return {"empty": True, "response": self._chitchat_response(query)}

        if pack == "github":
            self._ontology_registry.load("github")

        linked = self._link_for_pack(pack, query)
        graph_nodes: list[GraphNode] = []
        graph_paths: list[str] = []
        seen_nodes: set[tuple[str, str]] = set()

        one_hop_types = {"Document"} if pack == "documents" else {"Repository", "Path"}
        for node in linked:
            nodes, _edges, paths = self._graph.expand(
                self._tenant_id,
                node.entity_type,
                node.entity_id,
                hops=1 if node.entity_type in one_hop_types else 2,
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
        evidence = self._query_vectors(
            query_embedding,
            entity_ids=entity_ids or None,
            top_k=4,
            pack=pack,
            query=query,
        )
        if not evidence:
            evidence = self._query_vectors(
                query_embedding,
                entity_ids=None,
                top_k=4,
                pack=pack,
                query=query,
            )

        if not evidence and not graph_nodes:
            linked_n = len(linked)
            if pack == "documents":
                if linked_n == 0:
                    why = "We couldn't match your question to a synced document or extracted entity."
                    checked = "No linked document entities, no graph neighborhood, and no evidence snippets."
                    nxt = (
                        "Sync a documents folder (such as `data/sample_pdfs`) via **Sync Documents Folder** "
                        "or `POST /v1/sync/documents`, or name a synced filename and try again."
                    )
                else:
                    why = "We recognized a document reference in your question, but found no related synced details."
                    checked = (
                        f"Linked {linked_n} entit{'y' if linked_n == 1 else 'ies'}, "
                        "but 0 neighborhood nodes and 0 evidence snippets."
                    )
                    nxt = (
                        "Re-sync your documents folder (such as `data/sample_pdfs`) via **Sync Documents Folder**, "
                        "then name a synced filename or topic and try again."
                    )
            elif linked_n == 0:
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
        if pack == "documents":
            bundle = PromptBundle(
                system=_DOCUMENT_SYSTEM_PROMPT,
                user=bundle.user,
                query=bundle.query,
                context=bundle.context,
                naive_context=bundle.naive_context,
            )
        return {
            "empty": False,
            "pack": pack,
            "bundle": bundle,
            "clean_query": query,
            "cache_key": cache_key,
            "evidence": evidence,
            "graph_paths": graph_paths,
            "linked": linked,
        }

    def _ask_multidirectional(
        self,
        request: AskRequest,
        *,
        pack: str | None = None,
        decision: RouteDecision | None = None,
    ) -> AskResponse:
        active_pack = pack or select_pack(request.query, request.use_case)
        active_decision = decision or (
            self._router.route(request.query) if self._router is not None else None
        )
        if active_pack == "github":
            self._ontology_registry.load("github")

        captured_chunks: list[EvidenceChunk] = []
        captured_paths: list[str] = []
        captured_linked: list[GraphNode] = []
        captured_nodes: list[GraphNode] = []
        usage_holder: list[LLMUsage] = []
        one_hop_types = {"Document"} if active_pack == "documents" else {"Repository", "Path"}

        @traced("neo4j_graph_search", run_type="retriever")
        def graph_search_fn(q: str) -> dict[str, Any]:
            linked = self._link_for_pack(active_pack, q)
            captured_linked.extend(linked)
            nodes: list[GraphNode] = []
            paths: list[str] = []
            seen: set[tuple[str, str]] = set()
            for node in linked:
                exp_nodes, _edges, exp_paths = self._graph.expand(
                    self._tenant_id,
                    node.entity_type,
                    node.entity_id,
                    hops=1 if node.entity_type in one_hop_types else 2,
                    limit=25,
                )
                for n in exp_nodes:
                    key = (n.entity_type, n.entity_id)
                    if key not in seen:
                        seen.add(key)
                        nodes.append(n)
                paths.extend(exp_paths)
            captured_nodes.extend(nodes)
            captured_paths.extend(paths)
            return {
                "linked": [EntityRecord(n.entity_type, n.entity_id, n.properties) for n in linked],
                "nodes": [EntityRecord(n.entity_type, n.entity_id, n.properties) for n in nodes],
                "paths": paths,
            }

        @traced("pinecone_vector_search", run_type="retriever")
        def vector_search_fn(q: str, entity_ids: list[str] | None) -> list[ScoredEvidence]:
            emb = self._embedder.embed_query(q)
            chunks = self._query_vectors(
                emb,
                entity_ids=entity_ids,
                top_k=4,
                pack=active_pack,
                query=request.query,
            )
            captured_chunks.extend(chunks)
            return [
                ScoredEvidence(
                    chunk_id=c.chunk_id,
                    entity_type=c.entity_type,
                    entity_id=c.entity_id,
                    text=c.text,
                    score=c.score if c.score is not None else 0.75,
                    url=c.url or "",
                )
                for c in chunks
            ]

        @traced("neo4j_reverse_expand", run_type="retriever")
        def graph_expand_ids_fn(ids: list[str]) -> dict[str, Any]:
            rev_nodes: list[EntityRecord] = []
            rev_paths: list[str] = []
            id_to_type = {c.entity_id: c.entity_type for c in captured_chunks}
            default_type = "Document" if active_pack == "documents" else "Repository"
            for eid in ids[:5]:
                etype = id_to_type.get(eid, default_type)
                exp_nodes, _edges, exp_paths = self._graph.expand(
                    self._tenant_id, etype, eid, hops=1, limit=15
                )
                rev_nodes.extend(
                    EntityRecord(n.entity_type, n.entity_id, n.properties) for n in exp_nodes
                )
                rev_paths.extend(exp_paths)
            captured_paths.extend(rev_paths)
            return {"nodes": rev_nodes, "paths": rev_paths}

        @traced("groq_llm_call", run_type="llm")
        def llm_call_fn(model_name: str, system: str, user: str) -> str:
            route_max_tokens = active_decision.max_tokens if active_decision is not None else None
            route_reasoning = (
                active_decision.reasoning_effort if active_decision is not None else None
            )
            llm = self._resolve_llm(
                request.groq_api_key,
                model=model_name,
                max_tokens=route_max_tokens,
                reasoning_effort=route_reasoning,
            )
            effective_system = _DOCUMENT_SYSTEM_PROMPT if active_pack == "documents" else system
            answer, provider_usage = self._complete_llm(
                llm,
                effective_system,
                user,
                max_tokens=route_max_tokens,
                reasoning_effort=route_reasoning,
            )
            usage_holder.append(provider_usage)
            return answer

        toolkit = AgentToolkit(
            tenant_id=self._tenant_id,
            graph_search_fn=graph_search_fn,
            vector_search_fn=vector_search_fn,
            graph_expand_ids_fn=graph_expand_ids_fn,
            sync_fn=self._sync_fn if active_pack == "github" else None,
        )
        agent = MultidirectionalAgent(
            toolkit=toolkit,
            llm_call_fn=llm_call_fn,
            router=self._router,
            short_term=self._short_term,
            long_term=self._long_term,
            min_relevance_score=self._vector_min_score if self._vector_min_score > 0.0 else 0.35,
        )
        res = agent.run(
            tenant_id=self._tenant_id,
            query=request.query,
            session_id=request.session_id or "",
            user_id=request.user_id or "",
        )

        answer_text = res.answer
        if res.mode == "chitchat":
            answer_text = chitchat_reply(request.query)
        elif (
            active_pack == "documents"
            and res.model_used is None
            and answer_text.startswith("## Couldn't find enough context")
        ):
            answer_text = (
                "## Couldn't find enough context\n\n"
                "- **Why:** No matching synced documents, extracted entities, or high-relevance "
                "document snippets were found even after query refinement.\n"
                "- **Try next:** Sync a documents folder (such as `data/sample_pdfs`) via "
                "**Sync Documents Folder** or `POST /v1/sync/documents`, or name a synced filename and try again."
            )

        usage = usage_holder[-1] if usage_holder else LLMUsage()
        q_tokens = estimate_tokens(request.query)
        opt_tokens = res.optimized_context_tokens
        naive_tokens = max(res.naive_context_tokens, opt_tokens)
        saved = max(0, naive_tokens - opt_tokens)
        red_pct = round((saved / naive_tokens) * 100, 1) if naive_tokens > 0 else 0.0

        return AskResponse(
            answer=answer_text,
            citations=self._citations_from_evidence(
                captured_chunks,
                graph_nodes=(
                    [*captured_linked, *captured_nodes]
                    if active_pack == "documents"
                    else None
                ),
                route_mode=res.mode,
            ),
            confidence=(
                1.0
                if res.mode in {"chitchat", "agent_task"}
                else self._confidence(
                    captured_chunks,
                    captured_linked,
                    route_mode=res.mode,
                    graph_paths=captured_paths,
                )
            ),
            graph_path=captured_paths[:10],
            tokens=TokenBreakdown(
                query_tokens=q_tokens,
                context_tokens=opt_tokens,
                system_tokens=0,
                input_tokens=usage.input_tokens or (q_tokens + opt_tokens),
                output_tokens=usage.output_tokens or estimate_tokens(res.answer),
                total_tokens=usage.total_tokens or (q_tokens + opt_tokens + estimate_tokens(res.answer)),
                source="provider" if usage.total_tokens else "estimate",
                optimization=TokenOptimization(
                    optimized_context_tokens=opt_tokens,
                    naive_context_tokens=naive_tokens,
                    tokens_saved=saved,
                    reduction_pct=red_pct,
                ),
            ),
            route_mode=res.mode,
            model_used=res.model_used,
            retries_used=res.retries_used,
            tool_events=res.tool_events,
        )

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

    @staticmethod
    def _complete_llm(
        llm: LLMClient,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[str, LLMUsage]:
        params = inspect.signature(llm.complete).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if max_tokens is not None and (has_var_kw or "max_tokens" in params):
            kwargs["max_tokens"] = max_tokens
        if reasoning_effort is not None and (has_var_kw or "reasoning_effort" in params):
            kwargs["reasoning_effort"] = reasoning_effort
        if kwargs:
            return llm.complete(system, user, **kwargs)  # type: ignore[call-arg]
        return llm.complete(system, user)

    def _resolve_llm(
        self,
        groq_api_key: str | None,
        model: str | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMClient:
        if self._llm_factory is not None:
            params = inspect.signature(self._llm_factory).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            extra_kwargs: dict[str, Any] = {}
            if max_tokens is not None and (has_var_kw or "max_tokens" in params):
                extra_kwargs["max_tokens"] = max_tokens
            if reasoning_effort is not None and (has_var_kw or "reasoning_effort" in params):
                extra_kwargs["reasoning_effort"] = reasoning_effort

            if model:
                if extra_kwargs:
                    try:
                        return self._llm_factory(groq_api_key, model, **extra_kwargs)  # type: ignore[call-arg]
                    except TypeError:
                        pass
                try:
                    return self._llm_factory(groq_api_key, model)  # type: ignore[call-arg]
                except TypeError:
                    return self._llm_factory(groq_api_key)
            if extra_kwargs:
                try:
                    return self._llm_factory(groq_api_key, **extra_kwargs)  # type: ignore[call-arg]
                except TypeError:
                    pass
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
    def _clean_doc_title(
        raw_title: str | None,
        entity_id: str,
        *,
        page: int | None = None,
    ) -> str:
        base = (raw_title or "").strip()
        if base.startswith("doc:"):
            base = base[4:]
        if not base:
            base = entity_id[4:] if entity_id.startswith("doc:") else entity_id
        if page is not None:
            suffix = f"(p. {page})"
            if suffix not in base:
                return f"{base} {suffix}"
        return base

    @classmethod
    def _citations_from_evidence(
        cls,
        evidence: list[EvidenceChunk],
        *,
        graph_nodes: list[GraphNode] | None = None,
        route_mode: str | None = None,
    ) -> list[Citation]:
        citations: list[Citation] = []
        seen_chunk_ids: set[str] = set()
        seen_doc_keys: set[tuple[str, str, int | None]] = set()
        docs_with_snippets: set[str] = {
            c.entity_id
            for c in evidence
            if c.entity_type == "Document" and (c.text or "").strip()
        }

        for chunk in evidence:
            if chunk.entity_type == "Document":
                snippet_raw = (chunk.text or "").strip()
                if not snippet_raw and chunk.entity_id in docs_with_snippets:
                    continue
                match = _DOC_PAGE_HEADER_RE.search(snippet_raw)
                page = int(match.group(2)) if match else None
                header_name = match.group(1).strip() if match else None
                key = (chunk.entity_type, chunk.entity_id, page)
                if key in seen_doc_keys:
                    continue
                seen_doc_keys.add(key)
                title = cls._clean_doc_title(
                    chunk.title or header_name,
                    chunk.entity_id,
                    page=page,
                )
                snippet = (
                    (snippet_raw[:240] + "…")
                    if len(snippet_raw) > 240
                    else (snippet_raw or None)
                )
                citations.append(
                    Citation(
                        entity_type=chunk.entity_type,
                        entity_id=chunk.entity_id,
                        title=title,
                        url=chunk.url,
                        snippet=snippet,
                    )
                )
                continue

            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            citations.append(
                Citation(
                    entity_type=chunk.entity_type,
                    entity_id=chunk.entity_id,
                    title=chunk.title,
                    url=chunk.url,
                    snippet=(chunk.text[:240] + "…") if len(chunk.text) > 240 else chunk.text,
                )
            )

        if graph_nodes:
            for node in graph_nodes:
                if node.entity_type != "Document":
                    continue
                if node.entity_id in docs_with_snippets:
                    continue
                key = ("Document", node.entity_id, None)
                if key in seen_doc_keys:
                    continue
                if route_mode != "graph_only" and any(
                    k[0] == "Document" and k[1] == node.entity_id for k in seen_doc_keys
                ):
                    continue
                seen_doc_keys.add(key)
                raw_title = (
                    node.properties.get("path")
                    or node.properties.get("title")
                    or node.entity_id
                )
                citations.append(
                    Citation(
                        entity_type="Document",
                        entity_id=node.entity_id,
                        title=cls._clean_doc_title(str(raw_title), node.entity_id),
                        url=None,
                        snippet=None,
                    )
                )

        return citations

    @staticmethod
    def _confidence(
        evidence: list[EvidenceChunk],
        linked: list[GraphNode],
        route_mode: str | None = None,
        graph_paths: list[str] | None = None,
    ) -> float:
        if not evidence:
            if route_mode == "graph_only" and (linked or graph_paths):
                score = 0.70 + min(len(linked), 3) * 0.05
                if graph_paths:
                    score += 0.05
                return round(min(score, 0.90), 2)
            return 0.2 if linked else 0.0
        base = 0.45 + min(len(evidence), 4) * 0.05
        if linked:
            base += 0.15
        return round(min(base, 0.95), 2)
