from __future__ import annotations

import re

from core.models.graph import GraphNode
from core.observability import traced
from core.ports.graph import GraphStore

_DOC_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])"
    r"([A-Za-z0-9_.-]+(?:[/\\][A-Za-z0-9_.-]+)*\.(?:pdf|docx|txt|md|csv))"
    r"(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_DOUBLE_QUOTED_RE = re.compile(r'"([^"]{2,})"')
_SINGLE_QUOTED_RE = re.compile(r"(?<!\w)'([^']{2,})'(?!\w)")
_CAPITALIZED_PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z][A-Za-z0-9_-]*)+)\b"
)
_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]{3,}")

_BROAD_LISTING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:list|show|display|enumerate|summarize|overview|inventory)\b"
        r".*\b(?:documents|docs|files|pdfs|docx|notes|reports)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what|which)\s+(?:all\s+)?"
        r"(?:uploaded|synced|indexed|available|stored|local|ingested)?\s*"
        r"(?:documents|docs|files|pdfs)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\ball\s+(?:the\s+|our\s+|my\s+)?"
        r"(?:uploaded|synced|indexed|available|stored|local|ingested)?\s*"
        r"(?:documents|docs|files|pdfs)\b",
        re.IGNORECASE,
    ),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        # Common English stopwords (len >= 3)
        "about",
        "above",
        "after",
        "all",
        "also",
        "and",
        "any",
        "are",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "can",
        "could",
        "did",
        "does",
        "done",
        "during",
        "each",
        "every",
        "few",
        "for",
        "from",
        "had",
        "has",
        "have",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "into",
        "its",
        "just",
        "know",
        "let",
        "like",
        "make",
        "many",
        "may",
        "might",
        "mine",
        "more",
        "most",
        "much",
        "must",
        "need",
        "new",
        "not",
        "now",
        "old",
        "one",
        "only",
        "onto",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "please",
        "put",
        "same",
        "say",
        "see",
        "shall",
        "she",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "too",
        "two",
        "under",
        "use",
        "very",
        "want",
        "was",
        "way",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        # Document & query-action stopwords
        "available",
        "check",
        "content",
        "contents",
        "csv",
        "describe",
        "detail",
        "details",
        "doc",
        "docs",
        "document",
        "documents",
        "docx",
        "explain",
        "file",
        "files",
        "find",
        "folder",
        "folders",
        "get",
        "give",
        "indexed",
        "info",
        "information",
        "ingested",
        "list",
        "local",
        "look",
        "overview",
        "page",
        "pages",
        "pdf",
        "pdfs",
        "read",
        "search",
        "section",
        "sections",
        "show",
        "stored",
        "summaries",
        "summarize",
        "summary",
        "synced",
        "tell",
        "text",
        "txt",
        "uploaded",
    }
)


def _extract_doc_paths(query: str) -> list[str]:
    seen: set[str] = set()
    results: list[str] = []
    for raw in _DOC_PATH_RE.findall(query):
        normalized = raw.replace("\\", "/").strip()
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            results.append(normalized)
    return results


def _extract_entity_phrases(query: str) -> list[str]:
    seen: set[str] = set()
    phrases: list[str] = []

    def _record(candidate: str) -> None:
        cleaned = " ".join(candidate.strip().split())
        if len(cleaned) < 2:
            return
        if _DOC_PATH_RE.fullmatch(cleaned):
            return
        key = cleaned.lower()
        if key in _STOPWORDS or key in seen:
            return
        seen.add(key)
        phrases.append(cleaned)

    for match in _DOUBLE_QUOTED_RE.findall(query):
        _record(match)
    for match in _SINGLE_QUOTED_RE.findall(query):
        _record(match)

    for match in _CAPITALIZED_PHRASE_RE.findall(query):
        words = match.split()
        # Drop leading sentence-start stopwords (e.g., "Show Acme Corp" -> "Acme Corp")
        while words and words[0].lower() in _STOPWORDS:
            words.pop(0)
        if len(words) >= 2:
            _record(" ".join(words))

    return phrases


def _extract_filtered_tokens(query: str, *, max_tokens: int = 12) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    for raw in _ALNUM_TOKEN_RE.findall(query):
        key = raw.lower()
        if key in _STOPWORDS or key in seen:
            continue
        seen.add(key)
        tokens.append(raw)
        if len(tokens) >= max_tokens:
            break
    return tokens


def _is_broad_document_listing_query(query: str) -> bool:
    return any(pattern.search(query) for pattern in _BROAD_LISTING_PATTERNS)


@traced(name="documents_link_entities")
def link_document_entities(
    tenant_id: str,
    query: str,
    graph: GraphStore,
    *,
    max_results: int = 25,
) -> list[GraphNode]:
    """Zero-LLM entity and document linker scoped to ``:Document`` and ``:Entity`` nodes."""
    if not query or not query.strip() or max_results <= 0:
        return []

    linked: dict[tuple[str, str], GraphNode] = {}

    def add(nodes: list[GraphNode]) -> bool:
        for node in nodes:
            if len(linked) >= max_results:
                return True
            key = (node.entity_type, node.entity_id)
            if key not in linked:
                linked[key] = node
        return len(linked) >= max_results

    # (a) Explicit document filenames / paths (.pdf, .docx, .txt, .md, .csv)
    for doc_ref in _extract_doc_paths(query):
        if add(graph.find_entities(tenant_id, "Document", name_contains=doc_ref, limit=5)):
            return list(linked.values())

    # (b) Quoted phrases and contiguous capitalized multi-word phrases
    for phrase in _extract_entity_phrases(query):
        if add(graph.find_entities(tenant_id, "Entity", name_contains=phrase, limit=5)):
            return list(linked.values())

    # (c) Filtered alphanumeric tokens (len >= 3, excluding stopwords, capped at 12)
    for token in _extract_filtered_tokens(query, max_tokens=12):
        for etype in ("Entity", "Document"):
            if add(graph.find_entities(tenant_id, etype, name_contains=token, limit=5)):
                return list(linked.values())

    # (d) Broad document listing fallback when nothing specific matched
    if not linked and _is_broad_document_listing_query(query):
        add(graph.find_entities(tenant_id, "Document", limit=min(20, max_results)))

    return list(linked.values())
