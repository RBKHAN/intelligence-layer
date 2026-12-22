from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from core.observability import traced
from core.ports.llm import LLMClient
from core.tokens import estimate_tokens

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)

_SYSTEM_PROMPT = (
    "You are an information extraction engine. Extract key entities and relationships "
    "from the provided document.\n"
    "Respond with STRICT JSON ONLY: no prose, no explanations, no markdown code fences, "
    "and no tool calls.\n"
    "Use this exact JSON schema:\n"
    '{"entities": [{"category": "Person|Organization|Product|Concept|Location|System|Event|Metric", '
    '"name": "Entity Name", "summary": "Brief 1-sentence description"}], '
    '"relations": [{"source": "Entity A", "target": "Entity B", "relation": "UPPER_SNAKE_RELATION"}]}\n'
    "Rules:\n"
    '- Return a single valid JSON object with top-level keys "entities" and "relations".\n'
    "- Keep entity names concise and canonical; avoid duplicates.\n"
    "- Only include entities and relations supported by the document text.\n"
    '- If nothing can be extracted, return {"entities": [], "relations": []}.'
)


class ExtractedEntity(BaseModel):
    """Entity extracted dynamically from a document."""

    category: str
    name: str
    summary: str = ""


class ExtractedRelation(BaseModel):
    """Directed relation between two extracted entities."""

    source: str
    target: str
    relation: str


class ExtractionResult(BaseModel):
    """Structured graph extraction output for a single document."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


def _normalize_name(value: str) -> str:
    return " ".join(value.strip().split()).lower()


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text so ``estimate_tokens(result) <= max_tokens``."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1

    truncated = text[:lo].rstrip()
    # Avoid cutting mid-word when a nearby whitespace boundary exists
    if lo < len(text) and not text[lo].isspace():
        last_space = truncated.rfind(" ")
        if last_space > int(len(truncated) * 0.7):
            candidate = truncated[:last_space].rstrip()
            if candidate and estimate_tokens(candidate) <= max_tokens:
                truncated = candidate

    return truncated


class DynamicGraphExtractor:
    """Extracts typed entities and relations from arbitrary documents via an LLM."""

    def __init__(self, llm: LLMClient, max_input_tokens: int = 1500) -> None:
        if max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        self._llm = llm
        self._max_input_tokens = max_input_tokens

    @traced("documents_extract_graph", run_type="chain")
    def extract(self, doc_title: str, text: str) -> ExtractionResult:
        """Extract deduplicated entities and valid relations from document text."""
        if not text or not text.strip():
            return ExtractionResult()

        truncated_text = _truncate_text_to_tokens(text.strip(), self._max_input_tokens)
        if not truncated_text:
            return ExtractionResult()

        user_prompt = f"Document Title: {doc_title}\n\nDocument Content:\n{truncated_text}"

        try:
            raw_response, _usage = self._llm.complete(_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:
            logger.warning("LLM extraction failed for '%s': %s", doc_title, exc)
            return ExtractionResult()

        return self._parse_response(doc_title, raw_response)

    def _parse_response(self, doc_title: str, raw_response: str) -> ExtractionResult:
        if not isinstance(raw_response, str) or not raw_response.strip():
            logger.warning("Empty LLM extraction response for '%s'", doc_title)
            return ExtractionResult()

        cleaned = _strip_code_fences(raw_response)
        try:
            payload: Any = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Malformed JSON in LLM extraction for '%s': %s", doc_title, exc)
            return ExtractionResult()

        if not isinstance(payload, dict):
            logger.warning(
                "Expected JSON object from LLM extraction for '%s', got %s",
                doc_title,
                type(payload).__name__,
            )
            return ExtractionResult()

        entities = self._normalize_entities(payload.get("entities"))
        canonical_names = {_normalize_name(e.name): e.name for e in entities}
        relations = self._normalize_relations(payload.get("relations"), canonical_names)

        return ExtractionResult(entities=entities, relations=relations)

    @staticmethod
    def _normalize_entities(raw_entities: Any) -> list[ExtractedEntity]:
        if not isinstance(raw_entities, list):
            return []

        deduped: list[ExtractedEntity] = []
        seen_index: dict[str, int] = {}

        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            name = " ".join(str(item.get("name") or "").strip().split())
            if not name:
                continue

            category = " ".join(str(item.get("category") or "").strip().split()) or "Concept"
            summary = str(item.get("summary") or "").strip()
            key = _normalize_name(name)

            if key in seen_index:
                existing = deduped[seen_index[key]]
                if not existing.summary and summary:
                    deduped[seen_index[key]] = existing.model_copy(update={"summary": summary})
                continue

            seen_index[key] = len(deduped)
            deduped.append(ExtractedEntity(category=category, name=name, summary=summary))

        return deduped

    @staticmethod
    def _normalize_relations(
        raw_relations: Any,
        canonical_names: dict[str, str],
    ) -> list[ExtractedRelation]:
        if not isinstance(raw_relations, list):
            return []

        relations: list[ExtractedRelation] = []
        seen: set[tuple[str, str, str]] = set()

        for item in raw_relations:
            if not isinstance(item, dict):
                continue
            raw_source = " ".join(str(item.get("source") or "").strip().split())
            raw_target = " ".join(str(item.get("target") or "").strip().split())
            relation = " ".join(str(item.get("relation") or "").strip().split())

            if not raw_source or not raw_target or not relation:
                continue

            source = canonical_names.get(_normalize_name(raw_source), raw_source)
            target = canonical_names.get(_normalize_name(raw_target), raw_target)
            rel_key = (_normalize_name(source), _normalize_name(target), relation.lower())
            if rel_key in seen:
                continue

            seen.add(rel_key)
            relations.append(
                ExtractedRelation(source=source, target=target, relation=relation)
            )

        return relations
