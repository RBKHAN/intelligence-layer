from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.tokens import TokenBudget, TokenCounter


@dataclass(frozen=True)
class EntityRecord:
    entity_type: str
    entity_id: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class ScoredEvidence:
    chunk_id: str
    entity_type: str
    entity_id: str
    text: str
    score: float = 1.0
    title: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class PackedPrompt:
    optimized_context: str
    naive_context: str
    optimized_tokens: int
    naive_tokens: int
    tokens_saved: int
    reduction_pct: float
    dropped_duplicate_entities: int
    dropped_low_score_chunks: int


_ALLOWED_PROPS = (
    "full_name",
    "name",
    "path",
    "title",
    "login",
    "state",
    "merged",
    "conclusion",
    "status",
    "committed_at",
    "message",
    "sha",
    "number",
)

_ENTITY_PRIORITY = {
    "Repository": 0,
    "PullRequest": 1,
    "Commit": 2,
    "WorkflowRun": 3,
    "Job": 4,
    "Person": 5,
    "Team": 6,
    "Workflow": 7,
    "Branch": 8,
    "Organization": 9,
    "Path": 10,
    "Issue": 11,
}


class PromptPacker:
    """Canonical entity-centric context packer that eliminates 3x duplication and enforces token budgets."""

    def __init__(
        self,
        *,
        budget: TokenBudget | None = None,
        min_evidence_score: float = 0.35,
        max_prop_chars: int = 80,
    ) -> None:
        self.budget = budget or TokenBudget()
        self.counter: TokenCounter = self.budget.counter
        self.min_evidence_score = min_evidence_score
        self.max_prop_chars = max_prop_chars

    def _compact_props(self, props: dict[str, Any]) -> str:
        parts: list[str] = []
        for k in _ALLOWED_PROPS:
            v = props.get(k)
            if v is None or v == "":
                continue
            s = str(v)
            if len(s) > self.max_prop_chars:
                s = s[: self.max_prop_chars] + "…"
            parts.append(f"{k}={s}")
        return "{" + ", ".join(parts) + "}" if parts else ""

    def pack(
        self,
        *,
        linked: list[EntityRecord],
        neighborhood: list[EntityRecord],
        paths: list[str],
        evidence: list[ScoredEvidence],
    ) -> PackedPrompt:
        # 1. Deduplicate Linked + Neighborhood into ONE canonical entity map
        linked_keys = {(e.entity_type, e.entity_id) for e in linked}
        canonical: dict[tuple[str, str], EntityRecord] = {}
        duplicate_count = 0

        for record in [*linked, *neighborhood]:
            key = (record.entity_type, record.entity_id)
            if key in canonical:
                duplicate_count += 1
                continue
            canonical[key] = record

        ordered_entities = sorted(
            canonical.values(),
            key=lambda e: (_ENTITY_PRIORITY.get(e.entity_type, 50), e.entity_id),
        )

        # 2. Aggregates only (1 compact line, no repeated entity dumps)
        counts = Counter(e.entity_type for e in ordered_entities)
        summary_line = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "none"

        # 3. Canonical Entity Cards (each entity serialized once)
        entity_lines: list[str] = []
        for e in ordered_entities:
            tag = "[match] " if (e.entity_type, e.entity_id) in linked_keys else ""
            props = self._compact_props(e.properties)
            entity_lines.append(f"- {tag}{e.entity_type}:{e.entity_id} {props}".strip())

        # 4. Unique edges / paths only
        unique_paths = list(dict.fromkeys(paths))
        path_lines = [f"- {p}" for p in unique_paths]

        # Fit graph section strictly within max_graph_tokens
        graph_budget = self.budget.max_graph_tokens
        fitted_entities = self.budget.fit_lines(entity_lines, int(graph_budget * 0.7))
        remaining_graph = max(0, graph_budget - sum(self.counter.count(l) + 1 for l in fitted_entities))
        fitted_paths = self.budget.fit_lines(path_lines, remaining_graph)

        # 5. Evidence Delta: filter by score, deduplicate chunk_id, fit within max_evidence_tokens
        dropped_low_score = 0
        seen_chunks: set[str] = set()
        evidence_blocks: list[str] = []
        used_ev_tokens = 0

        for chunk in sorted(evidence, key=lambda c: c.score, reverse=True):
            if chunk.score < self.min_evidence_score:
                dropped_low_score += 1
                continue
            if chunk.chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk.chunk_id)

            header = f"[{len(evidence_blocks) + 1}] {chunk.entity_type}:{chunk.entity_id}"
            if chunk.title:
                header += f" ({chunk.title})"
            remaining = self.budget.max_evidence_tokens - used_ev_tokens
            if remaining < 25:
                break
            body = self.counter.truncate(chunk.text.strip(), remaining - self.counter.count(header) - 2)
            block = f"{header}\n{body}"
            block_tokens = self.counter.count(block) + 2
            evidence_blocks.append(block)
            used_ev_tokens += block_tokens

        optimized_context = (
            f"Summary: {summary_line}\n\n"
            f"Entities:\n{chr(10).join(fitted_entities) or '(none)'}\n\n"
            f"Paths:\n{chr(10).join(fitted_paths) or '(none)'}\n\n"
            f"Evidence:\n{chr(10).join(evidence_blocks) or '(none)'}"
        )

        # Honest naive baseline (the old un-deduplicated, uncapped format)
        naive_linked = [f"- {e.entity_type}:{e.entity_id} props={e.properties}" for e in linked]
        naive_nodes = [f"- {e.entity_type}:{e.entity_id} props={e.properties}" for e in neighborhood]
        naive_ev = [
            f"[{i}] {c.entity_type}:{c.entity_id} url={c.url or ''} title={c.title or ''}\n{c.text}"
            for i, c in enumerate(evidence, start=1)
        ]
        naive_context = (
            f"Linked:\n{chr(10).join(naive_linked) or '(none)'}\n\n"
            f"Neighborhood:\n{chr(10).join(naive_nodes) or '(none)'}\n\n"
            f"Paths:\n{chr(10).join(f'- {p}' for p in paths) or '(none)'}\n\n"
            f"Evidence:\n{chr(10).join(naive_ev) or '(none)'}"
        )

        opt_tokens = self.counter.count(optimized_context)
        naive_tokens = max(self.counter.count(naive_context), opt_tokens)
        saved = max(0, naive_tokens - opt_tokens)
        pct = round((saved / naive_tokens) * 100, 1) if naive_tokens > 0 else 0.0

        return PackedPrompt(
            optimized_context=optimized_context,
            naive_context=naive_context,
            optimized_tokens=opt_tokens,
            naive_tokens=naive_tokens,
            tokens_saved=saved,
            reduction_pct=pct,
            dropped_duplicate_entities=duplicate_count,
            dropped_low_score_chunks=dropped_low_score,
        )
