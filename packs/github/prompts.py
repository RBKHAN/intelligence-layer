from __future__ import annotations

from dataclasses import dataclass

from core.models.graph import EvidenceChunk, GraphNode
from core.optimization.prompt_packer import EntityRecord, PromptPacker, ScoredEvidence

SYSTEM_PROMPT = """You are a read-only GitHub intelligence assistant for an end-user UI.
Answer ONLY using the provided retrieval status, entities, paths, and evidence.
Never invent URLs, SHAs, owners, commits, files, or CI conclusions.

Write for humans:
- Clear, friendly tone (not raw retrieval logs or internal jargon).
- Use Markdown formatting: short headings, bullet lists, and `code` for file/repo names.
- Lead with the direct answer in one sentence, then brief supporting details.
- Keep it concise (usually under ~120 words unless listing files).

If you cannot answer confidently, do NOT say only "I don't know".
Use this Markdown shape:
## Couldn't find enough context
- **Why:** <precise reason in plain language>
- **What we checked:** <friendly summary of retrieval, not raw field names>
- **Try next:** <one concrete action>
"""

_DEFAULT_PACKER = PromptPacker(min_evidence_score=0.35)


@dataclass(frozen=True)
class PromptBundle:
    system: str
    user: str
    query: str
    context: str
    naive_context: str


def _retrieval_status(
    *,
    linked: list[GraphNode],
    graph_nodes: list[GraphNode],
    evidence: list[EvidenceChunk],
) -> list[str]:
    linked_n = len(linked)
    nodes_n = len(graph_nodes)
    evidence_n = len(evidence)
    lines = [
        f"- linked_entities: {linked_n}",
        f"- neighborhood_nodes: {nodes_n}",
        f"- evidence_chunks: {evidence_n}",
    ]
    if evidence_n == 0 and nodes_n == 0:
        lines.append("- issue: no graph neighborhood and no vector evidence retrieved")
    elif evidence_n == 0:
        lines.append("- issue: vector evidence empty; only graph neighborhood is available")
    elif linked_n == 0:
        lines.append("- issue: no entities linked from the question; retrieval may be weakly scoped")
    return lines


def build_ask_prompts(
    query: str,
    *,
    linked: list[GraphNode],
    graph_nodes: list[GraphNode],
    graph_paths: list[str],
    evidence: list[EvidenceChunk],
) -> PromptBundle:
    packed = _DEFAULT_PACKER.pack(
        linked=[EntityRecord(n.entity_type, n.entity_id, n.properties) for n in linked],
        neighborhood=[EntityRecord(n.entity_type, n.entity_id, n.properties) for n in graph_nodes],
        paths=graph_paths,
        evidence=[
            ScoredEvidence(
                chunk_id=c.chunk_id,
                entity_type=c.entity_type,
                entity_id=c.entity_id,
                text=c.text,
                score=c.score if c.score is not None else 1.0,
                title=c.title,
                url=c.url,
            )
            for c in evidence
        ],
    )

    status_header = "Retrieval status:\n" + "\n".join(
        _retrieval_status(linked=linked, graph_nodes=graph_nodes, evidence=evidence)
    )
    context_with_status = f"{status_header}\n\n{packed.optimized_context}"
    naive_with_status = f"{status_header}\n\n{packed.naive_context}"

    user = f"""Question:
{query}

{context_with_status}

Reply in user-friendly Markdown for the UI.
If you can answer, lead with the answer then short bullets.
If not, use the Couldn't find enough context format with Why / What we checked / Try next.
"""
    return PromptBundle(
        system=SYSTEM_PROMPT,
        user=user,
        query=query,
        context=context_with_status,
        naive_context=naive_with_status,
    )