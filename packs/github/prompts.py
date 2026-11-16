from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.models.graph import EvidenceChunk, GraphNode

# Keep prompts under Groq free-tier TPM (~8k) for small models.
_MAX_LINKED = 8
_MAX_NODES = 12
_MAX_PATHS = 6
_MAX_EVIDENCE = 4
_MAX_EVIDENCE_CHARS = 400
_MAX_PROP_CHARS = 80

SYSTEM_PROMPT = """You are a read-only GitHub intelligence assistant for an end-user UI.
Answer ONLY using the provided retrieval status, graph facts, neighborhood, and evidence.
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


def _retrieval_status(
    *,
    linked: list[GraphNode],
    graph_nodes: list[GraphNode],
    evidence: list[EvidenceChunk],
) -> list[str]:
    linked_n = len(linked)
    nodes_n = len(graph_nodes)
    evidence_n = len(evidence)
    path_n = sum(1 for n in graph_nodes if n.entity_type == "Path")
    commit_n = sum(1 for n in graph_nodes if n.entity_type == "Commit")
    lines = [
        f"- linked_entities: {linked_n}",
        f"- neighborhood_nodes: {nodes_n}",
        f"- evidence_chunks: {evidence_n}",
        f"- commits_in_neighborhood: {commit_n}",
        f"- paths_in_neighborhood: {path_n}",
    ]
    if evidence_n == 0 and nodes_n == 0:
        lines.append(
            "- issue: no graph neighborhood and no vector evidence retrieved for this query"
        )
    elif evidence_n == 0:
        lines.append(
            "- issue: vector evidence empty; only graph neighborhood is available"
        )
    elif linked_n == 0:
        lines.append(
            "- issue: no entities linked from the question; retrieval may be weakly scoped"
        )
    return lines

_PROP_KEYS = (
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
    "kind",
    "sha",
    "number",
)


@dataclass(frozen=True)
class PromptBundle:
    system: str
    user: str
    query: str
    context: str
    naive_context: str


def _compact_props(props: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in _PROP_KEYS:
        if key not in props:
            continue
        value = props.get(key)
        if value is None or value == "":
            continue
        text = str(value)
        if len(text) > _MAX_PROP_CHARS:
            text = text[:_MAX_PROP_CHARS] + "…"
        parts.append(f"{key}={text}")
    return "{" + ", ".join(parts) + "}"


def _prefer_nodes(graph_nodes: list[GraphNode], limit: int) -> list[GraphNode]:
    """Prefer structural entities over flooding the prompt with Path nodes."""
    priority = {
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
    ordered = sorted(
        graph_nodes,
        key=lambda n: (priority.get(n.entity_type, 50), n.entity_id),
    )
    selected: list[GraphNode] = []
    path_count = 0
    for node in ordered:
        if node.entity_type == "Path":
            if path_count >= 5:
                continue
            path_count += 1
        selected.append(node)
        if len(selected) >= limit:
            break
    return selected


def _graph_facts(graph_nodes: list[GraphNode]) -> list[str]:
    counts = Counter(n.entity_type for n in graph_nodes)
    facts = [f"- {etype} count: {count}" for etype, count in sorted(counts.items())]
    commits = [n for n in graph_nodes if n.entity_type == "Commit"]
    if commits:
        dated = sorted(
            commits,
            key=lambda n: str(n.properties.get("committed_at") or ""),
            reverse=True,
        )
        for commit in dated[:3]:
            facts.append(
                "- Commit "
                f"{commit.entity_id[:7]} @ {commit.properties.get('committed_at', '')}: "
                f"{str(commit.properties.get('message') or '')[:80]}"
            )
    else:
        facts.append("- Commit count: 0")

    paths = [n for n in graph_nodes if n.entity_type == "Path"]
    if paths:
        facts.append(f"- Path count: {len(paths)}")
        names = sorted({str(n.properties.get("path") or n.entity_id) for n in paths})
        facts.append(f"- Sample paths: {', '.join(names[:12])}")
    return facts


def _build_context_block(
    *,
    linked_lines: list[str],
    facts: list[str],
    node_lines: list[str],
    path_lines: list[str],
    evidence_lines: list[str],
) -> str:
    return f"""Graph facts:
{chr(10).join(facts) or '(none)'}

Linked:
{chr(10).join(linked_lines) or '(none)'}

Neighborhood:
{chr(10).join(node_lines) or '(none)'}

Paths:
{chr(10).join(path_lines) or '(none)'}

Evidence:
{chr(10).join(evidence_lines) or '(none)'}"""


def _naive_context(
    *,
    linked: list[GraphNode],
    graph_nodes: list[GraphNode],
    graph_paths: list[str],
    evidence: list[EvidenceChunk],
    status_lines: list[str],
) -> str:
    """Unbounded serialization of the same retrieve set — baseline for token-savings demo.

    Includes the same retrieval-status header as the optimized context so the
    comparison is apples-to-apples; only the payload below is uncapped.
    """
    linked_lines = [f"- {n.entity_type}:{n.entity_id} props={n.properties}" for n in linked]
    node_lines = [f"- {n.entity_type}:{n.entity_id} props={n.properties}" for n in graph_nodes]
    evidence_lines = [
        f"[{i}] {c.entity_type}:{c.entity_id} url={c.url or ''} title={c.title or ''}\n{c.text}"
        for i, c in enumerate(evidence, start=1)
    ]
    body = _build_context_block(
        linked_lines=linked_lines,
        facts=_graph_facts(graph_nodes),
        node_lines=node_lines,
        path_lines=[f"- {p}" for p in graph_paths],
        evidence_lines=evidence_lines,
    )
    return f"Retrieval status:\n{chr(10).join(status_lines)}\n\n{body}"


def build_ask_prompts(
    query: str,
    *,
    linked: list[GraphNode],
    graph_nodes: list[GraphNode],
    graph_paths: list[str],
    evidence: list[EvidenceChunk],
) -> PromptBundle:
    compact_nodes = _prefer_nodes(graph_nodes, _MAX_NODES)
    linked_lines = [
        f"- {n.entity_type}:{n.entity_id} {_compact_props(n.properties)}"
        for n in linked[:_MAX_LINKED]
    ]
    node_lines = [
        f"- {n.entity_type}:{n.entity_id} {_compact_props(n.properties)}"
        for n in compact_nodes
    ]
    evidence_lines = [
        f"[{i}] {chunk.entity_type}:{chunk.entity_id} "
        f"title={chunk.title or ''}\n{chunk.text[:_MAX_EVIDENCE_CHARS]}"
        for i, chunk in enumerate(evidence[:_MAX_EVIDENCE], start=1)
    ]
    path_lines = [f"- {p}" for p in graph_paths[:_MAX_PATHS]]
    status_lines = _retrieval_status(
        linked=linked, graph_nodes=graph_nodes, evidence=evidence
    )
    context = _build_context_block(
        linked_lines=linked_lines,
        facts=_graph_facts(graph_nodes),
        node_lines=node_lines,
        path_lines=path_lines,
        evidence_lines=evidence_lines,
    )
    # Include retrieval status in the optimized context for token accounting + the model
    context_with_status = (
        f"Retrieval status:\n{chr(10).join(status_lines)}\n\n{context}"
    )
    user = f"""Question:
{query}

{context_with_status}

Reply in user-friendly Markdown for the UI.
If you can answer, lead with the answer then short bullets.
If not, use the Couldn't find enough context format with Why / What we checked / Try next.
"""
    naive = _naive_context(
        linked=linked,
        graph_nodes=graph_nodes,
        graph_paths=graph_paths,
        evidence=evidence,
        status_lines=status_lines,
    )
    return PromptBundle(
        system=SYSTEM_PROMPT,
        user=user,
        query=query,
        context=context_with_status,
        naive_context=naive,
    )
