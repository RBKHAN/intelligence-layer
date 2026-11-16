from __future__ import annotations

import re

from core.models.graph import GraphNode
from core.ports.graph import GraphStore

_PR_RE = re.compile(r"(?:#|PR\s*|pr\s*)(\d+)", re.IGNORECASE)
_REPO_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")
_SHA_RE = re.compile(r"\b([0-9a-f]{7,40})\b", re.IGNORECASE)
_PATH_RE = re.compile(
    r"\b([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]+|[A-Za-z0-9_.-]+\.[A-Za-z0-9]+)\b"
)


def link_entities(tenant_id: str, query: str, graph: GraphStore) -> list[GraphNode]:
    """Lightweight entity linking for GitHub questions."""
    linked: dict[tuple[str, str], GraphNode] = {}

    def add(nodes: list[GraphNode]) -> None:
        for node in nodes:
            linked[(node.entity_type, node.entity_id)] = node

    for match in _REPO_RE.findall(query):
        add(graph.find_entities(tenant_id, "Repository", properties={"full_name": match}, limit=5))
        if not any(n.entity_id == match for n in linked.values()):
            add(graph.find_entities(tenant_id, "Repository", name_contains=match.split("/")[-1], limit=5))

    for number in _PR_RE.findall(query):
        add(
            graph.find_entities(
                tenant_id, "PullRequest", name_contains=f"#{number}", limit=10
            )
        )
        # also match entity_id suffix
        add(graph.find_entities(tenant_id, "PullRequest", name_contains=number, limit=10))

    for sha in _SHA_RE.findall(query):
        add(graph.find_entities(tenant_id, "Commit", name_contains=sha, limit=5))
        add(graph.find_entities(tenant_id, "Commit", properties={"sha": sha}, limit=5))

    for path in _PATH_RE.findall(query):
        add(graph.find_entities(tenant_id, "Path", name_contains=path, limit=10))
        add(graph.find_entities(tenant_id, "Path", properties={"path": path}, limit=5))
        add(graph.find_entities(tenant_id, "Path", properties={"name": path}, limit=5))

    # Token-ish names: workflows, teams, people, repos, files by short name
    tokens = [t for t in re.findall(r"[A-Za-z0-9_.-]{3,}", query) if t.lower() not in _STOPWORDS]
    for token in tokens[:12]:
        for etype in ("Repository", "Workflow", "Team", "Person", "WorkflowRun", "Job", "Path"):
            add(graph.find_entities(tenant_id, etype, name_contains=token, limit=3))

    return list(linked.values())


_STOPWORDS = {
    "what",
    "which",
    "who",
    "when",
    "where",
    "why",
    "how",
    "the",
    "and",
    "for",
    "from",
    "with",
    "this",
    "that",
    "have",
    "has",
    "are",
    "was",
    "were",
    "been",
    "repo",
    "repos",
    "repository",
    "pull",
    "request",
    "commit",
    "commits",
    "workflow",
    "workflows",
    "action",
    "actions",
    "failed",
    "failing",
    "latest",
    "about",
    "main",
    "branch",
    "owner",
    "owns",
    "team",
    "github",
    "file",
    "files",
    "path",
    "paths",
    "directory",
    "folder",
    "tree",
}
