from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from core.models.graph import EvidenceChunk, GraphEdge, GraphNode, GraphPayload
from core.ontology.models import Ontology

# Small set of high-signal files to embed as evidence (not full tree contents).
IMPORTANT_FILES = (
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "tsconfig.json",
    "nest-cli.json",
    "pyproject.toml",
    "requirements.txt",
    "Pipfile",
    "Dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "README.md",
    "README",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    ".env.example",
    "Makefile",
)


def _chunk_text(text: str, *, max_chars: int = 1200) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        start = end
    return chunks


def _parse_codeowners(content: str) -> list[tuple[str, list[str]]]:
    rules: list[tuple[str, list[str]]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        pattern, owners = parts[0], parts[1:]
        rules.append((pattern, owners))
    return rules


class GitHubMapper:
    """Maps GitHub API payloads into ontology-validated graph + evidence."""

    def __init__(self, ontology: Ontology, tenant_id: str) -> None:
        self._ontology = ontology
        self._tenant_id = tenant_id

    def _node(self, entity_type: str, entity_id: str, **properties: Any) -> GraphNode:
        self._ontology.validate_payload_types(entity_type=entity_type)
        return GraphNode(entity_type=entity_type, entity_id=entity_id, properties=properties)

    def _edge(
        self,
        relation_type: str,
        from_type: str,
        from_id: str,
        to_type: str,
        to_id: str,
        **properties: Any,
    ) -> GraphEdge:
        self._ontology.validate_payload_types(relation_type=relation_type)
        return GraphEdge(
            relation_type=relation_type,
            from_type=from_type,
            from_id=from_id,
            to_type=to_type,
            to_id=to_id,
            properties=properties,
        )

    def _evidence(
        self,
        entity_type: str,
        entity_id: str,
        text: str,
        *,
        url: str | None = None,
        repo: str | None = None,
        title: str | None = None,
        idx: int = 0,
    ) -> EvidenceChunk:
        chunk_id = f"{self._tenant_id}:{entity_type}:{entity_id}:{idx}"
        return EvidenceChunk(
            chunk_id=chunk_id,
            entity_type=entity_type,
            entity_id=entity_id,
            text=text,
            url=url,
            repo=repo,
            title=title,
        )

    def map_org(self, org_login: str, org_url: str | None = None) -> GraphPayload:
        node = self._node(
            "Organization",
            org_login,
            login=org_login,
            url=org_url or f"https://github.com/{org_login}",
        )
        return GraphPayload(nodes=[node])

    def map_repo(
        self,
        repo: dict[str, Any],
        *,
        org_login: str,
        readme: str | None = None,
        codeowners: str | None = None,
        teams: list[dict[str, Any]] | None = None,
    ) -> GraphPayload:
        full_name = repo["full_name"]
        default_branch = repo.get("default_branch") or "main"
        nodes: list[GraphNode] = [
            self._node(
                "Repository",
                full_name,
                full_name=full_name,
                name=repo.get("name") or full_name.split("/")[-1],
                default_branch=default_branch,
                url=repo.get("html_url") or f"https://github.com/{full_name}",
                description=repo.get("description") or "",
            ),
            self._node("Branch", f"{full_name}:{default_branch}", name=default_branch),
        ]
        edges: list[GraphEdge] = [
            self._edge("OWNS", "Organization", org_login, "Repository", full_name),
            self._edge(
                "HAS_BRANCH", "Repository", full_name, "Branch", f"{full_name}:{default_branch}"
            ),
        ]
        evidence: list[EvidenceChunk] = []

        desc = repo.get("description") or ""
        if desc:
            evidence.append(
                self._evidence(
                    "Repository",
                    full_name,
                    f"Repository {full_name}: {desc}",
                    url=repo.get("html_url"),
                    repo=full_name,
                    title=full_name,
                    idx=0,
                )
            )

        if readme:
            for i, part in enumerate(_chunk_text(readme), start=1):
                evidence.append(
                    self._evidence(
                        "Repository",
                        full_name,
                        part,
                        url=repo.get("html_url"),
                        repo=full_name,
                        title=f"{full_name} README",
                        idx=i,
                    )
                )

        team_nodes: dict[str, GraphNode] = {}
        if codeowners:
            for pattern, owners in _parse_codeowners(codeowners):
                for owner in owners:
                    slug = owner.lstrip("@")
                    if "/" in slug:
                        slug = slug.split("/", 1)[1]
                    team_id = f"{org_login}/{slug}"
                    if team_id not in team_nodes:
                        team_nodes[team_id] = self._node(
                            "Team",
                            team_id,
                            slug=slug,
                            name=slug,
                            url=f"https://github.com/orgs/{org_login}/teams/{slug}",
                        )
                    edges.append(
                        self._edge(
                            "OWNED_BY",
                            "Repository",
                            full_name,
                            "Team",
                            team_id,
                            path_pattern=pattern,
                        )
                    )
            evidence.append(
                self._evidence(
                    "Repository",
                    full_name,
                    f"CODEOWNERS for {full_name}:\n{codeowners[:2000]}",
                    url=repo.get("html_url"),
                    repo=full_name,
                    title=f"{full_name} CODEOWNERS",
                    idx=100,
                )
            )

        for team in teams or []:
            slug = team.get("slug") or team.get("name")
            if not slug:
                continue
            team_id = f"{org_login}/{slug}"
            team_nodes[team_id] = self._node(
                "Team",
                team_id,
                slug=slug,
                name=team.get("name") or slug,
                url=team.get("html_url") or f"https://github.com/orgs/{org_login}/teams/{slug}",
            )

        nodes.extend(team_nodes.values())
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def map_pull_request(
        self, full_name: str, pr: dict[str, Any], commits: list[dict[str, Any]]
    ) -> GraphPayload:
        number = pr["number"]
        pr_id = f"{full_name}#{number}"
        base_ref = (pr.get("base") or {}).get("ref") or "main"
        branch_id = f"{full_name}:{base_ref}"
        user = (pr.get("user") or {}).get("login") or "unknown"
        nodes: list[GraphNode] = [
            self._node(
                "PullRequest",
                pr_id,
                number=number,
                title=pr.get("title") or "",
                state=pr.get("state") or "",
                merged=bool(pr.get("merged_at")),
                url=pr.get("html_url") or "",
                body=(pr.get("body") or "")[:4000],
            ),
            self._node("Branch", branch_id, name=base_ref),
            self._node(
                "Person",
                user,
                login=user,
                url=f"https://github.com/{user}",
            ),
        ]
        edges: list[GraphEdge] = [
            self._edge("HAS_BRANCH", "Repository", full_name, "Branch", branch_id),
            self._edge("TARGETS", "PullRequest", pr_id, "Branch", branch_id),
            self._edge("OPENED_BY", "PullRequest", pr_id, "Person", user),
        ]
        evidence: list[EvidenceChunk] = []
        body = pr.get("body") or ""
        text = f"PR {pr_id}: {pr.get('title') or ''}\n{body}".strip()
        for i, part in enumerate(_chunk_text(text)):
            evidence.append(
                self._evidence(
                    "PullRequest",
                    pr_id,
                    part,
                    url=pr.get("html_url"),
                    repo=full_name,
                    title=pr.get("title"),
                    idx=i,
                )
            )

        for commit in commits:
            sha = commit.get("sha") or ""
            if not sha:
                continue
            commit_data = commit.get("commit") or {}
            author = ((commit.get("author") or {}) or {}).get("login")
            if not author:
                author = ((commit_data.get("author") or {}) or {}).get("name") or "unknown"
                author = re.sub(r"\s+", "-", author.lower())
            message = commit_data.get("message") or ""
            nodes.append(
                self._node(
                    "Commit",
                    sha,
                    sha=sha,
                    message=message[:500],
                    url=commit.get("html_url") or "",
                    committed_at=((commit_data.get("author") or {}) or {}).get("date") or "",
                )
            )
            nodes.append(
                self._node("Person", author, login=author, url=f"https://github.com/{author}")
            )
            edges.append(self._edge("INCLUDES", "PullRequest", pr_id, "Commit", sha))
            edges.append(self._edge("AUTHORED_BY", "Commit", sha, "Person", author))
            if message:
                evidence.append(
                    self._evidence(
                        "Commit",
                        sha,
                        f"Commit {sha[:7]}: {message[:1000]}",
                        url=commit.get("html_url"),
                        repo=full_name,
                        title=sha[:7],
                        idx=0,
                    )
                )

        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def map_repo_commits(self, full_name: str, commits: list[dict[str, Any]]) -> GraphPayload:
        """Map direct repository commits (not only PR commits)."""
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        evidence: list[EvidenceChunk] = []
        for commit in commits:
            sha = commit.get("sha") or ""
            if not sha:
                continue
            commit_data = commit.get("commit") or {}
            author = ((commit.get("author") or {}) or {}).get("login")
            if not author:
                author = ((commit_data.get("author") or {}) or {}).get("name") or "unknown"
                author = re.sub(r"\s+", "-", str(author).lower())
            message = commit_data.get("message") or ""
            committed_at = ((commit_data.get("author") or {}) or {}).get("date") or ""
            nodes.append(
                self._node(
                    "Commit",
                    sha,
                    sha=sha,
                    message=message[:500],
                    url=commit.get("html_url") or "",
                    committed_at=committed_at,
                    repo=full_name,
                )
            )
            nodes.append(
                self._node("Person", author, login=author, url=f"https://github.com/{author}")
            )
            edges.append(self._edge("HAS_COMMIT", "Repository", full_name, "Commit", sha))
            edges.append(self._edge("AUTHORED_BY", "Commit", sha, "Person", author))
            evidence.append(
                self._evidence(
                    "Commit",
                    sha,
                    (
                        f"Commit {sha[:7]} on {full_name} at {committed_at}: "
                        f"{message[:1000]}"
                    ),
                    url=commit.get("html_url"),
                    repo=full_name,
                    title=f"{sha[:7]} {message.splitlines()[0][:80] if message else ''}".strip(),
                    idx=0,
                )
            )
        # Summary chunk for yes/no style questions
        if commits:
            latest = commits[0]
            latest_sha = (latest.get("sha") or "")[:7]
            latest_msg = ((latest.get("commit") or {}).get("message") or "").splitlines()[0][:120]
            evidence.append(
                self._evidence(
                    "Repository",
                    full_name,
                    (
                        f"Repository {full_name} has {len(commits)} synced commit(s) "
                        f"in the selected window. Latest: {latest_sha} — {latest_msg}"
                    ),
                    url=f"https://github.com/{full_name}/commits",
                    repo=full_name,
                    title=f"{full_name} commit summary",
                    idx=200,
                )
            )
        else:
            evidence.append(
                self._evidence(
                    "Repository",
                    full_name,
                    f"Repository {full_name} has 0 synced commits in the selected window.",
                    url=f"https://github.com/{full_name}/commits",
                    repo=full_name,
                    title=f"{full_name} commit summary",
                    idx=200,
                )
            )
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def _path_node(self, full_name: str, path: str, *, kind: str) -> GraphNode:
        name = PurePosixPath(path).name or path
        ext = PurePosixPath(path).suffix.lstrip(".") if kind == "file" else ""
        entity_id = f"{full_name}:{path}"
        return self._node(
            "Path",
            entity_id,
            path=path,
            name=name,
            kind=kind,
            extension=ext,
            url=f"https://github.com/{full_name}/blob/HEAD/{path}",
            repo=full_name,
        )

    def map_repo_tree(self, full_name: str, tree_items: list[dict[str, Any]]) -> GraphPayload:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        file_paths: list[str] = []
        dir_paths: list[str] = []
        for item in tree_items:
            path = item.get("path") or ""
            if not path:
                continue
            kind = "dir" if item.get("type") == "tree" else "file"
            nodes.append(self._path_node(full_name, path, kind=kind))
            edges.append(
                self._edge("CONTAINS", "Repository", full_name, "Path", f"{full_name}:{path}")
            )
            if kind == "file":
                file_paths.append(path)
            else:
                dir_paths.append(path)

        # Compact tree summary for ask (yes/no + "what files exist")
        preview = ", ".join(file_paths[:40])
        more = len(file_paths) - 40
        summary = (
            f"Repository {full_name} file tree snapshot: "
            f"{len(file_paths)} files, {len(dir_paths)} directories. "
            f"Sample files: {preview}"
            + (f" (+{more} more)" if more > 0 else "")
        )
        evidence = [
            self._evidence(
                "Repository",
                full_name,
                summary,
                url=f"https://github.com/{full_name}",
                repo=full_name,
                title=f"{full_name} file tree",
                idx=300,
            )
        ]
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def map_commit_files(
        self, full_name: str, sha: str, files: list[dict[str, Any]]
    ) -> GraphPayload:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        evidence: list[EvidenceChunk] = []
        touched: list[str] = []
        for f in files:
            path = f.get("filename") or f.get("previous_filename") or ""
            if not path:
                continue
            touched.append(path)
            path_id = f"{full_name}:{path}"
            nodes.append(self._path_node(full_name, path, kind="file"))
            edges.append(self._edge("CONTAINS", "Repository", full_name, "Path", path_id))
            edges.append(
                self._edge(
                    "TOUCHES",
                    "Commit",
                    sha,
                    "Path",
                    path_id,
                    status=f.get("status") or "",
                    additions=int(f.get("additions") or 0),
                    deletions=int(f.get("deletions") or 0),
                )
            )
        if touched:
            evidence.append(
                self._evidence(
                    "Commit",
                    sha,
                    f"Commit {sha[:7]} on {full_name} touched files: {', '.join(touched[:40])}",
                    url=f"https://github.com/{full_name}/commit/{sha}",
                    repo=full_name,
                    title=f"{sha[:7]} files",
                    idx=1,
                )
            )
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def map_important_files(
        self, full_name: str, files: dict[str, str], *, ref: str
    ) -> GraphPayload:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        evidence: list[EvidenceChunk] = []
        for path, text in files.items():
            if not text:
                continue
            path_id = f"{full_name}:{path}"
            nodes.append(self._path_node(full_name, path, kind="file"))
            edges.append(self._edge("CONTAINS", "Repository", full_name, "Path", path_id))
            for i, part in enumerate(_chunk_text(text, max_chars=1500)):
                evidence.append(
                    self._evidence(
                        "Path",
                        path_id,
                        f"File {path} in {full_name} (ref={ref}):\n{part}",
                        url=f"https://github.com/{full_name}/blob/{ref}/{path}",
                        repo=full_name,
                        title=path,
                        idx=i,
                    )
                )
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    def map_workflow_run(
        self, full_name: str, run: dict[str, Any], jobs: list[dict[str, Any]]
    ) -> GraphPayload:
        run_id = str(run.get("id"))
        workflow_name = run.get("name") or run.get("display_title") or "workflow"
        workflow_path = (run.get("path") or workflow_name).replace("/", "_")
        workflow_id = f"{full_name}:{workflow_path}"
        nodes: list[GraphNode] = [
            self._node(
                "Workflow",
                workflow_id,
                name=workflow_name,
                path=run.get("path") or "",
                url=run.get("html_url") or "",
            ),
            self._node(
                "WorkflowRun",
                run_id,
                run_id=run.get("id"),
                conclusion=run.get("conclusion") or "",
                status=run.get("status") or "",
                head_branch=run.get("head_branch") or "",
                url=run.get("html_url") or "",
            ),
        ]
        edges: list[GraphEdge] = [
            self._edge("BELONGS_TO", "Workflow", workflow_id, "Repository", full_name),
            self._edge("FOR", "WorkflowRun", run_id, "Workflow", workflow_id),
            self._edge("RUN_ON", "WorkflowRun", run_id, "Repository", full_name),
        ]
        evidence: list[EvidenceChunk] = [
            self._evidence(
                "WorkflowRun",
                run_id,
                (
                    f"Workflow run {workflow_name} on {full_name} "
                    f"branch={run.get('head_branch')} "
                    f"status={run.get('status')} conclusion={run.get('conclusion')}"
                ),
                url=run.get("html_url"),
                repo=full_name,
                title=workflow_name,
                idx=0,
            )
        ]
        for job in jobs:
            job_id = str(job.get("id"))
            job_name = job.get("name") or job_id
            nodes.append(
                self._node(
                    "Job",
                    job_id,
                    name=job_name,
                    conclusion=job.get("conclusion") or "",
                    status=job.get("status") or "",
                    url=job.get("html_url") or "",
                )
            )
            edges.append(self._edge("PART_OF", "Job", job_id, "WorkflowRun", run_id))
            evidence.append(
                self._evidence(
                    "Job",
                    job_id,
                    (
                        f"Job {job_name} for run {run_id}: "
                        f"status={job.get('status')} conclusion={job.get('conclusion')}"
                    ),
                    url=job.get("html_url"),
                    repo=full_name,
                    title=job_name,
                    idx=0,
                )
            )
        return GraphPayload(nodes=nodes, edges=edges, evidence=evidence)

    @staticmethod
    def merge_payloads(payloads: list[GraphPayload]) -> GraphPayload:
        node_map: dict[tuple[str, str], GraphNode] = {}
        edges: list[GraphEdge] = []
        edge_keys: set[tuple[str, str, str, str, str]] = set()
        evidence: list[EvidenceChunk] = []
        evidence_ids: set[str] = set()
        for payload in payloads:
            for node in payload.nodes:
                node_map[(node.entity_type, node.entity_id)] = node
            for edge in payload.edges:
                key = (
                    edge.relation_type,
                    edge.from_type,
                    edge.from_id,
                    edge.to_type,
                    edge.to_id,
                )
                if key not in edge_keys:
                    edge_keys.add(key)
                    edges.append(edge)
            for chunk in payload.evidence:
                if chunk.chunk_id not in evidence_ids:
                    evidence_ids.add(chunk.chunk_id)
                    evidence.append(chunk)
        return GraphPayload(nodes=list(node_map.values()), edges=edges, evidence=evidence)
