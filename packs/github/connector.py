from __future__ import annotations

import logging
from typing import Any, Literal

from core.models.graph import GraphPayload
from core.ontology.models import Ontology
from core.ports.github import GitHubClient
from packs.github.mapper import IMPORTANT_FILES, GitHubMapper

logger = logging.getLogger(__name__)

AccountType = Literal["user", "org"]


class GitHubConnector:
    """Fetches GitHub data and maps it through github.v1 ontology."""

    def __init__(
        self,
        github: GitHubClient,
        ontology: Ontology,
        tenant_id: str,
        owner: str,
        *,
        account_type: AccountType = "user",
    ) -> None:
        self._github = github
        self._ontology = ontology
        self._tenant_id = tenant_id
        self._owner = owner
        self._account_type = account_type
        self._mapper = GitHubMapper(ontology, tenant_id)

    def fetch_payload(
        self,
        *,
        repos: list[str] | None = None,
        since_days: int = 90,
        max_prs_per_repo: int = 30,
        max_runs_per_repo: int = 20,
        max_commits_per_repo: int = 50,
        max_commit_file_details: int = 15,
        max_tree_paths: int = 300,
    ) -> GraphPayload:
        payloads: list[GraphPayload] = [
            self._mapper.map_org(self._owner, org_url=f"https://github.com/{self._owner}")
        ]
        teams = (
            self._github.list_org_teams(self._owner) if self._account_type == "org" else []
        )

        repo_list = self._resolve_repos(repos)
        for repo in repo_list:
            full_name = repo["full_name"]
            default_branch = repo.get("default_branch") or "main"
            logger.info("Syncing repository %s", full_name)
            readme = self._github.get_readme(full_name)
            codeowners = self._github.get_codeowners(full_name)
            payloads.append(
                self._mapper.map_repo(
                    repo,
                    org_login=self._owner,
                    readme=readme,
                    codeowners=codeowners,
                    teams=teams,
                )
            )

            # Commits: window first, then latest fallback for old repos
            repo_commits = self._github.list_commits(
                full_name, since_days=since_days, limit=max_commits_per_repo
            )
            logger.info("Found %s commits for %s", len(repo_commits), full_name)
            payloads.append(self._mapper.map_repo_commits(full_name, repo_commits))

            for commit in repo_commits[:max_commit_file_details]:
                sha = commit.get("sha")
                if not sha:
                    continue
                detail = self._github.get_commit(full_name, sha)
                files = list(detail.get("files") or [])
                payloads.append(self._mapper.map_commit_files(full_name, sha, files))

            # File tree (paths only) + important file contents
            tree_items = self._github.list_repo_paths(
                full_name, ref=default_branch, max_paths=max_tree_paths
            )
            logger.info("Found %s paths for %s", len(tree_items), full_name)
            payloads.append(self._mapper.map_repo_tree(full_name, tree_items))

            tree_path_set = {item.get("path") for item in tree_items if item.get("path")}
            important: dict[str, str] = {}
            for path in IMPORTANT_FILES:
                if tree_path_set and path not in tree_path_set:
                    # still try common root files even if truncated from tree cap
                    if "/" in path:
                        continue
                text = self._github.get_file_text(full_name, path, ref=default_branch)
                if text:
                    important[path] = text
            if important:
                logger.info(
                    "Embedded %s important files for %s: %s",
                    len(important),
                    full_name,
                    sorted(important),
                )
                payloads.append(
                    self._mapper.map_important_files(
                        full_name, important, ref=default_branch
                    )
                )

            prs = self._github.list_pull_requests(full_name, since_days=since_days)[
                :max_prs_per_repo
            ]
            for pr in prs:
                commits = self._github.list_pr_commits(full_name, pr["number"])
                payloads.append(self._mapper.map_pull_request(full_name, pr, commits))

            runs = self._github.list_workflow_runs(full_name, since_days=since_days)[
                :max_runs_per_repo
            ]
            for run in runs:
                jobs = self._github.list_jobs_for_run(full_name, int(run["id"]))
                payloads.append(self._mapper.map_workflow_run(full_name, run, jobs))

        return GitHubMapper.merge_payloads(payloads)

    def _resolve_repos(self, repos: list[str] | None) -> list[dict[str, Any]]:
        if not repos:
            if self._account_type == "user":
                return self._github.list_user_repos(self._owner)
            return self._github.list_org_repos(self._owner)
        resolved: list[dict[str, Any]] = []
        for name in repos:
            full_name = name if "/" in name else f"{self._owner}/{name}"
            resolved.append(self._github.get_repo(full_name))
        return resolved
