from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx


class GitHubPatClient:
    """Read-only GitHub API client using a personal access token."""

    def __init__(self, token: str, *, timeout: float = 60.0) -> None:
        self._client = httpx.Client(
            base_url="https://api.github.com",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self._client.get(path, params=params)
        response.raise_for_status()
        if response.status_code == 204:
            return None
        return response.json()

    def _paginate(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        params = dict(params or {})
        params.setdefault("per_page", 100)
        page = 1
        items: list[dict[str, Any]] = []
        while True:
            params["page"] = page
            batch = self._get(path, params)
            if not batch:
                break
            items.extend(batch)
            if len(batch) < params["per_page"]:
                break
            page += 1
            if page > 20:
                break
        return items

    def list_org_repos(self, org: str) -> list[dict[str, Any]]:
        return self._paginate(f"/orgs/{org}/repos", {"type": "all", "sort": "updated"})

    def list_user_repos(self, username: str | None = None) -> list[dict[str, Any]]:
        """Repos owned by a personal account (includes private when using /user/repos)."""
        if username:
            # Public + whatever the token can see for that user
            repos = self._paginate(
                f"/users/{username}/repos",
                {"type": "owner", "sort": "updated"},
            )
            # Prefer authenticated listing when username matches the token user (private repos)
            try:
                me = self.get_authenticated_login()
            except Exception:  # noqa: BLE001
                return repos
            if me.lower() != username.lower():
                return repos
        return self._paginate(
            "/user/repos",
            {"affiliation": "owner", "sort": "updated"},
        )

    def get_authenticated_login(self) -> str:
        payload = self._get("/user")
        login = (payload or {}).get("login")
        if not login:
            raise RuntimeError("Could not resolve authenticated GitHub login from /user")
        return str(login)

    def get_repo(self, full_name: str) -> dict[str, Any]:
        return self._get(f"/repos/{full_name}")

    def list_pull_requests(
        self, full_name: str, *, since_days: int, state: str = "all"
    ) -> list[dict[str, Any]]:
        since = datetime.now(timezone.utc) - timedelta(days=since_days)
        prs = self._paginate(
            f"/repos/{full_name}/pulls",
            {"state": state, "sort": "updated", "direction": "desc"},
        )
        filtered: list[dict[str, Any]] = []
        for pr in prs:
            updated = pr.get("updated_at") or pr.get("created_at")
            if not updated:
                continue
            ts = datetime.fromisoformat(updated.replace("Z", "+00:00"))
            if ts >= since:
                filtered.append(pr)
        return filtered

    def list_pr_commits(self, full_name: str, number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{full_name}/pulls/{number}/commits")

    def list_commits(
        self, full_name: str, *, since_days: int, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Prefer commits in the since window; if none (old repos), fall back to latest."""
        since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        commits = self._paginate(
            f"/repos/{full_name}/commits",
            {"since": since},
        )
        if commits:
            return commits[:limit]
        # Old / inactive repos: still ingest recent history by commit order
        latest = self._paginate(f"/repos/{full_name}/commits", {})
        return latest[:limit]

    def get_commit(self, full_name: str, sha: str) -> dict[str, Any]:
        return self._get(f"/repos/{full_name}/commits/{sha}")

    def list_repo_paths(
        self, full_name: str, *, ref: str, max_paths: int = 300
    ) -> list[dict[str, Any]]:
        """List file/dir paths from git tree, skipping noisy folders."""
        skip_prefixes = (
            "node_modules/",
            "dist/",
            "build/",
            ".git/",
            "vendor/",
            "coverage/",
            ".next/",
            "target/",
            "__pycache__/",
        )
        try:
            payload = self._get(
                f"/repos/{full_name}/git/trees/{ref}",
                {"recursive": "1"},
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return []
            raise
        if not payload:
            return []
        paths: list[dict[str, Any]] = []
        for item in payload.get("tree") or []:
            path = item.get("path") or ""
            if not path:
                continue
            if any(path.startswith(p) or f"/{p}" in f"/{path}" for p in skip_prefixes):
                continue
            # also skip if any path segment matches noisy dirs
            parts = path.split("/")
            if any(seg in {"node_modules", "dist", "build", ".git", "vendor", "coverage", ".next"} for seg in parts):
                continue
            paths.append(
                {
                    "path": path,
                    "type": item.get("type") or "blob",
                    "sha": item.get("sha"),
                    "size": item.get("size"),
                }
            )
            if len(paths) >= max_paths:
                break
        return paths

    def get_file_text(self, full_name: str, path: str, *, ref: str | None = None) -> str | None:
        params = {"ref": ref} if ref else None
        try:
            payload = self._get(f"/repos/{full_name}/contents/{path}", params)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        if not payload or payload.get("type") != "file":
            return None
        if payload.get("encoding") != "base64" or not payload.get("content"):
            return None
        # Skip large blobs
        size = int(payload.get("size") or 0)
        if size > 100_000:
            return None
        return base64.b64decode(payload["content"]).decode("utf-8", errors="replace")

    def list_workflow_runs(self, full_name: str, *, since_days: int) -> list[dict[str, Any]]:
        since = datetime.now(timezone.utc) - timedelta(days=since_days)
        created = since.strftime("%Y-%m-%d")
        payload = self._get(
            f"/repos/{full_name}/actions/runs",
            {"per_page": 50, "created": f">={created}"},
        )
        if not payload:
            return []
        return list(payload.get("workflow_runs") or [])

    def list_jobs_for_run(self, full_name: str, run_id: int) -> list[dict[str, Any]]:
        payload = self._get(f"/repos/{full_name}/actions/runs/{run_id}/jobs", {"per_page": 100})
        if not payload:
            return []
        return list(payload.get("jobs") or [])

    def get_readme(self, full_name: str) -> str | None:
        try:
            payload = self._get(f"/repos/{full_name}/readme")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        if not payload:
            return None
        content = payload.get("content")
        if not content:
            return None
        encoding = payload.get("encoding", "base64")
        if encoding != "base64":
            return None
        return base64.b64decode(content).decode("utf-8", errors="replace")

    def get_codeowners(self, full_name: str) -> str | None:
        for path in ("CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS"):
            try:
                payload = self._get(f"/repos/{full_name}/contents/{path}")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    continue
                raise
            if not payload or payload.get("encoding") != "base64":
                continue
            content = payload.get("content")
            if content:
                return base64.b64decode(content).decode("utf-8", errors="replace")
        return None

    def list_org_teams(self, org: str) -> list[dict[str, Any]]:
        try:
            return self._paginate(f"/orgs/{org}/teams")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {403, 404}:
                return []
            raise
