from __future__ import annotations

import logging
from typing import Literal

from core.models.api import SyncRequest, SyncResult
from core.ontology.loader import OntologyRegistry
from core.ports.embedder import Embedder
from core.ports.github import GitHubClient
from core.ports.graph import GraphStore
from core.ports.vector import VectorStore
from core.optimization.cache import SemanticCache
from packs.github.connector import GitHubConnector

logger = logging.getLogger(__name__)

AccountType = Literal["user", "org"]


class SyncService:
    def __init__(
        self,
        *,
        tenant_id: str,
        owner: str,
        account_type: AccountType,
        default_since_days: int,
        ontology_registry: OntologyRegistry,
        github: GitHubClient,
        graph: GraphStore,
        vectors: VectorStore,
        embedder: Embedder,
        cache: SemanticCache| None = None,
        default_repos: list[str] | None = None,
    ) -> None:
        self._tenant_id = tenant_id
        self._owner = owner
        self._account_type = account_type
        self._default_since_days = default_since_days
        self._default_repos = default_repos
        self._ontology_registry = ontology_registry
        self._github = github
        self._graph = graph
        self._vectors = vectors
        self._embedder = embedder
        self._cache = cache
    def sync(self, request: SyncRequest) -> SyncResult:
        ontology = self._ontology_registry.load("github")
        since_days = request.since_days or self._default_since_days
        owner = self._owner
        if not owner and self._account_type == "user":
            owner = self._github.get_authenticated_login()
            logger.info("Resolved GitHub owner from token login: %s", owner)
        if not owner:
            raise ValueError("GITHUB_ORG (owner login) is required")

        repos = request.repos if request.repos else self._default_repos
        if repos:
            logger.info("Sync scoped to repos: %s", repos)

        connector = GitHubConnector(
            self._github,
            ontology,
            self._tenant_id,
            owner,
            account_type=self._account_type,
        )
        payload = connector.fetch_payload(repos=repos, since_days=since_days)

        nodes = self._graph.upsert_nodes(self._tenant_id, payload.nodes)
        edges = self._graph.upsert_edges(self._tenant_id, payload.edges)

        chunks_upserted = 0
        if payload.evidence:
            embeddings = self._embedder.embed([c.text for c in payload.evidence])
            chunks_upserted = self._vectors.upsert(self._tenant_id, payload.evidence, embeddings)

        repos_synced = len({n.entity_id for n in payload.nodes if n.entity_type == "Repository"})
        logger.info(
            "Sync complete tenant=%s owner=%s type=%s repos=%s nodes=%s edges=%s chunks=%s",
            self._tenant_id,
            owner,
            self._account_type,
            repos_synced,
            nodes,
            edges,
            chunks_upserted,
        )
        if self._cache is not None:
            self._cache.invalidate_tenant(self._tenant_id)
        return SyncResult(
            tenant_id=self._tenant_id,
            repos_synced=repos_synced,
            nodes_upserted=nodes,
            edges_upserted=edges,
            chunks_upserted=chunks_upserted,
        )
