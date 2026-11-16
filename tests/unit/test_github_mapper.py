from core.ontology.loader import OntologyRegistry
from packs.github.mapper import GitHubMapper


def test_map_repo_and_pr(ontology_registry: OntologyRegistry) -> None:
    ontology = ontology_registry.load("github")
    mapper = GitHubMapper(ontology, tenant_id="t1")

    org = mapper.map_org("acme")
    repo = mapper.map_repo(
        {
            "full_name": "acme/payments",
            "name": "payments",
            "default_branch": "main",
            "html_url": "https://github.com/acme/payments",
            "description": "Payments service",
        },
        org_login="acme",
        readme="# Payments\nOwns billing.",
        codeowners="* @acme/platform\n",
    )
    pr = mapper.map_pull_request(
        "acme/payments",
        {
            "number": 12,
            "title": "Fix refunds",
            "state": "open",
            "merged_at": None,
            "html_url": "https://github.com/acme/payments/pull/12",
            "body": "Fixes refund window",
            "user": {"login": "alice"},
            "base": {"ref": "main"},
        },
        commits=[
            {
                "sha": "abc1234deadbeef",
                "html_url": "https://github.com/acme/payments/commit/abc1234deadbeef",
                "commit": {"message": "fix refunds", "author": {"date": "2024-01-01T00:00:00Z"}},
                "author": {"login": "alice"},
            }
        ],
    )
    payload = GitHubMapper.merge_payloads([org, repo, pr])
    assert any(n.entity_type == "Repository" and n.entity_id == "acme/payments" for n in payload.nodes)
    assert any(e.relation_type == "OWNS" for e in payload.edges)
    assert any(e.relation_type == "OWNED_BY" for e in payload.edges)
    assert any(c.entity_type == "PullRequest" for c in payload.evidence)
    assert all(c.chunk_id.startswith("t1:") for c in payload.evidence)


def test_map_repo_tree_and_files(ontology_registry: OntologyRegistry) -> None:
    ontology = ontology_registry.load("github")
    mapper = GitHubMapper(ontology, tenant_id="t1")
    tree = mapper.map_repo_tree(
        "acme/payments",
        [
            {"path": "src/main.ts", "type": "blob"},
            {"path": "package.json", "type": "blob"},
            {"path": "src", "type": "tree"},
        ],
    )
    assert any(n.entity_type == "Path" and n.properties.get("path") == "package.json" for n in tree.nodes)
    assert any(e.relation_type == "CONTAINS" for e in tree.edges)

    files = mapper.map_commit_files(
        "acme/payments",
        "deadbeef",
        [{"filename": "src/main.ts", "status": "modified", "additions": 2, "deletions": 1}],
    )
    assert any(e.relation_type == "TOUCHES" for e in files.edges)

    important = mapper.map_important_files(
        "acme/payments",
        {"package.json": '{"name":"payments"}'},
        ref="main",
    )
    assert any(c.entity_type == "Path" for c in important.evidence)


def test_map_repo_commits(ontology_registry: OntologyRegistry) -> None:
    ontology = ontology_registry.load("github")
    mapper = GitHubMapper(ontology, tenant_id="t1")
    payload = mapper.map_repo_commits(
        "acme/payments",
        [
            {
                "sha": "deadbeefcafebabe",
                "html_url": "https://github.com/acme/payments/commit/deadbeefcafebabe",
                "commit": {
                    "message": "feat: add diet plan",
                    "author": {"date": "2026-11-01T12:00:00Z", "name": "alice"},
                },
                "author": {"login": "alice"},
            }
        ],
    )
    assert any(n.entity_type == "Commit" for n in payload.nodes)
    assert any(e.relation_type == "HAS_COMMIT" for e in payload.edges)
    assert any("synced commit" in c.text for c in payload.evidence)


def test_rejects_unknown_entity(ontology_registry: OntologyRegistry) -> None:
    ontology = ontology_registry.load("github")
    mapper = GitHubMapper(ontology, tenant_id="t1")
    try:
        mapper._node("Widget", "x")  # noqa: SLF001 — intentional
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
