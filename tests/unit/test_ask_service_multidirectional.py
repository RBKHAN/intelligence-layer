from core.memory import LongTermMemoryStore, ShortTermMemoryManager
from core.models.api import AskRequest, LLMUsage
from core.models.graph import EvidenceChunk, GraphNode
from core.ontology.loader import OntologyRegistry
from core.optimization.router import FAST_MODEL, FRONTIER_MODEL, QueryRouter
from core.services.ask_service import AskService
from tests.unit.test_ask_service import FakeEmbedder, FakeGraph, FakeLLM, FakeVectors


def test_ask_service_multidirectional_vector_to_graph_and_memory(
    ontology_registry: OntologyRegistry,
) -> None:
    models_seen: list[str | None] = []

    def factory(api_key: str | None, model: str | None = None) -> FakeLLM:
        models_seen.append(model)
        return FakeLLM()

    stm = ShortTermMemoryManager(db_path=":memory:")
    ltm = LongTermMemoryStore(db_path=":memory:")
    nodes = [
        GraphNode(
            entity_type="PullRequest",
            entity_id="PR#42",
            properties={"title": "Fix OAuth timeout", "state": "merged"},
        )
    ]
    chunks = [
        EvidenceChunk(
            chunk_id="c1",
            entity_type="PullRequest",
            entity_id="PR#42",
            text="Increased OAuth timeout from 5s to 15s.",
            score=0.92,
        )
    ]
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph(nodes),
        vectors=FakeVectors(chunks),
        embedder=FakeEmbedder(),
        llm_factory=factory,
        router=QueryRouter(),
        short_term=stm,
        long_term=ltm,
    )

    resp = service.ask(
        AskRequest(
            use_case="github",
            query="Explain the root cause of OAuth timeout in acme/payments",
            session_id="sess-demo",
            user_id="user-demo",
        )
    )
    assert resp.route_mode == "hybrid_rag"
    assert resp.model_used == FRONTIER_MODEL
    assert models_seen == [FRONTIER_MODEL]
    assert resp.citations
    assert len(stm.get_raw_messages("sess-demo")) >= 2
    assert len(ltm.recall(tenant_id="t1", user_id="user-demo", query="acme/payments")) == 1
    stm.close()
    ltm.close()


def test_ask_service_multidirectional_executes_sync_task(
    ontology_registry: OntologyRegistry,
) -> None:
    synced: list[list[str] | None] = []
    service = AskService(
        tenant_id="t1",
        ontology_registry=ontology_registry,
        graph=FakeGraph([]),
        vectors=FakeVectors([]),
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        router=QueryRouter(),
        sync_fn=lambda repos: (
            synced.append(repos)
            or {"repos_synced": 1, "nodes_upserted": 10, "chunks_upserted": 20}
        ),
    )

    resp = service.ask(AskRequest(use_case="github", query="Please sync repo acme/payments now"))
    assert resp.route_mode == "agent_task"
    assert resp.model_used is None
    assert synced == [["acme/payments"]]
    assert "Synced 1 repo(s)" in resp.answer
