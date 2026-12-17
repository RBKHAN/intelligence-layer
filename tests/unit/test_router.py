from core.optimization.router import FAST_MODEL, FRONTIER_MODEL, QueryRouter


def test_chitchat_and_empty_queries_skip_retrieval_and_llm():
    router = QueryRouter()

    for query in ("", "   ", "hello!", "thanks", "just testing"):
        decision = router.route(query)
        assert decision.mode == "chitchat"
        assert decision.model_tier == "none"
        assert decision.model_name is None


def test_task_queries_route_to_agent_task_even_when_short():
    router = QueryRouter()

    # "sync now" has <=3 words and no GitHub noun, so _TASK_RE must run before needs_retrieval()
    for query in ("sync now", "Please sync repo acme/payments now", "re-sync"):
        decision = router.route(query)
        assert decision.mode == "agent_task"
        assert decision.model_tier == "frontier_70b"
        assert decision.model_name == FRONTIER_MODEL


def test_structural_queries_route_to_graph_only_fast_model():
    router = QueryRouter()

    for query in ("Which workflows failed recently?", "Who owns auth.py?", "List all repos"):
        decision = router.route(query)
        assert decision.mode == "graph_only"
        assert decision.model_tier == "fast_8b"
        assert decision.model_name == FAST_MODEL


def test_hybrid_rag_tiers_between_fast_and_frontier_models():
    router = QueryRouter()

    simple = router.route("What changed in auth.py?")
    assert simple.mode == "hybrid_rag"
    assert simple.model_tier == "fast_8b"
    assert simple.model_name == FAST_MODEL

    complex_q = router.route(
        "Explain the root cause of the OAuth failure across PR #42 and auth.py"
    )
    assert complex_q.mode == "hybrid_rag"
    assert complex_q.model_tier == "frontier_70b"
    assert complex_q.model_name == FRONTIER_MODEL
