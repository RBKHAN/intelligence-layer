import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.agent.graph import MultidirectionalAgent
from core.agent.tools import AgentToolkit
from core.memory.long_term import LongTermMemoryStore
from core.memory.short_term import ShortTermMemoryManager
from core.optimization.prompt_packer import EntityRecord, ScoredEvidence
from core.optimization.router import FAST_MODEL, FRONTIER_MODEL, QueryRouter


class TestStep2MultidirectionalAgent(unittest.TestCase):
    def test_router_modes_and_model_tiering(self) -> None:
        router = QueryRouter()

        r_chat = router.route("hello!")
        self.assertEqual(r_chat.mode, "chitchat")
        self.assertIsNone(r_chat.model_name)

        r_graph = router.route("Which workflows failed recently?")
        self.assertEqual(r_graph.mode, "graph_only")
        self.assertEqual(r_graph.model_name, FAST_MODEL)

        r_complex = router.route("Explain the root cause of the OAuth failure across PR #42 and auth.py")
        self.assertEqual(r_complex.mode, "hybrid_rag")
        self.assertEqual(r_complex.model_name, FRONTIER_MODEL)

        r_task = router.route("Please sync repo acme/payments now")
        self.assertEqual(r_task.mode, "agent_task")
        self.assertEqual(r_task.model_name, FRONTIER_MODEL)

    def test_short_term_memory_prunes_old_tool_dumps_and_caps_tokens(self) -> None:
        stm = ShortTermMemoryManager(db_path=":memory:", max_history_tokens=180, keep_recent_messages=4)
        stm.add_message("s1", "user", "What failed in CI?")
        stm.add_message("s1", "tool", "HUGE_RAW_JSON_DUMP " * 200)
        stm.add_message("s1", "assistant", "Workflow build-ci failed on main.")
        stm.add_message("s1", "user", "Who owns that repo?")
        stm.add_message("s1", "assistant", "The platform team owns acme/payments.")

        history = stm.get_optimized_history("s1")
        self.assertNotIn("HUGE_RAW_JSON_DUMP", history)
        self.assertLessEqual(stm.counter.count(history), 185)
        stm.close()

    def test_long_term_memory_selective_recall_and_isolation(self) -> None:
        vectors = {
            "user frequently works with repository acme/payments": [1.0, 0.0, 0.0],
            "user prefers concise bullet answers": [0.0, 1.0, 0.0],
            "payments repo status": [0.97, 0.24, 0.0],  # cosine ~0.97
        }
        ltm = LongTermMemoryStore(
            db_path=":memory:",
            embed_fn=lambda t: vectors.get(t.lower(), [0.0, 0.0, 1.0]),
            max_memory_tokens=100,
        )
        ltm.save_fact(tenant_id="t1", user_id="u1", fact="User frequently works with repository acme/payments")
        ltm.save_fact(tenant_id="t1", user_id="u1", fact="User prefers concise bullet answers")
        ltm.save_fact(tenant_id="t1", user_id="u2", fact="User frequently works with repository other/secret")

        recalled = ltm.recall(tenant_id="t1", user_id="u1", query="payments repo status", top_k=2, min_similarity=0.75)
        self.assertEqual(len(recalled), 1)
        self.assertIn("acme/payments", recalled[0].fact)
        ltm.close()

    def test_multidirectional_vector_to_graph_and_bounded_retry(self) -> None:
        # Graph search misses initially, but Vector -> Graph reverse expansion finds the entity!
        calls = {"vector": 0}

        def graph_search(q: str):
            return {"linked": [], "nodes": [], "paths": []}

        def vector_search(q: str, entity_ids):
            calls["vector"] += 1
            if calls["vector"] == 1:
                return []  # Force 1x bounded rewrite retry!
            return [
                ScoredEvidence(
                    chunk_id="c1",
                    entity_type="PullRequest",
                    entity_id="PR#42",
                    text="Increased OAuth token timeout from 5s to 15s.",
                    score=0.91,
                )
            ]

        def reverse_expand(ids):
            return {
                "nodes": [
                    EntityRecord("PullRequest", "PR#42", {"title": "Fix OAuth timeout", "state": "merged"})
                ],
                "paths": ["alice -[OPENED_BY]-> PullRequest:PR#42"],
            }

        toolkit = AgentToolkit(
            tenant_id="t1",
            graph_search_fn=graph_search,
            vector_search_fn=vector_search,
            graph_expand_ids_fn=reverse_expand,
        )
        used_models = []

        def fake_llm(model_name, system, user):
            used_models.append(model_name)
            return "PR #42 increased the OAuth timeout from 5s to 15s."

        stm = ShortTermMemoryManager(db_path=":memory:")
        ltm = LongTermMemoryStore(db_path=":memory:")
        agent = MultidirectionalAgent(
            toolkit=toolkit,
            llm_call_fn=fake_llm,
            short_term=stm,
            long_term=ltm,
            max_retries=1,
        )

        result = agent.run(
            tenant_id="t1",
            query="Explain the root cause of the OAuth timeout in acme/payments",
            session_id="sess-1",
            user_id="user-1",
        )
        self.assertEqual(result.mode, "hybrid_rag")
        self.assertEqual(result.retries_used, 1)
        self.assertEqual(used_models, [FRONTIER_MODEL])
        self.assertIn("PR #42", result.answer)
        # Verify repo focus was persisted to long-term memory
        self.assertTrue(len(stm.get_raw_messages("sess-1")) >= 2)
        recalled = ltm.recall(tenant_id="t1", user_id="user-1", query="acme/payments")
        self.assertEqual(len(recalled), 1)
        stm.close()
        ltm.close()

    def test_agent_executes_sync_task_without_llm_tokens(self) -> None:
        synced = {"repos": None}

        def fake_sync(repos):
            synced["repos"] = repos
            return {"repos_synced": 1, "nodes_upserted": 12, "chunks_upserted": 20}

        toolkit = AgentToolkit(
            tenant_id="t1",
            graph_search_fn=lambda q: {},
            vector_search_fn=lambda q, ids: [],
            sync_fn=fake_sync,
        )
        agent = MultidirectionalAgent(
            toolkit=toolkit,
            llm_call_fn=lambda m, s, u: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
        )
        res = agent.run(tenant_id="t1", query="Please sync repo acme/payments now")
        self.assertEqual(res.mode, "agent_task")
        self.assertIsNone(res.model_used)
        self.assertEqual(synced["repos"], ["acme/payments"])
        self.assertIn("Synced 1 repo(s)", res.answer)


if __name__ == "__main__":
    unittest.main()
