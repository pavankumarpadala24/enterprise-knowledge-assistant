"""Exercise the real LangGraph routing without fetching models or documents."""
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch


@skipUnless(find_spec("langgraph") is not None, "Install langgraph for graph tests")
class AgentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        import langgraph.graph  # Keep the real graph engine loaded across the provider patch.
        spec = spec_from_file_location("agent_under_test", "agent.py")
        cls.module = module_from_spec(spec)
        # Replace only external providers and model-loading imports.
        with patch.dict(sys.modules, {
            "llm": SimpleNamespace(complete=Mock()),
            "ingestion": SimpleNamespace(Chunk=object, build_chunks=Mock()),
            "index_store": SimpleNamespace(HybridIndex=Mock()),
            "reranker": SimpleNamespace(Reranker=Mock()),
            spec.name: cls.module,
        }):
            spec.loader.exec_module(cls.module)

    def ask(self, responses, documents=True):
        agent = self.module.KnowledgeAgent(Mock(), Mock())
        chunks = [
            SimpleNamespace(chunk_id="a", text="24 days", source="policy", page=1),
            SimpleNamespace(chunk_id="b", text="unrelated passage", source="misc", page=1),
        ] if documents else []
        agent.index.hybrid_search.return_value = chunks
        agent.reranker.rerank.return_value = chunks
        self.module.llm.complete.side_effect = responses
        return agent.ask("How many vacation days?")

    def test_retry_then_abstain(self):
        answer = self.ask(['{"route":"retrieve"}', '{}', 'rewrite twice', 'final retry'], False)
        self.assertEqual(answer["outcome"], "abstained")
        self.assertFalse(answer["grounded"])
        self.assertEqual(sum(t["step"] == "retrieve" for t in answer["trace"]), 3)

    def test_source_bound_verification(self):
        answer = self.ask(['{"route":"retrieve"}', '{}', '{"relevant":true}',
                           '24 days [1]', '{"grounded":true}'])
        self.assertTrue(answer["grounded"])
        self.assertNotIn("unrelated passage", self.module.llm.complete.call_args.args[1])

    def test_invalid_and_absent_citations(self):
        for response in ["24 days", "24 days [1] [7]", "ABSTAIN"]:
            answer = self.ask(['{"route":"retrieve"}', '{}', '{"relevant":true}', response])
            self.assertFalse(answer["grounded"])
        self.assertEqual(answer["outcome"], "abstained")

    def test_refusal(self):
        answer = self.ask(['{"route":"blocked"}'])
        self.assertEqual(answer["outcome"], "blocked")
        self.assertFalse(answer["grounded"])
