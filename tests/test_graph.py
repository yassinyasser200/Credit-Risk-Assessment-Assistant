import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent import graph


def initial_state():
    return {
        "run_id": "test-run",
        "messages": [{"role": "user", "content": "Test request"}],
        "iteration_count": 0,
        "pending_action": None,
        "tool_results": [],
        "tool_call_signatures": [],
        "action_log": [],
        "missing_fields": [],
        "final_response": None,
        "awaiting_user": False,
    }


class AgentGraphTests(unittest.TestCase):
    def test_malformed_tool_output_becomes_controlled_error(self):
        state = initial_state()
        state["pending_action"] = {
            "action": "tool_call",
            "tool_name": "predict_credit_risk",
            "tool_input": {"features": {"income": 50000}},
        }
        with patch.dict(graph.TOOLS, {"predict_credit_risk": lambda **kwargs: ["bad"]}), \
             patch.object(graph, "LOG_PATH", tempfile.mktemp()):
            update = graph.tool_node(state)
        self.assertEqual(update["tool_results"][0]["status"], "error")
        self.assertEqual(update["tool_results"][0]["data"]["code"], "INVALID_TOOL_RESULT")

    def test_agent_stops_after_needed_tool_and_final_decision(self):
        actions = [
            graph.Action(action="tool_call", tool_name="predict_credit_risk",
                         tool_input={"features": {"income": 50000}}),
            graph.Action(action="final_answer"),
        ]
        tool = lambda **kwargs: {
            "tool": "predict_credit_risk", "status": "ok",
            "data": {"risk_label": "medium"}, "warnings": [],
        }
        decide = Mock(side_effect=actions)
        fake_decider = SimpleNamespace(invoke=decide)
        fake_llm = SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="Estimate: medium.")))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(graph, "LOG_PATH", f"{directory}/agent.jsonl"), \
             patch.object(graph, "decider", fake_decider), \
             patch.object(graph, "llm", fake_llm), \
             patch.dict(graph.TOOLS, {"predict_credit_risk": tool}):
            result = graph.GRAPH.invoke(initial_state())
        self.assertEqual(result["iteration_count"], 2)
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual(decide.call_count, 2)

    def test_duplicate_identical_call_is_blocked(self):
        action = graph.Action(action="tool_call", tool_name="predict_credit_risk",
                              tool_input={"features": {"income": 50000}})
        tool = lambda **kwargs: {
            "tool": "predict_credit_risk", "status": "ok",
            "data": {"risk_label": "medium"}, "warnings": [],
        }
        decide = Mock(side_effect=[action, action])
        fake_decider = SimpleNamespace(invoke=decide)
        fake_llm = SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="Done.")))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(graph, "LOG_PATH", f"{directory}/agent.jsonl"), \
             patch.object(graph, "decider", fake_decider), \
             patch.object(graph, "llm", fake_llm), \
             patch.dict(graph.TOOLS, {"predict_credit_risk": tool}):
            result = graph.GRAPH.invoke(initial_state())
        self.assertEqual(len(result["tool_results"]), 1)
        self.assertEqual(decide.call_count, 2)
        self.assertTrue(any(item.get("error_code") == "DUPLICATE_TOOL_CALL"
                            for item in result["action_log"]))

    def test_fifth_tool_result_reaches_final_response_without_sixth_decision(self):
        actions = [
            graph.Action(action="tool_call", tool_name="predict_credit_risk",
                         tool_input={"features": {"income": value}})
            for value in range(1, graph.MAX_ITERATIONS + 1)
        ]
        tool = lambda **kwargs: {
            "tool": "predict_credit_risk", "status": "ok",
            "data": {"risk_label": kwargs["features"]["income"]}, "warnings": [],
        }
        decide = Mock(side_effect=actions)
        fake_decider = SimpleNamespace(invoke=decide)
        fake_llm = SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="Capped response.")))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(graph, "LOG_PATH", f"{directory}/agent.jsonl"), \
             patch.object(graph, "decider", fake_decider), \
             patch.object(graph, "llm", fake_llm), \
             patch.dict(graph.TOOLS, {"predict_credit_risk": tool}):
            result = graph.GRAPH.invoke(initial_state())
        self.assertEqual(result["iteration_count"], graph.MAX_ITERATIONS)
        self.assertEqual(len(result["tool_results"]), graph.MAX_ITERATIONS)
        self.assertEqual(decide.call_count, graph.MAX_ITERATIONS)
        self.assertEqual(result["tool_results"][-1]["data"]["risk_label"], graph.MAX_ITERATIONS)
        self.assertTrue(any(item.get("error_code") == "ITERATION_LIMIT"
                            for item in result["action_log"]))


if __name__ == "__main__":
    unittest.main()