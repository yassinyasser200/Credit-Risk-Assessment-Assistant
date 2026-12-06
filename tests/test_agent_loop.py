import json
import os

import pytest

os.environ["AGENT_LOG"] = os.path.join(os.path.dirname(__file__), "agent_test_log.jsonl")

import agent.graph as g
import tools.registry as reg


class FakeDecider:
    def __init__(self, actions=None, default=None):
        self.actions = list(actions or [])
        self.default = default
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.actions:
            return self.actions.pop(0)
        return self.default


class FakeLLM:
    def invoke(self, prompt):
        class R:
            content = "final answer"
        return R()


def tool(name, **inp):
    return g.Action(action="tool_call", tool_name=name, tool_input=inp)


@pytest.fixture(autouse=True)
def patch_llm(monkeypatch):
    monkeypatch.setattr(g, "llm", FakeLLM())
    stubs = {
        "predict_credit_risk": lambda features, evidence=None: {
            "tool": "predict_credit_risk", "status": "error",
            "data": {"code": "MISSING_FIELDS", "missing": ["income"]}, "warnings": []},
        "search_lending_docs": lambda query, top_k=4: {
            "tool": "search_lending_docs", "status": "no_result",
            "data": {"query": query, "matches": []}, "warnings": []},
        "query_lending_graph": lambda intent, parameters=None: {
            "tool": "query_lending_graph", "status": "ok",
            "data": {"intent": intent}, "warnings": []},
    }
    monkeypatch.setattr(g, "TOOLS", {name: reg.make_tool(name, fn) for name, fn in stubs.items()})


def run(decider, text="q"):
    g.decider = decider
    return g.run_agent(text)


def test_single_tool_then_stop():
    r = run(FakeDecider([tool("query_lending_graph", intent="docs"),
                         g.Action(action="final_answer")]))
    assert r["iteration_count"] == 2
    assert [a["selected_action"] for a in r["action_log"]] == ["tool_call", "final_answer"]


def test_no_tool_needed():
    r = run(FakeDecider([g.Action(action="final_answer")]))
    assert r["iteration_count"] == 1
    assert r["state"]["tool_results"] == []


def test_five_cycle_cap():
    d = FakeDecider(default=tool("search_lending_docs", query="x"))
    r = run(d)
    assert r["iteration_count"] == 5
    assert d.calls == 5
    assert len(r["state"]["tool_results"]) == 5
    assert r["response"] == "final answer"


def test_ask_user_stops_and_resumes():
    r = run(FakeDecider([g.Action(action="ask_user", question="need features")]))
    assert r["response"] == "need features"
    g.decider = FakeDecider([g.Action(action="final_answer")])
    r2 = g.run_agent("income 5000", r["state"])
    assert r2["iteration_count"] == 1
    assert len(r2["state"]["messages"]) == 4


def test_missing_fields_from_tool_error():
    r = run(FakeDecider([tool("predict_credit_risk", features={}),
                         g.Action(action="ask_user", question="income?")]))
    assert r["missing_fields"] == ["income"]


def test_tool_exception_is_controlled(monkeypatch):
    def boom(**kw):
        raise RuntimeError("down")
    monkeypatch.setitem(g.TOOLS, "query_lending_graph", reg.make_tool("query_lending_graph", boom))
    r = run(FakeDecider([tool("query_lending_graph", intent="x"),
                         g.Action(action="final_answer")]))
    assert r["state"]["tool_results"][0]["status"] == "error"
    assert r["action_log"][0]["error_code"] == "TOOL_FAILURE"


def test_invalid_tool_input_is_controlled():
    r = run(FakeDecider([tool("search_lending_docs", wrong_key=1),
                         g.Action(action="final_answer")]))
    assert r["action_log"][0]["error_code"] == "INVALID_INPUT"


def test_malformed_action_falls_back_without_extra_cycle():
    d = FakeDecider(default=None)
    r = run(d)
    assert r["iteration_count"] == 1
    assert d.calls == 2
    assert r["action_log"][-1]["error_code"] == "MALFORMED_ACTION"


def test_llm_down():
    class Down:
        def invoke(self, p):
            raise ConnectionError
    r = run(Down())
    assert r["iteration_count"] == 1
    assert r["action_log"][-1]["error_code"] == "LLM_UNAVAILABLE"


def test_log_file_and_sensitive_redaction():
    run(FakeDecider([tool("predict_credit_risk", features={"name": "x", "income": 1}),
                     g.Action(action="final_answer")]))
    with open(g.LOG_PATH, encoding="utf-8") as f:
        rec = [json.loads(line) for line in f][-2]
    assert rec["sanitized_input"]["features"]["name"] == "[redacted]"
    assert rec["sanitized_input"]["features"]["income"] == 1


def test_iteration_never_exceeds_five():
    for acts in ([], [g.Action(action="final_answer")]):
        r = run(FakeDecider(acts, default=tool("query_lending_graph", intent="x")))
        assert 0 <= r["iteration_count"] <= 5


def test_tool_results_do_not_carry_over_between_turns():
    r = run(FakeDecider([tool("query_lending_graph", intent="docs"),
                         g.Action(action="final_answer")]))
    assert len(r["state"]["tool_results"]) == 1
    g.decider = FakeDecider([g.Action(action="final_answer")])
    r2 = g.run_agent("another question", r["state"])
    assert r2["state"]["tool_results"] == []
    assert len(r2["state"]["messages"]) == 4


def test_earlier_answers_are_not_in_the_decision_prompt():
    r = run(FakeDecider([g.Action(action="final_answer")]), "first question")
    from agent.prompts import build_decision_prompt
    r["state"]["messages"][-1]["content"] = "OLD ANSWER 0.151"
    state = {**r["state"], "messages": r["state"]["messages"] + [{"role": "user", "content": "second"}]}
    prompt = build_decision_prompt(state, 1, 5, {})
    text = " ".join(part for _, part in prompt)
    assert "OLD ANSWER" not in text and "second" in text and "first question" in text


def test_clarification_question_stays_in_the_prompt():
    r = run(FakeDecider([g.Action(action="ask_user", question="need income")]))
    from agent.prompts import build_decision_prompt
    state = {**r["state"], "messages": r["state"]["messages"] + [{"role": "user", "content": "45000"}]}
    text = " ".join(part for _, part in build_decision_prompt(state, 1, 5, {}))
    assert "need income" in text
