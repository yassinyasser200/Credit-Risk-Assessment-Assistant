import json

import pytest

import agent.graph as g
import tools.registry as reg
from agent.routing import MAX_ITERATIONS
from conftest import LOG_FILE

USER_ML = ("Estimate risk: income 45000, 3 years employed, loan 12000 at 13.5%, 4 years credit history, "
           "rent, education loan, no previous default.")
FEATURES = {"person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
            "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
            "loan_intent": "EDUCATION", "cb_person_default_on_file": "N"}
EVIDENCE = {"person_income": "income 45000", "person_emp_length": "3 years employed",
            "loan_amnt": "loan 12000", "loan_int_rate": "13.5%",
            "cb_person_cred_hist_length": "4 years credit history", "person_home_ownership": "rent",
            "loan_intent": "education loan", "cb_person_default_on_file": "no previous default"}


class FakeDecider:
    """Plays the decision LLM: returns scripted actions, then `default`. Records every prompt."""
    def __init__(self, actions=(), default=None):
        self.actions, self.default, self.prompts = list(actions), default, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.actions.pop(0) if self.actions else self.default


class FakeLLM:
    """Plays the finalize LLM and records the prompt it was given.
    Also plays the planning LLM: set `plan` to a g.Plan; leave it None to simulate a planner failure."""
    def __init__(self, plan=None):
        self.prompts, self.plan, self.plan_calls = [], plan, 0

    def with_structured_output(self, schema):
        llm = self
        if llm.plan is None:
            raise RuntimeError("planner unavailable")

        class _Planner:
            def invoke(self, prompt):
                llm.plan_calls += 1
                return llm.plan
        return _Planner()

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"content": "final answer"})()


def call(name, **inp):
    return g.Action(action="tool_call", tool_name=name, tool_input=inp)


FINAL = lambda: g.Action(action="final_answer")  # noqa: E731
ML = lambda feats=FEATURES, ev=EVIDENCE: call("predict_credit_risk", features=feats, evidence=ev)  # noqa: E731


@pytest.fixture
def env(monkeypatch):
    llm = FakeLLM()
    calls = {"rag": 0, "graph": 0}

    def rag(query, top_k=4):
        calls["rag"] += 1
        return {"tool": "search_lending_docs", "status": "ok", "warnings": [],
                "data": {"query": query, "matches": [{"text": "DTI is monthly debt over income.",
                                                      "source": "dti.pdf", "page": 1}]}}

    def graph(intent, parameters=None):
        calls["graph"] += 1
        return {"tool": "query_lending_graph", "status": "ok", "warnings": [],
                "data": {"intent": intent, "facts": ["Demo Personal Loan requires National ID copy"]}}

    tools = reg.load_tools()  # real ML tool
    tools["search_lending_docs"] = reg.make_tool("search_lending_docs", rag)
    tools["query_lending_graph"] = reg.make_tool("query_lending_graph", graph)
    monkeypatch.setattr(g, "TOOLS", tools)
    monkeypatch.setattr(g, "llm", llm)
    monkeypatch.setattr(g, "decider", None)
    return type("Env", (), {"llm": llm, "calls": calls, "tools": tools})


def run(decider, text="q", state=None):
    g.decider = decider
    return g.run_agent(text, state)


def log_of(run_id):
    rows = [json.loads(x) for x in LOG_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if r["run_id"] == run_id]


# ---- Part 4: LangGraph structure ------------------------------------------------------------------
def test_state_holds_messages_tool_results_and_iteration_count(env):
    r = run(FakeDecider([ML(), FINAL()]), USER_ML)
    st = r["state"]
    assert st["messages"][0] == {"role": "user", "content": USER_ML}
    assert len(st["tool_results"]) == 1 and st["iteration_count"] == 2


def test_graph_has_llm_nodes_tool_node_and_conditional_edges():
    nodes = set(g.GRAPH.get_graph().nodes)
    assert {"decision", "tools", "finalize", "ask"} <= nodes
    edges = [(e.source, e.target, e.conditional) for e in g.GRAPH.get_graph().edges]
    assert any(c for s, t, c in edges if s == "decision")
    assert any(c for s, t, c in edges if s == "tools")


# ---- Part 5: agent behaviour ----------------------------------------------------------------------
@pytest.mark.parametrize("action, expect", [
    (ML(), "predict_credit_risk"),
    (call("search_lending_docs", query="debt to income"), "search_lending_docs"),
    (call("query_lending_graph", intent="documents_for_product", parameters={"product_id": "PROD_PERSONAL"}),
     "query_lending_graph"),
])
def test_each_tool_can_be_selected_and_runs_through_the_agent(env, action, expect):
    r = run(FakeDecider([action, FINAL()]), USER_ML)
    assert [x["tool"] for x in r["state"]["tool_results"]] == [expect]
    assert r["state"]["tool_results"][0]["status"] == "ok"


def test_next_action_is_chosen_from_previous_results(env):
    d = FakeDecider([call("search_lending_docs", query="dti"), FINAL()])
    run(d, "what is dti and which documents are needed?")
    second_prompt = json.dumps(d.prompts[1], default=str)
    assert "search_lending_docs" in second_prompt and "dti.pdf" in second_prompt
    assert env.calls["rag"] == 1 and env.calls["graph"] == 0


def test_stops_early_when_the_request_is_answered(env):
    d = FakeDecider([ML(), FINAL()], default=ML())
    r = run(d, USER_ML)
    assert r["iteration_count"] == 2 < MAX_ITERATIONS and len(d.prompts) == 2


def test_asks_for_missing_information_then_resumes(env):
    partial = {"person_income": 45000}
    d = FakeDecider([ML(partial, {"person_income": "income 45000"}),
                     g.Action(action="ask_user", question="Please give years employed, loan amount, ...")])
    r = run(d, "Estimate risk, income 45000")
    assert r["response"].startswith("Please give")
    assert "person_emp_length" in r["missing_fields"]
    assert [a["selected_action"] for a in r["action_log"]] == ["tool_call", "ask_user"]
    # the user answers: the same conversation continues
    r2 = run(FakeDecider([ML(), FINAL()]), USER_ML, r["state"])
    assert r2["state"]["tool_results"][-1]["status"] == "ok" and r2["missing_fields"] == []


def test_invalid_input_is_handled_and_reported_not_crashed(env):
    bad = {**FEATURES, "loan_intent": "HOLIDAY"}
    r = run(FakeDecider([ML(bad, {**EVIDENCE, "loan_intent": "education loan"}), FINAL()]), USER_ML)
    res = r["state"]["tool_results"][0]
    assert res["status"] == "error" and res["data"]["code"]
    assert r["response"] == "final answer"
    assert log_of(r["state"]["run_id"])[0]["status"] == "error"


def test_wrongly_shaped_tool_arguments_are_a_controlled_error(env):
    r = run(FakeDecider([call("search_lending_docs", wrong_argument="x"), FINAL()]))
    assert r["state"]["tool_results"][0]["data"]["code"] == "INVALID_INPUT"


def test_tool_crash_is_caught_and_the_agent_continues(env, monkeypatch):
    def broken(query, top_k=4):
        raise RuntimeError("chroma exploded")
    env.tools["search_lending_docs"] = reg.make_tool("search_lending_docs", broken)
    r = run(FakeDecider([call("search_lending_docs", query="x"), FINAL()]))
    assert r["state"]["tool_results"][0]["data"]["code"] == "TOOL_FAILURE"
    assert r["response"] == "final answer"


def test_stops_at_five_iterations_and_reports_unresolved_findings(env):
    d = FakeDecider(default=call("search_lending_docs", query="again"))
    r = run(d)
    assert r["iteration_count"] == MAX_ITERATIONS == 5
    assert len(d.prompts) == 5 and len(r["state"]["tool_results"]) == 5
    final_prompt = json.dumps(env.llm.prompts[-1], default=str)
    assert "5-cycle limit was reached" in final_prompt and "unresolved" in final_prompt
    assert log_of(r["state"]["run_id"])[-1]["capped"] is True


def test_final_answer_is_grounded_in_the_structured_tool_result(env):
    run(FakeDecider([ML(), FINAL()]), USER_ML)
    final_prompt = json.dumps(env.llm.prompts[-1], default=str)
    assert "default_probability" in final_prompt and "risk_label" in final_prompt


# ---- Part 6: logging ------------------------------------------------------------------------------
def test_every_iteration_is_logged_with_action_input_and_output(env):
    r = run(FakeDecider([call("search_lending_docs", query="dti"), ML(), FINAL()]), USER_ML)
    rows = log_of(r["state"]["run_id"])
    assert [x["iteration"] for x in rows] == [1, 2, 3]
    assert [x["selected_action"] for x in rows] == ["tool_call", "tool_call", "final_answer"]
    assert [x["tool_name"] for x in rows[:2]] == ["search_lending_docs", "predict_credit_risk"]
    assert rows[0]["sanitized_input"] == {"query": "dti"} and rows[0]["tool_output"]["status"] == "ok"
    ml_row = rows[1]
    assert ml_row["tool_output"]["status"] == "ok" and ml_row["status"] == "ok"
    assert all("timestamp" in x and "status" in x for x in rows)


def test_private_values_are_redacted_in_the_log(env):
    r = run(FakeDecider([ML(), FINAL()]), USER_ML)
    text = json.dumps(log_of(r["state"]["run_id"])[0])
    assert "45000" not in text and "12000" not in text and "[redacted]" in text


# ---- Part 4/5 additions: tools registered, planning step, grounding, LLM failure -------------------
def test_all_three_tools_are_registered_and_described_for_the_agent():
    tools = reg.load_tools()
    assert set(tools) == {"predict_credit_risk", "search_lending_docs", "query_lending_graph"}
    assert all(t.description.strip() and hasattr(t, "invoke") for t in tools.values())


def test_planning_step_runs_once_per_run_and_is_logged(env):
    env.llm.plan = g.Plan(needs_lending_principles=True)
    d = FakeDecider([call("search_lending_docs", query="dti"), FINAL()])
    r = run(d, "what is dti?")
    assert r["iteration_count"] == 2 and env.llm.plan_calls == 1   # planned once, not every cycle
    assert log_of(r["state"]["run_id"])[0]["planned_tools"] == ["search_lending_docs"]


def test_a_planned_tool_that_was_skipped_is_forced_before_finishing(env):
    env.llm.plan = g.Plan(needs_lending_principles=True, needs_product_facts=True)
    d = FakeDecider([call("search_lending_docs", query="dti"), FINAL(),   # LLM tries to stop too early
                     call("query_lending_graph", intent="list_products"), FINAL()])
    r = run(d, "what is dti and which products exist")
    assert [x["tool"] for x in r["state"]["tool_results"]] == ["search_lending_docs", "query_lending_graph"]
    rows = log_of(r["state"]["run_id"])
    assert rows[1]["tool_name"] == "query_lending_graph" and rows[1]["guard_override"] is True


def test_planner_failure_does_not_stop_the_run(env):
    env.llm.plan = None                                               # planner raises
    r = run(FakeDecider([call("search_lending_docs", query="dti"), FINAL()]), "what is dti?")
    assert r["response"] == "final answer"
    assert log_of(r["state"]["run_id"])[0]["planned_tools"] == []


def test_values_the_user_never_stated_are_rejected_not_predicted(env):
    r = run(FakeDecider([ML(), FINAL()]), "Estimate my risk please")   # no numbers in the user's words
    res = r["state"]["tool_results"][0]
    assert res["status"] == "error" and res["data"].get("rejected")
    assert "default_probability" not in json.dumps(res)


def test_llm_failure_gives_a_controlled_final_answer(env):
    class Down:
        def invoke(self, prompt):
            raise ConnectionError("ollama is down")
    r = run(Down(), "hello")
    assert r["response"] == "final answer" and r["state"]["tool_results"] == []
    last = log_of(r["state"]["run_id"])[-1]
    assert last["selected_action"] == "final_answer" and last["error_code"] == "LLM_UNAVAILABLE"
