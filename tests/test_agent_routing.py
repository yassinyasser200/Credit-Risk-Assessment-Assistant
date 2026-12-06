"""Integration tests: registry envelopes, tool descriptions, and the real ML tool inside the graph."""

import pytest

import agent.graph as g
from tools import registry as reg
from knowledge_graph.queries import INTENTS

STATED = ("I earn 45000 a year, employed 3 years, borrowing 12000 at 13.5% for education. "
          "I rent, my credit history is 4 years and I never had a default.")
FEATURES = {
    "person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
    "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
    "loan_intent": "EDUCATION", "cb_person_default_on_file": "N",
}
# the user's own words for each field, as the decision LLM must send them
EVIDENCE = {
    "person_income": "earn 45000 a year", "person_emp_length": "employed 3 years",
    "loan_amnt": "borrowing 12000", "loan_int_rate": "13.5%", "loan_intent": "for education",
    "person_home_ownership": "I rent", "cb_person_cred_hist_length": "credit history is 4 years",
    "cb_person_default_on_file": "never had a default",
}


class FakeDecider:
    def __init__(self, actions):
        self.actions = list(actions)

    def invoke(self, prompt):
        return self.actions.pop(0)


class FakeLLM:
    def invoke(self, prompt):
        class R:
            content = "final answer"
        return R()


# ---- envelope normalisation -------------------------------------------------

def test_ml_ok_is_flattened_into_data():
    env = reg.normalize_result("predict_credit_risk", {
        "status": "ok", "risk_label": "low_risk", "default_probability": 0.151, "note": "n"})
    assert env["status"] == "ok" and env["tool"] == "predict_credit_risk"
    assert env["data"]["risk_label"] == "low_risk"


def test_ml_missing_fields_become_data_missing():
    env = reg.normalize_result("predict_credit_risk", {
        "status": "error", "error": "missing fields", "missing_fields": ["loan_amnt"]})
    assert env["status"] == "error"
    assert env["data"] == {"code": "MISSING_FIELDS", "message": "missing fields", "missing": ["loan_amnt"]}


def test_ml_validation_error_is_invalid_input():
    env = reg.normalize_result("predict_credit_risk", {"status": "error", "error": "bad value"})
    assert env["data"]["code"] == "INVALID_INPUT"


def test_rag_no_match_becomes_no_result():
    env = reg.normalize_result("search_lending_docs", {"status": "no_match", "warnings": ["none"]})
    assert env["status"] == "no_result" and env["data"] == {"matches": []}


def test_rag_error_has_code_and_message():
    env = reg.normalize_result("search_lending_docs", {"status": "error", "warnings": ["Empty query."]})
    assert env["status"] == "error"
    assert env["data"]["code"] == "SEARCH_FAILED" and "Empty query" in env["data"]["message"]


def test_graph_error_code_is_upper_cased():
    env = reg.normalize_result("query_lending_graph", {
        "tool": "query_lending_graph", "status": "error", "data": None,
        "error": {"code": "database_unavailable", "message": "down"}, "warnings": []})
    assert env["data"]["code"] == "DATABASE_UNAVAILABLE"


def test_graph_ok_passes_data_and_warnings():
    env = reg.normalize_result("query_lending_graph", {
        "status": "ok", "data": {"facts": ["a"]}, "error": None, "warnings": ["fictional"]})
    assert env["data"] == {"facts": ["a"]} and env["warnings"] == ["fictional"]


# ---- LLM-written ML features -----------------------------------------------

def test_clean_features_never_invents_values():
    cleaned = reg.clean_ml_features({
        "person_income": "45,000", "loan_amnt": None, "loan_intent": "home improvement",
        "person_home_ownership": "rent", "person_emp_length": ""})
    assert cleaned == {"person_income": 45000, "loan_intent": "HOMEIMPROVEMENT",
                       "person_home_ownership": "RENT"}


# ---- registry wiring --------------------------------------------------------

def test_every_registered_tool_loads_and_has_a_description():
    tools = reg.load_tools()
    assert set(tools) == set(reg.TOOL_SOURCES) == set(reg.DESCRIPTIONS)


def test_graph_description_lists_every_intent():
    desc = reg.DESCRIPTIONS["query_lending_graph"]
    for intent in INTENTS:
        assert intent in desc


def test_the_three_functions_are_langchain_tools():
    from langchain_core.tools import StructuredTool
    tools = reg.load_tools()
    assert all(isinstance(t, StructuredTool) for t in tools.values())
    assert {n: t.description for n, t in tools.items()} == reg.DESCRIPTIONS


def test_tool_arguments_are_validated_by_the_schema():
    from pydantic import ValidationError
    tool = reg.load_tools()["search_lending_docs"]
    for bad in ({}, {"wrong_key": 1}, {"query": "x", "extra": 1}):
        with pytest.raises(ValidationError):
            tool.invoke(bad)


def test_ml_description_asks_for_evidence():
    desc = reg.DESCRIPTIONS["predict_credit_risk"]
    assert "evidence" in desc and "never reuse one phrase" in desc


def test_ml_description_lists_every_required_field():
    from tools.ml_tool import CHOICE_FIELDS, NUMBER_FIELDS
    desc = reg.DESCRIPTIONS["predict_credit_risk"]
    for field in NUMBER_FIELDS + list(CHOICE_FIELDS):
        assert field in desc


def test_graph_tool_without_database_gives_controlled_error(monkeypatch):
    for var in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    tool = reg.load_tools()["query_lending_graph"]
    env = tool.invoke({"intent": "list_products"})
    assert env["status"] == "error" and env["data"]["code"] in {"CONFIG_MISSING", "DATABASE_UNAVAILABLE"}
    assert tool.invoke({"intent": "drop_everything"})["data"]["code"] == "INVALID_INTENT"


def test_rag_tool_empty_query_is_controlled_error():
    tool = reg.load_tools()["search_lending_docs"]
    env = tool.invoke({"query": "  "})
    if env["data"].get("code") == "TOOL_NOT_IMPLEMENTED":
        pytest.skip("RAG dependencies not installed")
    assert env["status"] == "error" and env["data"]["code"] == "SEARCH_FAILED"


# ---- real ML tool inside the real graph (LLM faked) -------------------------

@pytest.fixture
def real_ml(monkeypatch):
    pytest.importorskip("xgboost")
    tools = reg.load_tools()
    monkeypatch.setattr(g, "llm", FakeLLM())
    monkeypatch.setattr(g, "TOOLS", tools)
    return tools


def _ml_action(features, evidence=EVIDENCE):
    return g.Action(action="tool_call", tool_name="predict_credit_risk",
                    tool_input={"features": features, "evidence": evidence})


def test_graph_runs_real_ml_tool_then_stops(real_ml):
    g.decider = FakeDecider([_ml_action(FEATURES), g.Action(action="final_answer")])
    r = g.run_agent(STATED)
    result = r["state"]["tool_results"][0]
    assert result["status"] == "ok" and result["data"]["risk_label"] in {"low_risk", "high_risk"}
    assert r["iteration_count"] == 2 and r["missing_fields"] == []


def test_graph_reports_missing_ml_fields_then_asks(real_ml):
    g.decider = FakeDecider([_ml_action({"person_income": 45000}, {"person_income": "income 45000"}),
                             g.Action(action="ask_user", question="Please give the remaining fields.")])
    r = g.run_agent("estimate risk, income 45000")
    assert "loan_amnt" in r["missing_fields"] and len(r["missing_fields"]) == 7
    assert r["action_log"][0]["error_code"] == "MISSING_FIELDS"
    assert r["response"] == "Please give the remaining fields."


def test_graph_normalises_llm_strings_before_calling_model(real_ml):
    messy = {**FEATURES, "person_income": "45000", "loan_intent": "education"}
    g.decider = FakeDecider([_ml_action(messy), g.Action(action="final_answer")])
    r = g.run_agent(STATED)
    assert r["state"]["tool_results"][0]["status"] == "ok"


def test_log_redacts_income_and_loan_amount(real_ml):
    g.decider = FakeDecider([_ml_action(FEATURES), g.Action(action="final_answer")])
    r = g.run_agent(STATED)
    logged = r["action_log"][0]["sanitized_input"]["features"]
    assert logged["person_income"] == "[redacted]" and logged["loan_amnt"] == "[redacted]"
    assert logged["loan_intent"] == "EDUCATION"


def test_log_keeps_the_full_tool_output(real_ml):
    g.decider = FakeDecider([_ml_action(FEATURES), g.Action(action="final_answer")])
    r = g.run_agent(STATED)
    rec = r["action_log"][0]
    assert rec["tool_output"]["status"] == "ok" and "risk_label" in rec["tool_output"]["data"]
    assert rec["tool_output"]["inputs_used"]["person_income"] == "[redacted]"
    assert rec["tool_output"]["inputs_evidence"]["loan_amnt"] == "[redacted]"
    assert rec["tool_output"]["inputs_used"]["loan_intent"] == "EDUCATION"


# ---- observation compaction -------------------------------------------------

def test_rag_observation_keeps_every_match_and_file_name():
    matches = [{"text": "x" * 800, "source": f"C:\\docs\\file{i}.pdf", "page": i} for i in range(4)]
    state = {"tool_results": [{"tool": "search_lending_docs", "status": "ok",
                               "data": {"query": "q", "matches": matches}, "warnings": []}]}
    text = g._observations(state)
    assert "[truncated]" not in text
    assert all(f"file{i}.pdf" in text for i in range(4))


def test_only_recent_observations_reach_the_prompt():
    state = {"tool_results": [{"tool": "t", "status": "ok", "data": {"n": i}, "warnings": []}
                              for i in range(10)]}
    text = g._observations(state)
    assert '"n": 9' in text and '"n": 3' not in text


# ---- routing.py / logging.py / prompts.py -----------------------------------

def test_route_action_maps_each_action():
    from agent.routing import route_action
    for action, target in {"tool_call": "tools", "ask_user": "ask", "final_answer": "finalize"}.items():
        assert route_action({"pending_action": {"action": action}}) == target


def test_route_after_tool_stops_at_the_cap():
    from agent.routing import MAX_ITERATIONS, route_after_tool
    assert MAX_ITERATIONS == 5
    assert route_after_tool({"iteration_count": 4}) == "decision"
    assert route_after_tool({"iteration_count": 5}) == "finalize"


def test_log_tool_output_is_not_cut_and_keeps_demo_names(tmp_path, monkeypatch):
    import agent.logging as alog
    monkeypatch.setattr(alog, "LOG_PATH", str(tmp_path / "log.jsonl"))
    output = {"status": "ok", "data": {"entities": [{"id": "PROD_PERSONAL", "name": "Demo Personal Loan"}],
                                       "text": "x" * 900}}
    rec = alog.log_action({"run_id": "r1", "iteration_count": 1}, "tool_call", "query_lending_graph",
                          {"intent": "list_products"}, "ok", "s" * 900, None, tool_output=output)
    assert len(rec["output_summary"]) == 200
    assert rec["tool_output"] == output           # complete, and fictional entity names stay readable


def test_log_record_has_the_required_fields(tmp_path, monkeypatch):
    import agent.logging as alog
    monkeypatch.setattr(alog, "LOG_PATH", str(tmp_path / "log.jsonl"))
    rec = alog.log_action({"run_id": "r1", "iteration_count": 2}, "tool_call", "query_lending_graph",
                          {"intent": "list_products", "token": "secret"}, "ok", "summary", None)
    assert set(rec) == {"timestamp", "run_id", "iteration", "selected_action", "tool_name",
                        "sanitized_input", "status", "output_summary", "error_code"}
    assert rec["sanitized_input"]["token"] == "[redacted]"


def test_decision_prompt_shows_tools_and_cycle_budget():
    from agent.prompts import build_decision_prompt
    state = {"messages": [{"role": "user", "content": "hi"}], "tool_results": [], "missing_fields": []}
    system, user = build_decision_prompt(state, 3, 5, reg.DESCRIPTIONS)
    assert "cycle 3 of 5" in system[1] and "query_lending_graph" in system[1]
    assert "user: hi" in user[1]


def test_final_prompt_mentions_cap_only_when_capped():
    from agent.prompts import build_final_prompt
    state = {"messages": [], "tool_results": []}
    assert "5-cycle limit" in build_final_prompt(state, True, 5)[0][1]
    assert "5-cycle limit" not in build_final_prompt(state, False, 5)[0][1]


def test_final_prompt_marks_fictional_demo_only_when_graph_used():
    from agent.prompts import build_final_prompt
    rag_state = {"messages": [], "tool_results": [{"tool": "search_lending_docs", "status": "ok"}]}
    graph_state = {"messages": [], "tool_results": [{"tool": "query_lending_graph", "status": "ok"}]}
    assert "Do not label public educational PDFs" in build_final_prompt(rag_state, False, 5)[0][1]
    assert "fictional demo data: say so" in build_final_prompt(graph_state, False, 5)[0][1]


def test_ml_tool_rejects_boolean_for_numeric_field():
    from tools.ml_tool import predict_credit_risk
    res = predict_credit_risk({**FEATURES, "person_emp_length": True})
    assert res["status"] == "error"


def test_env_driven_llm_config_requires_ollama_model(monkeypatch):
    monkeypatch.setattr(g, "llm", None)
    monkeypatch.setattr(g, "_default_llm", None)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="OLLAMA_MODEL"):
        g._get_llm()
