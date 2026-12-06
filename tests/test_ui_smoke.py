"""UI smoke tests (Member 5). They use a fake agent, so they need neither Ollama nor Neo4j.

Covers the definition of done in the task pack:
* a new user can submit a question and see the agent response          (happy path)
* conversation state is retained across a clarification turn           (resume)
* missing fields are displayed explicitly and never guessed             (clarification)
* prediction, RAG evidence, graph facts and disclaimer are separate     (view contract)
* source information comes from tool metadata only                     (no invented citations)
* a service failure is a recoverable message, not a crash              (failure paths)
* the UI never calls the ML / RAG / graph tools directly               (static check)
"""

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as ui_app
from ui import agent_client
from ui.components import build_view
from ui.input_forms import (compose_applicant_message, compose_field_message, validate_fields,
                            validate_message)

ROOT = Path(__file__).resolve().parents[1]

FULL = {"person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
        "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT", "loan_intent": "EDUCATION",
        "cb_person_default_on_file": "N"}
MISSING = ["person_emp_length", "loan_int_rate", "cb_person_cred_hist_length", "loan_intent",
           "cb_person_default_on_file"]


def _log(run_id, n, action, tool=None, status="ok", code=None, **extra):
    return {"run_id": run_id, "iteration": n, "selected_action": action, "tool_name": tool,
            "status": status, "error_code": code, **extra}


class FakeAgent:
    """Mimics run_agent's documented contract and records every call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, text, state):
        self.calls.append({"text": text, "state": state})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(text, state)


def answer_with_tools(tool_results, log, response="Grounded answer."):
    def step(text, state):
        prev = state or {"messages": [], "missing_fields": []}
        messages = prev["messages"] + [{"role": "user", "content": text},
                                       {"role": "assistant", "content": response, "kind": "answer"}]
        return {"response": response, "action_log": log, "missing_fields": [],
                "iteration_count": max(r["iteration"] for r in log),
                "state": {"run_id": log[0]["run_id"], "messages": messages, "tool_results": tool_results,
                          "missing_fields": [], "iteration_count": len(log)}}
    return step


def ask_for_fields(missing):
    def step(text, state):
        q = "Please provide: " + ", ".join(missing)
        messages = [{"role": "user", "content": text}, {"role": "assistant", "content": q, "kind": "question"}]
        tr = [{"tool": "predict_credit_risk", "status": "error",
               "data": {"code": "MISSING_FIELDS", "missing": missing}, "warnings": []}]
        log = [_log("r1", 1, "tool_call", "predict_credit_risk", "error", "MISSING_FIELDS"),
               _log("r1", 2, "ask_user", tool_mode="ml")]
        return {"response": q, "action_log": log, "missing_fields": missing, "iteration_count": 2,
                "state": {"run_id": "r1", "messages": messages, "tool_results": tr,
                          "missing_fields": missing, "iteration_count": 2}}
    return step


ML_OK = {"tool": "predict_credit_risk", "status": "ok",
         "data": {"risk_label": "low_risk", "default_probability": 0.151,
                  "note": "Educational estimate from simulated data, not a lending decision."},
         "warnings": [], "inputs_used": FULL}
RAG_OK = {"tool": "search_lending_docs", "status": "ok", "warnings": [],
          "data": {"query": "debt-to-income", "matches": [
              {"text": "DTI is your monthly debt divided by income.",
               "source": "rag\\corpus\\What is a debt-to-income ratio_ _ Consumer Financial Protection Bureau.pdf",
               "page": 0}]}}
GRAPH_OK = {"tool": "query_lending_graph", "status": "ok",
            "warnings": ["Demonstration graph: all products, conditions and policies are fictional, not real lender rules."],
            "data": {"intent": "documents_for_product", "parameters": {"product_id": "PROD_PERSONAL"},
                     "entities": [{"label": "LoanProduct", "id": "PROD_PERSONAL", "name": "Demo Personal Loan (fictional)"},
                                  {"label": "RequiredDocument", "id": "DOC_PAYSLIPS", "name": "Last 3 payslips"}],
                     "relationships": [{"source": "PROD_PERSONAL", "type": "REQUIRES_DOCUMENT", "target": "DOC_PAYSLIPS"}],
                     "facts": ["Demo Personal Loan (fictional) requires document Last 3 payslips"]}}


@pytest.fixture
def client():
    yield TestClient(ui_app.app)
    agent_client.set_agent(None)


def use(agent):
    agent_client.set_agent(agent)
    return agent


def new_session(client):
    return client.post("/api/session", json={}).json()["session"]["session_id"]


# --------------------------------------------------------------------------- happy paths

def test_index_page_and_config_load(client):
    page = client.get("/")
    assert page.status_code == 200 and "Educational demo" in page.text and "not a lender" in page.text
    cfg = client.get("/api/config").json()
    assert len(cfg["fields"]) == 8 and "not a lender" in cfg["disclaimer"]


def test_user_question_returns_agent_response_with_separate_sections(client):
    agent = use(FakeAgent([answer_with_tools(
        [ML_OK, RAG_OK, GRAPH_OK],
        [_log("r9", 1, "tool_call", "predict_credit_risk"), _log("r9", 2, "tool_call", "search_lending_docs"),
         _log("r9", 3, "tool_call", "query_lending_graph"), _log("r9", 4, "final_answer", tool_mode="ml+rag+neo4j")])]))
    sid = new_session(client)
    body = client.post("/api/chat", json={"session_id": sid, "message": "How risky and which policies?"}).json()

    assert agent.calls[0]["text"] == "How risky and which policies?" and agent.calls[0]["state"] is None
    assert body["ok"] and body["kind"] == "answer" and body["response"] == "Grounded answer."
    assert body["prediction"][0]["default_probability"] == 0.151
    assert body["rag_evidence"][0]["matches"][0]["page_label"] == 1
    assert body["graph_facts"][0]["facts"] == ["Demo Personal Loan (fictional) requires document Last 3 payslips"]
    assert any("not a lender" in l for l in body["limitations"])
    assert [r["cycle"] for r in body["iteration_summary"]] == [1, 2, 3, 4]
    assert body["tool_mode"] == "ml+rag+neo4j"


def test_sources_shown_come_only_from_tool_metadata():
    result = answer_with_tools([RAG_OK], [_log("r", 1, "tool_call", "search_lending_docs"), _log("r", 2, "final_answer")])("q", None)
    view = build_view(result)
    m = view["rag_evidence"][0]["matches"][0]
    assert m["source_path"] == RAG_OK["data"]["matches"][0]["source"]
    assert m["source_file"].endswith(".pdf") and "url" not in m   # no URL was in the metadata
    # a passage with no source keeps no citation
    no_src = {**RAG_OK, "data": {"query": "x", "matches": [{"text": "t", "source": None, "page": None}]}}
    v2 = build_view(answer_with_tools([no_src], [_log("r", 1, "tool_call", "search_lending_docs")])("q", None))
    assert v2["rag_evidence"][0]["matches"][0]["source_file"] is None


# --------------------------------------------------------------------------- clarification

def test_clarification_renders_exact_fields_and_resumes_same_state(client):
    agent = use(FakeAgent([
        ask_for_fields(MISSING),
        answer_with_tools([ML_OK], [_log("r2", 1, "tool_call", "predict_credit_risk"), _log("r2", 2, "final_answer", tool_mode="ml")]),
    ]))
    sid = new_session(client)
    first = client.post("/api/chat", json={"session_id": sid, "message": "Estimate my risk: income 45000, loan 12000, I rent."}).json()
    assert first["kind"] == "question"
    assert first["missing_fields"] == MISSING
    assert [f["name"] for f in first["missing_field_schema"]] == MISSING
    assert first["session"]["pending_fields"] == MISSING

    values = {"person_emp_length": "3", "loan_int_rate": "13.5", "cb_person_cred_hist_length": "4",
              "loan_intent": "EDUCATION", "cb_person_default_on_file": "N"}
    second = client.post("/api/chat/fields", json={"session_id": sid, "values": values}).json()
    resumed_state = agent.calls[1]["state"]
    assert resumed_state is not None and resumed_state["missing_fields"] == MISSING
    assert resumed_state["messages"][-1]["kind"] == "question"           # same conversation
    sent = agent.calls[1]["text"]
    for token in ("3 years", "13.5%", "4 years", "education", "no previous default"):
        assert token in sent
    assert second["kind"] == "answer" and second["prediction"][0]["risk_label"] == "low_risk"


def test_missing_fields_are_never_guessed(client):
    agent = use(FakeAgent([ask_for_fields(MISSING)]))
    sid = new_session(client)
    client.post("/api/chat", json={"session_id": sid, "message": "Estimate my risk, income 45000"})
    r = client.post("/api/chat/fields", json={"session_id": sid, "values": {"person_emp_length": "3"}})
    assert r.status_code == 422
    errors = r.json()["errors"]
    assert set(errors) == set(MISSING) - {"person_emp_length"}
    assert len(agent.calls) == 1     # nothing was sent with gaps filled in


# --------------------------------------------------------------------------- validation

def test_empty_submission_is_rejected_without_calling_the_agent(client):
    agent = use(FakeAgent([]))
    sid = new_session(client)
    for bad in ("", "   ", None, 42):
        r = client.post("/api/chat", json={"session_id": sid, "message": bad})
        assert r.status_code == 422 and "type a question" in r.json()["message"]
    assert agent.calls == []


def test_non_numeric_field_is_rejected_at_ui_level(client):
    agent = use(FakeAgent([]))
    r = client.post("/api/chat/applicant", json={"session_id": new_session(client),
                                                 "values": {**FULL, "person_income": "lots"}})
    assert r.status_code == 422 and "person_income" in r.json()["errors"]
    assert agent.calls == []


def test_form_messages_trace_back_to_user_words():
    from agent.provenance import verify_ml_features
    from ui.input_forms import FIELD_ORDER, field_sentences

    def quotes(values):  # each field has its own sentence, which can serve as its evidence quote
        return dict(zip([n for n in FIELD_ORDER if n in values], field_sentences(values)))

    for default in ("N", "Y"):
        values = validate_fields({**FULL, "cb_person_default_on_file": default}).values
        text = compose_applicant_message(values)
        kept, _, rejected = verify_ml_features(values, quotes(values), text)
        assert rejected == {} and kept == values
    partial = {"loan_intent": "DEBTCONSOLIDATION", "person_home_ownership": "MORTGAGE", "loan_int_rate": 9.25}
    _, _, rejected = verify_ml_features(partial, quotes(partial), compose_field_message(partial))
    assert rejected == {}


def test_validate_message_length_limit():
    ok, err, _ = validate_message("x" * 2001)
    assert not ok and "2000" in err


# --------------------------------------------------------------------------- failure paths

def test_agent_crash_is_a_recoverable_message_and_state_is_kept(client):
    agent = use(FakeAgent([
        ask_for_fields(MISSING),
        RuntimeError("boom"),
        answer_with_tools([ML_OK], [_log("r3", 1, "tool_call", "predict_credit_risk"), _log("r3", 2, "final_answer")]),
    ]))
    sid = new_session(client)
    client.post("/api/chat", json={"session_id": sid, "message": "Estimate my risk"})
    failed = client.post("/api/chat", json={"session_id": sid, "message": "retry"})
    assert failed.status_code == 200
    body = failed.json()
    assert body["ok"] is False and body["kind"] == "error" and "boom" not in body["response"]
    assert body["service_alerts"][0]["recoverable"] is True
    client.post("/api/chat", json={"session_id": sid, "message": "again"})
    assert agent.calls[2]["state"]["messages"][-1]["kind"] == "question"   # saved state untouched by the failure


def test_neo4j_and_llm_unavailable_show_safe_alerts():
    graph_down = {"tool": "query_lending_graph", "status": "error", "warnings": [],
                  "data": {"code": "DATABASE_UNAVAILABLE", "message": "Cannot reach Neo4j."}}
    log = [_log("r4", 1, "tool_call", "query_lending_graph", "error", "DATABASE_UNAVAILABLE"),
           _log("r4", 2, "final_answer", "error", "LLM_UNAVAILABLE")]
    view = build_view(answer_with_tools([graph_down], log,
                                        "Could not generate a full answer. Collected results:")("q", None))
    services = {a["service"] for a in view["service_alerts"]}
    assert services == {"neo4j", "llm"}
    assert view["graph_facts"] == [] and view["tool_errors"][0]["code"] == "DATABASE_UNAVAILABLE"
    assert all(a["recoverable"] for a in view["service_alerts"])
    assert view["degraded"] is True


def test_agent_import_failure_is_recoverable(client, monkeypatch):
    def broken(text, state):
        raise agent_client.AgentUnavailable("ModuleNotFoundError: langgraph")
    use(broken)
    r = client.post("/api/chat", json={"session_id": new_session(client), "message": "hi"})
    assert r.status_code == 200 and r.json()["kind"] == "error"
    assert "ModuleNotFoundError" not in r.json()["response"]


def test_health_endpoint_never_crashes(client):
    data = client.get("/api/health?force=true").json()
    for key in ("agent", "llm", "chromadb", "neo4j", "ml_model"):
        assert data[key]["status"] in {"up", "down", "degraded"}


# --------------------------------------------------------------------------- stretch goals

def test_scenario_comparison_runs_both_through_the_agent_and_is_auditable(client):
    def fixed(prob):
        def step(text, state):
            res = {**ML_OK, "data": {**ML_OK["data"], "default_probability": prob}}
            return answer_with_tools([res], [_log("s", 1, "tool_call", "predict_credit_risk"), _log("s", 2, "final_answer")])(text, state)
        return step
    agent = use(FakeAgent([fixed(0.151), fixed(0.09)]))
    body = client.post("/api/scenario", json={"session_id": new_session(client), "baseline": FULL,
                                              "changes": {"loan_amnt": "8000"}}).json()
    assert len(agent.calls) == 2 and all(c["state"] is None for c in agent.calls)
    assert body["changed_fields"] == [{"field": "loan_amnt", "label": "Loan amount requested",
                                       "baseline": 12000, "scenario": 8000}]
    assert body["baseline_input"]["loan_amnt"] == 12000 and body["scenario_input"]["loan_amnt"] == 8000
    assert "8000" in agent.calls[1]["text"]


def test_session_report_export(client):
    use(FakeAgent([answer_with_tools([GRAPH_OK], [_log("r5", 1, "tool_call", "query_lending_graph"), _log("r5", 2, "final_answer")])]))
    sid = new_session(client)
    client.post("/api/chat", json={"session_id": sid, "message": "What documents does the personal loan require?"})
    md = client.get(f"/api/session/{sid}/report?format=md")
    assert md.status_code == 200 and "attachment" in md.headers["content-disposition"]
    assert "Last 3 payslips" in md.text and "not a lender" in md.text
    js = client.get(f"/api/session/{sid}/report?format=json").json()
    assert js["turns"][0]["user"]["text"].startswith("What documents")


# --------------------------------------------------------------------------- boundaries

def test_ui_never_imports_tools_directly():
    files = [ROOT / "app.py", *sorted((ROOT / "ui").glob("*.py"))]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert not name.startswith(("tools", "rag.", "knowledge_graph.queries")), f"{path.name} imports {name}"
