"""Multi-tool orchestration, input provenance and the three required scenarios.

The LLM is replaced by scripted actions, so these tests check the graph, the guard, the
provenance check, the state and the log, not the quality of a real model's decisions.
"""

import json
import os

import pytest

os.environ["AGENT_LOG"] = os.path.join(os.path.dirname(__file__), "agent_test_log.jsonl")

import agent.graph as g
import tools.registry as reg
from agent.provenance import verify_ml_features

APPLICANT = ("I earn 48000 a year, employed 4 years, credit history 6 years. I rent, "
             "borrowing 15000 at 11% for debt consolidation. I had one previous default.")
PROFILE = {"person_income": 48000, "person_emp_length": 4, "loan_amnt": 15000, "loan_int_rate": 11,
           "cb_person_cred_hist_length": 6, "person_home_ownership": "RENT",
           "loan_intent": "DEBTCONSOLIDATION", "cb_person_default_on_file": "Y"}


class Decider:
    def __init__(self, actions):
        self.actions, self.prompts = list(actions), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.actions.pop(0)


class RecordingLLM:
    def __init__(self):
        self.prompt = None
        self.plan = None  # set a g.Plan to simulate the request analysis

    def with_structured_output(self, schema):
        if self.plan is None:
            raise AttributeError("no planner in this test")
        return type("P", (), {"invoke": lambda _s, prompt: self.plan})()

    def invoke(self, prompt):
        self.prompt = prompt

        class R:
            content = "final answer"
        return R()


def call(name, **inp):
    return g.Action(action="tool_call", tool_name=name, tool_input=inp)


FINAL = g.Action(action="final_answer")


@pytest.fixture
def env(monkeypatch):
    pytest.importorskip("xgboost")
    tools = reg.load_tools()  # real ML tool
    seen = []
    real_ml = tools["predict_credit_risk"]

    def spy_ml(**kw):
        seen.append(kw)
        return real_ml(**kw)

    def fake_rag(query, top_k=4):
        return {"tool": "search_lending_docs", "status": "ok", "warnings": [],
                "data": {"query": query, "matches": [
                    {"source": "creditworthiness.pdf", "page": 1, "text": "Lenders weigh debt-to-income."}]}}

    def fake_graph(intent, parameters=None):
        return {"tool": "query_lending_graph", "status": "ok", "warnings": [],
                "data": {"intent": intent, "entities": [], "facts": ["Demo Personal Loan has condition DTI 40"]}}

    monkeypatch.setattr(g, "TOOLS", {**tools, "predict_credit_risk": spy_ml,
                                     "search_lending_docs": fake_rag, "query_lending_graph": fake_graph})
    llm = RecordingLLM()
    monkeypatch.setattr(g, "llm", llm)
    return {"ml_calls": seen, "llm": llm}


def trace(result):
    return [a["tool_name"] or a["selected_action"] for a in result["action_log"]]


# ---- provenance -------------------------------------------------------------

def test_invented_values_are_removed():
    # the user never stated home ownership or the interest rate
    text = "I earn $48,000 a year, 4 years employed, 6 years of credit history, borrowing $15,000 for debt consolidation, one previous default."
    kept, removed = verify_ml_features({**PROFILE, "person_home_ownership": "OWN", "loan_int_rate": 7.0}, text)
    assert set(removed) == {"person_home_ownership", "loan_int_rate"}
    assert kept["person_income"] == 48000 and kept["cb_person_default_on_file"] == "Y"


def test_stated_values_pass_in_different_spellings():
    text = "income 48k, four years in my job, 15,000 loan at 11%, 6 years of history, I rent, debt consolidation, no previous defaults"
    kept, removed = verify_ml_features({**PROFILE, "cb_person_default_on_file": "N"}, text)
    assert removed == []


def test_default_flag_contradicting_the_text_is_removed():
    _, removed = verify_ml_features({"cb_person_default_on_file": "N"}, "I had one default in 2020")
    assert removed == ["cb_person_default_on_file"]
    _, removed = verify_ml_features({"cb_person_default_on_file": "Y"}, "I never had a default")
    assert removed == ["cb_person_default_on_file"]


def test_graph_does_not_predict_from_invented_values(env):
    text = "I earn 48000 a year, 4 years employed, 15000 loan for debt consolidation, one previous default, 6 years of history."
    g.decider = Decider([call("predict_credit_risk", features={**PROFILE, "person_home_ownership": "OWN", "loan_int_rate": 7.0}),
                         g.Action(action="ask_user", question="home ownership and rate?")])
    r = g.run_agent(text)
    assert env["ml_calls"][0]["features"].keys().isdisjoint({"person_home_ownership", "loan_int_rate"})
    assert set(r["missing_fields"]) == {"person_home_ownership", "loan_int_rate"}
    assert r["state"]["tool_results"][0]["status"] == "error"
    assert set(r["action_log"][0]["unverified_inputs"]) == {"person_home_ownership", "loan_int_rate"}
    assert r["response"] == "home ownership and rate?"


# ---- guard ------------------------------------------------------------------

def test_guard_forces_a_second_tool_when_parts_are_uncovered(env):
    g.decider = Decider([call("predict_credit_risk", features=PROFILE),
                         g.Action(action="final_answer", uncovered_parts=["lending principles"]),
                         call("search_lending_docs", query="principles"), FINAL])
    r = g.run_agent(APPLICANT)
    assert trace(r) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    assert r["action_log"][1]["guard_override"] is True and r["iteration_count"] == 3


def test_no_extra_call_when_everything_is_covered(env):
    d = Decider([call("query_lending_graph", intent="product_conditions", parameters={"product_id": "PROD_PERSONAL"}), FINAL])
    g.decider = d
    r = g.run_agent("Which conditions does the personal loan have?")
    assert trace(r) == ["query_lending_graph", "final_answer"] and len(d.prompts) == 2


def test_guard_cannot_loop_or_pass_the_cap(env):
    stubborn = g.Action(action="final_answer", uncovered_parts=["x"])
    g.decider = Decider([stubborn, stubborn])
    r = g.run_agent("hello")
    assert r["iteration_count"] == 1 and trace(r) == ["final_answer"]
    assert r["action_log"][0]["uncovered_parts"] == ["x"]


def test_decision_prompt_lists_tools_already_called(env):
    d = Decider([call("query_lending_graph", intent="list_products"), FINAL])
    g.decider = d
    g.run_agent("which products exist?")
    assert "Tools already called for this request: ['query_lending_graph']" in d.prompts[1][1][1]


def test_capped_run_still_logs_a_final_answer(env):
    g.decider = Decider([call("search_lending_docs", query="x")] * 5)
    r = g.run_agent("loop")
    last = r["action_log"][-1]
    assert last["selected_action"] == "final_answer" and last["capped"] is True


# ---- the three required scenarios (real ML tool, scripted LLM) ---------------

def test_scenario_1_ml_only(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    g.decider = Decider([call("predict_credit_risk", features=PROFILE), FINAL])
    r = g.run_agent(APPLICANT + " What is the probability that I default?")
    assert trace(r) == ["predict_credit_risk", "final_answer"]
    result = r["state"]["tool_results"][0]
    assert result["status"] == "ok" and result["inputs_used"]["person_home_ownership"] == "RENT"
    assert len(env["ml_calls"]) == 1


def test_scenario_2_rag_only_no_applicant(env):
    env["llm"].plan = g.Plan(needs_product_facts=True)
    g.decider = Decider([call("query_lending_graph", intent="product_conditions", parameters={"product_id": "PROD_PERSONAL"}), FINAL])
    r = g.run_agent("What conditions apply to a personal loan?")
    assert trace(r) == ["query_lending_graph", "final_answer"] and env["ml_calls"] == []


def test_scenario_3_ml_plus_retrieval_are_both_kept_and_reach_the_final_step(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True)
    # like the real qwen3:8b: stops after ML and reports NO uncovered parts
    g.decider = Decider([call("predict_credit_risk", features=PROFILE), FINAL,
                         call("search_lending_docs", query="how lenders evaluate default risk"), FINAL])
    r = g.run_agent(APPLICANT + " How risky am I, and which lending principles apply?")
    assert trace(r) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    assert [x["tool"] for x in r["state"]["tool_results"]] == ["predict_credit_risk", "search_lending_docs"]
    final_prompt = env["llm"].prompt[1][1]
    assert "default_probability" in final_prompt and "creditworthiness.pdf" in final_prompt
    assert "inputs_used" in final_prompt
    with open(g.LOG_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if r["state"]["run_id"] in line]
    assert [x["selected_action"] for x in rows] == ["tool_call", "tool_call", "final_answer"]


# ---- request analysis (plan) -------------------------------------------------

def test_plan_makes_the_agent_cover_the_second_tool_even_without_self_report(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True)
    d = Decider([call("predict_credit_risk", features=PROFILE), FINAL,
                 call("search_lending_docs", query="factors"), FINAL])
    g.decider = d
    r = g.run_agent(APPLICANT + " How risky am I and what factors does a lender weigh?")
    assert trace(r) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    assert r["action_log"][1]["guard_override"] is True
    assert r["action_log"][0]["planned_tools"] == ["predict_credit_risk", "search_lending_docs"]
    assert "Tools this request needs" in d.prompts[0][1][1]


def test_single_part_request_is_not_forced_into_a_second_tool(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    d = Decider([call("predict_credit_risk", features=PROFILE), FINAL])
    g.decider = d
    r = g.run_agent(APPLICANT)
    assert trace(r) == ["predict_credit_risk", "final_answer"] and len(d.prompts) == 2


def test_missing_fields_can_still_end_in_a_question_when_ml_is_planned(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True)
    g.decider = Decider([call("predict_credit_risk", features={}),
                         g.Action(action="ask_user", question="Which fields?")])
    r = g.run_agent("How risky am I and why?")
    assert r["response"] == "Which fields?" and trace(r) == ["predict_credit_risk", "ask_user"]


def test_planner_failure_does_not_crash_the_run(env):
    env["llm"].plan = None  # with_structured_output raises
    g.decider = Decider([FINAL])
    r = g.run_agent("hello")
    assert r["state"]["plan"] == [] and r["iteration_count"] == 1


def test_plan_is_made_once_per_run(env):
    calls = []
    env["llm"].with_structured_output = lambda schema: type("P", (), {"invoke": lambda _s, p: calls.append(1) or g.Plan(needs_product_facts=True)})()
    g.decider = Decider([call("query_lending_graph", intent="list_products"), FINAL])
    g.run_agent("which products exist?")
    assert len(calls) == 1


# ---- replay of a real conversation -------------------------------------------

REAL_QUESTION = (
    "I am considering applying for a personal loan of $15,000 over 36 months. I am 32 years old and "
    "currently work full-time, earning approximately $48,000 annually. I have been with my current "
    "employer for four years. My credit score is 645, and I currently have four active credit accounts. "
    "I also have an existing monthly debt obligation of around $850 and pay $900 in monthly housing "
    "expenses. My credit history goes back approximately six years, but I had one loan default in the "
    "past. I currently have $3,500 in savings, and I intend to use the new loan to consolidate some of "
    "my existing debts. Based on my financial circumstances, how would a lender evaluate my "
    "application, what factors might raise concerns about my ability to repay the loan, and what "
    "lending considerations or principles would be relevant when assessing my creditworthiness?")
GUESSED = {**PROFILE, "loan_int_rate": 8.5, "person_home_ownership": "RENT", "cb_person_default_on_file": "N"}


def test_rate_is_not_verified_by_coincidence_with_another_number():
    # 8.5 * 100 = 850 (the monthly debt): this must not count as "the user stated 8.5%"
    _, removed = verify_ml_features({"loan_int_rate": 8.5}, "my monthly debt is $850")
    assert removed == ["loan_int_rate"]


def test_default_status_per_sentence():
    from agent.provenance import default_status as ds
    assert ds("I had one loan default in the past.") == "yes"
    assert ds("I never had a default.") == "no"
    assert ds("No recent delays, but I had one default.") == "yes"
    assert ds("I had one default. The agent asked: no default records on file.") == "conflict"
    assert ds("I earn 40000.") == "none"


def test_conflicting_default_statements_are_not_passed_on():
    text = REAL_QUESTION + " 8.5%, I rent, no default records on file."
    kept, removed = verify_ml_features({**GUESSED, "cb_person_default_on_file": "Y"}, text)
    assert "cb_person_default_on_file" in removed
    _, removed_n = verify_ml_features(GUESSED, text)
    assert "cb_person_default_on_file" in removed_n


def test_real_question_replay_two_turns(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True)
    # turn 1: the LLM guesses the rate, home ownership and says N although the user said "one default"
    g.decider = Decider([call("predict_credit_risk", features=GUESSED),
                         g.Action(action="ask_user", question="Please give the interest rate and home ownership.")])
    r1 = g.run_agent(REAL_QUESTION)
    assert env["ml_calls"][0]["features"].get("cb_person_default_on_file") == "Y"      # corrected from the user's words
    assert set(r1["missing_fields"]) == {"loan_int_rate", "person_home_ownership"}     # only the two really missing
    assert r1["action_log"][0]["corrected_inputs"]
    # turn 2: the user answers; ML runs once with stated values, then retrieval is forced by the plan
    g.decider = Decider([call("predict_credit_risk", features=GUESSED), FINAL,
                         call("search_lending_docs", query="lender evaluation creditworthiness"), FINAL])
    r2 = g.run_agent("The rate is 8.5% and I rent.", r1["state"])
    assert trace(r2) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    ml = r2["state"]["tool_results"][0]
    assert ml["status"] == "ok" and ml["inputs_used"]["cb_person_default_on_file"] == "Y"
    assert r2["action_log"][1]["guard_override"] is True


# ---- loop reported by the user: "DEBTCONSOLIDATION" typed as one word ----------

def test_enum_names_typed_as_one_word_are_recognised():
    for text in ("loan intent DEBTCONSOLIDATION", "the purpose is debt consolidation",
                 "purpose: DEBT_CONSOLIDATION", "it is for home-improvement"):
        intent = "HOMEIMPROVEMENT" if "improvement" in text else "DEBTCONSOLIDATION"
        _, removed = verify_ml_features({"loan_intent": intent}, text)
        assert removed == [], text


def test_user_answer_is_used_before_asking_again(env):
    text1 = ("28 years old, income $45,000, four years employed, a loan of $12,000, interest rate 8.5%, "
             "I rent and have no previous defaults. How risky am I?")
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    base = {"person_income": 45000, "person_emp_length": 4, "loan_amnt": 12000, "loan_int_rate": 8.5,
            "person_home_ownership": "RENT", "cb_person_default_on_file": "N"}
    g.decider = Decider([call("predict_credit_risk", features=base),
                         g.Action(action="ask_user", question="History length and loan intent?")])
    r1 = g.run_agent(text1)
    assert set(r1["missing_fields"]) == {"cb_person_cred_hist_length", "loan_intent"}
    # turn 2: the model (wrongly) asks again at once; the guard makes it call the tool first
    full = {**base, "cb_person_cred_hist_length": 6, "loan_intent": "DEBTCONSOLIDATION"}
    g.decider = Decider([g.Action(action="ask_user", question="Please provide the loan intent."),
                         call("predict_credit_risk", features=full), FINAL])
    r2 = g.run_agent("Credit history 6 years, the purpose is DEBTCONSOLIDATION.", r1["state"])
    assert trace(r2) == ["predict_credit_risk", "final_answer"]
    assert r2["action_log"][0]["guard_override"] is True
    assert r2["state"]["tool_results"][0]["status"] == "ok" and r2["missing_fields"] == []


def test_default_status_ignores_non_history_phrases_and_colon_negations():
    from agent.provenance import default_status as ds
    assert ds("What is my default probability? I have no previous defaults.") == "no"
    assert ds("Estimate default risk. Default status: none.") == "no"
    assert ds("Default on file: no.") == "no"


def test_direct_ask_user_on_turn1_still_triggers_answered_guard_on_turn2(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    g.decider = Decider([g.Action(action="ask_user", question="Give remaining fields.")])
    r1 = g.run_agent("Estimate my risk, income 48000.")
    assert r1["missing_fields"] == []
    g.decider = Decider([g.Action(action="ask_user", question="Still missing?"),
                         call("predict_credit_risk", features=PROFILE), FINAL])
    r2 = g.run_agent(APPLICANT, r1["state"])
    assert trace(r2) == ["predict_credit_risk", "final_answer"]
    assert r2["action_log"][0]["guard_override"] is True


def test_followup_guard_triggers_for_partial_graph_and_comparison(env):
    env["llm"].plan = g.Plan(needs_product_facts=True)
    g.decider = Decider([call("query_lending_graph", intent="list_products"), FINAL,
                         call("query_lending_graph", intent="product_policy_path",
                              parameters={"product_id": "PROD_PERSONAL"}), FINAL])
    r_graph = g.run_agent("What loan products exist and what policies apply to them?")
    assert trace(r_graph) == ["query_lending_graph", "query_lending_graph", "final_answer"]
    assert r_graph["action_log"][1]["guard_override"] is True

    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    g.decider = Decider([call("predict_credit_risk", features=PROFILE), FINAL,
                         call("predict_credit_risk", features={**PROFILE, "loan_amnt": 8000}), FINAL])
    r_cmp = g.run_agent(APPLICANT + " Compare if the loan were 8000 instead.")
    assert trace(r_cmp) == ["predict_credit_risk", "predict_credit_risk", "final_answer"]
    assert r_cmp["action_log"][1]["guard_override"] is True


def test_log_records_tool_label_and_combination_mode(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True, needs_product_facts=True)
    g.decider = Decider([
        call("predict_credit_risk", features=PROFILE),
        call("search_lending_docs", query="dti"),
        call("query_lending_graph", intent="list_products"),
        FINAL,
    ])
    r = g.run_agent(APPLICANT + " Also explain DTI and list products.")
    assert [a["tool_label"] for a in r["action_log"][:3]] == ["ml", "rag", "neo4j"]
    final_rec = r["action_log"][-1]
    assert final_rec["tools_used_labels"] == ["ml", "rag", "neo4j"]
    assert final_rec["tool_mode"] == "ml+rag+neo4j"
