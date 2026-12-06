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
# the user's own words for each field of PROFILE, as the decision LLM must send them
EVIDENCE = {"person_income": "earn 48000 a year", "person_emp_length": "employed 4 years",
            "cb_person_cred_hist_length": "credit history 6 years", "person_home_ownership": "I rent",
            "loan_amnt": "borrowing 15000", "loan_int_rate": "11%", "loan_intent": "debt consolidation",
            "cb_person_default_on_file": "one previous default"}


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


def ml(features=None, evidence=None):
    """The ML tool call the decision LLM must make: values plus the user's words for each."""
    return call("predict_credit_risk", features=PROFILE if features is None else features,
                evidence=EVIDENCE if evidence is None else evidence)


@pytest.fixture
def env(monkeypatch):
    pytest.importorskip("xgboost")
    tools = reg.load_tools()  # real ML tool
    seen = []
    real_ml = tools["predict_credit_risk"]

    def spy_ml(features, evidence=None):
        seen.append({"features": features, "evidence": evidence})
        return real_ml.invoke({"features": features, "evidence": evidence or {}})

    def fake_rag(query, top_k=4):
        return {"tool": "search_lending_docs", "status": "ok", "warnings": [],
                "data": {"query": query, "matches": [
                    {"source": "creditworthiness.pdf", "page": 1, "text": "Lenders weigh debt-to-income."}]}}

    def fake_graph(intent, parameters=None):
        return {"tool": "query_lending_graph", "status": "ok", "warnings": [],
                "data": {"intent": intent, "entities": [], "facts": ["Demo Personal Loan has condition DTI 40"]}}

    monkeypatch.setattr(g, "TOOLS", {**tools,
                                     "predict_credit_risk": reg.make_tool("predict_credit_risk", spy_ml),
                                     "search_lending_docs": reg.make_tool("search_lending_docs", fake_rag),
                                     "query_lending_graph": reg.make_tool("query_lending_graph", fake_graph)})
    llm = RecordingLLM()
    monkeypatch.setattr(g, "llm", llm)
    return {"ml_calls": seen, "llm": llm}


def trace(result):
    return [a["tool_name"] or a["selected_action"] for a in result["action_log"]]


# ---- provenance -------------------------------------------------------------

THREE_YEARS = ("Estimate risk: income 45000, 3 years employed, loan 12000 at 13.5%, rent, "
               "education loan, no previous default.")
THREE_YEARS_FEATURES = {"person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000,
                        "loan_int_rate": 13.5, "cb_person_cred_hist_length": 3,
                        "person_home_ownership": "RENT", "loan_intent": "EDUCATION",
                        "cb_person_default_on_file": "N"}
THREE_YEARS_EVIDENCE = {"person_income": "income 45000", "person_emp_length": "3 years employed",
                        "loan_amnt": "loan 12000", "loan_int_rate": "13.5%", "person_home_ownership": "rent",
                        "loan_intent": "education loan", "cb_person_default_on_file": "no previous default"}


def test_the_three_years_collision_is_caught():
    # the user never gave the credit history; the LLM invents 3 and backs it with the employment phrase
    evidence = {**THREE_YEARS_EVIDENCE, "cb_person_cred_hist_length": "3 years employed"}
    kept, _, rejected = verify_ml_features(THREE_YEARS_FEATURES, evidence, THREE_YEARS)
    assert set(rejected) == {"person_emp_length", "cb_person_cred_hist_length"}
    assert "person_emp_length" not in kept and "cb_person_cred_hist_length" not in kept


def test_invented_value_without_a_quote_is_removed():
    kept, _, rejected = verify_ml_features(THREE_YEARS_FEATURES, THREE_YEARS_EVIDENCE, THREE_YEARS)
    assert rejected == {"cb_person_cred_hist_length": "no evidence quote"}
    assert kept["person_emp_length"] == 3


def test_a_made_up_quote_is_removed():
    evidence = {**THREE_YEARS_EVIDENCE, "cb_person_cred_hist_length": "3 years of credit history"}
    _, _, rejected = verify_ml_features(THREE_YEARS_FEATURES, evidence, THREE_YEARS)
    assert rejected == {"cb_person_cred_hist_length": "quote not found in the user's messages"}


def test_a_value_the_user_really_stated_passes():
    text = THREE_YEARS + " My credit history is 4 years."
    features = {**THREE_YEARS_FEATURES, "cb_person_cred_hist_length": 4}
    evidence = {**THREE_YEARS_EVIDENCE, "cb_person_cred_hist_length": "credit history is 4 years"}
    kept, kept_evidence, rejected = verify_ml_features(features, evidence, text)
    assert rejected == {} and kept == features and kept_evidence == evidence


def test_the_number_must_be_inside_its_own_quote():
    # 8.5 * 100 = 850 (the monthly debt) must not count as "the user stated 8.5%"
    _, _, rejected = verify_ml_features({"loan_int_rate": 8.5}, {"loan_int_rate": "$850"},
                                        "my monthly debt is $850")
    assert rejected == {"loan_int_rate": "value is not in its quote"}


def test_choice_fields_need_their_own_quote_too():
    text = "I rent and the purpose is debt consolidation"
    features = {"person_home_ownership": "RENT", "loan_intent": "DEBTCONSOLIDATION"}
    _, _, rejected = verify_ml_features(features, {"person_home_ownership": "I rent",
                                                   "loan_intent": "debt consolidation"}, text)
    assert rejected == {}
    _, _, rejected = verify_ml_features(features, {"person_home_ownership": "I rent",
                                                   "loan_intent": "I rent"}, text)
    assert set(rejected) == {"person_home_ownership", "loan_intent"}


def test_quotes_ignore_case_and_spacing_and_number_spellings():
    text = "Income 48K,   four years in my job,  15,000 loan at 11%, 6 years of history, I rent, debt consolidation, no previous defaults"
    evidence = {"person_income": "income 48k", "person_emp_length": "four years in my job",
                "loan_amnt": "15,000 loan", "loan_int_rate": "11%", "cb_person_cred_hist_length": "6 years of history",
                "person_home_ownership": "I RENT", "loan_intent": "debt  consolidation",
                "cb_person_default_on_file": "no previous defaults"}
    _, _, rejected = verify_ml_features({**PROFILE, "cb_person_default_on_file": "N"}, evidence, text)
    assert rejected == {}


def test_fields_that_are_not_model_inputs_pass_through():
    kept, _, rejected = verify_ml_features({"credit_score": 645}, {}, "my credit score is 645")
    assert kept == {"credit_score": 645} and rejected == {}


def test_graph_does_not_predict_from_invented_values(env):
    text = "I earn 48000 a year, 4 years employed, 15000 loan for debt consolidation, one previous default, 6 years of history."
    evidence = {"person_income": "earn 48000 a year", "person_emp_length": "4 years employed",
                "loan_amnt": "15000 loan", "loan_intent": "debt consolidation",
                "cb_person_default_on_file": "one previous default", "cb_person_cred_hist_length": "6 years of history",
                "person_home_ownership": "I own my house"}   # made up; the rate has no quote at all
    g.decider = Decider([call("predict_credit_risk", features={**PROFILE, "person_home_ownership": "OWN", "loan_int_rate": 7.0},
                              evidence=evidence),
                         g.Action(action="ask_user", question="home ownership and rate?")])
    r = g.run_agent(text)
    assert env["ml_calls"][0]["features"].keys().isdisjoint({"person_home_ownership", "loan_int_rate"})
    assert set(r["missing_fields"]) == {"person_home_ownership", "loan_int_rate"}
    first = r["state"]["tool_results"][0]
    assert first["status"] == "error" and first["data"]["rejected"]["loan_int_rate"] == "no evidence quote"
    assert "exact words" in first["data"]["message"]
    assert set(r["action_log"][0]["unverified_inputs"]) == {"person_home_ownership", "loan_int_rate"}
    assert r["response"] == "home ownership and rate?"


def test_rejected_fields_can_be_resent_with_their_own_quote(env):
    # both lengths really are 4 years, so one shared phrase would fit either field
    text = "I earn 48000 a year, employed 4 years, credit history 4 years. I rent, borrowing 15000 at 11% for debt consolidation. One previous default."
    features = {**PROFILE, "cb_person_cred_hist_length": 4}
    shared = {**EVIDENCE, "cb_person_cred_hist_length": "employed 4 years"}  # first attempt reuses a phrase
    own = {**EVIDENCE, "cb_person_cred_hist_length": "credit history 4 years"}
    g.decider = Decider([ml(features, shared), ml(features, own), FINAL])
    r = g.run_agent(text)
    first, second = r["state"]["tool_results"]
    assert first["status"] == "error" and set(first["data"]["unverified"]) == {"person_emp_length", "cb_person_cred_hist_length"}
    assert second["status"] == "ok" and second["inputs_evidence"]["cb_person_cred_hist_length"] == "credit history 4 years"
    assert len(env["ml_calls"]) == 2


def test_accepted_quotes_are_returned_with_the_inputs(env):
    g.decider = Decider([ml(), FINAL])
    r = g.run_agent(APPLICANT)
    ml_result = r["state"]["tool_results"][0]
    assert ml_result["inputs_evidence"] == EVIDENCE and set(ml_result["inputs_used"]) == set(PROFILE)


# ---- guard ------------------------------------------------------------------

def test_guard_forces_a_second_tool_when_parts_are_uncovered(env):
    g.decider = Decider([ml(),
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
    g.decider = Decider([ml(), FINAL])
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
    g.decider = Decider([ml(), FINAL,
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
    d = Decider([ml(), FINAL,
                 call("search_lending_docs", query="factors"), FINAL])
    g.decider = d
    r = g.run_agent(APPLICANT + " How risky am I and what factors does a lender weigh?")
    assert trace(r) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    assert r["action_log"][1]["guard_override"] is True
    assert r["action_log"][0]["planned_tools"] == ["predict_credit_risk", "search_lending_docs"]
    assert "Tools this request needs" in d.prompts[0][1][1]


def test_single_part_request_is_not_forced_into_a_second_tool(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    d = Decider([ml(), FINAL])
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
def test_real_question_replay_two_turns(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True)
    stated = {"person_income": "$48,000 annually", "person_emp_length": "four years",
              "loan_amnt": "$15,000", "cb_person_cred_hist_length": "six years",
              "loan_intent": "consolidate some of my existing debts", "cb_person_default_on_file": "one loan default"}
    features = {**PROFILE, "loan_amnt": 15000, "cb_person_default_on_file": "Y"}
    # turn 1: the LLM guesses the rate and home ownership and cannot quote the user for them
    guessed = {**features, "loan_int_rate": 8.5, "person_home_ownership": "RENT"}
    g.decider = Decider([call("predict_credit_risk", features=guessed, evidence={**stated, "loan_int_rate": "8.5%"}),
                         g.Action(action="ask_user", question="Please give the interest rate and home ownership.")])
    r1 = g.run_agent(REAL_QUESTION)
    assert set(r1["missing_fields"]) == {"loan_int_rate", "person_home_ownership"}     # only the two really missing
    assert set(r1["action_log"][0]["unverified_inputs"]) == {"loan_int_rate", "person_home_ownership"}
    # turn 2: the user answers; ML runs with stated values, then retrieval is forced by the plan
    answered = {**stated, "loan_int_rate": "8.5%", "person_home_ownership": "I rent"}
    g.decider = Decider([call("predict_credit_risk", features=guessed, evidence=answered), FINAL,
                         call("search_lending_docs", query="lender evaluation creditworthiness"), FINAL])
    r2 = g.run_agent("The rate is 8.5% and I rent.", r1["state"])
    assert trace(r2) == ["predict_credit_risk", "search_lending_docs", "final_answer"]
    ml_result = r2["state"]["tool_results"][0]
    assert ml_result["status"] == "ok" and ml_result["inputs_used"]["cb_person_default_on_file"] == "Y"
    assert ml_result["inputs_evidence"]["person_home_ownership"] == "I rent"
    assert r2["action_log"][1]["guard_override"] is True


# ---- loop reported by the user: asking again for what was just answered -----------

def test_user_answer_is_used_before_asking_again(env):
    text1 = ("28 years old, income $45,000, four years employed, a loan of $12,000, interest rate 8.5%, "
             "I rent and have no previous defaults. How risky am I?")
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    base = {"person_income": 45000, "person_emp_length": 4, "loan_amnt": 12000, "loan_int_rate": 8.5,
            "person_home_ownership": "RENT", "cb_person_default_on_file": "N"}
    base_ev = {"person_income": "income $45,000", "person_emp_length": "four years employed",
               "loan_amnt": "a loan of $12,000", "loan_int_rate": "interest rate 8.5%",
               "person_home_ownership": "I rent", "cb_person_default_on_file": "no previous defaults"}
    g.decider = Decider([call("predict_credit_risk", features=base, evidence=base_ev),
                         g.Action(action="ask_user", question="History length and loan intent?")])
    r1 = g.run_agent(text1)
    assert set(r1["missing_fields"]) == {"cb_person_cred_hist_length", "loan_intent"}
    # turn 2: the model (wrongly) asks again at once; the guard makes it call the tool first
    full = {**base, "cb_person_cred_hist_length": 6, "loan_intent": "DEBTCONSOLIDATION"}
    full_ev = {**base_ev, "cb_person_cred_hist_length": "Credit history 6 years",
               "loan_intent": "the purpose is DEBTCONSOLIDATION"}
    g.decider = Decider([g.Action(action="ask_user", question="Please provide the loan intent."),
                         call("predict_credit_risk", features=full, evidence=full_ev), FINAL])
    r2 = g.run_agent("Credit history 6 years, the purpose is DEBTCONSOLIDATION.", r1["state"])
    assert trace(r2) == ["predict_credit_risk", "final_answer"]
    assert r2["action_log"][0]["guard_override"] is True
    assert r2["state"]["tool_results"][0]["status"] == "ok" and r2["missing_fields"] == []


def test_direct_ask_user_on_turn1_still_triggers_answered_guard_on_turn2(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True)
    g.decider = Decider([g.Action(action="ask_user", question="Give remaining fields.")])
    r1 = g.run_agent("Estimate my risk, income 48000.")
    assert r1["missing_fields"] == []
    g.decider = Decider([g.Action(action="ask_user", question="Still missing?"),
                         ml(), FINAL])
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
    g.decider = Decider([ml(), FINAL,
                         ml({**PROFILE, "loan_amnt": 8000}, {**EVIDENCE, "loan_amnt": "loan were 8000"}), FINAL])
    r_cmp = g.run_agent(APPLICANT + " Compare if the loan were 8000 instead.")
    assert trace(r_cmp) == ["predict_credit_risk", "predict_credit_risk", "final_answer"]
    assert r_cmp["action_log"][1]["guard_override"] is True


def test_log_records_tool_label_and_combination_mode(env):
    env["llm"].plan = g.Plan(needs_risk_estimate=True, needs_lending_principles=True, needs_product_facts=True)
    g.decider = Decider([
        ml(),
        call("search_lending_docs", query="dti"),
        call("query_lending_graph", intent="list_products"),
        FINAL,
    ])
    r = g.run_agent(APPLICANT + " Also explain DTI and list products.")
    assert [a["tool_label"] for a in r["action_log"][:3]] == ["ml", "rag", "neo4j"]
    final_rec = r["action_log"][-1]
    assert final_rec["tools_used_labels"] == ["ml", "rag", "neo4j"]
    assert final_rec["tool_mode"] == "ml+rag+neo4j"
