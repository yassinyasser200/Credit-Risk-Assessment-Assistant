import json
import os
import uuid
from typing import Literal, Optional

from dotenv import load_dotenv

load_dotenv()  # before the agent modules, so .env values reach them

from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from agent.logging import LOG_PATH, log_action as _log
from agent.prompts import (_observations, build_decision_prompt, build_final_prompt,
                           build_plan_prompt, covered_tools)
from agent.provenance import correct_default_flag, verify_ml_features
from agent.routing import MAX_ITERATIONS, route_action, route_after_tool
from agent.state import AgentState
from tools.registry import DESCRIPTIONS, clean_ml_features, load_tools

MODEL = os.getenv("OLLAMA_MODEL") or "qwen3:8b"
BASE_URL = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX") or 8192)

TOOLS = load_tools()
llm_kwargs = {"model": MODEL, "base_url": BASE_URL, "temperature": 0, "num_ctx": NUM_CTX}
if MODEL.startswith("qwen3"):
    llm_kwargs["reasoning"] = False
llm = ChatOllama(**llm_kwargs)


class Action(BaseModel):
    # Filled BEFORE the action: parts of the latest request that still have no tool result.
    uncovered_parts: list[str] = Field(
        default_factory=list,
        description="Parts of the latest request with no tool observation yet. Empty only if all are covered.",
    )
    action: Literal["tool_call", "ask_user", "final_answer"]
    tool_name: Optional[Literal[
        "predict_credit_risk", "search_lending_docs", "query_lending_graph"
    ]] = None
    tool_input: dict = Field(default_factory=dict)
    question: Optional[str] = None


decider = llm.with_structured_output(Action)


class Plan(BaseModel):
    """Request analysis: which kinds of information the latest request needs."""
    needs_risk_estimate: bool = False
    needs_lending_principles: bool = False
    needs_product_facts: bool = False


PLAN_TOOLS = (("needs_risk_estimate", "predict_credit_risk"),
              ("needs_lending_principles", "search_lending_docs"),
              ("needs_product_facts", "query_lending_graph"))


def _plan(state):
    """One narrow yes/no analysis of the request. A failure means no plan, never a crash."""
    try:
        plan = llm.with_structured_output(Plan).invoke(build_plan_prompt(state))
        return [tool for flag, tool in PLAN_TOOLS if getattr(plan, flag, False)]
    except Exception as exc:
        if os.getenv("AGENT_DEBUG"):
            print(f"[plan unavailable] {type(exc).__name__}: {exc}")
        return []


def _valid(action):
    if action is None:
        return False
    if action.action == "tool_call":
        return action.tool_name in TOOLS
    if action.action == "ask_user":
        return bool(action.question)
    return True


def _decide(state, n, hint=None):
    prompt = build_decision_prompt(state, n, MAX_ITERATIONS, DESCRIPTIONS)
    if hint:
        prompt = prompt + [("user", hint)]
    error = "MALFORMED_ACTION"
    for _ in range(2):
        try:
            action = decider.invoke(prompt)
        except Exception as exc:
            error = "LLM_UNAVAILABLE"
            print(f"[llm error] {type(exc).__name__}: {exc}")
            continue
        if _valid(action):
            return action, None
        error = "MALFORMED_ACTION"
        print(f"[invalid action] {action}")
    return Action(action="final_answer"), error


def decision_node(state: AgentState):
    n = state["iteration_count"] + 1
    plan = state.get("plan")
    if plan is None:  # first cycle of this run
        plan = _plan(state)
    view = {**state, "plan": plan}
    action, error = _decide(view, n)
    remaining = [t for t in plan if t not in covered_tools(state)]
    answered = (n == 1 and state["missing_fields"] and not state["tool_results"]
                and len(state["messages"]) >= 2
                and state["messages"][-2].get("kind") == "question")
    hint = None
    # The model may stop after the first successful tool although the request needs more.
    if action.action == "final_answer" and (remaining or action.uncovered_parts):
        hint = ("Do not give the final answer yet. "
                f"Tools this request needs that have no result yet: {remaining or 'none'}. "
                f"Parts you listed as uncovered: {action.uncovered_parts or 'none'}. "
                "Choose tool_call for the first missing tool, or ask_user if a required "
                "value is missing.")
    # The user just answered the clarification question: use the answer before asking again.
    elif action.action == "ask_user" and answered:
        hint = ("The user just replied to your last question. Call predict_credit_risk again "
                "now with EVERY value stated anywhere in the conversation. Ask again only if "
                "the tool then reports fields as missing.")
    guard = False
    if hint and n < MAX_ITERATIONS and not error:
        guard = True
        action, error = _decide(view, n, hint)
    pending = action.model_dump()
    pending["error"] = error
    pending["guard_override"] = guard
    pending["planned_tools"] = plan
    if os.getenv("AGENT_DEBUG"):
        print(f"[cycle {n}] {pending['action']} {pending['tool_name'] or ''} "
              f"{pending['tool_input'] or ''} plan={plan} guard={guard} {error or ''}")
    return {"iteration_count": n, "pending_action": pending, "plan": plan}


def _decision_extra(pa, **more):
    """Fields that make tool selection observable in the log."""
    return {"planned_tools": pa.get("planned_tools") or [],
            "uncovered_parts": pa.get("uncovered_parts") or [],
            "guard_override": bool(pa.get("guard_override")), **more}


def _verify_ml_inputs(inp, state):
    """Keep only ML inputs the user stated. Returns (tool input, removed names, corrections)."""
    features = inp.get("features", inp)
    if not isinstance(features, dict):
        return inp, [], {}
    user_text = " ".join(m["content"] for m in state["messages"] if m.get("role") == "user")
    features, corrected = correct_default_flag(clean_ml_features(features), user_text)
    kept, removed = verify_ml_features(features, user_text)
    return {"features": kept}, removed, corrected


def tool_node(state: AgentState):
    pa = state["pending_action"]
    name, inp = pa["tool_name"], pa["tool_input"]
    call_inp, removed, corrected = (_verify_ml_inputs(inp, state)
                                    if name == "predict_credit_risk" else (inp, [], {}))
    try:
        result = TOOLS[name](**call_inp)
        if not isinstance(result, dict) or "status" not in result:
            result = {"tool": name, "status": "ok", "data": result, "warnings": []}
    except TypeError:
        result = {"tool": name, "status": "error",
                  "data": {"code": "INVALID_INPUT"}, "warnings": []}
    except Exception:
        result = {"tool": name, "status": "error",
                  "data": {"code": "TOOL_FAILURE"}, "warnings": []}

    if removed and result["status"] == "error" and isinstance(result.get("data"), dict):
        result["data"]["unverified"] = removed
        result["data"]["message"] = (
            f"These values were not stated by the user and were removed: {removed}. "
            "Ask the user for them; never guess a value.")
    elif name == "predict_credit_risk" and result["status"] == "ok":
        result = {**result, "inputs_used": call_inp.get("features", {})}  # shown to the final step
        if corrected:
            result["inputs_corrected"] = corrected

    missing = list(state["missing_fields"])
    if result["status"] == "error" and isinstance(result.get("data"), dict):
        missing = result["data"].get("missing", missing)
    elif name == "predict_credit_risk" and result["status"] == "ok":
        missing = []

    code = result["data"].get("code") if isinstance(result.get("data"), dict) else None
    record = _log(state, "tool_call", name, inp, result["status"],
                  json.dumps(result.get("data"), ensure_ascii=False, default=str),
                  code if result["status"] == "error" else None,
                  extra=_decision_extra(pa, unverified_inputs=removed, corrected_inputs=corrected))
    return {
        "tool_results": state["tool_results"] + [result],
        "action_log": state["action_log"] + [record],
        "missing_fields": missing,
    }


def ask_node(state: AgentState):
    question = state["pending_action"]["question"]
    record = _log(state, "ask_user", summary=question,
                  extra=_decision_extra(state["pending_action"]))
    return {
        "final_response": question,
        "messages": state["messages"] + [{"role": "assistant", "content": question, "kind": "question"}],
        "action_log": state["action_log"] + [record],
    }


def _fallback_text(state):
    lines = ["Could not generate a full answer. Collected results:"]
    for r in state["tool_results"]:
        lines.append(f"- {r.get('tool')}: {r.get('status')}")
    return "\n".join(lines)


def finalize_node(state: AgentState):
    pa = state["pending_action"]
    capped = (state["iteration_count"] >= MAX_ITERATIONS
              and pa["action"] == "tool_call")
    prompt = build_final_prompt(state, capped, MAX_ITERATIONS)
    try:
        text = llm.invoke(prompt).content
    except Exception:
        text = _fallback_text(state)

    record = _log(state, "final_answer", status="error" if pa["error"] else "ok",
                  summary=text, error_code=pa["error"],
                  extra=_decision_extra(pa, capped=capped))
    log = state["action_log"] + [record]
    return {
        "final_response": text,
        "messages": state["messages"] + [{"role": "assistant", "content": text, "kind": "answer"}],
        "action_log": log,
    }


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("decision", decision_node)
    g.add_node("tools", tool_node)
    g.add_node("ask", ask_node)
    g.add_node("finalize", finalize_node)
    g.set_entry_point("decision")
    g.add_conditional_edges("decision", route_action,
                            {"tools": "tools", "ask": "ask", "finalize": "finalize"})
    g.add_conditional_edges("tools", route_after_tool,
                            {"decision": "decision", "finalize": "finalize"})
    g.add_edge("ask", END)
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def run_agent(user_text: str, conversation_state=None) -> dict:
    prev = conversation_state or {"messages": [], "missing_fields": []}
    state = {
        "run_id": uuid.uuid4().hex[:8],
        "messages": prev["messages"] + [{"role": "user", "content": user_text}],
        "iteration_count": 0,
        "pending_action": None,
        "plan": None,
        "tool_results": [],  # observations belong to one run; messages carry the history
        "action_log": [],
        "missing_fields": prev["missing_fields"],
        "final_response": None,
    }
    out = GRAPH.invoke(state)
    return {
        "response": out["final_response"],
        "action_log": out["action_log"],
        "missing_fields": out["missing_fields"],
        "iteration_count": out["iteration_count"],
        "state": out,
    }


if __name__ == "__main__":
    st = None
    while True:
        text = input("you> ").strip()
        if text in {"exit", "quit"}:
            break
        if text == "new":
            st = None
            print("new session")
            continue
        res = run_agent(text, st)
        st = res["state"]
        print(res["response"], f"\n[cycles: {res['iteration_count']}]")
