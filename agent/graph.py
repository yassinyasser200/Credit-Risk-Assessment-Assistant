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
from agent.prompts import _observations, build_decision_prompt, build_final_prompt
from agent.routing import MAX_ITERATIONS, route_action, route_after_tool
from agent.state import AgentState
from tools.registry import DESCRIPTIONS, load_tools

MODEL = os.getenv("OLLAMA_MODEL") or "qwen3:8b"
BASE_URL = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX") or 8192)

TOOLS = load_tools()
llm_kwargs = {"model": MODEL, "base_url": BASE_URL, "temperature": 0, "num_ctx": NUM_CTX}
if MODEL.startswith("qwen3"):
    llm_kwargs["reasoning"] = False
llm = ChatOllama(**llm_kwargs)


class Action(BaseModel):
    action: Literal["tool_call", "ask_user", "final_answer"]
    tool_name: Optional[Literal[
        "predict_credit_risk", "search_lending_docs", "query_lending_graph"
    ]] = None
    tool_input: dict = Field(default_factory=dict)
    question: Optional[str] = None


decider = llm.with_structured_output(Action)


def _valid(action):
    if action is None:
        return False
    if action.action == "tool_call":
        return action.tool_name in TOOLS
    if action.action == "ask_user":
        return bool(action.question)
    return True


def _decide(state, n):
    prompt = build_decision_prompt(state, n, MAX_ITERATIONS, DESCRIPTIONS)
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
    action, error = _decide(state, n)
    pending = action.model_dump()
    pending["error"] = error
    if os.getenv("AGENT_DEBUG"):
        print(f"[cycle {n}] {pending['action']} {pending['tool_name'] or ''} {pending['tool_input'] or ''} {error or ''}")
    return {"iteration_count": n, "pending_action": pending}


def tool_node(state: AgentState):
    pa = state["pending_action"]
    name, inp = pa["tool_name"], pa["tool_input"]
    try:
        result = TOOLS[name](**inp)
        if not isinstance(result, dict) or "status" not in result:
            result = {"tool": name, "status": "ok", "data": result, "warnings": []}
    except TypeError:
        result = {"tool": name, "status": "error",
                  "data": {"code": "INVALID_INPUT"}, "warnings": []}
    except Exception:
        result = {"tool": name, "status": "error",
                  "data": {"code": "TOOL_FAILURE"}, "warnings": []}

    missing = list(state["missing_fields"])
    if result["status"] == "error" and isinstance(result.get("data"), dict):
        missing = result["data"].get("missing", missing)
    elif name == "predict_credit_risk" and result["status"] == "ok":
        missing = []

    code = result["data"].get("code") if isinstance(result.get("data"), dict) else None
    record = _log(state, "tool_call", name, inp, result["status"],
                  json.dumps(result.get("data"), ensure_ascii=False, default=str),
                  code if result["status"] == "error" else None)
    return {
        "tool_results": state["tool_results"] + [result],
        "action_log": state["action_log"] + [record],
        "missing_fields": missing,
    }


def ask_node(state: AgentState):
    question = state["pending_action"]["question"]
    record = _log(state, "ask_user", summary=question)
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

    record = None
    if pa["action"] == "final_answer":
        record = _log(state, "final_answer", status="error" if pa["error"] else "ok",
                      summary=text, error_code=pa["error"])
    log = state["action_log"] + ([record] if record else [])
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
