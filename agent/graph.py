import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from agent.state import AgentState
from agent.tools_registry import DESCRIPTIONS, load_tools

MAX_ITERATIONS = 5
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
MAX_OBS_CHARS = 1500
LOG_PATH = os.getenv("AGENT_LOG", "logs/agent_log.jsonl")
SENSITIVE_KEYS = {"name", "id", "email", "phone", "password", "api_key", "token"}

TOOLS = load_tools()
llm_kwargs = {"model": MODEL, "base_url": BASE_URL, "temperature": 0, "num_ctx": NUM_CTX}
if MODEL.startswith("qwen3"):
    llm_kwargs["reasoning"] = False
llm = ChatOllama(**llm_kwargs)


class Action(BaseModel):
    action: Literal["tool_call", "ask_user", "final_answer"]
    tool_name: Optional[str] = None
    tool_input: dict = Field(default_factory=dict)
    question: Optional[str] = None


decider = llm.with_structured_output(Action)

DECISION_PROMPT = """You are the decision step of a credit risk assistant (educational prototype).
Choose exactly ONE next action:
- tool_call: set tool_name and tool_input.
- ask_user: set question, when required information is missing. Never guess values.
- final_answer: when the observations already answer the request, or no tool is needed.

Tools:
{tools}

Rules:
- Use only the tools the request needs. Stop as soon as the evidence is enough.
- Do not repeat a tool call that already returned a result.
- Never approve or reject an applicant. A prediction is an estimate.
- Decision cycle {n} of {max_n}.
"""

FINAL_PROMPT = """Write the final answer to the user from the tool observations only.
- Do not invent values, sources or policy statements.
- Keep the model estimate separate from retrieved policy text and graph facts.
- Name the sources you used. Label predictions as estimates, never approved/denied.
- If a tool failed, was empty, or information is missing, say what remains unresolved.
{cap_note}"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: "[redacted]" if k.lower() in SENSITIVE_KEYS else _sanitize(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(value) for value in obj]
    return obj


def _log(state, action, tool_name=None, tool_input=None, status="ok",
         summary="", error_code=None):
    record = {
        "timestamp": _now(),
        "run_id": state["run_id"],
        "iteration": state["iteration_count"],
        "selected_action": action,
        "tool_name": tool_name,
        "sanitized_input": _sanitize(tool_input or {}),
        "status": status,
        "output_summary": summary[:200],
        "error_code": error_code,
    }
    try:
        os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        record["logging_error"] = "LOG_WRITE_FAILED"
    return record


def _observations(state):
    items = []
    for r in state["tool_results"]:
        text = json.dumps(r, ensure_ascii=False, default=str)
        items.append(text if len(text) <= MAX_OBS_CHARS else text[:MAX_OBS_CHARS] + "...[truncated]")
    return "[" + ",\n".join(items) + "]"


def _build_prompt(state, n):
    tools = "\n".join(f"- {k}: {v}" for k, v in DESCRIPTIONS.items())
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"])
    obs = _observations(state)
    user = (f"Conversation:\n{convo}\n\nTool observations:\n{obs}\n\n"
            f"Fields still missing: {state['missing_fields']}")
    system = DECISION_PROMPT.format(tools=tools, n=n, max_n=MAX_ITERATIONS)
    return [("system", system), ("user", user)]


def _valid(action):
    if action is None:
        return False
    if action.action == "tool_call":
        return action.tool_name in TOOLS and isinstance(action.tool_input, dict)
    if action.action == "ask_user":
        return bool(action.question)
    return True


def _decide(state, n):
    prompt = _build_prompt(state, n)
    error = "MALFORMED_ACTION"
    for _ in range(2):
        try:
            action = decider.invoke(prompt)
        except Exception:
            error = "LLM_UNAVAILABLE"
            continue
        if _valid(action):
            return action, None
        error = "MALFORMED_ACTION"
    return Action(action="final_answer"), error


def _tool_signature(name, tool_input):
    payload = json.dumps([name, tool_input], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tool_error(name, code, message):
    return {
        "tool": name,
        "status": "error",
        "data": {"code": code, "message": message},
        "warnings": [],
    }


def _normalize_tool_result(name, result):
    if not isinstance(result, dict):
        return _tool_error(name, "INVALID_TOOL_RESULT", "Tool returned a non-object result.")
    if result.get("status") not in {"ok", "no_result", "error"}:
        return _tool_error(name, "INVALID_TOOL_RESULT", "Tool returned an unsupported status.")
    if not isinstance(result.get("data"), dict):
        return _tool_error(name, "INVALID_TOOL_RESULT", "Tool result data must be an object.")
    warnings = result.get("warnings", [])
    if not isinstance(warnings, list):
        return _tool_error(name, "INVALID_TOOL_RESULT", "Tool result warnings must be a list.")
    return {
        "tool": name,
        "status": result["status"],
        "data": result["data"],
        "warnings": warnings,
    }


def decision_node(state: AgentState):
    n = state["iteration_count"] + 1
    action, error = _decide(state, n)
    if action.action == "tool_call":
        signature = _tool_signature(action.tool_name, action.tool_input)
        if signature in state.get("tool_call_signatures", []):
            action = Action(action="final_answer")
            error = "DUPLICATE_TOOL_CALL"
    pending = action.model_dump()
    pending["error"] = error
    return {"iteration_count": n, "pending_action": pending}


def route_action(state: AgentState):
    return {"tool_call": "tools", "ask_user": "ask",
            "final_answer": "finalize"}[state["pending_action"]["action"]]


def tool_node(state: AgentState):
    pa = state["pending_action"]
    name, inp = pa["tool_name"], pa["tool_input"]
    if name not in TOOLS:
        result = _tool_error(name, "UNKNOWN_TOOL", "The requested tool is not registered.")
    elif not isinstance(inp, dict):
        result = _tool_error(name, "INVALID_INPUT", "Tool input must be an object.")
    else:
        try:
            result = _normalize_tool_result(name, TOOLS[name](**inp))
        except TypeError:
            result = _tool_error(name, "INVALID_INPUT", "Tool input did not match its callable interface.")
        except Exception:
            result = _tool_error(name, "TOOL_FAILURE", "The tool failed while processing the request.")

    missing = list(state["missing_fields"])
    if result["status"] == "error":
        reported_missing = result["data"].get("missing")
        if isinstance(reported_missing, list):
            missing = reported_missing
    elif name == "predict_credit_risk" and result["status"] == "ok":
        missing = []

    code = result["data"].get("code")
    record = _log(state, "tool_call", name, inp, result["status"],
                  json.dumps(_sanitize(result["data"]), ensure_ascii=False, default=str),
                  code if result["status"] == "error" else None)
    signatures = list(state.get("tool_call_signatures", []))
    if isinstance(inp, dict):
        signatures.append(_tool_signature(name, inp))
    return {
        "tool_results": state["tool_results"] + [result],
        "tool_call_signatures": signatures,
        "action_log": state["action_log"] + [record],
        "missing_fields": missing,
    }


def route_after_tool(state: AgentState):
    return "finalize" if state["iteration_count"] >= MAX_ITERATIONS else "decision"


def ask_node(state: AgentState):
    question = state["pending_action"]["question"]
    record = _log(state, "ask_user", summary=question)
    return {
        "final_response": question,
        "messages": state["messages"] + [{"role": "assistant", "content": question}],
        "action_log": state["action_log"] + [record],
        "awaiting_user": True,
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
    cap_note = ("- The 5-cycle limit was reached: state what was found and what is "
                "still unresolved.") if capped else ""
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"])
    obs = _observations(state)
    prompt = [("system", FINAL_PROMPT.format(cap_note=cap_note)),
              ("user", f"Conversation:\n{convo}\n\nTool observations:\n{obs}")]
    try:
        text = llm.invoke(prompt).content
    except Exception:
        text = _fallback_text(state)

    record = None
    if pa["action"] == "final_answer" or capped:
        error_code = pa.get("error") or ("ITERATION_LIMIT" if capped else None)
        record = _log(state, "final_answer", status="error" if error_code else "ok",
                      summary=text, error_code=error_code)
    log = state["action_log"] + ([record] if record else [])
    return {
        "final_response": text,
        "messages": state["messages"] + [{"role": "assistant", "content": text}],
        "action_log": log,
        "awaiting_user": False,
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
    prev = conversation_state or {"messages": [], "tool_results": [], "missing_fields": []}
    continuing = bool(prev.get("awaiting_user"))
    state = {
        "run_id": uuid.uuid4().hex[:8],
        "messages": prev.get("messages", []) + [{"role": "user", "content": user_text}],
        "iteration_count": 0,
        "pending_action": None,
        "tool_results": prev.get("tool_results", []) if continuing else [],
        "tool_call_signatures": prev.get("tool_call_signatures", []) if continuing else [],
        "action_log": [],
        "missing_fields": prev.get("missing_fields", []) if continuing else [],
        "final_response": None,
        "awaiting_user": False,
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
        res = run_agent(text, st)
        st = res["state"]
        print(res["response"], f"\n[cycles: {res['iteration_count']}]")
