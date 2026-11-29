"""Prompt templates and prompt/observation builders for the agent."""

import json
import os

MAX_OBS_CHARS = 3000   # per observation sent to the LLM
MAX_OBS_ITEMS = 6      # most recent observations shown to the LLM (state keeps all)
MAX_MATCH_CHARS = 600  # per retrieved RAG passage

DECISION_PROMPT = """You are the decision step of a credit risk assistant (educational prototype).
Choose exactly ONE next action:
- tool_call: set tool_name and tool_input.
- ask_user: set question, when required information is missing. Never guess values.
- final_answer: when the observations already answer the request, or no tool is needed.

Tools:
{tools}

Rules:
- Use only the tools the request needs. Stop as soon as the evidence is enough.
- Do not repeat a tool call with the same input that already returned a result.
  After a MISSING_FIELDS error, ask the user; once they answer, call the tool again.
- Use query_lending_graph for products, conditions, documents and policies; use
  search_lending_docs for general explanations; use predict_credit_risk only for an applicant estimate.
- Questions about lending, credit, loans, or why/how a lending concept matters are answered from
  search_lending_docs or query_lending_graph, even if you already know the answer. Use
  final_answer without a tool only for greetings and small talk, or when the observations
  already answer the request.
- Earlier requests were already answered and their results are gone. Act on the latest user
  request (plus the clarification exchange that follows it). If it needs a prediction, a document
  or a policy fact, call the tool again; never answer from earlier turns.
- Copy numbers exactly as the user wrote them, including a minus sign. Never correct, round or
  reinterpret a value; the tool validates it.
- Never approve or reject an applicant. A prediction is an estimate.
- Decision cycle {n} of {max_n}.

Examples (request -> action):
- "hello" -> final_answer
- "Why does debt-to-income ratio matter?" -> tool_call search_lending_docs,
  tool_input {{"query": "why debt-to-income ratio matters"}}
- "What documents does the personal loan require?" -> tool_call query_lending_graph,
  tool_input {{"intent": "documents_for_product", "parameters": {{"product_id": "PROD_PERSONAL"}}}}
"""

FINAL_PROMPT = """Write the final answer to the user from the tool observations only.
- Do not invent values, sources or policy statements.
- Use only the tool observations of this request. If they are empty and the request needs data,
  say that nothing was retrieved.
- Keep the model estimate separate from retrieved policy text and graph facts.
- Name the sources you used (document file names for retrieved passages). Label predictions as
  estimates, never approved/denied.
- Graph products, conditions and policies are fictional demo data: say so when you use them.
- If a tool failed, was empty, or information is missing, say what remains unresolved.
- When two predictions are compared, label the changed one as hypothetical and say it does not
  guarantee any outcome.
{cap_note}"""


def _source_name(source):
    return os.path.basename(str(source or "").replace("\\", "/")) or None


def _compact(result):
    """Shrink bulky tool output so it fits the LLM context without cutting it mid-JSON."""
    if not isinstance(result, dict) or not isinstance(result.get("data"), dict):
        return result
    data = result["data"]
    if result.get("tool") == "search_lending_docs" and isinstance(data.get("matches"), list):
        matches = [{"source": _source_name(m.get("source")), "page": m.get("page"),
                    "text": (m.get("text") or "")[:MAX_MATCH_CHARS]}
                   for m in data["matches"] if isinstance(m, dict)]
        return {**result, "data": {**data, "matches": matches}}
    if result.get("tool") == "query_lending_graph" and isinstance(data.get("entities"), list):
        slim = {k: data[k] for k in ("intent", "parameters", "facts") if k in data}
        slim["entities"] = [
            f"{e.get('id')}: {e.get('name')} - {e.get('description', '')}".rstrip(" -")
            for e in data["entities"] if isinstance(e, dict)]
        return {**result, "data": slim}
    return result


def _observations(state):
    items = []
    for r in state["tool_results"][-MAX_OBS_ITEMS:]:
        text = json.dumps(_compact(r), ensure_ascii=False, default=str)
        items.append(text if len(text) <= MAX_OBS_CHARS else text[:MAX_OBS_CHARS] + "...[truncated]")
    return "[" + ",\n".join(items) + "]"


def _conversation(state):
    # earlier final answers are not evidence, so they are left out of the prompts
    return "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"]
                     if m.get("kind") != "answer")


def build_decision_prompt(state, n, max_n, descriptions):
    """Messages for the decision step: request, observations, tool descriptions, cycle budget."""
    tools = "\n".join(f"- {k}: {v}" for k, v in descriptions.items())
    user = (f"Conversation:\n{_conversation(state)}\n\nTool observations:\n{_observations(state)}\n\n"
            f"Fields still missing: {state['missing_fields']}")
    system = DECISION_PROMPT.format(tools=tools, n=n, max_n=max_n)
    return [("system", system), ("user", user)]


def build_final_prompt(state, capped, max_n):
    """Messages for the final synthesis step."""
    cap_note = (f"- The {max_n}-cycle limit was reached: state what was found and what is "
                "still unresolved.") if capped else ""
    return [("system", FINAL_PROMPT.format(cap_note=cap_note)),
            ("user", f"Conversation:\n{_conversation(state)}\n\nTool observations:\n{_observations(state)}")]
