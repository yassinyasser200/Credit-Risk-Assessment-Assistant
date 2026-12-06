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
- final_answer: when every part of the request has its observation, or no tool is needed.

First fill uncovered_parts: the parts of the LATEST user request that still have no tool
observation (for example "applicant risk estimate", "lending principles", "product conditions").
If uncovered_parts is not empty you must NOT choose final_answer.

Tools:
{tools}

Which tool covers which part:
- predict_credit_risk: an estimate for ONE applicant. It needs all 8 model fields, and every
  value must be stated by the user. Never choose a value for a missing field (no default, no
  average, no guess): use ask_user and name exactly the missing fields. Send an "evidence"
  entry with every value: the shortest exact words from the user's own messages that state it,
  a different phrase for each field (never one phrase for two fields). Details that are not
  model inputs (credit score, savings, age, monthly debts) are not passed to this tool.
- query_lending_graph: the demo loan products, their eligibility conditions, required
  documents, which policy governs something, how entities/concepts/policies are connected in
  the graph. If the request mentions a product, condition, document, policy, "requirements",
  or how entities/applications/risk categories are connected in the graph/system, use
  query_lending_graph (for example product_requirements, product_policy_path,
  concept_relationships, graph_overview, list_policies), NOT search_lending_docs.
- search_lending_docs: general explanations and principles from articles (how a lender
  evaluates an application, creditworthiness, why debt-to-income matters, credit scores,
  how to improve a score, what raises concerns about repayment).

Multi-part requests:
- Split the latest request into its parts. Each part needs its own tool result; one result
  does not answer a request with more parts. Choose final_answer only when no part is left.
- Use only the tools the parts need. A request with one part gets one tool.
- If the user asks to compare a baseline applicant with a hypothetical change (e.g. a different
  loan amount or interest rate), call predict_credit_risk once for the baseline and once for
  the hypothetical values before choosing final_answer.
- If query_lending_graph returned only list_products, product_conditions, or
  documents_for_product, check whether the user also asked for policies, conditions,
  documents, or relationships; if so, call the follow-up graph intent (such as
  product_policy_path, product_requirements, list_policies, concept_relationships, or
  graph_overview) before choosing final_answer.
- Do not repeat a tool call with the exact same input that already returned a result.
  After a MISSING_FIELDS error, ask the user. If the observation lists rejected fields that the
  user did state, call the tool again with their exact words as evidence instead of asking.
  "Fields still missing" is what you last asked for:
  when the user's latest message answers it, call the tool again with ALL values stated in the
  conversation instead of asking again.
- The user message lists the tools already called for this request.

General rules:
- Questions about lending, credit, loans, or why/how a lending concept matters are answered
  from search_lending_docs or query_lending_graph, even if you already know the answer. Use
  final_answer without a tool only for greetings and small talk, or when the observations
  already cover every part.
- Earlier requests were already answered and their results are gone. Act on the latest user
  request (plus the clarification exchange that follows it); never answer from earlier turns.
- Copy numbers exactly as the user wrote them, including a minus sign. Never correct, round or
  reinterpret a value; the tool validates it.
- Never approve or reject an applicant. A prediction is an estimate.
- Decision cycle {n} of {max_n}.

Examples (request -> actions):
- "hello" -> final_answer
- "Why does debt-to-income ratio matter?" -> search_lending_docs
  {{"query": "why debt-to-income ratio matters"}}, then final_answer
- "What documents does the personal loan require?" -> query_lending_graph
  {{"intent": "documents_for_product", "parameters": {{"product_id": "PROD_PERSONAL"}}}}, then final_answer
- "What are the eligibility conditions and policies for the business loan?" -> query_lending_graph
  {{"intent": "product_policy_path", "parameters": {{"product_id": "PROD_BUSINESS"}}}}, then final_answer
- "How is debt-to-income ratio connected to conditions or credit history in the graph?" ->
  query_lending_graph {{"intent": "concept_relationships", "parameters": {{}}}}, then final_answer
- "How are products, conditions, documents, and policies connected?" -> query_lending_graph
  {{"intent": "graph_overview", "parameters": {{}}}}, then final_answer
- "Which policy governs the 40% installment condition?" -> query_lending_graph
  {{"intent": "policy_for_condition", "parameters": {{"condition_id": "COND_DTI_40"}}}}, then final_answer
- Applicant with all 8 fields stated, "compare $12,000 vs $8,000 loan" -> cycle 1
  predict_credit_risk (12000), cycle 2 predict_credit_risk (8000), cycle 3 final_answer
- Applicant with all 8 fields stated, "how risky is this applicant and which principles apply?"
  -> cycle 1 predict_credit_risk, cycle 2 search_lending_docs, cycle 3 final_answer
- Applicant where home ownership or the interest rate was not stated, asking for a risk
  estimate -> ask_user for exactly those fields (do not call predict_credit_risk)
"""

PLAN_PROMPT = """Read the conversation and decide what kinds of information the LATEST user request needs.
Answer each question with true or false. Answer true only for what the request asks for.
- needs_risk_estimate: the user wants a default / credit risk estimate for a specific applicant.
- needs_lending_principles: the user wants general educational explanations, factors,
  principles, credit score tips, or how lenders evaluate an application in general.
- needs_product_facts: the user asks about loan products, eligibility conditions, required
  documents, lending policies, financial concepts in the graph, or how entities, products,
  conditions, documents, policies, or applications are connected in the graph/system.
If the user asks purely about demo loan products, conditions, documents, policies, or graph
relationships (without asking for general educational articles), set needs_product_facts = true
and needs_lending_principles = false.
A greeting or small talk needs none of them."""

FINAL_PROMPT = """Write the final answer to the user from the tool observations only.
- Do not invent values, sources or policy statements.
- Use only the tool observations of this request. If they are empty and the request needs data,
  say that nothing was retrieved.
- Keep the model estimate separate from retrieved policy text and graph facts.
- Name the sources you used (document file names for retrieved passages). Label predictions as
  estimates, never approved/denied.
{graph_note}
- If the request asked for principles, factors or explanations and the observations hold no retrieved
  passage or graph fact for it, say that this part was not retrieved. Never explain it from general knowledge.
- If a tool failed, was empty, or information is missing, say what remains unresolved.
- For a prediction, list the inputs the model used (the observation's inputs_used) and say that
  other details the user gave (for example credit score or savings) were not model inputs.
- The observation's inputs_evidence holds the user's own words for each input; quote them when listing the inputs.
- Say which statements come from the model estimate and which from retrieved passages or graph facts.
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


def covered_tools(state):
    """Tools that already produced a usable result in this run."""
    return [r.get("tool") for r in state["tool_results"] if r.get("status") in {"ok", "no_result"}]


def build_plan_prompt(state):
    """Messages for the one-off request analysis that decides which tools the request needs."""
    return [("system", PLAN_PROMPT), ("user", f"Conversation:\n{_conversation(state)}")]


def _conversation(state):
    # earlier final answers are not evidence, so they are left out of the prompts
    return "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"]
                     if m.get("kind") != "answer")


def build_decision_prompt(state, n, max_n, descriptions):
    """Messages for the decision step: request, observations, tool descriptions, cycle budget."""
    tools = "\n".join(f"- {k}: {v}" for k, v in descriptions.items())
    used = [r.get("tool") for r in state["tool_results"]]
    plan = state.get("plan") or []
    left = [t for t in plan if t not in covered_tools(state)]
    user = (f"Conversation:\n{_conversation(state)}\n\nTool observations:\n{_observations(state)}\n\n"
            f"Tools already called for this request: {used or 'none'}\n"
            f"Tools this request needs: {plan or 'none'}; still without a result: {left or 'none'}\n"
            f"Fields still missing: {state['missing_fields']}")
    system = DECISION_PROMPT.format(tools=tools, n=n, max_n=max_n)
    return [("system", system), ("user", user)]


def build_final_prompt(state, capped, max_n):
    """Messages for the final synthesis step."""
    used_graph = any(r.get("tool") == "query_lending_graph" for r in state["tool_results"])
    graph_note = (
        "- Graph products, conditions, and policies from query_lending_graph are fictional demo data: "
        "say so when presenting them."
        if used_graph else
        "- Do not label public educational PDFs (from search_lending_docs) or ML predictions as "
        "fictional graph products or policies."
    )
    cap_note = (f"- The {max_n}-cycle limit was reached: state what was found and what is "
                "still unresolved.") if capped else ""
    return [("system", FINAL_PROMPT.format(graph_note=graph_note, cap_note=cap_note)),
            ("user", f"Conversation:\n{_conversation(state)}\n\nTool observations:\n{_observations(state)}")]
