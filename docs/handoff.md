# LangGraph agent: handoff notes

These are the things the rest of the team needs to use my part: how to call the agent, what is in the state, how tools are registered, and what the log looks like.

## Calling the agent

```python
from agent.graph import run_agent

res = run_agent("user text")
# res has: response, state, iteration_count, action_log, missing_fields

# if the agent asked a question, pass the saved state back with the answer
res2 = run_agent("the user's answer", res["state"])
```

From the command line I run `python -m agent.graph` and type `exit` to quit. The CLI keeps the state between questions on its own.

## State

The state is a TypedDict in `agent/state.py` with these fields:

- `run_id`: a short id for one call of `run_agent`
- `messages`: the conversation so far, each message is `{"role", "content"}`
- `iteration_count`: how many decision cycles this run has used, from 1 to 5
- `pending_action`: the action the decision node picked
- `tool_results`: every tool result so far
- `action_log`: the log records written in this run
- `missing_fields`: ML inputs we still need from the user
- `final_response`: the text that goes back to the user

`iteration_count` goes up by one every time the LLM makes a decision. The first decision is cycle 1, and there is never a sixth. The check is `route_after_tool` in `agent/routing.py`: once 5 cycles are used it goes to `finalize` and does not return to the decision node. So if the fifth decision is a tool call, that tool still runs and its result is used in the final answer.

## Tools

Tools are registered in `tools/registry.py`. `TOOL_SOURCES` says where each function lives and `DESCRIPTIONS` is the text the LLM sees about it. Each function becomes a LangChain `StructuredTool` (`make_tool`) with an argument schema (`ARGS_SCHEMAS`), and `tool_node` runs it with `tool.invoke(args)`. A call with wrong or misspelled arguments raises a pydantic `ValidationError`, which the graph turns into an `INVALID_INPUT` result.

**ML inputs and evidence.** The decision LLM must send `evidence` with every ML value: the exact words from the user's own messages that state it. `agent/provenance.py` checks that each quote occurs in the user's messages, that a number is inside its own quote, and that no two fields share a quote. A field that fails is removed and reported in `data.rejected` (field and reason), and the agent either calls the tool again with the right quote or asks the user. The accepted quotes come back as `inputs_evidence` next to `inputs_used`.

The three tools return different shapes, so the registry converts every result to the same one before the graph sees it:

```json
{"tool": "name", "status": "ok", "data": {}, "warnings": []}
```

`status` is `ok`, `no_result` or `error`. When it is an error, `data` has a `code` and a `message`. If ML fields are missing, `data` also has a `missing` list. The codes I use are `MISSING_FIELDS`, `INVALID_INPUT`, `SEARCH_FAILED`, `TOOL_FAILURE` and `TOOL_NOT_IMPLEMENTED`. The Neo4j tool adds its own, like `INVALID_INTENT`, `CONFIG_MISSING` and `DATABASE_UNAVAILABLE`.

To add a fourth tool, put it in `TOOL_SOURCES`, `DESCRIPTIONS` and `ARGS_SCHEMAS`, and also add its name to the `tool_name` list in the `Action` model in `agent/graph.py`. The model can't pick a name that isn't in that list.

## Log

Each action writes one JSON line to `logs/agent_log.jsonl`. The fields are:

- `timestamp` (UTC), `run_id`, `iteration`
- `selected_action`: `tool_call`, `ask_user` or `final_answer`
- `tool_name`: the tool used, or null
- `tool_label` (on `tool_call`): `"ml"`, `"rag"`, or `"neo4j"`
- `tools_used` / `tools_used_labels` / `tool_mode` (on `final_answer` / `ask_user`): tools used in that run (e.g., `tool_mode`: `"none"`, `"ml"`, `"rag"`, `"neo4j"`, or `"ml+rag+neo4j"`)
- `sanitized_input`: the tool input, with private values replaced by `[redacted]`
- `status`: `ok`, `no_result` or `error`
- `output_summary`: the first 200 characters of the output
- `tool_output` (on `tool_call`): the complete result the tool returned, with income, loan amount and credentials replaced by `[redacted]`
- `error_code`: for example `MISSING_FIELDS`, `TOOL_FAILURE`, `MALFORMED_ACTION`, `LLM_UNAVAILABLE`, or null

These keys get redacted: `name`, `id`, `email`, `phone`, `password`, `api_key`, `token`, `person_income` and `loan_amnt`. I don't log any of the model's reasoning, only what it chose to do.

An example line, just to show the format:

```json
{"timestamp": "2026-11-28T18:00:00+00:00", "run_id": "a1b2c3d4", "iteration": 1, "selected_action": "tool_call", "tool_name": "query_lending_graph", "tool_label": "neo4j", "sanitized_input": {"intent": "documents_for_product", "parameters": {"product_id": "PROD_PERSONAL"}}, "status": "ok", "output_summary": "{\"intent\": \"documents_for_product\", ...", "error_code": null}
```

## Traces


**1. ML only.** Ask for a risk estimate and give all 8 fields. It should call `predict_credit_risk` once and then answer.

- **Observed trace (2 cycles, `tool_mode: "ml"`):**
  - Cycle 1: `tool_call` → `predict_credit_risk` (`tool_label: "ml"`, all 8 stated features, `person_income` and `loan_amnt` redacted in log) → `status: "ok"`, `risk_label: "low_risk"`, `default_probability: 0.151`.
  - Cycle 2: `final_answer` → reports the `0.151` (`low_risk`) estimate, lists the 8 `inputs_used`, and labels it an educational estimate from simulated data.

**2. RAG or graph.** Ask "What documents does the personal loan require?". It should call `query_lending_graph` and then answer.

- **Observed trace (2 cycles, `tool_mode: "neo4j"`):**
  - Cycle 1: `tool_call` → `query_lending_graph` (`tool_label: "neo4j"`, `{"intent": "documents_for_product", "parameters": {"product_id": "PROD_PERSONAL"}}`) → `status: "ok"`, returning `DOC_BANK_STATEMENTS`, `DOC_NATIONAL_ID`, `DOC_PAYSLIPS`.
  - Cycle 2: `final_answer` → lists the 3 required documents (6 months bank statements, National ID copy, last 3 payslips) and notes they come from fictional demonstration graph data.

**3. Clarification.** Ask "Estimate my risk, income 45000". It should ask for the missing fields. Then answer, and check that the run continues from the same state.

- **Observed trace (2 turns, continuing with `res["state"]`):**
  - **Turn 1** (`"Estimate my risk: income 45000, loan 12000, I rent."`, 1 cycle): `ask_user` asks for the missing fields (`person_emp_length`, `loan_int_rate`, `cb_person_cred_hist_length`, `loan_intent`, `cb_person_default_on_file`) and appends the question to `state["messages"]`.
  - **Turn 2** (`run_agent("<missing fields>", r1["state"])`, 2 cycles, `tool_mode: "ml"`): Cycle 1 calls `predict_credit_risk` combining the Turn 1 values (`45000`, `12000`, `RENT`) with the Turn 2 values (`3`, `13.5`, `4`, `EDUCATION`, `N`) → `status: "ok"`, `default_probability: 0.151` (`low_risk`); Cycle 2 outputs `final_answer`. Message history carries forward across turns (`tool_results` resets per run).

**4. Error handling.** Stop the Neo4j instance and ask a graph question. The tool should return `DATABASE_UNAVAILABLE`, and the answer should say what could not be found.

- **Observed trace (from `logs/agent_log.jsonl`, `run_id: dd1e5316`):**
  - Cycle 1: `tool_call` → `query_lending_graph` (`{"intent": "documents_for_product", "parameters": {"product_id": "PROD_PERSONAL"}}`) → `status: "error"`, `error_code: "DATABASE_UNAVAILABLE"`, message: `"Cannot reach Neo4j. Is it running, and are the credentials right?"`.
  - Cycle 2: Controlled fallback without crashing — informs the user that the loan-product graph database is currently unavailable (so the demo product documents could not be retrieved) and offers to search public lending documentation instead if desired.