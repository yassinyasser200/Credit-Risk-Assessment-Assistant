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

Tools are registered in `tools/registry.py`. `TOOL_SOURCES` says where each function lives and `DESCRIPTIONS` is the text the LLM sees about it.

The three tools return different shapes, so the registry converts every result to the same one before the graph sees it:

```json
{"tool": "name", "status": "ok", "data": {}, "warnings": []}
```

`status` is `ok`, `no_result` or `error`. When it is an error, `data` has a `code` and a `message`. If ML fields are missing, `data` also has a `missing` list. The codes I use are `MISSING_FIELDS`, `INVALID_INPUT`, `SEARCH_FAILED`, `TOOL_FAILURE` and `TOOL_NOT_IMPLEMENTED`. The Neo4j tool adds its own, like `INVALID_INTENT`, `CONFIG_MISSING` and `DATABASE_UNAVAILABLE`.

To add a fourth tool, put it in `TOOL_SOURCES` and `DESCRIPTIONS`, and also add its name to the `tool_name` list in the `Action` model in `agent/graph.py`. The model can't pick a name that isn't in that list.

## Log

Each action writes one JSON line to `logs/agent_log.jsonl`. The fields are:

- `timestamp` (UTC), `run_id`, `iteration`
- `selected_action`: `tool_call`, `ask_user` or `final_answer`
- `tool_name`: the tool used, or null
- `sanitized_input`: the tool input, with private values replaced by `[redacted]`
- `status`: `ok`, `no_result` or `error`
- `output_summary`: the first 200 characters of the output
- `error_code`: for example `MISSING_FIELDS`, `TOOL_FAILURE`, `MALFORMED_ACTION`, `LLM_UNAVAILABLE`, or null

These keys get redacted: `name`, `id`, `email`, `phone`, `password`, `api_key`, `token`, `person_income` and `loan_amnt`. I don't log any of the model's reasoning, only what it chose to do.

An example line, just to show the format:

```json
{"timestamp": "2026-11-28T18:00:00+00:00", "run_id": "a1b2c3d4", "iteration": 1, "selected_action": "tool_call", "tool_name": "query_lending_graph", "sanitized_input": {"intent": "documents_for_product", "parameters": {"product_id": "PROD_PERSONAL"}}, "status": "ok", "output_summary": "{\"intent\": \"documents_for_product\", ...", "error_code": null}
```

## Traces


**1. ML only.** Ask for a risk estimate and give all 8 fields. It should call `predict_credit_risk` once and then answer.

...

**2. RAG or graph.** Ask "What documents does the personal loan require?". It should call `query_lending_graph` and then answer.

...

**3. Clarification.** Ask "Estimate my risk, income 45000". It should ask for the missing fields. Then answer, and check that the run continues from the same state.

...

**4. Error handling.** Stop the Neo4j instance and ask a graph question. The tool should return `DATABASE_UNAVAILABLE`, and the answer should say what could not be found.

...