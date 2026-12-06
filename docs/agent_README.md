# LangGraph agent

The decision-making part of the Credit Risk Assessment Assistant. One LangGraph agent reads the user's
request, chooses which of three tools to call, looks at each result, and stops as soon as the request is
answered or after **five decision cycles**. Its final answer is written from the tool results, not from the
model's memory.

| Tool | Name the agent uses | Backend |
|---|---|---|
| ML | `predict_credit_risk` | XGBoost default-probability model |
| ChromaDB | `search_lending_docs` | semantic search over 8 lending articles |
| Neo4j | `query_lending_graph` | fictional lending-policy graph |

## Flow

The diagram is in `docs/architecture.pdf`.

> **Planning in the code:** the planning step is not a separate LangGraph node. It runs at the start of
> `decision_node` on the first cycle of a run (one extra LLM call with a three-yes/no `Plan` output), is
> stored in `state["plan"]`, and is reused on later cycles. It does not use up an iteration. The LangGraph
> graph itself has four nodes: `decision`, `tools`, `ask`, `finalize`.

## Files

| File | What it does |
|---|---|
| `agent/graph.py` | Nodes, graph wiring, planning, guards, `run_agent`, CLI |
| `agent/state.py` | `AgentState`, the shared state |
| `agent/routing.py` | The two conditional-edge functions and `MAX_ITERATIONS = 5` |
| `agent/prompts.py` | Decision, plan and final-answer prompts; how observations are shown to the LLM |
| `agent/provenance.py` | Check that every ML input value is backed by the user's own words |
| `agent/logging.py` | Structured JSON-lines log with redaction |
| `tools/registry.py` | Descriptions, argument schemas and the common result envelope for the three tools |

## State

`AgentState` (a `TypedDict`) is what every node reads and updates:

| Field | Meaning |
|---|---|
| `run_id` | short id for one call of `run_agent` |
| `messages` | the conversation so far, `{"role", "content"}` (plus `kind`: `question` / `answer`) |
| `iteration_count` | decision cycles used in this run, 1 to 5 |
| `pending_action` | the action the decision node chose (action, tool name, tool input, question, flags) |
| `plan` | tools the request needs, decided once per run |
| `tool_results` | every tool result of this run, in the common envelope |
| `action_log` | the log records written in this run |
| `missing_fields` | ML inputs still needed from the user |
| `final_response` | the text returned to the user |

`messages` and `missing_fields` carry over between turns; `tool_results` belong to one run.

## Nodes

| Node | Type | What it does |
|---|---|---|
| `decision` | LLM | Adds 1 to `iteration_count`, makes the plan on cycle 1, then asks the LLM for one structured `Action`: `tool_call`, `ask_user` or `final_answer` |
| `tools` | tool | Runs the chosen tool, validates arguments, records the result in `tool_results` |
| `ask` | tool-free | Puts the clarification question in `messages` and ends the run so the user can answer |
| `finalize` | LLM | Writes the final answer from the tool results; adds a cap note when the limit was hit |

## Conditional edges (`agent/routing.py`)

- **After `decision`: `route_action`** goes to `tools` for `tool_call`, `ask` for `ask_user`, `finalize` for `final_answer`.
- **After `tools`: `route_after_tool`** goes back to `decision` while `iteration_count < 5`, otherwise to `finalize`.

## Agent behaviour

**Choosing tools.** The decision prompt describes what each tool covers and lists the tools already called.
The LLM must first list `uncovered_parts` (parts of the latest request that still have no result) and may not
finish while any remain. Every later decision sees the earlier tool results (the six most recent, truncated).

**Guards.** A small model sometimes stops too early. Three checks re-ask the LLM, with a hint, **once per
cycle and never past the cap**:
1. it chose `final_answer` but a planned tool has no result yet, or it listed uncovered parts;
2. it chose `final_answer` after one partial result when the request clearly needs more (a "compare / what if"
   needs two ML calls; a graph `list_products` result when conditions, documents or policies were also asked);
3. the user just answered a clarification question but the LLM asked again instead of using the answer.

**Missing information.** `predict_credit_risk` needs all 8 fields. If any is missing the tool returns
`MISSING_FIELDS`, the agent chooses `ask_user` and names the fields, the run ends, and the user's next message
continues the same conversation (`run_agent(text, previous_state)`).

**No invented values.** For every ML value the LLM must send an `evidence` quote copied from the user's own
messages. `agent/provenance.py` removes any value whose quote is missing, not found in the user's words, does not
contain the number, or is shared with another field. Removed fields are reported as rejected, and the agent asks
the user or retries with the right quote. Accepted quotes come back as `inputs_evidence`.

**Stopping.**
- *Early:* as soon as the LLM chooses `final_answer` (and no guard objects), or `ask_user`.
- *At five cycles:* if the fifth decision is a tool call, that tool still runs, then `finalize` receives a note
  to state what was found **and what is still unresolved**. There is never a sixth decision.

**Errors.** Nothing crashes the run; every failure becomes a result the agent can report.

| Code | Cause | Result |
|---|---|---|
| `MISSING_FIELDS` | ML input incomplete | agent asks the user |
| `INVALID_INPUT` | wrong or misspelled tool arguments, or invalid ML values | error result, agent continues |
| `TOOL_FAILURE` | a tool raised an exception | error result, agent continues |
| `SEARCH_FAILED`, `DATABASE_UNAVAILABLE`, `CONFIG_MISSING`, `INVALID_INTENT`, ... | tool-specific errors | error result, agent continues |
| `MALFORMED_ACTION` | LLM output unusable twice in a row | falls back to a final answer |
| `LLM_UNAVAILABLE` | LLM (Ollama) not reachable | falls back to a final answer |

If the final-answer LLM call itself fails, `finalize` returns a plain list of the collected results.

**Grounding.** The final prompt contains the structured tool observations. It marks Neo4j facts as fictional demo
data, and the agent never approves or rejects a loan.

## Tool result envelope

`tools/registry.py` converts each tool's own return shape into one structure before the graph sees it:

```json
{"tool": "name", "status": "ok" | "no_result" | "error", "data": {}, "warnings": []}
```

On errors `data` holds `code` and `message` (and `missing` for ML fields). Each tool is a LangChain
`StructuredTool` with an argument schema, run by the tool node with `tool.invoke(args)`.

## Log

One JSON line per action in `logs/agent_log.jsonl` (override with `AGENT_LOG`):

| Field | Meaning |
|---|---|
| `timestamp`, `run_id`, `iteration` | when, which run, which cycle |
| `selected_action` | `tool_call`, `ask_user` or `final_answer` |
| `tool_name`, `tool_label` | tool used (`ml`, `rag`, `neo4j`) |
| `sanitized_input` | tool input with private values replaced by `[redacted]` |
| `status`, `error_code` | outcome of the step |
| `output_summary` | first 200 characters of the output |
| `tool_output` | the complete tool result (tool calls only) |
| `planned_tools`, `uncovered_parts`, `guard_override` | how the tool choice was made |
| `capped` | on `final_answer`: the five-cycle limit was hit |
| `tools_used`, `tool_mode` | tools used in the run, e.g. `ml+rag+neo4j` |

Redacted keys: `name`, `id`, `email`, `phone`, `password`, `api_key`, `token`, `person_income`, `loan_amnt`.
(In tool *outputs* `name` and `id` are kept, because they name the fictional demo products.) The model's
reasoning is never logged.

## Run it

Needs Ollama running with the model set as `OLLAMA_MODEL` in `.env`, and Neo4j started and seeded for graph questions.

```powershell
python -m agent.graph
```

Type a question at `you>`; `new` starts a fresh conversation, `exit` quits. After each answer it prints
`[cycles: n | tools: ...]`.

```python
from agent.graph import run_agent

res = run_agent("What documents does the personal loan require?")
# res = {response, state, iteration_count, action_log, missing_fields}
res2 = run_agent("my answer", res["state"])      # continue after an ask_user
```

Settings (`.env`): `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX` (default 8192), `OLLAMA_REASONING`.
The LLM runs at temperature 0. Set `AGENT_DEBUG=1` to print each decision.

## Tests

`required_tests/test_agent.py` tests the agent with a scripted fake LLM, so it needs no Ollama or Neo4j:
state, graph structure, each tool selected and run, the next action chosen from earlier results, early stop,
asking for missing information and resuming, invalid input, tool crashes, the planning step, the five-cycle
limit with unresolved findings, grounding, LLM failure, per-iteration logging and redaction.

```powershell
pytest required_tests/test_agent.py -v
```
