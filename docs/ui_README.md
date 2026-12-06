# User interface and input validation (Member 5)

A web UI for the Credit Risk Assessment Assistant. It collects valid input, calls the LangGraph
agent, and shows grounded results. The model estimate, retrieved policy passages, graph facts and
limitations each have their own section. The background and the policy-graph view use three.js.

> Educational prototype. The UI says on the landing screen, in the chat and on every reply that the
> assistant **is not a lender and does not approve or reject loans**.

## Files I own

| File | Purpose |
|---|---|
| `app.py` | FastAPI server and entry point (`python app.py`). It is a thin layer over `run_agent`. |
| `ui/agent_client.py` | The only place the UI calls the agent (`run_agent(user_text, conversation_state)`). |
| `ui/session_state.py` | Keeps each browser session's agent state, so a clarification turn resumes the same conversation. |
| `ui/input_forms.py` | Field schema, UI-level validation (empty input, numbers, known choices) and plain-language message composition. |
| `ui/components.py` | Turns one agent result into the display contract (separate sections, iteration summary, safe error messages, session report). |
| `ui/health.py` | Service status pings (Ollama, Chroma store, Neo4j, model file). These never answer questions. |
| `ui/insights.py` | Read-only project overview: dataset statistics, model card, corpus register, graph schema. |
| `ui/static/` | Frontend: `index.html`, `css/app.css`, `js/main.js`, `js/scene.js` (three.js scene), `js/graph3d.js` (3D graph), `js/charts.js`, and `vendor/` (three.js 0.170, GSAP 3.12, marked, DOMPurify, copied locally so the UI works offline). |
| `tests/test_ui_smoke.py` | 16 automated smoke tests (success and failure paths). They use a fake agent. |
| `docs/ui_test_script.md` | Manual test script and demo script. |

## How the UI calls the LangGraph workflow (handoff to M4)

The browser never talks to the agent or the tools directly. It posts to `app.py`, which calls the
agent through `ui/agent_client.py`:

```python
from agent.graph import run_agent
result = run_agent(user_text, conversation_state)    # conversation_state = previous result["state"] or None
# result = {response, state, iteration_count, action_log, missing_fields}
```

The UI keeps `result["state"]` per session in `ui/session_state.py` and passes it back unchanged on
the next turn. It reads:

| Shown as | Read from |
|---|---|
| Reply text | `result["response"]` |
| Needs-information form | `result["missing_fields"]` (only when the last action is `ask_user`) |
| Model estimate | `state["tool_results"]` where `tool == "predict_credit_risk"` (`data.risk_label`, `data.default_probability`, `data.note`, `inputs_used`, `inputs_evidence`) |
| Policy passages | `tool == "search_lending_docs"` → `data.query`, `data.matches[].text / source / page` |
| Graph facts | `tool == "query_lending_graph"` → `data.intent`, `data.parameters`, `data.facts`, `data.entities`, `data.relationships`, `warnings` |
| Tool errors | `status == "error"` → `data.code`, `data.missing`, `data.unverified` |
| Iteration summary | `result["action_log"][]` → `iteration`, `selected_action`, `tool_name`, `status`, `error_code` |

`tests/test_ui_smoke.py::test_ui_never_imports_tools_directly` fails if `app.py` or `ui/` ever imports
`tools.*`.

### HTTP API (browser → `app.py`)

| Method & path | Body | Notes |
|---|---|---|
| `POST /api/session` | `{session_id?}` | Creates or resumes a UI session. |
| `POST /api/chat` | `{session_id, message}` | Free-text turn. Returns `422` for empty or too-long input, and the agent is not called. |
| `POST /api/chat/fields` | `{session_id, values, fields?}` | Clarification turn. Every requested field is required, nothing is filled in by the UI, and the agent gets the same saved state. |
| `POST /api/chat/applicant` | `{session_id, values, question?}` | The full 8-field applicant form, sent to the agent as a sentence. |
| `POST /api/scenario` | `{session_id, baseline, changes}` | Stretch goal: two agent runs side by side, with the baseline input, the changed fields and the exact messages kept for auditing. |
| `GET /api/session/{id}/report?format=md\|json` | | Stretch goal: exportable session report. |
| `GET /api/health`, `/api/config`, `/api/insights` | | Status, form schema and project overview. |

Each chat response is the display contract from `ui/components.build_view`:
`{ok, kind: answer|question|error, response, sent_message, missing_fields, missing_field_schema,
prediction[], rag_evidence[], graph_facts[], tool_errors[], limitations[], iteration_summary[],
cycles, tool_mode, run_id, service_alerts[], disclaimer, session}`.

### Form values are sent as the user's own words

The agent's provenance check (`agent/provenance.py`) only accepts a value when the model sends the
user's own words for it as evidence and those words occur in the user's messages. The forms therefore send sentences such as *"I have been employed for 3 years. The loan
interest rate is 13.5%. I have no previous default on file."*. Each field gets its own
sentence, so it can serve as that field's evidence quote; a test checks that every composed
message passes `verify_ml_features` when each sentence is used as the quote.

## Installation and launch (handoff to M7)

Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then fill in the values below
```

### Environment variables

| Variable | Example | Used by |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:8b` | Agent LLM (required) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Agent LLM and embeddings |
| `OLLAMA_NUM_CTX` | `8192` | Agent LLM context size |
| `OLLAMA_REASONING` | `false` | Turns off thinking mode for models that have one |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | ChromaDB query embeddings (must match the built store) |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | `bolt://localhost:7687` / `neo4j` / … / `neo4j` | Graph tool |
| `AGENT_LOG` | `logs/agent_log.jsonl` | Agent action log |
| `UI_HOST` / `UI_PORT` (optional) | `127.0.0.1` / `8501` | Web UI address |

### Services

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
# Neo4j: start your instance (Neo4j Desktop, or the Community server: bin\neo4j.bat console)
python -m knowledge_graph.seed_graph       # once: "Seeded 18 nodes and 24 relationships."
```

Or start everything with one script. It starts Ollama and Neo4j if they are not running, seeds the
graph, then opens the UI:

```powershell
.\scripts\start_ui.ps1 -Neo4jHome "D:\path\to\neo4j-community-5.26.16"
```

### Run the UI

```powershell
python app.py
```

Then open **http://127.0.0.1:8501**. The API docs are at `/api/docs`.

### Tests

```powershell
pytest tests/test_ui_smoke.py -v     # UI only, no services needed
pytest -v                            # the whole team suite
```

## What happens when a service is down

| Situation | What the user sees |
|---|---|
| Ollama down or model not pulled | The header light turns red. The reply is marked *Recoverable error* with an *Ollama unavailable* alert. The agent's fallback text lists whatever the tools collected. |
| Neo4j down | The graph tool returns `DATABASE_UNAVAILABLE`. The inspector shows a *Neo4j graph unavailable* alert, and the answer says what could not be retrieved. |
| ChromaDB or embeddings fail | `SEARCH_FAILED` is shown as a *ChromaDB search unavailable* alert. |
| The agent raises or cannot import | `AGENT_ERROR` or `AGENT_UNAVAILABLE` is shown with a *Check services* button. The saved conversation state is unchanged, so the user can retry. |
| UI server stopped | A *server unreachable* message with a **Retry** button. |

Raw exception text is never shown, only fixed messages from `ui/components.ERROR_MESSAGES`.

## Discussion answers

- **How does the UI call LangGraph?** `app.py` → `ui/agent_client.call_agent` → `agent.graph.run_agent(text, saved_state)`, in a worker thread. It never imports the tools.
- **How is state kept during a clarification?** `ui/session_state.SessionStore` keeps the exact `result["state"]` for each session and passes a deep copy back on the next call. The clarification form posts to `/api/chat/fields`, which uses the same session. A failed call does not overwrite the saved state.
- **How do we stop users thinking a loan was approved?** There is an acknowledgement gate on the landing screen, a demo notice in the chat and a disclaimer on every reply. The estimate is labelled *"Model estimate · not a decision"* and worded as *"Lower/Higher estimated risk"*. The gauge uses the neutral ML colour, not green or red. The footer repeats the notice.
- **How are passages and graph facts kept apart from the prediction?** They are separate, colour-coded sections (violet ML, cyan ChromaDB, green Neo4j, amber limitations), each labelled with its tool name. Sources and pages are the Chroma metadata as returned.
- **What if Neo4j or the LLM is unavailable?** See the table above: the user gets a recoverable alert, the page does not go blank, and the conversation is kept.
