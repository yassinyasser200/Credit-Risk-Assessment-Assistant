# Credit Risk Assessment Assistant (merged project)

Educational prototype. It estimates a credit-risk category, retrieves lending guidance and explores a
fictional lending-policy graph. It never approves or rejects a loan.

One LangGraph agent (`agent/`) decides which of three tools to call, with a hard limit of five decision cycles:

| Tool | Folder | What it does |
|---|---|---|
| `predict_credit_risk` | `tools/ml_tool.py`, `ml/` | XGBoost default-probability estimate (8 applicant fields) |
| `search_lending_docs` | `tools/rag_tool.py`, `rag/` | ChromaDB semantic search over 8 public lending PDFs |
| `query_lending_graph` | `tools/graph_tool.py`, `knowledge_graph/` | Neo4j facts: products, conditions, documents, policies |

## Architecture

```mermaid
flowchart TD
    U([User Question]) --> D["Decision Node - LLM<br/>cycle 1: plan = which tools the request needs<br/>every cycle: choose the next action<br/>guard: re-decide if a planned tool is uncovered"]
    D --> R{route_action}
    R -- tool_call --> T["Tool Node<br/>ML inputs: evidence check<br/>then tool.invoke - LangChain tools"]
    R -- ask_user --> A[Ask Node] --> E1([END: wait for user])
    R -- final_answer --> F["Finalize Node - LLM<br/>grounded answer from tool results"]
    T --- ML["predict_credit_risk - ML"]
    T --- RAG["search_lending_docs - ChromaDB"]
    T --- KG["query_lending_graph - Neo4j"]
    T --> C{"iteration < 5?"}
    C -- yes --> D
    C -- no --> F
    F --> E2([END])
```

## Layout

```
agent/            LangGraph agent: state, graph, prompts, routing, logging   <- Member 4
tools/registry.py  tool registry: descriptions + result envelopes (also Member 4)
tools/            the three tools the agent calls
ml/               notebook, dataset, saved model (credit_risk_model.joblib)
rag/              config, ingest, corpus PDFs, chroma_store (already built)
knowledge_graph/  Neo4j connection, queries, seed script
tests/            test_agent_loop.py, test_agent_orchestration.py, test_agent_routing.py, test_graph_tool.py
docs/             teammates' READMEs and Neo4j screenshots
ask.py            RAG-only demo (from the RAG role)
app.py            web UI server (FastAPI)                                    <- Member 5
ui/               UI: agent client, session state, input forms, components, static three.js frontend
scripts/          start_ui.ps1: start Ollama + Neo4j, seed the graph, open the UI
```

## Setup (Windows PowerShell; use `source .venv/bin/activate` on macOS/Linux)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then edit .env: set Neo4j + Ollama settings (OLLAMA_MODEL, etc.)
```

**Ollama** (LLM and embeddings): install Ollama, then pull the LLM configured as `OLLAMA_MODEL` in `.env` and the embedding model (`OLLAMA_EMBED_MODEL`):

```powershell
ollama pull <your-OLLAMA_MODEL>
ollama pull nomic-embed-text
```

**Neo4j**: in Neo4j Desktop create an instance, set a password, click Start, then load the demo graph:

```powershell
python -m knowledge_graph.seed_graph      # prints: Seeded 18 nodes and 24 relationships.
```

**RAG**: the vector store is already built in `rag/chroma_store`. To rebuild it: `python -m rag.ingest`.

## Run

### Web UI (recommended)

```powershell
python app.py              # open http://127.0.0.1:8501
```

Or start Ollama, Neo4j and the UI together: `.\scripts\start_ui.ps1 -Neo4jHome "<path to neo4j-community>"`.
The UI calls `run_agent` only. It shows the model estimate, retrieved passages, graph facts, limitations and
the iteration summary in separate sections. It renders a form for missing fields, has a scenario comparison
view, a 3D policy-graph view (three.js) and session export. See [docs/ui_README.md](docs/ui_README.md) and
[docs/ui_test_script.md](docs/ui_test_script.md).

### CLI

```powershell
python -m agent.graph
```

Type a question at `you>`; `exit` quits. The agent prints `[cycles: n]` after every answer and writes one
JSON line per action to `logs/agent_log.jsonl`.

Example questions:
- `What documents does the personal loan require?` (graph)
- `Why does debt-to-income ratio matter?` (RAG)
- `Estimate risk: income 45000, 3 years employed, loan 12000 at 13.5%, 4 years credit history, rent, education loan, no previous default.` (ML)

If an ML field is missing, the agent asks for it; your next message resumes the same conversation.

## Tests

```powershell
pytest -v
```

`tests/test_ui_smoke.py` covers the web UI (success and failure paths). All tests use a fake LLM, so they need neither Ollama nor Neo4j. `test_live_neo4j` runs only when `NEO4J_URI` is set.

## Agent contract

```python
from agent.graph import run_agent
res = run_agent("user text", conversation_state=None)
# res = {response, state, iteration_count, action_log, missing_fields}
res2 = run_agent("answer", res["state"])      # resume after ask_user
```

Every tool result reaches the agent as `{"tool", "status": "ok"|"no_result"|"error", "data", "warnings"}`.
Errors carry `data.code` (for example `MISSING_FIELDS`, `DATABASE_UNAVAILABLE`, `SEARCH_FAILED`, `TOOL_FAILURE`).
`tools/registry.py` translates each teammate's native return shape into this envelope and exposes
each function as a LangChain `StructuredTool` that the tool node runs with `tool.invoke(args)`.

## Limitations

Simulated training data, fictional graph data and public educational articles. Results are estimates, not
lending decisions. Do not enter real personal or financial information.
