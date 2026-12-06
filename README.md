# Credit Risk Assessment Assistant

An educational agentic-AI prototype (Introduction to Data Science 2, Project 4). One LangGraph agent
estimates a credit-risk category with a machine-learning model, retrieves lending guidance from public
documents, queries a lending-policy knowledge graph, and explains how it reached its answer.

> **It is not a lending system.** It never approves or rejects a loan. Predictions are estimates from
> simulated data, graph facts are fictional, and hypothetical changes are not guaranteed outcomes.
> Do not enter real personal or financial information.

**Contents:** [Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) ·
[Installation](#installation-step-by-step) · [Configuration](#configuration) · [Artifacts](#artifacts-saved-vs-recreated) ·
[Run](#run-the-application) · [Sample questions](#sample-questions) · [Tools](#tools) · [Tests and evidence](#tests-release-check-and-evidence) ·
[Troubleshooting](#troubleshooting) · [Limitations](#known-limitations) · [Team](#team-and-ownership)

---

## Overview

| Capability | Tool the agent calls | Backed by |
|---|---|---|
| Estimate default probability and a risk label from 8 applicant fields | `predict_credit_risk` | XGBoost pipeline, `ml/credit_risk_model.joblib` |
| Explain lending concepts with cited passages | `search_lending_docs` | ChromaDB store of 8 public lending PDFs (`rag/`) |
| Look up products, eligibility conditions, documents, policies | `query_lending_graph` | Neo4j graph of fictional demo products (`knowledge_graph/`) |

The agent decides **which tool to call, in which order, and when to stop**, for at most **5 decision
cycles** per request. If an ML field is missing it asks for it and resumes the same conversation state.
Every action is written to a JSON-lines log with sensitive values redacted.

## Architecture

![Agent architecture](docs/architecture.png)

[PDF version](docs/architecture.pdf) · [SVG source](docs/architecture.svg)

How the diagram maps to the code (checked automatically by `tests/test_release.py`, which compares the SVG
with the compiled graph):

| Diagram | Code |
|---|---|
| `decision_node`: plan once, choose `tool_call` / `ask_user` / `final_answer` | `agent/graph.py` `decision_node`, structured `Action` model |
| Conditional routes out of decision | `agent/routing.py` `route_action` |
| `tool_node`: run the chosen tool, verify ML inputs, log | `agent/graph.py` `tool_node`, `agent/provenance.py` |
| Iteration loop back to decision while `iteration < 5`; otherwise finalize | `agent/routing.py` `route_after_tool`, `MAX_ITERATIONS = 5` |
| `ask_node` → END (wait for the user) | `agent/graph.py` `ask_node` |
| `finalize_node` → END (grounded answer) | `agent/graph.py` `finalize_node`, `agent/prompts.py` |
| Tool registry and common envelope | `tools/registry.py` |
| ML / ChromaDB / Neo4j tools | `tools/ml_tool.py`, `tools/rag_tool.py`, `tools/graph_tool.py` |

## Repository layout

```
agent/              LangGraph agent: state, graph, prompts, routing, provenance, logging      M4
tools/              registry.py (envelope) + the three tools the agent calls                  M4, M1-M3
ml/                 notebook, dataset, saved model credit_risk_model.joblib                    M1
rag/                config, ingest, corpus PDFs, source register, chroma_store (built)         M2
knowledge_graph/    Neo4j connection, read-only queries, seed script                           M3
app.py, ui/         web UI: FastAPI server + three.js frontend                                 M5
tests/              agent, routing, graph tool, UI smoke and release tests                     M4-M7
evaluation/         trace runner, report builder, packaged reports                             M6, M7
scripts/            setup, artifact build, release check, diagram render, UI launcher          M7 (start_ui.ps1: M5)
docs/               architecture, demo script, release checklist, module READMEs              all
ask.py              RAG-only command-line demo                                                 M2
```

## Quick start

Prerequisites installed and running: Python 3.10-3.13, Ollama, a Neo4j 5 instance (see below).

```powershell
git clone https://github.com/yassinyasser200/Credit-Risk-Assessment-Assistant.git
cd Credit-Risk-Assessment-Assistant
powershell -ExecutionPolicy Bypass -File scripts\setup_demo.ps1          # Windows
```

```bash
bash scripts/setup_demo.sh                                              # macOS / Linux
```

The bootstrap creates `.venv`, installs pinned dependencies, creates `.env` (then **stops and asks you to
set your Neo4j password**), pulls the Ollama models, builds/loads the ChromaDB store, seeds the graph, runs
the release check and the tests. Re-run it after each manual step; it skips finished work. Add `-Launch`
(`--launch`) to start the UI at the end.

## Installation step by step

The same steps as the bootstrap, by hand. Commands are PowerShell; on macOS/Linux use
`source .venv/bin/activate` and `cp` instead of `copy`.

### 1. Prerequisites

| Software | Version tested | Why | Get it |
|---|---|---|---|
| Python | 3.13.17 (3.10-3.13 supported) | everything | python.org |
| Ollama | 0.40.21 | local LLM + embeddings | ollama.com/download, or `winget install Ollama.Ollama` |
| Neo4j | 5.26 Community / Neo4j Desktop | lending-policy graph | neo4j.com/download |
| Java | 21 (only for Neo4j Community server) | runs Neo4j | `winget install Microsoft.OpenJDK.21` |
| Chrome or Edge | any recent | renders the architecture diagram (optional) | |

Hardware used for the release test: 16 GB RAM laptop with an NVIDIA RTX 5060 GPU. `qwen3:8b` needs about 6 GB of RAM/VRAM; without a GPU it still runs, only slower.

### 2. Python environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` pins every direct dependency to the version that passed the clean-clone test.
`requirements-lock.txt` pins the whole tree (`pip install -r requirements-lock.txt` for an exact copy).
`requirements-notebook.txt` adds the packages needed only to retrain the model.

### 3. Configuration

```powershell
copy .env.example .env
notepad .env          # set NEO4J_PASSWORD; check OLLAMA_MODEL
```

See [Configuration](#configuration) for every variable.

### 4. Ollama models

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

The Ollama desktop app starts the server automatically; otherwise run `ollama serve`.

### 5. Neo4j

**Neo4j Desktop:** create a local DBMS (5.x), set its password to the value in `.env`, click **Start**.
**Community server:** unzip it, then `bin\neo4j.bat console` (Java 21). On first start set the password:
`bin\neo4j-admin.bat dbms set-initial-password <your password>`.
`scripts\start_ui.ps1 -Neo4jHome <folder>` can start a Community server, seed it and open the UI for you.

Then load the demo graph (needed once per Neo4j instance; safe to repeat):

```powershell
python scripts/build_artifacts.py --graph      # Seeded 18 nodes and 24 relationships.
```

### 6. Check the setup

```powershell
python scripts/check_release.py
```

Every line should be `PASS`. A `FAIL` line names the setup problem and the command that fixes it.

## Configuration

All settings live in `.env` (git-ignored). `.env.example` documents every variable the code reads; a test
fails if code starts reading a variable that is not documented there.

| Variable | Required | Default | Used by | Meaning |
|---|---|---|---|---|
| `NEO4J_URI` | yes | `bolt://localhost:7687` | graph tool, seed | Bolt address of your Neo4j instance |
| `NEO4J_USER` | yes | `neo4j` | graph tool, seed | Neo4j user |
| `NEO4J_PASSWORD` | yes | placeholder | graph tool, seed | the password you chose (never commit it) |
| `NEO4J_DATABASE` | no | `neo4j` | graph tool | database name |
| `OLLAMA_MODEL` | yes | `qwen3:8b` | agent, `ask.py` | chat model for decisions and answers |
| `OLLAMA_BASE_URL` | no | `http://localhost:11434` | agent, RAG | Ollama server |
| `OLLAMA_NUM_CTX` | no | `8192` | agent | context window |
| `OLLAMA_REASONING` | no | `false` | agent | thinking mode on/off (`false` is faster) |
| `OLLAMA_EMBED_MODEL` | no | `nomic-embed-text` | RAG | must match the model that built `rag/chroma_store` |
| `AGENT_LOG` | no | `logs/agent_log.jsonl` | agent | action log file |
| `AGENT_DEBUG` | no | unset | agent | `1` prints every decision cycle |
| `UI_HOST`, `UI_PORT` | no | `127.0.0.1`, `8501` | `app.py` | web UI address |
| `ML_MODEL_PATH` | no | `ml/credit_risk_model.joblib` | ML tool | alternative model file |

## Artifacts: saved vs recreated

| Artifact | Size | In Git | Recreate with | Needs |
|---|---|---|---|---|
| `ml/credit_risk_model.joblib` | 0.7 MB | yes | `python scripts/build_artifacts.py --ml` | `pip install -r requirements-notebook.txt` |
| `ml/credit_risk_dataset.csv` (Kaggle, CC0, simulated) | 1.8 MB | yes | download (see `ml/README.md`) | |
| `rag/chroma_store/` (collection `lending_docs`, 140 chunks) | 4.0 MB | yes | `python scripts/build_artifacts.py --chroma --rebuild` | Ollama + `nomic-embed-text` |
| `rag/corpus/` (8 public PDFs, listed in `rag/source_register.csv`) | 5.2 MB | yes | | |
| Neo4j demo graph (18 nodes, 24 relationships, tag `demo_v1`) | | no (lives in Neo4j) | `python scripts/build_artifacts.py --graph` | running Neo4j |
| `ui/static/vendor/` (three.js, GSAP, marked, DOMPurify) | 1.0 MB | yes | | |
| `.venv/` | ~1 GB | no | `pip install -r requirements.txt` | |
| Ollama models (`qwen3:8b` 5.2 GB, `nomic-embed-text` 0.3 GB) | 5.5 GB | no | `ollama pull ...` | Ollama |
| `logs/agent_log.jsonl` | grows | no | written by the agent | |

Retraining was verified to reproduce the saved model (same sample estimate, 0.151); rebuilding the
ChromaDB store produces the same 140 chunks. No file in the repository is larger than 3 MB.

## Run the application

**One launch command** (from the activated `.venv`):

```powershell
python app.py              # web UI at http://127.0.0.1:8501
```

The web UI calls `run_agent()` only. It shows the model estimate, retrieved passages with their sources,
graph facts, limitations and the per-cycle iteration summary in separate sections, renders a form for
missing fields, compares scenarios, draws the policy graph in 3D and exports a session report. Details:
[docs/ui_README.md](docs/ui_README.md).

Other entry points:

```powershell
python -m agent.graph      # command-line chat: type a question at "you>", "new" resets, "exit" quits
python ask.py "What is a good debt-to-income ratio?"     # RAG-only demo
.\scripts\start_ui.ps1 -Neo4jHome "<neo4j folder>"       # Windows: start Ollama + Neo4j server + UI together
```

The first answer after a restart takes 1-2 minutes while Ollama loads the model; later answers take about
5-30 seconds.

## Sample questions

| Question | Expected tools | Shows |
|---|---|---|
| What documents does the demo personal loan require? | Neo4j | graph facts (3 documents) |
| Why does the debt-to-income ratio matter to lenders? | ChromaDB | cited passages |
| Estimate my credit risk: yearly income 45000, employed 3 years, loan amount 12000 at 13.5% interest, 4 years of credit history, I rent, the loan is for education, and I have no previous default on file. | ML | estimate 0.151, low_risk |
| *(same applicant)* … Also, which documents does the demo personal loan require? | ML + Neo4j | several tools in one request |
| Estimate my risk: income 45000, loan 12000, I rent. | ML → ask | clarification, then answer the follow-up in the next message |
| What if the interest rate were 10% instead? *(after an estimate)* | ML twice | hypothetical comparison |
| What policies govern the business loan's conditions? | Neo4j | product → condition → policy path |

Recorded runs of these scenarios are in [evaluation/reports/traces/](evaluation/reports/traces/).

## Tools

Every tool result reaches the agent in one envelope, built by `tools/registry.py`:

```json
{"tool": "query_lending_graph", "status": "ok | no_result | error", "data": {}, "warnings": []}
```

Errors carry `data.code` and `data.message`; missing ML fields also carry `data.missing`.

| Tool | Input | Output (`data`) | Error codes |
|---|---|---|---|
| `predict_credit_risk` | `{"features": {person_income, person_emp_length, loan_amnt, loan_int_rate, cb_person_cred_hist_length, person_home_ownership: RENT/OWN/MORTGAGE/OTHER, loan_intent: EDUCATION/MEDICAL/VENTURE/PERSONAL/DEBTCONSOLIDATION/HOMEIMPROVEMENT, cb_person_default_on_file: Y/N}}` | `risk_label`, `default_probability`, `note` | `MISSING_FIELDS`, `INVALID_INPUT` |
| `search_lending_docs` | `{"query": str, "top_k": int = 4}` | `matches`: text, source, page | `SEARCH_FAILED` |
| `query_lending_graph` | `{"intent": str, "parameters": {...}}`; intents: `list_products`, `list_policies`, `graph_overview`, `concept_relationships`, `product_conditions`, `documents_for_product`, `product_requirements`, `policy_for_condition`, `explain_condition`, `product_policy_path` | `entities`, `relationships`, `facts` | `CONFIG_MISSING`, `DATABASE_UNAVAILABLE`, `INVALID_INTENT` |

The agent also guards its inputs: ML values that do not appear in the user's own text are removed and
asked for (`agent/provenance.py`), and a malformed LLM action ends in a safe answer
(`MALFORMED_ACTION`, `LLM_UNAVAILABLE`).

### Agent contract

```python
from agent.graph import run_agent

res = run_agent("What documents does the demo personal loan require?", conversation_state=None)
# res = {"response", "state", "iteration_count", "action_log", "missing_fields"}
res2 = run_agent("I have been employed 3 years ...", res["state"])   # resume after a question
```

Each action appends one line to `logs/agent_log.jsonl`: `timestamp`, `run_id`, `iteration`,
`selected_action`, `tool_name`, `tool_label`, `sanitized_input` (income and loan amount `[redacted]`),
`status`, `output_summary`, `error_code`, `tool_mode`. No model reasoning is stored. More in
[docs/handoff.md](docs/handoff.md).

## Tests, release check and evidence

| Command | What it does | Needs services |
|---|---|---|
| `pytest -v` | 115 tests: agent loop, routing, orchestration, graph tool, UI smoke, release | no (2 live-Neo4j tests run when `NEO4J_URI` is set) |
| `python scripts/check_release.py` | preflight: Python, pinned packages, `.env`, secrets, artifacts, architecture vs code, Ollama, Neo4j seed | yes (`--offline` skips them) |
| `python evaluation/run_traces.py` | records 7 demo scenarios through `run_agent` | yes |
| `python evaluation/build_report.py` | runs the tests and the release check, writes the report and dashboard | optional |
| `python scripts/render_architecture.py` | regenerates `docs/architecture.png` / `.pdf` from the SVG | Chrome or Edge |

Packaged evidence in [evaluation/reports/](evaluation/reports/):
[test_report.md](evaluation/reports/test_report.md) (exportable report),
`run_summary.html` (one-page dashboard, open in a browser), `pytest_output.txt`, `test_results.xml`
(JUnit), `release_check.json`, and `traces/` (per-cycle traces + a sample action log).

### Setup failure vs tool-level error

- A **setup failure** means the environment is not ready: a package is missing, `.env` is not filled in,
  Ollama or Neo4j is not running, the graph is not seeded. `check_release.py` reports it **before** the demo
  as a `FAIL` line with the fix. The agent should not be started until these are fixed.
- A **tool-level error** happens **during** a run: a tool returns `{"status": "error", "data": {"code": ...}}`
  (for example `DATABASE_UNAVAILABLE` when Neo4j stops mid-demo, or `MISSING_FIELDS`). The agent receives it
  as an observation and turns it into a controlled answer or a clarification question; nothing crashes.
  See `evaluation/reports/traces/failure.json` and `clarification.json`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `check_release.py`: `env_file` / `required_env` FAIL | no `.env` or empty values | `copy .env.example .env`, fill it in |
| `neo4j` FAIL `AuthError` | wrong password in `.env` | use the password of *your* instance |
| `neo4j` FAIL `ServiceUnavailable` | Neo4j not started | start it (Desktop: Start; server: `neo4j console`) |
| `neo4j_seed` FAIL, graph answers empty | graph not loaded in this instance | `python scripts/build_artifacts.py --graph` |
| `ollama` FAIL, UI says LLM unavailable | Ollama not running | start the Ollama app or `ollama serve` |
| `ollama_model:...` FAIL | model not pulled | `ollama pull qwen3:8b`, `ollama pull nomic-embed-text` |
| `model_package_versions` FAIL, model will not load | different scikit-learn/xgboost | `pip install -r requirements.txt` |
| RAG returns nothing / embedding errors | store missing or other embed model | `python scripts/build_artifacts.py --chroma --rebuild` |
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `powershell -ExecutionPolicy Bypass -File ...` or run `.venv\Scripts\python.exe` directly |
| Port 8501 in use | another UI still running | stop it, or set `UI_PORT` in `.env` |
| First answer very slow | model loading into memory | wait 1-2 min; later answers are faster |
| Neo4j Community does not start | Java missing / wrong version | install Java 21, set `JAVA_HOME` |
| `git status` shows `rag/chroma_store/*` modified after a run | ChromaDB rewrites its index files when it is used | do not commit them: `git checkout -- rag/chroma_store` |

## Known limitations

- **Educational only.** Simulated training data (Kaggle, CC0), a fictional policy graph and 8 public
  articles. Results are estimates, never lending decisions.
- **Model scope.** The ML model uses only 8 fields; credit score, savings, age and monthly debts are not
  inputs. `person_age` and `loan_grade` were deliberately excluded.
- **Local LLM variance.** Answers come from a local 8B model at temperature 0; wording can still vary
  between machines and Ollama versions.
- **Multi-tool planning.** A request that needs both graph facts and document passages may be answered from
  the graph only (trace `multi_tool`); ML + graph requests do use both tools (trace `multi_tool_ml_graph`).
  Reported to the agent owner.
- **Retries on an unavailable database.** When Neo4j is down the agent retries the graph tool until the
  5-cycle cap (about 60 s) before answering (trace `failure`). The answer is safe, just slow.
- **Source paths.** The prebuilt ChromaDB store records the PDF paths of the machine that built it;
  the UI shows the file name, title and section. Rebuilding records your own paths.
- **Single user.** UI sessions are kept in memory and reset when the server restarts.

## Team and ownership

| Member | Role | Main folders | Branch |
|---|---|---|---|
| M1 | ML model and tool | `ml/`, `tools/ml_tool.py` | `Ahmad-Alkordy` |
| M2 | RAG / ChromaDB | `rag/`, `tools/rag_tool.py`, `ask.py` | `Mina` |
| M3 | Neo4j knowledge graph | `knowledge_graph/`, `tools/graph_tool.py` | `Yassin` |
| M4 | LangGraph agent and registry | `agent/`, `tools/registry.py` | `Mohamed` |
| M5 | User interface and input validation | `app.py`, `ui/` | `mahmoud-Ui` |
| M6 | Evaluation and testing | `tests/`, `evaluation/` | |
| M7 | Integration, reproducibility and release | `README.md`, `requirements*.txt`, `.env.example`, `scripts/`, `docs/architecture.*`, `docs/demo_script.md`, `evaluation/reports/` | `Malak` |

Release documents: [demo run sheet](docs/demo_script.md) · [release checklist](docs/release_checklist.md) ·
[clean-clone test report](docs/clean_clone_test_report.md) · [integration notes](docs/integration_notes.md).
