# Final demo run sheet

Credit Risk Assessment Assistant · Project 4 · team of 7 · target length **15 minutes + questions**.
Owner of this sheet: M7 (integration and release). Every member has a speaking section and must be able to
open their module, point to the code, run a small example and explain the returned structure.

> Say it once at the start and keep to it: this is an **educational prototype**. It does not approve or
> reject loans; predictions are estimates from simulated data; graph facts are fictional.

## Before the session (T-30 min, M7 with M5)

| Check | Command / action | Expected |
|---|---|---|
| Services up | start Ollama; start Neo4j (Desktop: Start, or `scripts\start_ui.ps1 -Neo4jHome <folder>`) | |
| Preflight | `python scripts/check_release.py` | `READY`, 18 PASS |
| Tests | `pytest -q` | `115 passed` |
| Warm the model | ask one question in the UI and wait for the answer | first answer 1-2 min, later 5-30 s |
| Browser tabs | UI `http://127.0.0.1:8501`, `docs/architecture.png`, `evaluation/reports/run_summary.html`, Neo4j Browser `http://localhost:7474` | |
| Terminal | repository folder, `.venv` active, font size large | |
| Backup | `evaluation/reports/traces/*.json` and screenshots in `docs/neo4j-output/` if a live service fails | |
| Phones silent, laptop on power, notifications off | | |

## Running order

| # | Time | Speaker | Segment | What is on screen |
|---|---|---|---|---|
| 1 | 0:00-1:30 | M7 | Problem, project boundary, architecture | `docs/architecture.png` |
| 2 | 1:30-3:00 | M1 | ML model and `predict_credit_risk` | notebook metrics, terminal example |
| 3 | 3:00-4:30 | M2 | Document retrieval with ChromaDB | `rag/`, terminal example |
| 4 | 4:30-6:00 | M3 | Lending-policy graph in Neo4j | Neo4j Browser, graph tool example |
| 5 | 6:00-8:00 | M4 | LangGraph agent: decide, act, observe, stop | `agent/graph.py`, action log |
| 6 | 8:00-11:00 | M5 | Live demo in the web UI | `http://127.0.0.1:8501` |
| 7 | 11:00-13:00 | M6 | Evaluation, tests, failure handling | `run_summary.html`, traces |
| 8 | 13:00-15:00 | M7 | Reproducibility, release, limitations, wrap-up | README, `check_release.py` |

## Speaking sections

### 1. M7: opening and architecture (1:30)

- One sentence on the goal: an agent that estimates a risk category, retrieves guidance, queries policy
  relationships, and explains how it got there. Then the boundary statement above.
- Walk the diagram left to right: `run_agent()` is the only entry → `decision_node` chooses
  `tool_call` / `ask_user` / `final_answer` → `tool_node` runs one tool through the registry → back to
  decision while fewer than 5 cycles are used → `finalize_node` writes a grounded answer.
- "The diagram is checked against the compiled graph by a test, so it cannot drift from the code."

### 2. M1: ML tool (1:30)

- Dataset: 32,581 simulated applicants (Kaggle, CC0); `person_age` and `loan_grade` excluded and why.
- XGBoost vs logistic-regression baseline: ROC AUC 0.942 vs 0.851; recall on defaults 0.807.
- Run:
  ```powershell
  python -c "from tools.ml_tool import predict_credit_risk as p; print(p({'person_income':45000,'person_emp_length':3,'loan_amnt':12000,'loan_int_rate':13.5,'cb_person_cred_hist_length':4,'person_home_ownership':'RENT','loan_intent':'EDUCATION','cb_person_default_on_file':'N'}))"
  ```
  Expected: `low_risk`, `default_probability 0.151`. Then remove a field: the tool returns the missing list.

### 3. M2: RAG tool (1:30)

- 8 public lending PDFs, registered in `rag/source_register.csv`; chunks of 800 characters with 100 overlap;
  `nomic-embed-text` embeddings; 140 chunks in collection `lending_docs`.
- Run: `python ask.py "Why does the debt-to-income ratio matter?"` and point at the cited passages.
- Empty query → error envelope, not a crash.

### 4. M3: Neo4j graph (1:30)

- Fictional demo data: 2 products, 5 conditions, 5 documents, 4 policies, 2 concepts (18 nodes, 24 relationships).
- Neo4j Browser: `MATCH (n {seed:'demo_v1'}) RETURN n` to show the whole graph.
- Run: `python -c "from tools.graph_tool import query_lending_graph as q; print(q('documents_for_product', {'product_id':'PROD_PERSONAL'}))"`
- Only fixed, parameterised read queries: the LLM never writes Cypher.

### 5. M4: agent (2:00)

- `AgentState` fields; the plan step; the structured `Action`; `route_action` and `route_after_tool`.
- Show one log line from `logs/agent_log.jsonl`: iteration, selected action, tool, status, redacted inputs.
- Provenance guard: ML values that the user did not state are removed and asked for, never guessed.

### 6. M5: live demo (3:00)

Type these in the web UI, in this order:

1. `What documents does the demo personal loan require?` → Graph facts section, 2 cycles.
2. `Estimate my risk: income 45000, loan 12000, I rent.` → the missing-fields form appears; fill it in
   (3 years, 13.5%, 4 years, education, no default) → `low_risk`, 0.151; the first-turn values are kept.
3. `What if the interest rate were 10% instead?` → the ML tool runs twice; 15.1% → 7.9%.
4. Open the iteration summary (cycle, action, tool, status) and the 3D policy graph; export the session report.

### 7. M6: evaluation (2:00)

- `evaluation/reports/run_summary.html`: 115 tests, release check READY, 7 recorded scenarios.
- Dynamic tool selection: the same agent picked Neo4j, ChromaDB, ML, and ML + Neo4j for different questions.
- Controlled failure (`traces/failure.json`): Neo4j unreachable → `DATABASE_UNAVAILABLE` → the answer says
  what could not be retrieved; no crash. Clarification (`traces/clarification.json`): `MISSING_FIELDS` → question → resume.
- Name the known limitation honestly: graph + documents in one request may skip the documents (`traces/multi_tool.json`).

### 8. M7: reproducibility and close (2:00)

- From a clean clone: `scripts\setup_demo.ps1` (or the README steps), and the manual steps it will not hide:
  your Neo4j password, installing Ollama and Neo4j.
- `python scripts/check_release.py`: a setup failure is caught here, before the demo; a tool-level error
  is an envelope the agent handles during a run.
- Saved artifacts (model, ChromaDB store) vs recreated (`build_artifacts.py --graph/--chroma/--ml`);
  retraining reproduces the same model.
- Limitations slide from the README, then "Questions?"

## If something fails live

| Failure | Say | Do |
|---|---|---|
| UI shows "LLM unavailable" | "That is the controlled LLM-down path." | start Ollama; retry; else show `traces/*.json` |
| Graph answers fail | "This is the `DATABASE_UNAVAILABLE` envelope." | start Neo4j, `python scripts/build_artifacts.py --graph`; else show `traces/failure.json` |
| Answer is slow (> 60 s) | "The local model is loading." | keep talking through the iteration summary of the previous answer |
| Laptop fails completely | | second laptop prepared with the same `scripts/setup_demo.ps1` run, or present the dashboard and traces |

## Viva preparation: each member answers without notes

| Member | Be ready to answer |
|---|---|
| M1 | Why XGBoost; how class imbalance is handled; why age and loan grade are excluded; what happens with a missing or invalid field |
| M2 | Chunk size and overlap; why the same embedding model must be used to query; how a source is cited; what an empty store returns |
| M3 | The graph schema; why read-only parameterised queries; what `DATABASE_UNAVAILABLE` means; how to re-seed |
| M4 | How the agent chooses a tool; how the 5-cycle limit is enforced; how a clarification resumes state; what is logged and redacted |
| M5 | Why the UI calls only `run_agent`; UI validation vs tool validation; how missing fields are rendered; how service errors are shown |
| M6 | Which tests cover success and failure paths; how dynamic tool selection is evidenced; what the known limitations are |
| M7 | Steps from a clean checkout to a demo; saved vs recreated artifacts; configuring services without committing credentials; how the diagram maps to the code; setup failure vs tool-level error |

## Speaker roster (fill in names, then tick after the rehearsal)

| Member | Name | Segment | Rehearsed |
|---|---|---|---|
| M1 | | ML tool | ☐ |
| M2 | | RAG tool | ☐ |
| M3 | | Neo4j graph | ☐ |
| M4 | | Agent | ☐ |
| M5 | Mahmoud | Live UI demo | ☐ |
| M6 | | Evaluation | ☐ |
| M7 | Malak | Opening, reproducibility, close | ☐ |
