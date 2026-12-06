# Integration notes: module contracts and open items

Collected by M7 from the integrated branch (`mahmoud-Ui`, which contains M1-M5's work merged by M4) on
2026-12-05. Contracts below were confirmed by running each module, not only by reading its README.
**No model, retrieval, graph, agent or UI logic was changed by M7.** Items that need a code change are
listed for the owner to review and fix.

## Module contracts

| Owner | Module | Entry point | Input | Output | Startup / setup command | Verified by |
|---|---|---|---|---|---|---|
| M1 | ML tool | `tools.ml_tool.predict_credit_risk(features)` | dict with the 8 fields | `{status, risk_label, default_probability, note}` or `{status: error, missing_fields}` | none (model checked in); retrain `python scripts/build_artifacts.py --ml` | sample → `low_risk` 0.151; retrain reproduces it |
| M2 | RAG tool | `tools.rag_tool.search_lending_docs(query, top_k=4)` | non-empty string | `{status, data: {query, matches: [{text, source, page}]}, warnings}` | Ollama + `nomic-embed-text`; rebuild `python scripts/build_artifacts.py --chroma --rebuild` | 140 chunks rebuilt in 12 s; empty query → `SEARCH_FAILED` |
| M3 | Graph tool | `tools.graph_tool.query_lending_graph(intent, parameters)` | one of 10 intents | `{status, data: {intent, parameters, entities, relationships, facts}}` | Neo4j running; `python scripts/build_artifacts.py --graph` | 18 nodes / 24 rels; bad intent → `INVALID_INTENT`; no Neo4j → `DATABASE_UNAVAILABLE` |
| M4 | Registry | `tools.registry.load_tools()` | | callables returning `{tool, status: ok/no_result/error, data, warnings}` | | normalises all three native shapes (verified) |
| M4 | Agent | `agent.graph.run_agent(user_text, conversation_state=None)` | text + previous `state` | `{response, state, iteration_count, action_log, missing_fields}` | `python -m agent.graph` | 7 recorded scenarios in `evaluation/reports/traces/` |
| M5 | Web UI | `python app.py` | browser at `UI_HOST:UI_PORT` | calls `run_agent` only | `python app.py` or `scripts\start_ui.ps1` | 16 UI smoke tests; live run |
| M6 | Tests | `pytest` | | 115 tests | `pytest -v` | `evaluation/reports/test_report.md` |
| M7 | Release | `scripts/check_release.py`, `scripts/build_artifacts.py`, `scripts/setup_demo.*` | | release report `{ready, counts, checks}` | `python scripts/check_release.py` | 18 release tests |

## Configuration mismatches resolved by M7 (release files only)

| Item | Before | After |
|---|---|---|
| `.env.example` | variable names only, no values or explanations; `AGENT_DEBUG` missing | every variable the code reads, with safe defaults, placeholders and comments; a test keeps it complete |
| `requirements.txt` | ranges (`>=`); only scikit-learn/xgboost pinned | every direct dependency pinned to the clean-install versions; full `requirements-lock.txt`; notebook extras split into `requirements-notebook.txt` |
| Artifact commands | spread over three READMEs (`python -m rag.ingest`, `python -m knowledge_graph.seed_graph`, "Run All" in Jupyter) | one script, `scripts/build_artifacts.py --graph / --chroma [--rebuild] / --ml`, calling the owners' own functions |
| Architecture diagram | Mermaid sketch in README + `docs/Untitled Diagram.drawio.pdf` | `docs/architecture.svg/.png/.pdf`, machine-checked against the compiled graph |
| `.gitignore` | no entry for notebook checkpoints or the retrain backup | `.ipynb_checkpoints/` and `*.joblib.bak` added |

## Open items for owners (need a code or doc change by the owner)

| # | Owner | Finding | Evidence | Suggested change |
|---|---|---|---|---|
| 1 | M4 | When a request needs graph facts **and** document passages, the planner can mark only the graph as needed, so the document-passage half of the question is not retrieved from ChromaDB. | `evaluation/reports/traces/multi_tool.json` (1 tool, 2 cycles) | Let the plan flag `needs_lending_principles` when the request asks "why" / "what do the articles say", or add a follow-up hint like the existing `_followup_hint` cases. |
| 2 | M4 | With Neo4j down the agent calls the graph tool again in every cycle until the 5-cycle cap (about 60 s) before answering. The answer is correct and safe, but slow. | `evaluation/reports/traces/failure.json` (5 × `DATABASE_UNAVAILABLE`) | Treat `DATABASE_UNAVAILABLE` / `CONFIG_MISSING` as non-retryable within one run: finalize after the first one. |
| 3 | M2 | ChromaDB metadata stores absolute PDF paths of the machine that built the store (`C:\Users\<builder>\...`). Other machines see a path that does not exist. | `rag/chroma_store/chroma.sqlite3` metadata `source` | In `rag/ingest.py`, store the path relative to `rag/` (or just the file name) in `metadata["source"]`, then rebuild once. |
| 4 | M3 | `docs/neo4j_README.md` shows `NEO4J_USERNAME` and `LLM_API_KEY`; the code reads `NEO4J_USER` and uses Ollama (no API key). | `docs/neo4j_README.md` lines 76-81 | Use the names from `.env.example`. |
| 5 | M1 | `ml/README.md` still says `cd credit-risk-ml` (standalone repo path); `ml/requirements.txt` repeats unpinned versions of shared packages. | `ml/README.md` Setup | Point to the root README / `requirements.txt` + `requirements-notebook.txt`. |
| 6 | M2 | `langchain_community.document_loaders.PyPDFLoader` prints a deprecation warning (`langchain-community` is being sunset). Works today with the pinned versions. | pytest warnings | Plan a move to the standalone loader package before upgrading LangChain. |
| 7 | M2 | Using the agent rewrites tracked files in `rag/chroma_store/` (`chroma.sqlite3`, `*.bin`), so every teammate sees them as modified and may commit them by accident. | `git status` after any RAG query | Document `git checkout -- rag/chroma_store` (done in README troubleshooting), or copy the store to a git-ignored working folder on first use. |
| 8 | All | `main` contains only a README; integration lives on feature branches. | `git ls-tree origin/main` | Merge through pull requests in this order: `Mohamed` → `mahmoud-Ui` → `Malak` → `main`, then tag `v1.0-demo`. |

## Branch and merge process (agreed convention)

- One branch per member, named after the member (`Ahmad-Alkordy`, `Mina`, `Yassin`, `Mohamed`, `mahmoud-Ui`, `Malak`).
- Changes reach `main` only through a pull request reviewed by the module owner it touches.
- Before merging into `main`: `pytest -q` and `python scripts/check_release.py --offline` must pass.
- Nobody commits `.env`, `.venv/`, `logs/` or real applicant data (`check_release.py` checks the first and the
  `.gitignore` entries).
- Issue board: one GitHub issue per open item above, labelled with the owner (M1-M7) and closed by the PR that fixes it.
