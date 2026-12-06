# Test and release report

Generated 2026-12-04 22:56 UTC on Windows 11 with Python 3.13.17.
Regenerate with `python evaluation/build_report.py`.

## Summary

| Evidence | Result |
|---|---|
| Automated tests | 115 passed, 0 failed, 0 skipped (40.2 s) |
| Release check | READY: 18 passed, 0 warnings, 0 failed, 0 skipped |
| Agent traces | 6 of 7 scenarios met their checks, 1 documented known limitation (model qwen3:8b) |

## Tests by file

| File | Passed | Failed | Skipped |
|---|---:|---:|---:|
| `test_agent_loop.py` | 14 | 0 | 0 |
| `test_agent_orchestration.py` | 27 | 0 | 0 |
| `test_agent_routing.py` | 27 | 0 | 0 |
| `test_graph_tool.py` | 13 | 0 | 0 |
| `test_release.py` | 18 | 0 | 0 |
| `test_ui_smoke.py` | 16 | 0 | 0 |

## Release check

| Status | Check | Detail |
|---|---|---|
| PASS | `python_version` | Python 3.13.17 |
| PASS | `packages_installed` | all 20 pinned packages installed |
| PASS | `env_file` | .env present (values not shown) |
| PASS | `required_env` | set: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, OLLAMA_MODEL |
| PASS | `env_example_complete` | every variable the code reads is documented in .env.example |
| PASS | `gitignore` | .env, .venv/ and logs/ are git-ignored |
| PASS | `no_secrets_tracked` | 109 tracked files, no .env or credential values |
| PASS | `ml_model` | credit_risk_model.joblib loads; sample estimate -> low_risk |
| PASS | `chroma_store` | collection lending_docs: 140 chunks |
| PASS | `rag_corpus` | 8 registered PDFs present |
| PASS | `ml_dataset` | ml/credit_risk_dataset.csv present |
| PASS | `agent_import` | agent.graph compiles the LangGraph |
| PASS | `architecture_matches_code` | docs/architecture.svg matches the compiled graph and tool registry |
| PASS | `ollama` | reachable at http://localhost:11434 |
| PASS | `ollama_model:qwen3:8b` | OLLAMA_MODEL=qwen3:8b pulled |
| PASS | `ollama_model:nomic-embed-text` | OLLAMA_EMBED_MODEL=nomic-embed-text pulled |
| PASS | `neo4j` | connected to bolt://localhost:7687 |
| PASS | `neo4j_seed` | 18 nodes / 24 relationships tagged demo_v1 |

## Agent traces

Recorded with `python evaluation/run_traces.py` against the live services. Full cycle-by-cycle traces are in `evaluation/reports/traces/<id>.json`.

| Scenario | Purpose | Tools per turn | Cycles | Error codes | Checks |
|---|---|---|---|---|---|
| `graph_only` | Dynamic tool selection: a product-requirements question goes to Neo4j only. | neo4j | 2 | - | pass |
| `rag_only` | Dynamic tool selection: a general lending concept goes to ChromaDB only. | rag | 2 | - | pass |
| `multi_tool_ml_graph` | Dynamic tool selection across cycles: one request needs the ML estimate AND graph facts. | ml+neo4j | 3 | - | pass |
| `multi_tool` | Known limitation (reported to M4): graph + documents in one request; the planner may skip RAG. | neo4j | 2 | - | known limitation |
| `ml_estimate` | ML tool with all 8 fields stated by the user (fictional applicant). | ml | 2 | - | pass |
| `clarification` | Controlled clarification: missing ML fields -> ask_user, then the next turn resumes the same state. | ml → ml | 2 / 2 | MISSING_FIELDS | pass |
| `failure` | Controlled failure: Neo4j unreachable -> DATABASE_UNAVAILABLE envelope -> safe answer, no crash. | neo4j | 5 | DATABASE_UNAVAILABLE | pass |

## Files

- `pytest_output.txt`: full console output of `pytest -v`
- `test_results.xml`: JUnit XML of the same run
- `release_check.json`: output of `python scripts/check_release.py --json`
- `traces/`: agent traces and `agent_log_sample.jsonl` (income and loan amount redacted)
- `run_summary.html`: the same numbers as a one-page dashboard
