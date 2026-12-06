# Evaluation and release evidence

| File | What it is | Regenerate with |
|---|---|---|
| `run_traces.py` | runs 7 fixed demo scenarios through `run_agent()` with the live services | `python evaluation/run_traces.py` (or `--only <id>`) |
| `build_report.py` | runs the tests and the release check, then writes the report and dashboard | `python evaluation/build_report.py` |
| `reports/test_report.md` | exportable test and release report (renders on GitHub) | `build_report.py` |
| `reports/run_summary.html` | one-page dashboard; open it in any browser, works offline | `build_report.py` |
| `reports/pytest_output.txt`, `reports/test_results.xml` | full `pytest -v` output and JUnit XML | `build_report.py` |
| `reports/release_check.json` | `scripts/check_release.py` report (no secret values) | `build_report.py` |
| `reports/traces/<id>.json` | per-turn, per-cycle trace: action, tool, status, error code, response | `run_traces.py` |
| `reports/traces/summary.json` | one line per scenario | `run_traces.py` |
| `reports/traces/agent_log_sample.jsonl` | the agent's own action log for these runs (income and loan amount redacted) | `run_traces.py` |

## Scenarios

| Id | Shows |
|---|---|
| `graph_only` | dynamic tool selection: product question → Neo4j |
| `rag_only` | dynamic tool selection: concept question → ChromaDB |
| `multi_tool_ml_graph` | one request, two tools across cycles (ML, then Neo4j) |
| `multi_tool` | known limitation: graph + documents request answered from the graph only |
| `ml_estimate` | ML tool with all 8 fields |
| `clarification` | `MISSING_FIELDS` → question → next turn resumes the same state |
| `failure` | Neo4j unreachable → `DATABASE_UNAVAILABLE` → safe answer, no crash |

All applicant values in the scenarios are fictional. LLM answers can vary slightly between runs and
machines; the checks look at tool selection, cycle counts and error codes, not at exact wording.
