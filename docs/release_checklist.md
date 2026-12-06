# Release checklist

Every deliverable, its owner and where to find it. ☑ = present and verified on the release branch;
☐ = still to be done by the owner. Verified 2026-12-05 by M7.

## Course common requirements

| ☑ | Requirement | Owner | Evidence |
|---|---|---|---|
| ☑ | ML classifier for a risk category | M1 | `ml/`, `tools/ml_tool.py`; ROC AUC 0.942 (`ml/README.md`) |
| ☑ | ChromaDB retrieval over a lending corpus | M2 | `rag/`, `tools/rag_tool.py`; 8 PDFs, 140 chunks |
| ☑ | Neo4j knowledge graph of lending policies | M3 | `knowledge_graph/`, `tools/graph_tool.py`; 18 nodes, 24 relationships |
| ☑ | LangGraph agent choosing tools dynamically, max 5 cycles | M4 | `agent/`; traces `graph_only`, `rag_only`, `ml_estimate`, `multi_tool_ml_graph` |
| ☑ | Clarification when inputs are missing, resuming the same state | M4, M5 | trace `clarification`; UI missing-fields form |
| ☑ | Controlled failure handling | M4, M5 | trace `failure` (`DATABASE_UNAVAILABLE`); UI service alerts |
| ☑ | Action log, sensitive values redacted | M4 | `logs/agent_log.jsonl`; sample `evaluation/reports/traces/agent_log_sample.jsonl` |
| ☑ | User interface | M5 | `app.py`, `ui/`, `docs/ui_README.md` |
| ☑ | Tests with success and failure paths | M4-M7 | 115 tests, `evaluation/reports/test_report.md` |
| ☑ | Educational boundary stated (no lending decisions) | all | README "Known limitations", opening line of `docs/demo_script.md` |

## Member 7 deliverables (task pack section 3)

| ☑ | File | Evidence |
|---|---|---|
| ☑ | `README.md` | overview, install, configuration, startup, sample questions, tools, artifacts, troubleshooting, limitations |
| ☑ | `requirements.txt` (+ `requirements-lock.txt`, `requirements-notebook.txt`) | pinned after the clean install; `pip check` clean |
| ☑ | `.env.example` | every variable the code reads; placeholder password only |
| ☑ | `docs/architecture.png` and `docs/architecture.pdf` (source `docs/architecture.svg`) | matches the compiled graph (`tests/test_release.py`) |
| ☑ | `docs/demo_script.md` | run sheet, 7 speaking sections, fallback plan, viva questions |
| ☑ | `scripts/setup_demo.sh` (+ `scripts/setup_demo.ps1`) | one-command bootstrap; manual steps printed |
| ☑ | `evaluation/reports/` packaged logs | test log, JUnit XML, release check, 7 traces, sample action log, report, dashboard |
| ☑ | Clean-clone test report | `docs/clean_clone_test_report.md` |
| ☑ | Release checklist | this file |
| ☑ | Integration contract: one launch command + repeatable artifact commands | `python app.py`; `scripts/build_artifacts.py --ml / --chroma / --graph` |
| ☑ | Module success + failure tests | `tests/test_release.py` (18 tests) |
| ☑ | Stretch: one-command bootstrap, exportable test report, run-summary dashboard | `scripts/setup_demo.*`, `evaluation/reports/test_report.md`, `evaluation/reports/run_summary.html` |

## Definition of done (task pack)

| ☑ | Criterion | How it was checked |
|---|---|---|
| ☑ | A clean environment can follow the README without relying on one member's machine | `docs/clean_clone_test_report.md` |
| ☑ | All three tools and the agent launch with documented configuration | `check_release.py` READY; `/api/health` all up |
| ☑ | No secrets or real applicant data committed | `check_release.py` `no_secrets_tracked`; dataset is simulated (Kaggle, CC0); traces use fictional values |
| ☑ | Architecture diagram matches the implemented graph and tool connections | `test_architecture_diagram_matches_compiled_graph` |
| ☑ | Test logs and a reproducible demo script are included | `evaluation/reports/`, `docs/demo_script.md` |
| ☐ | Every member has a clear demo/viva contribution | sections written in `docs/demo_script.md`; **names and rehearsal ticks to fill in by the team** |

## Before tagging the release

| ☐ | Step | Owner |
|---|---|---|
| ☐ | Fill in speaker names in `docs/demo_script.md` and rehearse once end to end | all |
| ☐ | Review the open items in `docs/integration_notes.md` (fix or accept as known limitations) | M1-M4 |
| ☐ | Merge by pull request: `Mohamed` → `mahmoud-Ui` → `Malak` → `main` | M4, M5, M7 |
| ☐ | On `main`: `pytest -q`, `python scripts/check_release.py`, `python evaluation/build_report.py` | M7 |
| ☐ | Tag `v1.0-demo` | M7 |
