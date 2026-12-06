# Clean-clone test report

**Tester:** M7 (integration and release) · **Date:** 2026-12-05 · **Result: PASS**. A fresh clone reaches a
working demo by following the README only; every gap found on the way was fixed in the release files.

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home (10.0.26300), PowerShell 5.1 and Git Bash |
| Hardware | 16 GB RAM, NVIDIA GeForce RTX 5060 |
| Python | 3.13.17 (new virtual environment, no packages carried over) |
| Ollama | 0.40.21 with `qwen3:8b` and `nomic-embed-text` |
| Neo4j | Community 5.26.16 on Java 21 (Microsoft OpenJDK 21) |
| Source | `git clone https://github.com/yassinyasser200/Credit-Risk-Assessment-Assistant.git --branch mahmoud-Ui` into an empty folder, then branch `Malak` |

**What "clean" covers:** a new clone, no `.env`, a new `.venv`, no Python packages, no logs, no build output.
**What it does not cover:** Ollama, Neo4j and Java were already installed on this machine, and the Ollama
models were already downloaded. Those are the three manual installs the README lists, and the bootstrap
prints them as `MANUAL` steps rather than hiding them.

## Steps, exact commands and results

| # | Step | Command | Result | Time |
|---|---|---|---|---|
| 1 | Clone | `git clone ... --branch mahmoud-Ui` | 109 tracked files | 10 s |
| 2 | Virtual environment | `py -3.13 -m venv .venv` | created | 5 s |
| 3 | Dependencies | `pip install -r requirements.txt` (pinned) | 124 packages, `pip check`: no broken requirements | 169 s |
| 4 | Tests before any configuration | `pytest -q` | 95 passed, 2 skipped (live-Neo4j tests skip without `NEO4J_URI`) | 12 s |
| 5 | Release check before configuration | `python scripts/check_release.py --offline` | NOT READY: `env_file` and `required_env` FAIL with the fix printed (expected) | 3 s |
| 6 | Bootstrap without `.env` | `scripts\setup_demo.ps1` | stops at step 2: creates `.env`, prints MANUAL "set NEO4J_PASSWORD", exit code 1 (expected) | 10 s |
| 7 | Configuration | `copy .env.example .env`, set `NEO4J_PASSWORD` | `.env` git-ignored (`git check-ignore .env`) | manual |
| 8 | Release check | `python scripts/check_release.py` | READY, 18/18 PASS | 4 s |
| 9 | Seed graph | `python scripts/build_artifacts.py --graph` | Seeded 18 nodes and 24 relationships | 3 s |
| 10 | Rebuild vector store | `python scripts/build_artifacts.py --chroma --rebuild` | Stored 140 chunks (same as the committed store; then restored with `git checkout`) | 12 s |
| 11 | Retrain model | `pip install -r requirements-notebook.txt` then `python scripts/build_artifacts.py --ml` | notebook ran; sample estimate `low_risk` 0.151 (identical); `git status ml/` clean, so the joblib file is byte-identical | 38 s + 10 s |
| 12 | Full bootstrap | `powershell -ExecutionPolicy Bypass -File scripts\setup_demo.ps1` | all 7 steps OK, READY, 115 passed | 59 s |
| 13 | Launch | `python app.py` (`UI_PORT=8512` because 8501 was in use) | `/api/health`: agent, LLM, ChromaDB (140), Neo4j (18 nodes), model all up; `GET /` 200 | 8 s |
| 14 | One real turn through the UI API | `POST /api/session`, `POST /api/chat` "What documents does the demo personal loan require?" | `ok`, 2 cycles, `tool_mode` neo4j, 3 documents listed | 20 s |
| 15 | Recorded traces | `python evaluation/run_traces.py` | 7 scenarios; 6 met their checks, 1 known limitation (see below) | 150 s |
| 16 | Packaged report | `python evaluation/build_report.py` | `test_report.md`, `run_summary.html`, JUnit XML, release JSON | 45 s |

Total time on a machine with the services installed: about 10 minutes, most of it `pip install`.

## Problems found and fixed

| Problem found in the clean clone | Fix (release files only) |
|---|---|
| Dependencies were ranges (`>=`), so a later install could differ from the tested one | pinned every direct dependency; added `requirements-lock.txt` |
| Retraining needed `jupyter`, `matplotlib`, `seaborn`, which were commented out | `requirements-notebook.txt` + `build_artifacts.py --ml`, which runs the notebook headless without modifying it |
| `.env.example` had names but no values or explanations; `AGENT_DEBUG` was undocumented | documented every variable; a test now fails if the code reads an undocumented variable |
| Artifact commands were spread over three module READMEs | one command per artifact in `scripts/build_artifacts.py` |
| No way to tell a setup problem from an agent problem before a demo | `scripts/check_release.py` with a fix for every failure |
| README assumed Neo4j Desktop and an already-seeded graph | README covers Desktop and Community server, seeding, and the manual steps |
| Headless Edge sometimes exits without writing the diagram while Edge is open | `render_architecture.py` prefers Chrome and checks that the files were written |

## Findings handed to owners (not changed by M7)

See [integration_notes.md](integration_notes.md#open-items-for-owners-need-a-code-or-doc-change-by-the-owner):
graph + documents requests can skip RAG (M4); repeated retries while Neo4j is down (M4); absolute source
paths in the ChromaDB metadata (M2); outdated variable names in `docs/neo4j_README.md` (M3); outdated paths in
`ml/README.md` (M1).

## Not tested

- macOS / Linux: `scripts/setup_demo.sh` passes `bash -n` and mirrors the PowerShell script, but was not run
  on those systems.
- A machine without a GPU (expect slower answers, same results).
- Neo4j Desktop (the test used the Community server; both expose the same Bolt port and API).
