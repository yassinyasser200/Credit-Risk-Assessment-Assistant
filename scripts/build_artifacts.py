"""Recreate the project's generated artifacts with repeatable commands (Member 7).

This script only CALLS the owners' code; it does not change model, retrieval or graph logic.

    python scripts/build_artifacts.py --graph            # Neo4j: load the 18-node demo graph (needed once per instance)
    python scripts/build_artifacts.py --chroma           # ChromaDB: build rag/chroma_store if it is empty
    python scripts/build_artifacts.py --chroma --rebuild # ChromaDB: delete and re-embed all PDFs
    python scripts/build_artifacts.py --ml               # ML: re-run the notebook, recreate ml/credit_risk_model.joblib
    python scripts/build_artifacts.py --all              # --graph and --chroma (the model is checked in)

| Artifact                       | In git? | Recreated by                     | Needs                  |
|--------------------------------|---------|----------------------------------|------------------------|
| ml/credit_risk_model.joblib    | yes     | --ml (ml/credit_risk_model.ipynb)| requirements-notebook  |
| rag/chroma_store/              | yes     | --chroma --rebuild (rag.ingest)  | Ollama + embed model   |
| Neo4j demo graph (seed demo_v1)| no      | --graph (knowledge_graph.seed_graph) | running Neo4j      |
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def step(title):
    print(f"\n== {title}")
    return time.perf_counter()


def done(start, message):
    print(f"   {message} ({time.perf_counter() - start:.1f}s)")


def build_graph() -> None:
    t = step("Neo4j demo graph (knowledge_graph/seed_graph.py)")
    from knowledge_graph.seed_graph import seed  # owner: Neo4j module
    seed()  # prints "Seeded 18 nodes and 24 relationships."
    done(t, "graph seeded")


def build_chroma(rebuild: bool) -> None:
    t = step(f"ChromaDB store (rag/ingest.py){' - full rebuild' if rebuild else ''}")
    from rag import ingest  # owner: RAG module
    ingest.main(rebuild=rebuild)
    done(t, "vector store ready")


def build_ml() -> None:
    t = step("ML model (ml/credit_risk_model.ipynb)")
    try:
        import nbconvert  # noqa: F401
    except ImportError:
        sys.exit("   nbconvert is missing: pip install -r requirements-notebook.txt")
    model = ROOT / "ml" / "credit_risk_model.joblib"
    backup = model.with_suffix(".joblib.bak")
    if model.exists():
        shutil.copy2(model, backup)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # The notebook reads credit_risk_dataset.csv and writes credit_risk_model.joblib relative
        # to its own folder; nbconvert runs it there. The executed copy goes to a temp folder so
        # the committed notebook is not modified.
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
               "--ExecutePreprocessor.timeout=900", "--output-dir", tmp,
               str(ROOT / "ml" / "credit_risk_model.ipynb")]
        result = subprocess.run(cmd, cwd=ROOT / "ml", capture_output=True, text=True)
    if result.returncode != 0:
        if backup.exists():
            shutil.move(backup, model)
        print(result.stderr[-2000:])
        sys.exit("   notebook failed; the previous model was restored")
    backup.unlink(missing_ok=True)
    from tools.ml_tool import predict_credit_risk
    sample = {"person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
              "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
              "loan_intent": "EDUCATION", "cb_person_default_on_file": "N"}
    done(t, f"model recreated; sample estimate: {predict_credit_risk(sample)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Recreate generated artifacts.")
    parser.add_argument("--graph", action="store_true", help="seed the Neo4j demo graph")
    parser.add_argument("--chroma", action="store_true", help="build the ChromaDB store if empty")
    parser.add_argument("--rebuild", action="store_true", help="with --chroma: delete and re-embed")
    parser.add_argument("--ml", action="store_true", help="re-run the ML notebook")
    parser.add_argument("--all", action="store_true", help="--graph and --chroma")
    args = parser.parse_args(argv)
    if not (args.graph or args.chroma or args.ml or args.all):
        parser.print_help()
        return 2
    os.chdir(ROOT)  # owners' modules use paths relative to the repository root
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    try:
        if args.ml:
            build_ml()
        if args.chroma or args.all:
            build_chroma(args.rebuild)
        if args.graph or args.all:
            build_graph()
    except Exception as exc:  # noqa: BLE001 - turn a stack trace into a setup instruction
        name = type(exc).__name__
        print(f"\nSETUP FAILURE: {name}: {exc}")
        if "ConfigError" in name:
            print("Fill NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in .env (copy .env.example).")
        elif "ServiceUnavailable" in name or "Auth" in name:
            print("Start Neo4j and check the password in .env; then run this command again.")
        elif "Connect" in name or "ollama" in str(exc).lower():
            print("Start Ollama and run: ollama pull nomic-embed-text")
        print("Diagnose everything at once with: python scripts/check_release.py")
        return 1
    print("\nAll requested artifacts are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
