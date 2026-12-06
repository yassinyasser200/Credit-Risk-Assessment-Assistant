"""Release preflight check (Member 7: Integration, Reproducibility & Release).

Answers one question before a demo: "is this machine set up so the agent can run?"
It looks only at the environment (Python, packages, .env, artifacts, services, repo hygiene).
It never calls the agent and never changes model, retrieval or graph logic.

    python scripts/check_release.py            # human-readable report, exit 1 on any FAIL
    python scripts/check_release.py --offline  # skip Ollama/Neo4j (CI, laptops without services)
    python scripts/check_release.py --json     # machine-readable report

A FAIL here is a release/setup failure: the environment is not ready and the README step that
fixes it is printed next to the check. It is different from a tool-level error, which is a
{"status": "error", "data": {"code": ...}} envelope the agent receives at run time
(for example DATABASE_UNAVAILABLE) and turns into a controlled answer.

Contract
--------
run_checks(root=ROOT, offline=False, probes=None) -> {
    "ready": bool,                      # True when no check failed
    "counts": {"pass": int, "warn": int, "fail": int, "skip": int},
    "checks": [{"name", "category", "status", "detail", "fix"}],
}
category is one of: python, packages, config, repo, artifacts, services, agent.
status is one of: pass, warn, fail, skip.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Variables the agent cannot start without.
REQUIRED_ENV = ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "OLLAMA_MODEL"]
PLACEHOLDER_VALUES = {"", "change-me", "changeme", "password", "your-password", "<password>"}


def is_placeholder(value: str) -> bool:
    """True for documentation values such as change-me, your_password, <password>, ${VAR}."""
    v = value.strip().strip("\"'").lower()
    return (v in PLACEHOLDER_VALUES or v.startswith(("your", "<", "$", "%", "os.", "xxx", "example"))
            or "placeholder" in v)
# Packages whose exact version matters: the saved model only loads with these.
STRICT_PACKAGES = {"scikit-learn", "xgboost"}
SEED_TAG = "demo_v1"
EXPECTED_GRAPH = {"nodes": 18, "rels": 24}
MUST_IGNORE = [".env", ".venv/", "logs/"]

SAMPLE_APPLICANT = {
    "person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
    "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
    "loan_intent": "EDUCATION", "cb_person_default_on_file": "N",
}


def _check(name, category, status, detail, fix=""):
    return {"name": name, "category": category, "status": status, "detail": detail, "fix": fix}


def read_env_file(path: Path) -> dict:
    """Parse KEY=VALUE lines of a .env file (comments and blank lines ignored)."""
    values = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def pinned_requirements(path: Path) -> dict:
    """name -> pinned version for every 'name==version' line (extras stripped)."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==([^\s;]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(3)
    return pins


def env_vars_read_by_code(root: Path) -> set:
    """Every variable name passed to os.getenv / os.environ in the project's own Python files."""
    names = set()
    pattern = re.compile(r"""os\.(?:getenv|environ\.get)\(\s*["']([A-Z0-9_]+)["']|os\.environ\[\s*["']([A-Z0-9_]+)["']\s*\]""")
    skip = {".venv", ".git", "node_modules", "__pycache__"}
    for py in root.rglob("*.py"):
        if any(part in skip for part in py.parts) or "tests" in py.parts:
            continue
        for m in pattern.finditer(py.read_text(encoding="utf-8", errors="ignore")):
            names.add(m.group(1) or m.group(2))
    # Helper in agent/graph.py reads OLLAMA_REASONING through a variable name.
    if (root / "agent" / "graph.py").exists() and "_parse_bool_env(\"OLLAMA_REASONING\")" in (
            root / "agent" / "graph.py").read_text(encoding="utf-8"):
        names.add("OLLAMA_REASONING")
    return names


def _git(root: Path, *args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


# --------------------------------------------------------------------------- checks

def check_python():
    ok = sys.version_info >= (3, 10)
    version = ".".join(map(str, sys.version_info[:3]))
    return [_check("python_version", "python", "pass" if ok else "fail",
                   f"Python {version}", "" if ok else "Install Python 3.10 - 3.13 and recreate .venv.")]


def check_packages(root: Path):
    req = root / "requirements.txt"
    if not req.exists():
        return [_check("requirements_file", "packages", "fail", "requirements.txt not found",
                       "Restore requirements.txt from the repository.")]
    results, missing, drift = [], [], []
    for name, pinned in pinned_requirements(req).items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if installed != pinned:
            drift.append((name, installed, pinned))
    fix = "Activate .venv, then: pip install -r requirements.txt"
    if missing:
        results.append(_check("packages_installed", "packages", "fail",
                              f"missing: {', '.join(sorted(missing))}", fix))
    else:
        results.append(_check("packages_installed", "packages", "pass",
                              f"all {len(pinned_requirements(req))} pinned packages installed"))
    strict = [d for d in drift if d[0] in STRICT_PACKAGES]
    loose = [d for d in drift if d[0] not in STRICT_PACKAGES]
    if strict:
        results.append(_check("model_package_versions", "packages", "fail",
                              "; ".join(f"{n} {i} (needs {p})" for n, i, p in strict),
                              "The saved model needs the exact versions: " + fix))
    if loose:
        results.append(_check("package_versions", "packages", "warn",
                              "; ".join(f"{n} {i} (pinned {p})" for n, i, p in loose), fix))
    return results


def check_config(root: Path, env: dict):
    results = []
    env_path = root / ".env"
    if not env_path.exists():
        results.append(_check("env_file", "config", "fail", ".env not found",
                              "copy .env.example .env, then set NEO4J_PASSWORD and OLLAMA_MODEL."))
    else:
        results.append(_check("env_file", "config", "pass", ".env present (values not shown)"))
    unset = [k for k in REQUIRED_ENV if not (env.get(k) or "").strip()]
    if unset:
        results.append(_check("required_env", "config", "fail", f"not set: {', '.join(unset)}",
                              "Fill these in .env (see the table in README.md -> Configuration)."))
    else:
        results.append(_check("required_env", "config", "pass", f"set: {', '.join(REQUIRED_ENV)}"))
    password = (env.get("NEO4J_PASSWORD") or "").strip()
    if password and is_placeholder(password):
        results.append(_check("neo4j_password", "config", "fail", "NEO4J_PASSWORD is still the placeholder",
                              "Put the password of YOUR Neo4j instance in .env."))
    example = read_env_file(root / ".env.example")
    documented = set(example) | set(re.findall(r"^#\s*([A-Z][A-Z0-9_]+)=",
                                                  (root / ".env.example").read_text(encoding="utf-8")
                                                  if (root / ".env.example").exists() else "", re.M))
    undocumented = sorted(env_vars_read_by_code(root) - documented)
    if undocumented:
        results.append(_check("env_example_complete", "config", "fail",
                              f"read by code but missing from .env.example: {', '.join(undocumented)}",
                              "Add them to .env.example with a placeholder and a comment."))
    else:
        results.append(_check("env_example_complete", "config", "pass",
                              "every variable the code reads is documented in .env.example"))
    return results


def check_repo(root: Path):
    results = []
    gitignore = (root / ".gitignore").read_text(encoding="utf-8").splitlines() if (root / ".gitignore").exists() else []
    lines = {l.strip() for l in gitignore}
    not_ignored = [p for p in MUST_IGNORE if p not in lines and p.rstrip("/") not in lines]
    results.append(_check("gitignore", "repo", "fail" if not_ignored else "pass",
                          f"not ignored: {', '.join(not_ignored)}" if not_ignored else ".env, .venv/ and logs/ are git-ignored",
                          "Add them to .gitignore." if not_ignored else ""))
    tracked = _git(root, "ls-files")
    if tracked is None:
        results.append(_check("no_secrets_tracked", "repo", "skip", "not a git checkout"))
        return results
    tracked_files = tracked.splitlines()
    bad = [f for f in tracked_files if Path(f).name == ".env" or f.endswith((".pem", ".key"))]
    leaked = []
    secret_line = re.compile(r"^\s*(NEO4J_PASSWORD|[A-Z_]*API_KEY|[A-Z_]*TOKEN)[ \t]*=[ \t]*(\S+)", re.M)
    for f in tracked_files:
        if not f.endswith((".py", ".md", ".txt", ".env.example", ".example", ".ps1", ".sh", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg")):
            continue
        try:
            text = (root / f).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in secret_line.finditer(text):
            if not is_placeholder(m.group(2)):
                leaked.append(f"{f}: {m.group(1)}")
    problems = bad + leaked
    results.append(_check("no_secrets_tracked", "repo", "fail" if problems else "pass",
                          f"possible secrets in git: {', '.join(problems)}" if problems
                          else f"{len(tracked_files)} tracked files, no .env or credential values",
                          "Remove the file from git (git rm --cached) and rotate the password." if problems else ""))
    return results


def check_artifacts(root: Path):
    results = []
    model = Path(os.getenv("ML_MODEL_PATH") or root / "ml" / "credit_risk_model.joblib")
    if not model.exists():
        results.append(_check("ml_model", "artifacts", "fail", f"{model.name} not found",
                              "python scripts/build_artifacts.py --ml   (needs requirements-notebook.txt)"))
    else:
        try:
            sys.path.insert(0, str(root))
            from tools.ml_tool import predict_credit_risk
            out = predict_credit_risk(dict(SAMPLE_APPLICANT))
            ok = out.get("status") == "ok" or "default_probability" in json.dumps(out)
            results.append(_check("ml_model", "artifacts", "pass" if ok else "fail",
                                  f"{model.name} loads; sample estimate -> {out.get('risk_label', out.get('status'))}",
                                  "" if ok else "Reinstall the pinned scikit-learn/xgboost versions."))
        except Exception as exc:  # noqa: BLE001 - report, never crash the checker
            results.append(_check("ml_model", "artifacts", "fail", f"model does not load: {type(exc).__name__}",
                                  "pip install -r requirements.txt (exact scikit-learn/xgboost versions)."))

    db = root / "rag" / "chroma_store" / "chroma.sqlite3"
    if not db.exists():
        results.append(_check("chroma_store", "artifacts", "fail", "rag/chroma_store is empty",
                              "python scripts/build_artifacts.py --chroma  (Ollama must be running)"))
    else:
        try:
            con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
            row = con.execute(
                "SELECT count(*) FROM embeddings e JOIN segments s ON e.segment_id = s.id "
                "JOIN collections c ON s.collection = c.id WHERE c.name = 'lending_docs'").fetchone()
            con.close()
            count = row[0] if row else 0
            results.append(_check("chroma_store", "artifacts", "pass" if count else "fail",
                                  f"collection lending_docs: {count} chunks",
                                  "" if count else "python scripts/build_artifacts.py --chroma --rebuild"))
        except sqlite3.Error as exc:
            results.append(_check("chroma_store", "artifacts", "fail", f"cannot read store: {exc}",
                                  "python scripts/build_artifacts.py --chroma --rebuild"))

    register = root / "rag" / "source_register.csv"
    if register.exists():
        with open(register, encoding="utf-8") as f:
            names = [r["file_name"] for r in csv.DictReader(f)]
        missing = [n for n in names if not (root / "rag" / "corpus" / n).exists()]
        results.append(_check("rag_corpus", "artifacts", "fail" if missing else "pass",
                              f"missing PDFs: {missing}" if missing else f"{len(names)} registered PDFs present",
                              "Restore rag/corpus from the repository." if missing else ""))
    dataset = root / "ml" / "credit_risk_dataset.csv"
    results.append(_check("ml_dataset", "artifacts", "pass" if dataset.exists() else "warn",
                          "ml/credit_risk_dataset.csv present" if dataset.exists() else "dataset missing (only needed to retrain)",
                          "" if dataset.exists() else "Download it from Kaggle (see ml/README.md)."))
    return results


def _http_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - local URL from config
        return json.loads(resp.read().decode("utf-8"))


def probe_ollama(env):
    base = (env.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    tags = _http_json(f"{base}/api/tags")
    return base, {m.get("name", "") for m in tags.get("models", [])}


def probe_neo4j(env):
    from neo4j import GraphDatabase
    with GraphDatabase.driver(env["NEO4J_URI"], auth=(env["NEO4J_USER"], env["NEO4J_PASSWORD"]),
                              connection_timeout=5) as driver:
        records, _, _ = driver.execute_query(
            "MATCH (n {seed: $tag}) OPTIONAL MATCH (n)-[r]->() "
            "RETURN count(DISTINCT n) AS nodes, count(r) AS rels",
            tag=SEED_TAG, database_=env.get("NEO4J_DATABASE") or "neo4j", routing_="r")
    return {"nodes": records[0]["nodes"], "rels": records[0]["rels"]}


def _has_model(names, wanted):
    wanted = wanted.strip()
    return any(n == wanted or n == f"{wanted}:latest" or n.split(":")[0] == wanted for n in names)


def check_services(env, probes):
    results = []
    try:
        base, names = probes["ollama"](env)
        results.append(_check("ollama", "services", "pass", f"reachable at {base}"))
        for var, default in (("OLLAMA_MODEL", ""), ("OLLAMA_EMBED_MODEL", "nomic-embed-text")):
            wanted = (env.get(var) or default).strip()
            if not wanted:
                continue
            ok = _has_model(names, wanted)
            results.append(_check(f"ollama_model:{wanted}", "services", "pass" if ok else "fail",
                                  f"{var}={wanted} {'pulled' if ok else 'not pulled'}",
                                  "" if ok else f"ollama pull {wanted}"))
    except Exception as exc:  # noqa: BLE001
        results.append(_check("ollama", "services", "fail", f"not reachable ({type(exc).__name__})",
                              "Start Ollama (tray app or `ollama serve`)."))
    if not all((env.get(k) or "").strip() for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")):
        results.append(_check("neo4j", "services", "skip", "Neo4j settings missing in .env"))
        return results
    try:
        counts = probes["neo4j"](env)
        results.append(_check("neo4j", "services", "pass", f"connected to {env['NEO4J_URI']}"))
        seeded = counts == EXPECTED_GRAPH
        results.append(_check("neo4j_seed", "services", "pass" if seeded else "fail",
                              f"{counts['nodes']} nodes / {counts['rels']} relationships tagged {SEED_TAG}",
                              "" if seeded else "python scripts/build_artifacts.py --graph"))
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        hint = ("Check NEO4J_USER/NEO4J_PASSWORD in .env." if "Auth" in name
                else "Start your Neo4j instance (Neo4j Desktop: Start, or `neo4j console`).")
        results.append(_check("neo4j", "services", "fail", f"cannot connect ({name})", hint))
    return results


def check_agent(root: Path):
    try:
        sys.path.insert(0, str(root))
        from scripts.architecture import compare_with_code
        diff = compare_with_code()
    except Exception as exc:  # noqa: BLE001
        return [_check("agent_import", "agent", "fail", f"agent.graph does not import: {type(exc).__name__}: {exc}",
                       "pip install -r requirements.txt, then python -c \"import agent.graph\"")]
    results = [_check("agent_import", "agent", "pass", "agent.graph compiles the LangGraph")]
    results.append(_check("architecture_matches_code", "agent", "pass" if not diff else "fail",
                          "docs/architecture.svg matches the compiled graph and tool registry" if not diff
                          else "; ".join(diff),
                          "" if not diff else "Update docs/architecture.svg, then python scripts/render_architecture.py"))
    return results


def run_checks(root: Path = ROOT, offline: bool = False, probes: dict | None = None,
               env: dict | None = None) -> dict:
    """Run every check and return the report described in the module docstring."""
    root = Path(root)
    if env is None:
        env = {**read_env_file(root / ".env"),
               **{k: v for k, v in os.environ.items() if k.startswith(("NEO4J_", "OLLAMA_"))}}
    probes = {"ollama": probe_ollama, "neo4j": probe_neo4j, **(probes or {})}
    checks = []
    checks += check_python()
    checks += check_packages(root)
    checks += check_config(root, env)
    checks += check_repo(root)
    checks += check_artifacts(root)
    checks += check_agent(root)
    if offline:
        checks.append(_check("services", "services", "skip", "--offline: Ollama and Neo4j not contacted"))
    else:
        checks += check_services(env, probes)
    counts = {s: sum(c["status"] == s for c in checks) for s in ("pass", "warn", "fail", "skip")}
    return {"ready": counts["fail"] == 0, "counts": counts, "checks": checks}


ICONS = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "skip": "SKIP"}


def format_report(report: dict) -> str:
    lines = ["Credit Risk Assessment Assistant - release check", ""]
    for c in report["checks"]:
        lines.append(f"[{ICONS[c['status']]}] {c['category']:<9} {c['name']:<28} {c['detail']}")
        if c["fix"] and c["status"] in ("fail", "warn"):
            lines.append(f"{'':>17}fix: {c['fix']}")
    n = report["counts"]
    lines += ["", f"{n['pass']} passed, {n['warn']} warnings, {n['fail']} failed, {n['skip']} skipped",
              "READY: the demo can run." if report["ready"] else
              "NOT READY: fix the FAIL lines above (setup failures, not agent errors)."]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--offline", action="store_true", help="do not contact Ollama or Neo4j")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = run_checks(offline=args.offline)
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
