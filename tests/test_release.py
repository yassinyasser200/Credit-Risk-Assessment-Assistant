"""Release / reproducibility checks (Member 7).

Success paths: the diagram matches the compiled graph, configuration is documented, a healthy
environment is reported READY. Failure paths: a wrong diagram, a missing .env, a placeholder
password, stopped services and a committed password are each reported as setup failures with a fix.
None of these tests needs Ollama or Neo4j.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import architecture  # noqa: E402
import build_artifacts  # noqa: E402
import check_release  # noqa: E402

HEALTHY_ENV = {"NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "neo4j",
               "NEO4J_PASSWORD": "test-only-password", "OLLAMA_MODEL": "qwen3:8b",
               "OLLAMA_EMBED_MODEL": "nomic-embed-text"}


def healthy_probes():
    return {"ollama": lambda env: ("http://localhost:11434", {"qwen3:8b", "nomic-embed-text:latest"}),
            "neo4j": lambda env: dict(check_release.EXPECTED_GRAPH)}


def by_name(checks):
    return {c["name"]: c for c in checks}


# ---------------------------------------------------------------- architecture diagram

def test_architecture_diagram_matches_compiled_graph():
    assert architecture.compare_with_code() == []


def test_architecture_spec_covers_loop_and_all_tools():
    spec = architecture.diagram_spec()
    assert ("tools", "decision", True) in spec["edges"]        # iteration loop
    assert ("tools", "finalize", True) in spec["edges"]        # cycle cap
    assert spec["tools"] == {"predict_credit_risk", "search_lending_docs", "query_lending_graph"}
    assert spec["max_iterations"] == 5


def test_wrong_diagram_is_detected(tmp_path):
    svg = (ROOT / "docs" / "architecture.svg").read_text(encoding="utf-8")
    broken = svg.replace('data-edge="tools->decision"', 'data-edge="tools->ask"')
    broken = broken.replace('data-max-iterations="5"', 'data-max-iterations="3"')
    path = tmp_path / "architecture.svg"
    path.write_text(broken, encoding="utf-8")
    diffs = architecture.compare_with_code(path)
    assert any("('tools', 'decision', True)" in d for d in diffs)
    assert any("cycle limit" in d for d in diffs)


def test_rendered_diagram_files_exist():
    for name in ("architecture.svg", "architecture.png", "architecture.pdf"):
        assert (ROOT / "docs" / name).stat().st_size > 10_000, name


# ---------------------------------------------------------------- configuration

def test_env_example_documents_every_variable_the_code_reads():
    example_text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in check_release.env_vars_read_by_code(ROOT):
        assert f"{name}=" in example_text, f"{name} missing from .env.example"


def test_env_example_contains_no_real_secret():
    values = check_release.read_env_file(ROOT / ".env.example")
    assert check_release.is_placeholder(values["NEO4J_PASSWORD"])


def test_gitignore_protects_env_and_local_state():
    lines = {l.strip() for l in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for entry in (".env", ".venv/", "logs/"):
        assert entry in lines


def test_every_runtime_requirement_is_pinned():
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            assert "==" in line, f"not pinned: {line}"
    pins = check_release.pinned_requirements(ROOT / "requirements.txt")
    assert pins["scikit-learn"] == "1.9.1" and pins["xgboost"] == "3.2.0"  # the saved model needs these


# ---------------------------------------------------------------- release check: success

def test_healthy_environment_is_ready():
    report = check_release.run_checks(ROOT, probes=healthy_probes(), env=HEALTHY_ENV)
    checks = by_name(report["checks"])
    assert checks["ollama"]["status"] == "pass"
    assert checks["neo4j_seed"]["status"] == "pass"
    assert checks["architecture_matches_code"]["status"] == "pass"
    assert checks["ml_model"]["status"] == "pass"
    assert checks["chroma_store"]["status"] == "pass"
    failing = [c for c in report["checks"] if c["status"] == "fail" and c["name"] != "env_file"]
    assert failing == []                      # env_file depends on the developer's own .env
    assert set(report["counts"]) == {"pass", "warn", "fail", "skip"}
    for c in report["checks"]:
        assert set(c) == {"name", "category", "status", "detail", "fix"}


def test_report_never_prints_secret_values():
    report = check_release.run_checks(ROOT, probes=healthy_probes(), env=HEALTHY_ENV)
    assert "test-only-password" not in check_release.format_report(report)
    assert "test-only-password" not in str(report)


# ---------------------------------------------------------------- release check: failures

def test_missing_env_file_and_values_are_setup_failures(tmp_path):
    shutil.copy(ROOT / ".env.example", tmp_path / ".env.example")
    checks = by_name(check_release.check_config(tmp_path, env={}))
    assert checks["env_file"]["status"] == "fail"
    assert "copy .env.example .env" in checks["env_file"]["fix"]
    assert checks["required_env"]["status"] == "fail"
    assert "NEO4J_PASSWORD" in checks["required_env"]["detail"]


def test_placeholder_password_is_rejected(tmp_path):
    shutil.copy(ROOT / ".env.example", tmp_path / ".env.example")
    (tmp_path / ".env").write_text("x=1\n", encoding="utf-8")
    env = {**HEALTHY_ENV, "NEO4J_PASSWORD": "change-me"}
    checks = by_name(check_release.check_config(tmp_path, env=env))
    assert checks["neo4j_password"]["status"] == "fail"


def test_stopped_services_are_setup_failures_with_fixes():
    def down(env):
        raise ConnectionRefusedError("connection refused")

    report = check_release.run_checks(ROOT, probes={"ollama": down, "neo4j": down}, env=HEALTHY_ENV)
    checks = by_name(report["checks"])
    assert report["ready"] is False
    assert checks["ollama"]["status"] == "fail" and "Start Ollama" in checks["ollama"]["fix"]
    assert checks["neo4j"]["status"] == "fail" and "Neo4j" in checks["neo4j"]["fix"]
    assert "NOT READY" in check_release.format_report(report)


def test_unseeded_graph_and_unpulled_model_are_reported():
    probes = {"ollama": lambda env: ("http://localhost:11434", {"nomic-embed-text:latest"}),
              "neo4j": lambda env: {"nodes": 0, "rels": 0}}
    checks = by_name(check_release.check_services(HEALTHY_ENV, probes))
    assert checks["ollama_model:qwen3:8b"]["fix"] == "ollama pull qwen3:8b"
    assert checks["neo4j_seed"]["status"] == "fail"
    assert "--graph" in checks["neo4j_seed"]["fix"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_committed_password_is_caught(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text(".env\n.venv/\nlogs/\n", encoding="utf-8")
    (tmp_path / "settings.txt").write_text("NEO4J_PASSWORD=hunter2-real\n", encoding="utf-8")
    git("add", ".")
    checks = by_name(check_release.check_repo(tmp_path))
    assert checks["no_secrets_tracked"]["status"] == "fail"
    assert "settings.txt" in checks["no_secrets_tracked"]["detail"]
    assert "hunter2-real" not in checks["no_secrets_tracked"]["detail"]


def test_repository_itself_tracks_no_secrets():
    checks = by_name(check_release.check_repo(ROOT))
    assert checks["no_secrets_tracked"]["status"] in {"pass", "skip"}


# ---------------------------------------------------------------- setup failure vs tool error

def test_tool_level_error_is_an_envelope_not_a_crash(monkeypatch):
    """Without Neo4j settings the TOOL returns a structured error the agent can explain,
    while check_release reports the same situation as a setup failure before the demo."""
    from tools.registry import load_tools

    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    result = load_tools()["query_lending_graph"](intent="list_products", parameters={})
    assert result["status"] == "error"
    assert result["data"]["code"] in {"CONFIG_MISSING", "DATABASE_UNAVAILABLE"}

    checks = by_name(check_release.check_services({}, healthy_probes()))
    assert checks["neo4j"]["status"] == "skip"


def test_build_artifacts_without_arguments_prints_help():
    assert build_artifacts.main([]) == 2
