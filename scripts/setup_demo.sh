#!/usr/bin/env bash
# One-command demo bootstrap for macOS / Linux (Member 7). Safe to re-run.
#   bash scripts/setup_demo.sh            # set up and check
#   bash scripts/setup_demo.sh --launch   # ... then start the web UI
# Manual steps are printed, never hidden: your Neo4j password in .env, installing Ollama,
# and creating/starting a Neo4j instance.
set -euo pipefail
cd "$(dirname "$0")/.."

LAUNCH=0; SKIP_TESTS=0
for arg in "$@"; do
  case "$arg" in
    --launch) LAUNCH=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

step()   { printf '\n[%s/7] %s\n' "$1" "$2"; }
ok()     { printf '      OK  %s\n' "$1"; }
manual() { printf '  MANUAL  %s\n' "$1"; }
envval() { local v; v=$(grep -E "^[[:space:]]*$1[[:space:]]*=" .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"' \r"); echo "${v:-$2}"; }
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

step 1 "Python environment"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Python 3.10 - 3.13 not found."; exit 1; }
[ -x .venv/bin/python ] || { "$PY" -m venv .venv; ok "created .venv"; }
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install -r requirements.txt --quiet
ok "pinned dependencies installed"

step 2 "Configuration (.env)"
if [ ! -f .env ]; then
  cp .env.example .env
  manual "Created .env from .env.example. Set NEO4J_PASSWORD to YOUR Neo4j password, then re-run."
  exit 1
fi
case "$(envval NEO4J_PASSWORD '')" in ''|change-me|changeme|password)
  manual "NEO4J_PASSWORD in .env is still a placeholder. Set it, then re-run."; exit 1 ;;
esac
ok ".env present (values not printed)"

step 3 "Ollama (LLM + embeddings)"
OLLAMA_URL="$(envval OLLAMA_BASE_URL http://localhost:11434)"
UP=0; curl -fsS -m 3 "$OLLAMA_URL/api/tags" >/dev/null 2>&1 && UP=1
if [ $UP = 0 ] && command -v ollama >/dev/null; then (ollama serve >/dev/null 2>&1 &); sleep 4; curl -fsS -m 3 "$OLLAMA_URL/api/tags" >/dev/null 2>&1 && UP=1; fi
if [ $UP = 1 ]; then
  for m in "$(envval OLLAMA_MODEL qwen3:8b)" "$(envval OLLAMA_EMBED_MODEL nomic-embed-text)"; do
    if curl -fsS "$OLLAMA_URL/api/tags" | grep -q "\"name\":\"$m"; then ok "model $m present"
    elif command -v ollama >/dev/null; then ollama pull "$m"; else manual "run: ollama pull $m"; fi
  done
else manual "Ollama is not running/installed: https://ollama.com/download"; fi

step 4 "Neo4j (lending-policy graph)"
NEO_PORT="$(envval NEO4J_URI bolt://localhost:7687 | sed -E 's/.*:([0-9]+)$/\1/')"
NEO_UP=0; port_open "$NEO_PORT" && NEO_UP=1
if [ $NEO_UP = 1 ]; then ok "Neo4j listening on port $NEO_PORT"
else manual "Start Neo4j (Neo4j Desktop: create a 5.x instance with the password from .env, click Start;"
     manual "or a Community server: <neo4j>/bin/neo4j console)."; fi

step 5 "Artifacts (scripts/build_artifacts.py)"
[ $UP = 1 ] && .venv/bin/python scripts/build_artifacts.py --chroma || manual "skipped ChromaDB check: needs Ollama"
[ $NEO_UP = 1 ] && .venv/bin/python scripts/build_artifacts.py --graph || manual "skipped graph seed: python scripts/build_artifacts.py --graph"

step 6 "Release check and tests"
READY=1
.venv/bin/python scripts/check_release.py || READY=0
if [ $SKIP_TESTS = 0 ]; then .venv/bin/python -m pytest -q || READY=0; fi

step 7 "Launch"
if [ $READY = 0 ]; then echo "  Not ready yet: fix the FAIL / MANUAL lines above and re-run."; exit 1; fi
if [ $LAUNCH = 1 ]; then .venv/bin/python app.py
else ok "Everything is ready: .venv/bin/python app.py  ->  http://127.0.0.1:$(envval UI_PORT 8501)"; fi
