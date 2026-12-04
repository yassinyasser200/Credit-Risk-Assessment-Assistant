"""Service status checks shown in the UI (System view and the header status lights).

These are infrastructure pings only (is Ollama up, does the Chroma store hold chunks, can we
reach Neo4j, is the model file present). They never answer a user question - all answers go
through the agent.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROMA_SQLITE = ROOT / "rag" / "chroma_store" / "chroma.sqlite3"
COLLECTION = "lending_docs"
CACHE_SECONDS = 8

_cache: dict = {"at": 0.0, "data": None}
_lock = threading.Lock()


def _ollama_base() -> str:
    return (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip().rstrip("/")


def check_llm() -> dict:
    model = (os.getenv("OLLAMA_MODEL") or "").strip()
    embed = (os.getenv("OLLAMA_EMBED_MODEL") or "nomic-embed-text").strip()
    base = _ollama_base()
    if not model:
        return {"status": "down", "detail": "OLLAMA_MODEL is not set in .env.", "model": None,
                "embed_model": embed}
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2.5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return {"status": "down", "detail": f"Ollama is not reachable at {base}.", "model": model,
                "embed_model": embed}
    names = {m.get("name", "") for m in tags.get("models", [])}

    def present(name):
        return any(n == name or n.split(":")[0] == name or n == f"{name}:latest" for n in names)

    missing = [n for n in (model, embed) if not present(n)]
    if missing:
        return {"status": "degraded", "detail": f"Ollama is running but these models are not pulled: "
                f"{', '.join(missing)}.", "model": model, "embed_model": embed}
    return {"status": "up", "detail": "Ollama is running and both models are available.",
            "model": model, "embed_model": embed}


def check_chroma() -> dict:
    if not CHROMA_SQLITE.exists():
        return {"status": "down", "detail": "rag/chroma_store is missing. Run: python -m rag.ingest",
                "chunks": 0}
    try:
        con = sqlite3.connect(f"file:{CHROMA_SQLITE.as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute(
                "SELECT COUNT(*) FROM embeddings e JOIN segments s ON e.segment_id = s.id "
                "JOIN collections c ON s.collection = c.id WHERE c.name = ?", (COLLECTION,)).fetchone()
        finally:
            con.close()
        count = int(row[0]) if row else 0
    except sqlite3.Error:
        return {"status": "degraded", "detail": "The Chroma store exists but could not be read.",
                "chunks": None}
    if count == 0:
        return {"status": "down", "detail": "The Chroma collection is empty. Run: python -m rag.ingest",
                "chunks": 0}
    return {"status": "up", "detail": f"Collection '{COLLECTION}' holds {count} chunks.",
            "chunks": count}


def check_neo4j() -> dict:
    uri, user, pwd = os.getenv("NEO4J_URI"), os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")
    if not (uri and user and pwd):
        return {"status": "down", "detail": "NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD are not set.",
                "nodes": None}
    try:
        from neo4j import GraphDatabase

        with GraphDatabase.driver(uri, auth=(user, pwd), connection_timeout=3,
                                  max_transaction_retry_time=1) as driver:
            records, _, _ = driver.execute_query(
                "MATCH (n {seed: 'demo_v1'}) RETURN count(n) AS nodes",
                database_=os.getenv("NEO4J_DATABASE") or "neo4j", routing_="r")
        nodes = records[0]["nodes"] if records else 0
    except Exception:
        return {"status": "down", "detail": "Cannot reach Neo4j. Is the instance running and are "
                "the credentials right?", "nodes": None}
    if not nodes:
        return {"status": "degraded", "detail": "Neo4j is up but the demo graph is not seeded. Run: "
                "python -m knowledge_graph.seed_graph", "nodes": 0}
    return {"status": "up", "detail": f"Demo graph loaded ({nodes} nodes).", "nodes": nodes}


def check_model() -> dict:
    path = Path(os.getenv("ML_MODEL_PATH") or ROOT / "ml" / "credit_risk_model.joblib")
    if not path.exists():
        return {"status": "down", "detail": f"Model file not found: {path.name}", "size_kb": None}
    return {"status": "up", "detail": f"{path.name} present.", "size_kb": round(path.stat().st_size / 1024)}


def check_agent() -> dict:
    from ui.agent_client import AgentUnavailable, _load

    try:
        _load()
    except AgentUnavailable as exc:
        return {"status": "down", "detail": f"The agent package could not be loaded ({exc})."}
    return {"status": "up", "detail": "LangGraph agent loaded (run_agent)."}


def all_status(force: bool = False) -> dict:
    with _lock:
        if not force and _cache["data"] and time.time() - _cache["at"] < CACHE_SECONDS:
            return _cache["data"]
    data = {
        "agent": check_agent(),
        "llm": check_llm(),
        "chromadb": check_chroma(),
        "neo4j": check_neo4j(),
        "ml_model": check_model(),
        "checked_at": time.time(),
    }
    with _lock:
        _cache.update(at=time.time(), data=data)
    return data
