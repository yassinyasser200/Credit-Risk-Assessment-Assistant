"""The single doorway from the UI into the LangGraph agent.

Integration contract (Member 4 -> Member 5):

    from agent.graph import run_agent
    result = run_agent(user_text, conversation_state)
    # result = {response, state, iteration_count, action_log, missing_fields}

The UI never imports ``tools.*`` (ML / ChromaDB / Neo4j). Everything the user sees about a tool
comes from ``result["state"]["tool_results"]`` and ``result["action_log"]``.

The agent module is imported lazily, so the web server still starts (and can show a recoverable
"agent unavailable" message) when a dependency such as Ollama or Neo4j is missing.
"""

from __future__ import annotations

import threading
from typing import Callable

AgentFn = Callable[[str, dict | None], dict]

_agent_fn: AgentFn | None = None
_import_error: str | None = None
_lock = threading.Lock()


class AgentUnavailable(RuntimeError):
    """The agent package could not be imported (missing dependency or configuration)."""


def set_agent(fn: AgentFn | None):
    """Inject an agent function (tests use a fake one). ``None`` restores the real agent."""
    global _agent_fn, _import_error
    with _lock:
        _agent_fn = fn
        _import_error = None


def _load() -> AgentFn:
    global _agent_fn, _import_error
    with _lock:
        if _agent_fn is not None:
            return _agent_fn
        try:
            from agent.graph import run_agent  # Member 4's public API
        except Exception as exc:  # pragma: no cover - depends on the environment
            _import_error = f"{type(exc).__name__}: {exc}"
            raise AgentUnavailable(_import_error) from exc
        _agent_fn = run_agent
        return _agent_fn


def agent_import_error() -> str | None:
    return _import_error


def call_agent(user_text: str, conversation_state: dict | None) -> dict:
    """Call ``run_agent`` and check that the result keeps the documented shape."""
    fn = _load()
    result = fn(user_text, conversation_state)
    if not isinstance(result, dict) or "response" not in result or "state" not in result:
        raise ValueError("The agent returned an unexpected result shape.")
    result.setdefault("action_log", [])
    result.setdefault("missing_fields", [])
    result.setdefault("iteration_count", 0)
    return result
