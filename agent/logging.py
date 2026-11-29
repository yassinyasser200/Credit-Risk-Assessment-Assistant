"""Structured action log (JSON lines). Sensitive values are redacted, no reasoning is stored."""

import json
import os
from datetime import datetime, timezone

LOG_PATH = os.getenv("AGENT_LOG") or "logs/agent_log.jsonl"
SENSITIVE_KEYS = {"name", "id", "email", "phone", "password", "api_key", "token",
                  "person_income", "loan_amnt"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: "[redacted]" if k.lower() in SENSITIVE_KEYS else _sanitize(v)
                for k, v in obj.items()}
    return obj


def log_action(state, action, tool_name=None, tool_input=None, status="ok",
         summary="", error_code=None, extra=None):
    record = {
        "timestamp": _now(),
        "run_id": state["run_id"],
        "iteration": state["iteration_count"],
        "selected_action": action,
        "tool_name": tool_name,
        "sanitized_input": _sanitize(tool_input or {}),
        "status": status,
        "output_summary": summary[:200],
        "error_code": error_code,
        **(extra or {}),
    }
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
