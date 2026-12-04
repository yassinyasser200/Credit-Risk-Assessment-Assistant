"""Per-browser-session storage of the agent conversation state.

The agent is stateless between calls: ``run_agent(text, conversation_state)`` returns
``result["state"]`` and the caller must pass it back on the next turn. This module keeps that
state per UI session so a clarification turn (``ask_user`` -> user supplies missing fields)
resumes *the same* conversation. It also records every turn so the session can be exported as an
auditable report.

Storage is in memory (one process). It is a demo prototype: nothing is written to disk and no
personal data is persisted.
"""

from __future__ import annotations

import copy
import threading
import time
import uuid
from dataclasses import dataclass, field

MAX_SESSIONS = 200
SESSION_TTL_SECONDS = 6 * 60 * 60


def _now() -> float:
    return time.time()


@dataclass
class UISession:
    session_id: str
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)
    conversation_state: dict | None = None   # exactly what run_agent returned as result["state"]
    turns: list = field(default_factory=list)  # [{"user": {...}, "view": {...}}]
    scenarios: list = field(default_factory=list)
    busy: bool = False

    @property
    def pending_fields(self) -> list:
        state = self.conversation_state or {}
        return list(state.get("missing_fields") or [])

    def summary(self) -> dict:
        state = self.conversation_state or {}
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "turn_count": len(self.turns),
            "message_count": len(state.get("messages") or []),
            "pending_fields": self.pending_fields,
            "scenario_count": len(self.scenarios),
        }


class SessionStore:
    """Thread-safe in-memory store. One agent call at a time per session."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, ttl: int = SESSION_TTL_SECONDS):
        self._sessions: dict[str, UISession] = {}
        self._lock = threading.RLock()
        self.max_sessions = max_sessions
        self.ttl = ttl

    def _evict(self):
        cutoff = _now() - self.ttl
        for sid in [s for s, v in self._sessions.items() if v.updated_at < cutoff]:
            del self._sessions[sid]
        while len(self._sessions) >= self.max_sessions:
            oldest = min(self._sessions.values(), key=lambda s: s.updated_at)
            del self._sessions[oldest.session_id]

    def create(self) -> UISession:
        with self._lock:
            self._evict()
            session = UISession(session_id=uuid.uuid4().hex)
            self._sessions[session.session_id] = session
            return session

    def get(self, session_id: str | None) -> UISession | None:
        if not session_id:
            return None
        with self._lock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None) -> UISession:
        with self._lock:
            return self.get(session_id) or self.create()

    def reset(self, session_id: str) -> UISession:
        with self._lock:
            self._sessions.pop(session_id, None)
            session = UISession(session_id=session_id)
            self._sessions[session_id] = session
            return session

    def begin(self, session: UISession) -> bool:
        """Mark the session busy. False if an agent call is already running for it."""
        with self._lock:
            if session.busy:
                return False
            session.busy = True
            return True

    def end(self, session: UISession):
        with self._lock:
            session.busy = False
            session.updated_at = _now()

    def snapshot_state(self, session: UISession) -> dict | None:
        """A deep copy of the saved state, so the agent can never mutate the stored one."""
        with self._lock:
            return copy.deepcopy(session.conversation_state)

    def record_turn(self, session: UISession, user_entry: dict, view: dict, new_state: dict | None):
        with self._lock:
            if new_state is not None:
                session.conversation_state = new_state
            session.turns.append({"user": user_entry, "view": view, "at": _now()})
            session.updated_at = _now()

    def record_failure(self, session: UISession, user_entry: dict, view: dict):
        """A failed call is shown and exported, but the saved conversation state is untouched,
        so the user can simply retry."""
        with self._lock:
            session.turns.append({"user": user_entry, "view": view, "at": _now(), "failed": True})
            session.updated_at = _now()

    def record_scenario(self, session: UISession, scenario: dict):
        with self._lock:
            session.scenarios.append({**scenario, "at": _now()})
            session.updated_at = _now()


STORE = SessionStore()
