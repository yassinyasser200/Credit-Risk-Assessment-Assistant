"""Credit Risk Assessment Assistant - web UI (Member 5: User Interface & Input Validation).

Run:   python app.py            (then open http://127.0.0.1:8501)
   or: uvicorn app:app --port 8501

The server is a thin layer between the browser and the LangGraph agent:

    browser  --POST /api/chat-->  validate input  -->  run_agent(text, saved_state)
             <--display view---   ui.components.build_view(result)  <--

It never calls the ML, ChromaDB or Neo4j tools itself (see ui/agent_client.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                      # the agent writes logs/agent_log.jsonl relative to the cwd
load_dotenv(ROOT / ".env")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from ui import health, insights  # noqa: E402
from ui.agent_client import AgentUnavailable, call_agent  # noqa: E402
from ui.components import (DISCLAIMER, build_view, error_view,  # noqa: E402
                           session_report_markdown)
from ui.input_forms import (FIELD_ORDER, changed_fields, compose_applicant_message,  # noqa: E402
                            compose_field_message, field_schema, validate_fields,
                            validate_message)
from ui.session_state import STORE, UISession  # noqa: E402

STATIC = ROOT / "ui" / "static"
MAX_CYCLES = 5

EXAMPLES = [
    {"label": "Risk estimate", "tool": "ml",
     "text": "Estimate risk: income 45000, 3 years employed, loan 12000 at 13.5%, 4 years credit "
             "history, rent, education loan, no previous default."},
    {"label": "Clarification", "tool": "ml",
     "text": "Estimate my risk: income 45000, loan 12000, I rent."},
    {"label": "Policy search", "tool": "rag",
     "text": "Why does debt-to-income ratio matter to lenders?"},
    {"label": "Graph documents", "tool": "neo4j",
     "text": "What documents does the personal loan require?"},
    {"label": "Graph policies", "tool": "neo4j",
     "text": "What are the eligibility conditions and policies for the business loan?"},
    {"label": "Multi-tool", "tool": "multi",
     "text": "Income 60000, 5 years employed, loan 20000 at 11%, 6 years credit history, mortgage, "
             "debt consolidation, no previous default. How risky is this applicant and which "
             "lending principles apply?"},
]

GRAPH_OVERVIEW_PROMPT = "How are products, conditions, documents, and policies connected?"

# Telemetry off: the UI sends nothing anywhere, and ChromaDB's OpenTelemetry pin clashes with
# FastAPI's built-in instrumentation.
app = FastAPI(title="Credit Risk Assessment Assistant UI", version="1.0.0",
              docs_url="/api/docs", redoc_url=None,
              telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False})
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    """Browsers revalidate UI files on every load (ETag), so an update is never hidden by cache."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# --------------------------------------------------------------------------- helpers

async def _json(request: Request) -> dict:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def _invalid(message: str, errors: dict | None = None, status: int = 422) -> JSONResponse:
    return JSONResponse({"ok": False, "kind": "validation", "message": message,
                         "errors": errors or {}}, status_code=status)


def _session_payload(session: UISession) -> dict:
    return session.summary()


async def _run_turn(session: UISession, text: str, user_entry: dict) -> JSONResponse:
    """Call the agent with the saved state and record the turn. Failures are recoverable."""
    if not STORE.begin(session):
        return _invalid("The assistant is still working on your previous message.", status=409)
    try:
        state = STORE.snapshot_state(session)
        try:
            result = await run_in_threadpool(call_agent, text, state)
        except AgentUnavailable:
            view = error_view("AGENT_UNAVAILABLE",
                              "The agent could not be started in this environment (a dependency is "
                              "missing). Check the System view, fix the service and retry.",
                              sent_message=text)
            STORE.record_failure(session, user_entry, view)
            return JSONResponse({**view, "session": _session_payload(session)})
        except Exception:
            view = error_view("AGENT_ERROR",
                              "The assistant hit an unexpected error while answering. Your "
                              "conversation is kept, so you can retry.", sent_message=text)
            STORE.record_failure(session, user_entry, view)
            return JSONResponse({**view, "session": _session_payload(session)})

        view = build_view(result, sent_message=text)
        STORE.record_turn(session, user_entry, view, result.get("state"))
        return JSONResponse({**view, "session": _session_payload(session)})
    finally:
        STORE.end(session)


# --------------------------------------------------------------------------- pages

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")


# --------------------------------------------------------------------------- API

@app.get("/api/config")
def config():
    return {
        "disclaimer": DISCLAIMER,
        "max_cycles": MAX_CYCLES,
        "fields": field_schema(),
        "field_order": FIELD_ORDER,
        "examples": EXAMPLES,
        "graph_overview_prompt": GRAPH_OVERVIEW_PROMPT,
        "llm_model": os.getenv("OLLAMA_MODEL") or None,
    }


@app.get("/api/health")
def service_health(force: bool = False):
    return health.all_status(force=force)


@app.get("/api/insights")
def project_insights():
    return insights.overview()


@app.post("/api/session")
async def new_session(request: Request):
    body = await _json(request)
    session = STORE.get(body.get("session_id")) if body.get("session_id") else None
    session = session or STORE.create()
    return {"session": _session_payload(session)}


@app.post("/api/session/{session_id}/reset")
def reset_session(session_id: str):
    session = STORE.reset(session_id)
    return {"session": _session_payload(session)}


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    session = STORE.get(session_id)
    if session is None:
        return JSONResponse({"ok": False, "message": "Session not found."}, status_code=404)
    return {"session": _session_payload(session), "turns": session.turns, "scenarios": session.scenarios}


@app.post("/api/chat")
async def chat(request: Request):
    """Free-text turn: {session_id, message}."""
    body = await _json(request)
    ok, error, text = validate_message(body.get("message"))
    if not ok:
        return _invalid(error, {"message": error})
    session = STORE.get_or_create(body.get("session_id"))
    return await _run_turn(session, text, {"type": "message", "text": text})


@app.post("/api/chat/fields")
async def answer_fields(request: Request):
    """Clarification turn: the user supplies the fields the agent asked for.

    {session_id, values: {field: value}} - only the fields the agent listed as missing are
    required; the composed message is sent to the agent with the SAME saved state.
    """
    body = await _json(request)
    session = STORE.get(body.get("session_id"))
    if session is None:
        return _invalid("This conversation has expired. Start a new one and ask again.", status=404)
    requested = body.get("fields") or session.pending_fields
    if not requested:
        return _invalid("The agent is not waiting for any fields in this conversation.")
    result = validate_fields(body.get("values"), required=requested)
    if not result.ok:
        return _invalid("Please fix the highlighted fields.", result.errors)
    text = compose_field_message(result.values)
    return await _run_turn(session, text, {"type": "fields", "text": text,
                                           "form_values": result.values})


@app.post("/api/chat/applicant")
async def applicant_form(request: Request):
    """Full applicant form inside the assistant: {session_id, values, question?}."""
    body = await _json(request)
    result = validate_fields(body.get("values"))
    if not result.ok:
        return _invalid("Please fix the highlighted fields.", result.errors)
    question = body.get("question")
    if question is not None:
        ok, error, question = validate_message(question)
        if not ok:
            question = None
    text = compose_applicant_message(result.values, question)
    session = STORE.get_or_create(body.get("session_id"))
    return await _run_turn(session, text, {"type": "applicant_form", "text": text,
                                           "form_values": result.values})


@app.post("/api/scenario")
async def scenario(request: Request):
    """Side-by-side comparison (stretch goal). Both runs go through the agent.

    {session_id, baseline: {8 fields}, changes: {subset of fields}}
    Each scenario runs in a fresh agent conversation so the two estimates cannot leak into each
    other; the exact baseline input, changed fields and messages are returned for auditing.
    """
    body = await _json(request)
    base = validate_fields(body.get("baseline"))
    if not base.ok:
        return _invalid("Please complete the baseline applicant.", {"baseline": base.errors})
    raw_changes = {k: v for k, v in (body.get("changes") or {}).items()
                   if k in FIELD_ORDER and v not in (None, "")}
    changes = validate_fields(raw_changes, required=list(raw_changes)) if raw_changes else None
    if changes is None:
        return _invalid("Change at least one field for the hypothetical scenario.")
    if not changes.ok:
        return _invalid("Please fix the changed fields.", {"changes": changes.errors})
    scenario_values = {**base.values, **changes.values}
    diff = changed_fields(base.values, scenario_values)
    if not diff:
        return _invalid("The scenario is identical to the baseline. Change at least one value.")

    session = STORE.get_or_create(body.get("session_id"))
    if not STORE.begin(session):
        return _invalid("The assistant is still working on your previous request.", status=409)
    try:
        views = {}
        for label, values in (("baseline", base.values), ("scenario", scenario_values)):
            text = compose_applicant_message(values, "Please estimate the credit risk for this applicant")
            try:
                result = await run_in_threadpool(call_agent, text, None)
                view = build_view(result, sent_message=text)
            except AgentUnavailable:
                view = error_view("AGENT_UNAVAILABLE", "The agent could not be started. Check the "
                                  "System view and retry.", sent_message=text)
            except Exception:
                view = error_view("AGENT_ERROR", "The assistant hit an unexpected error. Retry the "
                                  "comparison.", sent_message=text)
            pred = (view.get("prediction") or [None])[-1]
            used = {i["field"]: i["value"] for i in (pred or {}).get("inputs_used", [])}
            view["inputs_match_request"] = (used == values) if pred else None
            views[label] = view
        record = {"baseline_input": base.values, "scenario_input": scenario_values,
                  "changed_fields": diff, "baseline": views["baseline"], "scenario": views["scenario"]}
        STORE.record_scenario(session, record)
        return {"ok": True, **record, "session": _session_payload(session)}
    finally:
        STORE.end(session)


@app.get("/api/session/{session_id}/report")
def report(session_id: str, format: str = "md"):
    session = STORE.get(session_id)
    if session is None:
        return JSONResponse({"ok": False, "message": "Session not found."}, status_code=404)
    if format == "json":
        payload = {"disclaimer": DISCLAIMER, "session": session.summary(),
                   "turns": session.turns, "scenarios": session.scenarios}
        return JSONResponse(payload, headers={
            "Content-Disposition": f'attachment; filename="credit-risk-session-{session_id[:8]}.json"'})
    text = session_report_markdown(session.summary(), session.turns, session.scenarios)
    return PlainTextResponse(text, media_type="text/markdown", headers={
        "Content-Disposition": f'attachment; filename="credit-risk-session-{session_id[:8]}.md"'})


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("UI_HOST") or "127.0.0.1"
    port = int(os.getenv("UI_PORT") or 8501)
    print(f"\n  Credit Risk Assessment Assistant UI -> http://{host}:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="info")
