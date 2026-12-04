"""Turns one ``run_agent`` result into the display contract rendered by the frontend.

The view keeps four kinds of content in *separate* sections so a user cannot confuse them:

* ``prediction``      - the ML model estimate (predict_credit_risk)
* ``rag_evidence``    - retrieved policy passages (search_lending_docs / ChromaDB)
* ``graph_facts``     - lending-policy graph facts (query_lending_graph / Neo4j)
* ``limitations``     - disclaimer and agent limitations

Every source, page, fact and entity shown comes from the tool output inside
``result["state"]["tool_results"]``. Nothing is added that the tools did not return.
The ``iteration_summary`` lists only what the agent *did* (cycle, action, tool, status) from
``result["action_log"]`` - never hidden reasoning.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from ui.input_forms import FIELD_SPECS, field_schema

DISCLAIMER = ("Educational demo only. This assistant is not a lender and does not approve or "
              "reject loans. Model outputs are estimates from simulated data; policy and product "
              "information comes from public articles and a fictional demo graph.")

TOOL_LABELS = {
    "predict_credit_risk": {"key": "ml", "title": "ML model", "service": "Model file"},
    "search_lending_docs": {"key": "rag", "title": "Policy search", "service": "ChromaDB"},
    "query_lending_graph": {"key": "neo4j", "title": "Policy graph", "service": "Neo4j"},
}

# Safe, user-facing explanations. Raw exception text is never shown.
ERROR_MESSAGES = {
    "LLM_UNAVAILABLE": ("llm", "The language model service (Ollama) did not respond. Check that "
                        "Ollama is running and the configured model is pulled, then retry."),
    "MALFORMED_ACTION": ("llm", "The language model returned an action the agent could not use. "
                         "Rephrase the question or retry."),
    "DATABASE_UNAVAILABLE": ("neo4j", "The Neo4j policy graph is unreachable. Start the Neo4j "
                             "instance and check the credentials, then retry."),
    "CONFIG_MISSING": ("neo4j", "Neo4j connection settings are missing (NEO4J_URI / NEO4J_USER / "
                       "NEO4J_PASSWORD in .env)."),
    "QUERY_FAILED": ("neo4j", "Neo4j could not run the graph query."),
    "SEARCH_FAILED": ("chromadb", "The policy document search (ChromaDB + embeddings) failed. Check "
                      "that Ollama is running with the embedding model, then retry."),
    "TOOL_FAILURE": ("tool", "A tool failed unexpectedly. The agent continued without its result."),
    "TOOL_NOT_IMPLEMENTED": ("tool", "A tool is not installed in this environment."),
    "INVALID_INPUT": ("ml", "The model rejected an input value. See the validation message."),
    "MISSING_FIELDS": ("ml", "The model needs more applicant fields. The agent asks for them "
                       "instead of guessing."),
    "INVALID_INTENT": ("neo4j", "The agent asked the graph for an unknown query type."),
    "MISSING_PARAMETERS": ("neo4j", "The graph query was missing a parameter."),
}

SERVICE_NAMES = {"llm": "Language model", "neo4j": "Neo4j graph", "chromadb": "ChromaDB search",
                 "ml": "ML model", "tool": "Agent tool", "agent": "Agent"}


def _source_name(source) -> str | None:
    if not source:
        return None
    return os.path.basename(str(source).replace("\\", "/")) or None


def _title_from_file(name: str | None) -> str | None:
    if not name:
        return None
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    return stem.replace(" _ ", " | ").replace("_", "").strip()


def _prediction(result: dict) -> dict:
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    prob = data.get("default_probability")
    return {
        "status": result.get("status"),
        "risk_label": data.get("risk_label"),
        "default_probability": prob,
        "note": data.get("note"),
        "inputs_used": [
            {"field": k, "label": FIELD_SPECS.get(k, {}).get("label", k), "value": v}
            for k, v in (result.get("inputs_used") or {}).items()
        ],
        "inputs_corrected": result.get("inputs_corrected") or {},
        "warnings": list(result.get("warnings") or []),
    }


def _rag(result: dict) -> dict:
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    matches = []
    for m in data.get("matches") or []:
        if not isinstance(m, dict):
            continue
        name = _source_name(m.get("source"))
        page = m.get("page")
        matches.append({
            "text": m.get("text") or "",
            "source_path": m.get("source"),          # exactly as stored in Chroma metadata
            "source_file": name,
            "source_title": _title_from_file(name),
            "page_index": page,                     # PyPDFLoader metadata is 0-based
            "page_label": (page + 1) if isinstance(page, int) else None,
        })
    return {"status": result.get("status"), "query": data.get("query"), "matches": matches,
            "warnings": list(result.get("warnings") or [])}


def _graph(result: dict) -> dict:
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    entities = [
        {"id": e.get("id"), "label": e.get("label"), "name": e.get("name"),
         "description": e.get("description"), "fictional": e.get("fictional")}
        for e in data.get("entities") or [] if isinstance(e, dict)
    ]
    return {
        "status": result.get("status"),
        "intent": data.get("intent"),
        "parameters": data.get("parameters") or {},
        "facts": [str(f) for f in data.get("facts") or []],
        "entities": entities,
        "relationships": [r for r in data.get("relationships") or [] if isinstance(r, dict)],
        "warnings": list(result.get("warnings") or []),
    }


def _error(result: dict) -> dict:
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    code = str(data.get("code") or "TOOL_ERROR").upper()
    service, friendly = ERROR_MESSAGES.get(code, ("tool", "The tool returned an error."))
    tool = result.get("tool")
    return {
        "tool": tool,
        "tool_title": TOOL_LABELS.get(tool, {}).get("title", tool),
        "code": code,
        "service": service,
        "message": friendly,
        # validation text from M1's ML function is safe and useful to show the user
        "detail": data.get("message") if tool == "predict_credit_risk" else None,
        "missing": list(data.get("missing") or []),
        "unverified": list(data.get("unverified") or []),
    }


def iteration_summary(action_log: list) -> list[dict]:
    rows = []
    for rec in action_log or []:
        if not isinstance(rec, dict):
            continue
        tool = rec.get("tool_name")
        rows.append({
            "cycle": rec.get("iteration"),
            "action": rec.get("selected_action"),
            "tool": tool,
            "tool_key": TOOL_LABELS.get(tool, {}).get("key") if tool else None,
            "status": rec.get("status"),
            "error_code": rec.get("error_code"),
        })
    return rows


def _alerts(errors: list, action_log: list, response: str) -> list[dict]:
    alerts, seen = [], set()

    def add(code):
        service, message = ERROR_MESSAGES.get(code, ("agent", "The agent reported an error."))
        if (service, code) in seen:
            return
        seen.add((service, code))
        alerts.append({"service": service, "service_name": SERVICE_NAMES.get(service, service),
                       "code": code, "message": message, "recoverable": True})

    for rec in action_log or []:
        code = (rec or {}).get("error_code")
        if code in {"LLM_UNAVAILABLE", "MALFORMED_ACTION"}:
            add(code)
    for err in errors:
        if err["code"] in ERROR_MESSAGES and err["code"] not in {"MISSING_FIELDS", "INVALID_INPUT"}:
            add(err["code"])
    if (response or "").startswith("Could not generate a full answer"):
        add("LLM_UNAVAILABLE")
    return alerts


def build_view(result: dict, *, sent_message: str | None = None) -> dict:
    """The full display contract for one agent turn."""
    state = result.get("state") or {}
    tool_results = [r for r in state.get("tool_results") or [] if isinstance(r, dict)]
    action_log = result.get("action_log") or []

    predictions, rag, graph, errors = [], [], [], []
    for r in tool_results:
        tool, status = r.get("tool"), r.get("status")
        if status == "error":
            errors.append(_error(r))
        elif tool == "predict_credit_risk":
            predictions.append(_prediction(r))
        elif tool == "search_lending_docs":
            rag.append(_rag(r))
        elif tool == "query_lending_graph":
            graph.append(_graph(r))

    last = action_log[-1] if action_log else {}
    kind = "question" if last.get("selected_action") == "ask_user" else "answer"
    missing = list(result.get("missing_fields") or [])
    response = result.get("response") or ""

    limitations = [DISCLAIMER]
    for p in predictions:
        if p.get("note"):
            limitations.append(p["note"])
        if p["inputs_corrected"]:
            limitations.append("A model input was corrected to match the user's own words: "
                               + "; ".join(f"{k}: {v}" for k, v in p["inputs_corrected"].items()))
    if len(predictions) > 1:
        limitations.append("Comparing estimates: the changed scenario is hypothetical and does not "
                           "guarantee any outcome.")
    for g in graph:
        for w in g["warnings"]:
            if w not in limitations:
                limitations.append(w)
    if any(r.get("capped") for r in action_log if isinstance(r, dict)):
        limitations.append("The agent reached its 5-cycle limit; some parts may be unresolved.")
    for e in errors:
        if e["unverified"]:
            limitations.append("Values not stated by the user were removed instead of guessed: "
                               + ", ".join(e["unverified"]))
        if e["code"] not in {"MISSING_FIELDS"}:
            limitations.append(f"{e['tool_title']} result unavailable ({e['code']}).")
    alerts = _alerts(errors, action_log, response)
    if alerts:
        limitations.append("A service was unavailable, so this reply may be incomplete. Fix it in the "
                           "System view and ask again.")
    elif not tool_results and kind == "answer":
        limitations.append("No tool was used for this reply, so it contains no retrieved evidence "
                           "or model estimate.")

    final = next((r for r in reversed(action_log) if r.get("selected_action") in {"final_answer", "ask_user"}), {})
    return {
        "ok": True,
        "kind": kind,
        "response": response,
        "sent_message": sent_message,
        "missing_fields": missing,
        "missing_field_schema": field_schema(missing) if (missing and kind == "question") else [],
        "prediction": predictions,
        "rag_evidence": rag,
        "graph_facts": graph,
        "tool_errors": errors,
        "limitations": limitations,
        "iteration_summary": iteration_summary(action_log),
        "cycles": result.get("iteration_count", 0),
        "tool_mode": final.get("tool_mode") or "none",
        "run_id": (action_log[0].get("run_id") if action_log else state.get("run_id")),
        "service_alerts": alerts,
        "degraded": bool(alerts),
        "disclaimer": DISCLAIMER,
    }


def error_view(code: str, message: str, *, service: str = "agent", sent_message: str | None = None) -> dict:
    """A recoverable failure shown in the chat instead of a crash or a blank page."""
    return {
        "ok": False,
        "kind": "error",
        "response": message,
        "sent_message": sent_message,
        "missing_fields": [],
        "missing_field_schema": [],
        "prediction": [], "rag_evidence": [], "graph_facts": [], "tool_errors": [],
        "limitations": [DISCLAIMER],
        "iteration_summary": [],
        "cycles": 0,
        "tool_mode": "none",
        "run_id": None,
        "service_alerts": [{"service": service, "service_name": SERVICE_NAMES.get(service, service),
                            "code": code, "message": message, "recoverable": True}],
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------- session report

def _fmt_time(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError):
        return "-"


def _md_view(view: dict) -> list[str]:
    out = []
    if view.get("kind") == "error":
        out.append(f"> **Recoverable error:** {view.get('response')}")
        return out
    out.append("**Assistant:**\n")
    out.append(view.get("response") or "_(empty)_")
    if view.get("missing_fields"):
        out.append("\n**Fields requested by the agent:** " + ", ".join(view["missing_fields"]))
    for p in view.get("prediction") or []:
        out.append("\n#### Model estimate (ML tool)")
        out.append(f"- Risk label: `{p.get('risk_label')}`")
        out.append(f"- Default probability (estimate): `{p.get('default_probability')}`")
        if p.get("inputs_used"):
            out.append("- Inputs used: " + ", ".join(f"{i['field']}={i['value']}" for i in p["inputs_used"]))
        if p.get("note"):
            out.append(f"- Note: {p['note']}")
    for r in view.get("rag_evidence") or []:
        out.append(f"\n#### Retrieved policy passages (ChromaDB) - query: \"{r.get('query')}\"")
        for m in r.get("matches") or []:
            page = f", page {m['page_label']}" if m.get("page_label") else ""
            snippet = " ".join((m.get("text") or "").split())[:300]
            out.append(f"- **{m.get('source_file')}**{page} (`{m.get('source_path')}`): {snippet}...")
    for g in view.get("graph_facts") or []:
        out.append(f"\n#### Graph facts (Neo4j) - intent `{g.get('intent')}` {json.dumps(g.get('parameters'))}")
        for f in g.get("facts") or []:
            out.append(f"- {f}")
        if not g.get("facts"):
            for e in g.get("entities") or []:
                out.append(f"- {e.get('id')}: {e.get('name')}")
    for e in view.get("tool_errors") or []:
        out.append(f"\n> Tool error `{e['code']}` from {e['tool_title']}: {e['message']}")
    if view.get("iteration_summary"):
        out.append("\n| Cycle | Action | Tool | Status | Error |\n|---|---|---|---|---|")
        for row in view["iteration_summary"]:
            out.append(f"| {row['cycle']} | {row['action']} | {row['tool'] or '-'} | {row['status']} | "
                       f"{row['error_code'] or '-'} |")
    return out


def session_report_markdown(session_summary: dict, turns: list, scenarios: list) -> str:
    lines = [
        "# Credit Risk Assessment Assistant - session report",
        "",
        f"> {DISCLAIMER}",
        "",
        f"- Session: `{session_summary.get('session_id')}`",
        f"- Started: {_fmt_time(session_summary.get('created_at'))}",
        f"- Exported: {_fmt_time(datetime.now(timezone.utc).timestamp())}",
        f"- Turns: {len(turns)} | Scenario comparisons: {len(scenarios)}",
        "",
        "## Conversation",
    ]
    for i, turn in enumerate(turns, 1):
        user = turn.get("user") or {}
        lines.append(f"\n### Turn {i} - {_fmt_time(turn.get('at'))}")
        lines.append(f"**User:** {user.get('text')}")
        if user.get("form_values"):
            lines.append("\nForm values submitted: " + ", ".join(f"{k}={v}" for k, v in user["form_values"].items()))
        lines.append("")
        lines.extend(_md_view(turn.get("view") or {}))
    if scenarios:
        lines.append("\n## Scenario comparisons")
        for i, sc in enumerate(scenarios, 1):
            lines.append(f"\n### Comparison {i} - {_fmt_time(sc.get('at'))}")
            lines.append("Baseline input: " + ", ".join(f"{k}={v}" for k, v in (sc.get("baseline_input") or {}).items()))
            lines.append("\nChanged fields:")
            for d in sc.get("changed_fields") or []:
                lines.append(f"- {d['field']}: {d['baseline']} -> {d['scenario']}")
            for label in ("baseline", "scenario"):
                v = sc.get(label) or {}
                lines.append(f"\n#### {label.title()} result")
                lines.extend(_md_view(v))
    lines.append("")
    return "\n".join(lines)
