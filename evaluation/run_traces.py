"""Record sample agent traces with the live services (Member 7, with M4 agent and M6 evaluation).

Runs fixed demo scenarios through run_agent() - the same entry point the UI and CLI use - and
saves what happened in each decision cycle to evaluation/reports/traces/.

    python evaluation/run_traces.py                 # all scenarios (needs Ollama + Neo4j)
    python evaluation/run_traces.py --only failure  # one scenario by id

Scenarios cover the release requirements: dynamic tool selection (different questions -> different
tools, including a multi-tool request), a clarification that resumes the same state, and a
controlled failure (Neo4j unreachable -> DATABASE_UNAVAILABLE envelope -> safe answer).
All applicant values below are fictional. Income and loan amount are redacted in the log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "reports" / "traces"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT.mkdir(parents=True, exist_ok=True)
# Must be set before agent.logging is imported: the sample log goes next to the traces.
os.environ["AGENT_LOG"] = str(OUT / "agent_log_sample.jsonl")

SCENARIOS = [
    {
        "id": "graph_only",
        "purpose": "Dynamic tool selection: a product-requirements question goes to Neo4j only.",
        "turns": ["What documents does the demo personal loan require?"],
        "expect_tools": [["query_lending_graph"]],
    },
    {
        "id": "rag_only",
        "purpose": "Dynamic tool selection: a general lending concept goes to ChromaDB only.",
        "turns": ["Why does the debt-to-income ratio matter to lenders?"],
        "expect_tools": [["search_lending_docs"]],
    },
    {
        "id": "multi_tool_ml_graph",
        "purpose": "Dynamic tool selection across cycles: one request needs the ML estimate AND graph facts.",
        "turns": ["Estimate my credit risk: yearly income 45000, employed 3 years, loan amount 12000 at "
                  "13.5% interest, 4 years of credit history, I rent, the loan is for education, and I "
                  "have no previous default on file. Also, which documents does the demo personal loan require?"],
        "expect_tools": [["predict_credit_risk", "query_lending_graph"]],
    },
    {
        "id": "multi_tool",
        "purpose": "Known limitation (reported to M4): graph + documents in one request; the planner may skip RAG.",
        "known_limitation": True,
        "turns": ["For the demo personal loan, which eligibility conditions apply, and what do the "
                  "lending articles say about why debt-to-income ratio matters?"],
        "expect_tools": [["query_lending_graph", "search_lending_docs"]],
    },
    {
        "id": "ml_estimate",
        "purpose": "ML tool with all 8 fields stated by the user (fictional applicant).",
        "turns": ["Estimate my credit risk: yearly income 45000, employed 3 years, loan amount 12000 at "
                  "13.5% interest, 4 years of credit history, I rent, the loan is for education, and I "
                  "have no previous default on file."],
        "expect_tools": [["predict_credit_risk"]],
    },
    {
        "id": "clarification",
        "purpose": "Controlled clarification: missing ML fields -> ask_user, then the next turn resumes the same state.",
        "turns": ["Estimate my risk: income 45000, loan 12000, I rent.",
                  "I have been employed for 3 years, the interest rate is 13.5%, I have 4 years of credit "
                  "history, the loan is for education and I have no previous default on file."],
        "expect_tools": [["predict_credit_risk?"], ["predict_credit_risk"]],
        "expect_first_action": "ask_user",
    },
    {
        "id": "failure",
        "purpose": "Controlled failure: Neo4j unreachable -> DATABASE_UNAVAILABLE envelope -> safe answer, no crash.",
        "turns": ["What documents does the demo personal loan require?"],
        "expect_tools": [["query_lending_graph"]],
        "expect_error_code": "DATABASE_UNAVAILABLE",
        "env": {"NEO4J_URI": "bolt://localhost:7699"},  # nothing listens there
    },
]


@contextmanager
def patched_env(values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def cycle_view(record):
    """The parts of one log record a reader needs: no reasoning, values already redacted."""
    keys = ("iteration", "selected_action", "tool_name", "tool_label", "sanitized_input", "status",
            "error_code", "planned_tools", "guard_override", "tool_mode", "output_summary")
    return {k: record.get(k) for k in keys if k in record}


def evaluate(scenario, turns):
    checks = []
    for i, (turn, expected) in enumerate(zip(turns, scenario["expect_tools"])):
        used = set(turn["tools_used"])
        required = {t for t in expected if not t.endswith("?")}
        checks.append({"check": f"turn {i + 1} used {sorted(required) or 'no tool'}",
                       "ok": required <= used})
        checks.append({"check": f"turn {i + 1} within 5 cycles", "ok": 1 <= turn["iteration_count"] <= 5})
    if "expect_first_action" in scenario:
        last = turns[0]["cycles"][-1]["selected_action"] if turns[0]["cycles"] else None
        checks.append({"check": f"turn 1 ended with {scenario['expect_first_action']}",
                       "ok": last == scenario["expect_first_action"]})
        checks.append({"check": "turn 2 resumed with no missing fields", "ok": turns[-1]["missing_fields"] == []})
    if "expect_error_code" in scenario:
        codes = [c.get("error_code") for t in turns for c in t["cycles"]]
        checks.append({"check": f"tool returned {scenario['expect_error_code']}",
                       "ok": scenario["expect_error_code"] in codes})
        checks.append({"check": "agent still produced an answer", "ok": bool(turns[-1]["response"])})
    return checks


def run_scenario(scenario, run_agent):
    turns, state = [], None
    with patched_env(scenario.get("env", {})):
        for text in scenario["turns"]:
            t0 = time.perf_counter()
            res = run_agent(text, state)
            elapsed = time.perf_counter() - t0
            state = res["state"]
            log = res["action_log"]
            used = list(dict.fromkeys(r["tool_name"] for r in log if r.get("tool_name")))
            turns.append({
                "user": text,
                "response": res["response"],
                "iteration_count": res["iteration_count"],
                "tools_used": used,
                "tool_mode": log[-1].get("tool_mode", "none") if log else "none",
                "missing_fields": res["missing_fields"],
                "seconds": round(elapsed, 1),
                "cycles": [cycle_view(r) for r in log],
            })
    checks = evaluate(scenario, turns)
    return {
        "id": scenario["id"],
        "purpose": scenario["purpose"],
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": os.getenv("OLLAMA_MODEL"),
        "passed": all(c["ok"] for c in checks),
        "known_limitation": bool(scenario.get("known_limitation")),
        "checks": checks,
        "turns": turns,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record sample agent traces.")
    parser.add_argument("--only", help="run one scenario id: " + ", ".join(s["id"] for s in SCENARIOS))
    args = parser.parse_args(argv)
    from agent.graph import run_agent  # imported after AGENT_LOG is set

    chosen = [s for s in SCENARIOS if not args.only or s["id"] == args.only]
    if not chosen:
        parser.error(f"unknown scenario {args.only}")
    summary = []
    for scenario in chosen:
        print(f"-> {scenario['id']}: {scenario['purpose']}")
        trace = run_scenario(scenario, run_agent)
        (OUT / f"{scenario['id']}.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
        modes = " | ".join(f"{t['tool_mode']} ({t['iteration_count']} cycles, {t['seconds']}s)" for t in trace["turns"])
        print(f"   {'PASS' if trace['passed'] else 'CHECK'}  {modes}")
        summary.append({"id": trace["id"], "purpose": trace["purpose"], "passed": trace["passed"],
                        "known_limitation": bool(scenario.get("known_limitation")),
                        "turns": [{k: t[k] for k in ("tool_mode", "tools_used", "iteration_count", "seconds")}
                                  for t in trace["turns"]],
                        "error_codes": sorted({c.get("error_code") for t in trace["turns"]
                                               for c in t["cycles"] if c.get("error_code")})})
    index = OUT / "summary.json"
    previous = json.loads(index.read_text(encoding="utf-8")) if index.exists() and args.only else {"scenarios": []}
    merged = {s["id"]: s for s in previous.get("scenarios", [])}
    merged.update({s["id"]: s for s in summary})
    order = [s["id"] for s in SCENARIOS]
    index.write_text(json.dumps({"model": os.getenv("OLLAMA_MODEL"),
                                 "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "scenarios": [merged[i] for i in order if i in merged]}, indent=2),
                     encoding="utf-8")
    print(f"\nwrote {len(summary)} trace(s) to {OUT.relative_to(ROOT)}")
    return 0 if all(s["passed"] or s["known_limitation"] for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
