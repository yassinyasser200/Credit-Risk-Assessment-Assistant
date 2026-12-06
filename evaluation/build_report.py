"""Package the release evidence: test log, release check, traces -> one exportable report + dashboard.

    python evaluation/build_report.py              # run pytest + release check, then build the report
    python evaluation/build_report.py --offline    # release check without contacting Ollama/Neo4j
    python evaluation/build_report.py --no-tests   # reuse the last test_results.xml

Writes to evaluation/reports/:
    pytest_output.txt     full pytest console output
    test_results.xml      JUnit XML (readable by CI tools)
    release_check.json    scripts/check_release.py report (no secret values)
    test_report.md        exportable test report (Markdown, renders on GitHub)
    run_summary.html      compact run-summary dashboard (open in any browser, no internet needed)
Traces come from evaluation/run_traces.py (evaluation/reports/traces/).
"""

from __future__ import annotations

import argparse
import html
import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evaluation" / "reports"
TRACES = REPORTS / "traces"
sys.path.insert(0, str(ROOT / "scripts"))

STATUS_HTML = {"pass": "<span class=ok>✓ pass</span>",
               "known limitation": "<span class=warn>! known limitation</span>",
               "check": "<span class=bad>✕ check</span>"}
TOOL_STYLE = {  # same hues as the web UI: identity colour + text label, never colour alone
    "predict_credit_risk": ("ML", "#8b5cf6"),
    "search_lending_docs": ("RAG", "#0ea5c6"),
    "query_lending_graph": ("Neo4j", "#10b981"),
}


# ------------------------------------------------------------------ collect

def run_pytest() -> None:
    cmd = [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider",
           f"--junitxml={REPORTS / 'test_results.xml'}"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (REPORTS / "pytest_output.txt").write_text(scrub(out.stdout + out.stderr), encoding="utf-8")
    xml_path = REPORTS / "test_results.xml"
    if xml_path.exists():  # drop the machine name and local paths before the file is committed
        tree = ET.parse(xml_path)
        for suite in tree.getroot().iter("testsuite"):
            suite.attrib.pop("hostname", None)
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
        xml_path.write_text(scrub(xml_path.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"pytest exit code {out.returncode}")


def scrub(text: str) -> str:
    """Replace this checkout's absolute path with <repo> so reports do not reveal local folders."""
    for variant in {str(ROOT), ROOT.as_posix(), str(ROOT).replace("\\", "\\\\")}:
        text = text.replace(variant, "<repo>")
    return text


def read_junit() -> dict:
    path = REPORTS / "test_results.xml"
    if not path.exists():
        return {"total": 0, "files": {}, "cases": [], "seconds": 0.0}
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    files = defaultdict(Counter)
    cases = []
    for case in suite.iter("testcase"):
        module = case.get("classname", "").split(".")
        file = next((m for m in module if m.startswith("test_")), module[-1]) + ".py"
        if case.find("failure") is not None or case.find("error") is not None:
            status = "failed"
        elif case.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        files[file][status] += 1
        cases.append({"file": file, "name": case.get("name"), "status": status,
                      "seconds": float(case.get("time") or 0)})
    return {"total": len(cases), "files": {f: dict(c) for f, c in sorted(files.items())},
            "cases": cases, "seconds": float(suite.get("time") or 0),
            "timestamp": suite.get("timestamp")}


def run_release_check(offline: bool) -> dict:
    from check_release import run_checks
    report = run_checks(offline=offline)
    (REPORTS / "release_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def read_traces() -> dict:
    path = TRACES / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"scenarios": []}


# ------------------------------------------------------------------ markdown report

def markdown(tests, release, traces, meta) -> str:
    totals = Counter()
    for counts in tests["files"].values():
        totals.update(counts)
    lines = [
        "# Test and release report",
        "",
        f"Generated {meta['generated']} on {meta['platform']} with Python {meta['python']}.",
        "Regenerate with `python evaluation/build_report.py`.",
        "",
        "## Summary",
        "",
        "| Evidence | Result |",
        "|---|---|",
        f"| Automated tests | {totals['passed']} passed, {totals.get('failed', 0)} failed, "
        f"{totals.get('skipped', 0)} skipped ({tests['seconds']:.1f} s) |",
        f"| Release check | {'READY' if release['ready'] else 'NOT READY'}: "
        f"{release['counts']['pass']} passed, {release['counts']['warn']} warnings, "
        f"{release['counts']['fail']} failed, {release['counts']['skip']} skipped |",
        f"| Agent traces | {sum(s['passed'] for s in traces['scenarios'])} of {len(traces['scenarios'])} "
        f"scenarios met their checks, {sum(bool(s.get('known_limitation')) for s in traces['scenarios'])} "
        f"documented known limitation (model {traces.get('model') or 'n/a'}) |",
        "",
        "## Tests by file",
        "",
        "| File | Passed | Failed | Skipped |",
        "|---|---:|---:|---:|",
    ]
    for file, c in tests["files"].items():
        lines.append(f"| `{file}` | {c.get('passed', 0)} | {c.get('failed', 0)} | {c.get('skipped', 0)} |")
    skipped = [c for c in tests["cases"] if c["status"] != "passed"]
    if skipped:
        lines += ["", "Not passed:", ""] + [f"- `{c['file']}::{c['name']}`: {c['status']}" for c in skipped]
    lines += ["", "## Release check", "", "| Status | Check | Detail |", "|---|---|---|"]
    for c in release["checks"]:
        lines.append(f"| {c['status'].upper()} | `{c['name']}` | {c['detail'].replace('|', '/')} |")
    lines += ["", "## Agent traces", "",
              "Recorded with `python evaluation/run_traces.py` against the live services. "
              "Full cycle-by-cycle traces are in `evaluation/reports/traces/<id>.json`.", "",
              "| Scenario | Purpose | Tools per turn | Cycles | Error codes | Checks |",
              "|---|---|---|---|---|---|"]
    for s in traces["scenarios"]:
        tools = " → ".join(t["tool_mode"] for t in s["turns"])
        cycles = " / ".join(str(t["iteration_count"]) for t in s["turns"])
        lines.append(f"| `{s['id']}` | {s['purpose']} | {tools} | {cycles} | "
                     f"{', '.join(s['error_codes']) or '-'} | {verdict(s)} |")
    lines += ["", "## Files", "",
              "- `pytest_output.txt`: full console output of `pytest -v`",
              "- `test_results.xml`: JUnit XML of the same run",
              "- `release_check.json`: output of `python scripts/check_release.py --json`",
              "- `traces/`: agent traces and `agent_log_sample.jsonl` (income and loan amount redacted)",
              "- `run_summary.html`: the same numbers as a one-page dashboard", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ dashboard

def verdict(s) -> str:
    if s["passed"]:
        return "pass"
    return "known limitation" if s.get("known_limitation") else "check"


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def chips(tools) -> str:
    if not tools:
        return '<span class="chip none">no tool</span>'
    out = []
    for t in tools:
        label, colour = TOOL_STYLE.get(t, (t, "#64748b"))
        out.append(f'<span class="chip"><i style="background:{colour}"></i>{esc(label)}</span>')
    return "".join(out)


def test_bars(tests) -> str:
    """Horizontal bars: tests per file, one series (passed), skipped shown as a lighter segment."""
    rows = list(tests["files"].items())
    if not rows:
        return "<p class='muted'>No test results yet.</p>"
    width, row_h, left, right = 640, 30, 210, 60
    vmax = max(sum(c.values()) for _, c in rows)
    scale = (width - left - right) / max(vmax, 1)
    height = len(rows) * row_h + 26
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Tests per file">']
    for i in range(0, 5):
        x = left + (vmax * i / 4) * scale
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{height - 20}"/>'
                     f'<text class="axis" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{round(vmax * i / 4)}</text>')
    for i, (file, c) in enumerate(rows):
        y = i * row_h + 6
        passed, skipped, failed = c.get("passed", 0), c.get("skipped", 0), c.get("failed", 0)
        tip = f"{file}: {passed} passed, {failed} failed, {skipped} skipped"
        parts.append(f'<text class="lbl" x="{left - 10}" y="{y + 13}" text-anchor="end">{esc(file)}</text>')
        x = left
        for count, cls in ((passed, "pass"), (failed, "fail"), (skipped, "skip")):
            if count:
                w = count * scale
                parts.append(f'<rect class="bar {cls}" x="{x:.1f}" y="{y}" width="{max(w - 2, 1.5):.1f}" height="18" rx="3">'
                             f'<title>{esc(tip)}</title></rect>')
                x += w
        parts.append(f'<text class="val" x="{x + 6:.1f}" y="{y + 13}">{passed + failed + skipped}</text>')
    parts.append("</svg>")
    return "".join(parts)


def cycle_bars(traces) -> str:
    """Cycles used per turn against the hard limit of 5 (reference line)."""
    rows = [(f"{s['id']}" + (f" · turn {j + 1}" if len(s["turns"]) > 1 else ""), t, s)
            for s in traces["scenarios"] for j, t in enumerate(s["turns"])]
    if not rows:
        return "<p class='muted'>No traces yet. Run <code>python evaluation/run_traces.py</code>.</p>"
    width, row_h, left, right = 640, 30, 210, 60
    scale = (width - left - right) / 5
    height = len(rows) * row_h + 26
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Decision cycles per turn">']
    for i in range(6):
        x = left + i * scale
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{height - 20}"/>'
                     f'<text class="axis" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{i}</text>')
    for i, (label, t, s) in enumerate(rows):
        y = i * row_h + 6
        w = t["iteration_count"] * scale
        tip = f"{label}: {t['iteration_count']} cycles, tools {t['tool_mode']}, {t['seconds']} s"
        parts.append(f'<text class="lbl" x="{left - 10}" y="{y + 13}" text-anchor="end">{esc(label)}</text>')
        parts.append(f'<rect class="bar cyc" x="{left}" y="{y}" width="{max(w, 2):.1f}" height="18" rx="3">'
                     f'<title>{esc(tip)}</title></rect>')
        parts.append(f'<text class="val" x="{left + w + 6:.1f}" y="{y + 13}">{t["iteration_count"]}</text>')
    x5 = left + 5 * scale
    parts.append(f'<line class="limit" x1="{x5:.1f}" x2="{x5:.1f}" y1="0" y2="{height - 20}"/>'
                 f'<text class="axis" x="{x5 - 4:.1f}" y="10" text-anchor="end">limit 5</text></svg>')
    return "".join(parts)


def dashboard(tests, release, traces, meta) -> str:
    totals = Counter()
    for counts in tests["files"].values():
        totals.update(counts)
    scen = traces["scenarios"]
    turns = [t for s in scen for t in s["turns"]]
    avg_cycles = sum(t["iteration_count"] for t in turns) / len(turns) if turns else 0
    tiles = [
        ("Tests passed", f"{totals['passed']}/{tests['total']}",
         f"{totals.get('skipped', 0)} skipped · {totals.get('failed', 0)} failed"),
        ("Release check", "READY" if release["ready"] else "NOT READY",
         f"{release['counts']['pass']} pass · {release['counts']['fail']} fail · {release['counts']['skip']} skip"),
        ("Trace scenarios", f"{sum(s['passed'] for s in scen)}/{len(scen)}",
         f"met their checks · {sum(bool(s.get('known_limitation')) for s in scen)} known limitation"),
        ("Avg. decision cycles", f"{avg_cycles:.1f}", "per turn · hard limit 5"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
                        f'<div class="s">{esc(s)}</div></div>' for k, v, s in tiles)
    trace_rows = []
    for s in scen:
        for j, t in enumerate(s["turns"]):
            trace_rows.append(
                f"<tr><td><code>{esc(s['id'])}</code>{f' <span class=muted>turn {j + 1}</span>' if len(s['turns']) > 1 else ''}</td>"
                f"<td>{esc(s['purpose']) if j == 0 else ''}</td><td>{chips(t['tools_used'])}</td>"
                f"<td class=num>{t['iteration_count']}</td><td class=num>{t['seconds']}</td>"
                f"<td>{esc(', '.join(s['error_codes'])) if j == 0 and s['error_codes'] else ''}</td>"
                f"<td>{STATUS_HTML[verdict(s)] if j == 0 else ''}</td></tr>")
    status_icon = {"pass": "✓", "warn": "!", "fail": "✕", "skip": "–"}
    check_rows = "".join(
        f"<tr><td class='st {c['status']}'>{status_icon[c['status']]} {c['status']}</td><td>{esc(c['category'])}</td>"
        f"<td><code>{esc(c['name'])}</code></td><td>{esc(c['detail'])}</td></tr>" for c in release["checks"])
    test_table = "".join(
        f"<tr><td><code>{esc(f)}</code></td><td class=num>{c.get('passed', 0)}</td><td class=num>{c.get('failed', 0)}</td>"
        f"<td class=num>{c.get('skipped', 0)}</td></tr>" for f, c in tests["files"].items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run summary · Credit Risk Assessment Assistant</title>
<style>
:root {{ --bg:#f8fafc; --card:#fff; --text:#0f172a; --muted:#64748b; --line:#e2e8f0; --grid:#eef2f7;
        --pass:#2563eb; --skip:#bfdbfe; --fail:#dc2626; --cyc:#4f46e5; --ok:#047857; --bad:#b91c1c; }}
@media (prefers-color-scheme: dark) {{
 :root {{ --bg:#0b1120; --card:#111a2e; --text:#e2e8f0; --muted:#94a3b8; --line:#1e293b; --grid:#1b2538;
          --pass:#60a5fa; --skip:#1e3a5f; --fail:#f87171; --cyc:#818cf8; --ok:#34d399; --bad:#fca5a5; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; font:14px/1.5 "Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif; background:var(--bg); color:var(--text) }}
main {{ max-width:1180px; margin:0 auto; padding:28px 24px 48px }}
h1 {{ font-size:24px; margin:0 }} h2 {{ font-size:16px; margin:0 0 12px }}
.sub {{ color:var(--muted); margin:4px 0 20px }}
.tiles {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:16px }}
.tile, .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px }}
.tile .k {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em }}
.tile .v {{ font-size:28px; font-weight:700; margin-top:4px }} .tile .s {{ color:var(--muted); font-size:12px }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:16px }}
.card {{ margin-bottom:16px }} .grid2 .card {{ margin:0 }}
svg {{ width:100%; height:auto; display:block }}
svg .grid {{ stroke:var(--grid) }} svg .axis {{ fill:var(--muted); font-size:11px }}
svg .lbl {{ fill:var(--text); font-size:12px }} svg .val {{ fill:var(--text); font-size:12px; font-weight:600 }}
svg .bar.pass {{ fill:var(--pass) }} svg .bar.skip {{ fill:var(--skip) }} svg .bar.fail {{ fill:var(--fail) }}
svg .bar.cyc {{ fill:var(--cyc) }} svg .limit {{ stroke:var(--fail); stroke-dasharray:4 3; stroke-width:1.5 }}
svg rect.bar:hover {{ opacity:.8 }}
.legend {{ display:flex; gap:14px; color:var(--muted); font-size:12px; margin-bottom:6px }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px }}
table {{ width:100%; border-collapse:collapse }} th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top }}
th {{ color:var(--muted); font-weight:600; font-size:12px }} td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums }}
code {{ font-family:Consolas,"Cascadia Mono",Menlo,monospace; font-size:12.5px }}
.chip {{ display:inline-flex; align-items:center; gap:5px; border:1px solid var(--line); border-radius:999px; padding:1px 8px; margin:0 4px 2px 0; font-size:12px }}
.chip i {{ width:8px; height:8px; border-radius:50% }} .chip.none {{ color:var(--muted) }}
.ok {{ color:var(--ok); font-weight:600 }} .warn {{ color:#b45309; font-weight:600 }} .bad {{ color:var(--bad); font-weight:600 }} .muted {{ color:var(--muted) }}
.st.pass {{ color:var(--ok) }} .st.fail {{ color:var(--bad) }} .st.warn {{ color:#b45309 }} .st.skip {{ color:var(--muted) }}
details summary {{ cursor:pointer; color:var(--muted); font-size:12px; margin-top:8px }}
footer {{ color:var(--muted); font-size:12px; margin-top:20px }}
@media (max-width: 860px) {{ .tiles {{ grid-template-columns:1fr 1fr }} .grid2 {{ grid-template-columns:1fr }} }}
</style></head>
<body><main>
<h1>Run summary</h1>
<p class="sub">Credit Risk Assessment Assistant · educational prototype, not a lending decision system ·
generated {esc(meta['generated'])} · Python {esc(meta['python'])} on {esc(meta['platform'])}</p>
<section class="tiles">{tile_html}</section>
<section class="grid2">
 <div class="card"><h2>Automated tests by file</h2>
  <div class="legend"><span><i style="background:var(--pass)"></i>passed</span><span><i style="background:var(--skip)"></i>skipped</span><span><i style="background:var(--fail)"></i>failed</span></div>
  {test_bars(tests)}
  <details><summary>Table view</summary><table><tr><th>File</th><th class=num>Passed</th><th class=num>Failed</th><th class=num>Skipped</th></tr>{test_table}</table></details>
 </div>
 <div class="card"><h2>Decision cycles per turn</h2>
  <div class="legend"><span><i style="background:var(--cyc)"></i>cycles used</span><span><i style="background:var(--fail)"></i>hard limit (agent/routing.py)</span></div>
  {cycle_bars(traces)}
 </div>
</section>
<section class="card"><h2>Agent traces (live services, model {esc(traces.get('model') or 'n/a')})</h2>
 <table><tr><th>Scenario</th><th>What it shows</th><th>Tools used</th><th class=num>Cycles</th><th class=num>Seconds</th><th>Error code</th><th>Checks</th></tr>
 {''.join(trace_rows) or '<tr><td colspan=7 class=muted>No traces recorded.</td></tr>'}</table>
</section>
<section class="card"><h2>Release check</h2>
 <table><tr><th>Status</th><th>Area</th><th>Check</th><th>Detail</th></tr>{check_rows}</table>
</section>
<footer>Sources: evaluation/reports/test_results.xml · release_check.json · traces/summary.json.
Regenerate: <code>python evaluation/build_report.py</code></footer>
</main></body></html>
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the test/release report and dashboard.")
    parser.add_argument("--offline", action="store_true", help="release check without Ollama/Neo4j")
    parser.add_argument("--no-tests", action="store_true", help="reuse the last test_results.xml")
    args = parser.parse_args(argv)
    REPORTS.mkdir(parents=True, exist_ok=True)
    if not args.no_tests:
        run_pytest()
    tests = read_junit()
    release = run_release_check(args.offline)
    traces = read_traces()
    meta = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "python": platform.python_version(), "platform": f"{platform.system()} {platform.release()}"}
    (REPORTS / "test_report.md").write_text(markdown(tests, release, traces, meta), encoding="utf-8")
    (REPORTS / "run_summary.html").write_text(dashboard(tests, release, traces, meta), encoding="utf-8")
    print(f"wrote {REPORTS.relative_to(ROOT) / 'test_report.md'} and run_summary.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
