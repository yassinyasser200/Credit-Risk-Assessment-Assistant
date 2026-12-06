"""Keep docs/architecture.svg honest: compare it with the compiled LangGraph and tool registry.

The SVG marks its parts with data attributes:
    data-node="decision"                      a LangGraph node (including __start__ / __end__)
    data-edge="decision->tools" data-conditional="true|false"
    data-tool="predict_credit_risk"           a registered tool
    data-max-iterations="5"                   on the root <svg>

    python scripts/architecture.py            prints the differences (exit 1 if any)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG_PATH = ROOT / "docs" / "architecture.svg"


def diagram_spec(svg_path: Path = SVG_PATH) -> dict:
    """What the diagram claims: nodes, edges (source, target, conditional), tools, cycle limit."""
    text = svg_path.read_text(encoding="utf-8")
    nodes = set(re.findall(r'data-node="([^"]+)"', text))
    edges = set()
    for m in re.finditer(r'data-edge="([^"]+)->([^"]+)"\s+data-conditional="(true|false)"', text):
        edges.add((m.group(1), m.group(2), m.group(3) == "true"))
    tools = set(re.findall(r'data-tool="([^"]+)"', text))
    limit = re.search(r'data-max-iterations="(\d+)"', text)
    return {"nodes": nodes, "edges": edges, "tools": tools,
            "max_iterations": int(limit.group(1)) if limit else None}


def code_spec() -> dict:
    """What the code implements: read from the compiled graph, not from a hand-written list."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from agent.graph import GRAPH
    from agent.routing import MAX_ITERATIONS
    from tools.registry import TOOL_SOURCES

    g = GRAPH.get_graph()
    return {
        "nodes": set(g.nodes),
        "edges": {(e.source, e.target, bool(e.conditional)) for e in g.edges},
        "tools": set(TOOL_SOURCES),
        "max_iterations": MAX_ITERATIONS,
    }


def compare(diagram: dict, code: dict) -> list[str]:
    """Human-readable differences; an empty list means the diagram matches the code."""
    diffs = []
    for key in ("nodes", "edges", "tools"):
        missing = code[key] - diagram[key]
        extra = diagram[key] - code[key]
        if missing:
            diffs.append(f"{key} in code but not in diagram: {sorted(missing, key=str)}")
        if extra:
            diffs.append(f"{key} in diagram but not in code: {sorted(extra, key=str)}")
    if diagram["max_iterations"] != code["max_iterations"]:
        diffs.append(f"cycle limit: diagram {diagram['max_iterations']}, code {code['max_iterations']}")
    return diffs


def compare_with_code(svg_path: Path = SVG_PATH) -> list[str]:
    return compare(diagram_spec(svg_path), code_spec())


if __name__ == "__main__":
    differences = compare_with_code()
    for d in differences:
        print("MISMATCH:", d)
    print("docs/architecture.svg matches agent/graph.py" if not differences else f"{len(differences)} mismatch(es)")
    sys.exit(1 if differences else 0)
