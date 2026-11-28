import importlib

TOOL_SOURCES = {
    "predict_credit_risk": ("tools.ml_tool", "predict_credit_risk"),
    "search_lending_docs": ("tools.rag_tool", "search_lending_docs"),
    "query_lending_graph": ("tools.graph_tool", "query_lending_graph"),
}

DESCRIPTIONS = {
    "predict_credit_risk": (
        "Estimate credit risk category. tool_input = {\"features\": {<model features>}}. "
        "Only call with values the user actually gave."
    ),
    "search_lending_docs": (
        "Semantic search over lending policy documents. "
        "tool_input = {\"query\": str, \"top_k\": int (optional)}."
    ),
    "query_lending_graph": (
        "Query loan products, eligibility conditions, required documents and policies. "
        "tool_input = {\"intent\": str, \"parameters\": dict (optional)}."
    ),
}


def _not_implemented(name):
    def fn(*args, **kwargs):
        return {"tool": name, "status": "error",
                "data": {"code": "TOOL_NOT_IMPLEMENTED"}, "warnings": []}
    return fn


def load_tools():
    registry = {}
    for name, (module, attr) in TOOL_SOURCES.items():
        try:
            registry[name] = getattr(importlib.import_module(module), attr)
        except (ImportError, AttributeError):
            registry[name] = _not_implemented(name)
    return registry
