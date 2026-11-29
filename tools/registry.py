"""Tool registry for the LangGraph agent.

Loads the three team tools and wraps each one so the graph always sees the same envelope:

    {"tool": str, "status": "ok" | "no_result" | "error", "data": ..., "warnings": [str]}

On errors, data = {"code": "UPPER_SNAKE_CODE", "message": str} and, for missing ML
fields, data["missing"] = [field names]. The three owners' own return shapes are
left untouched; the adapters below translate them.
"""

import importlib
import re

TOOL_SOURCES = {
    "predict_credit_risk": ("tools.ml_tool", "predict_credit_risk"),
    "search_lending_docs": ("tools.rag_tool", "search_lending_docs"),
    "query_lending_graph": ("tools.graph_tool", "query_lending_graph"),
}

DESCRIPTIONS = {
    "predict_credit_risk": (
        "Estimate the credit risk (default probability) of ONE applicant with the ML model. "
        "tool_input = {\"features\": {person_income: number (yearly income), "
        "person_emp_length: number (years employed), loan_amnt: number (the NEW loan requested, not existing debt), "
        "loan_int_rate: number (percent), cb_person_cred_hist_length: number (years), "
        "person_home_ownership: RENT|OWN|MORTGAGE|OTHER, "
        "loan_intent: EDUCATION|MEDICAL|VENTURE|PERSONAL|DEBTCONSOLIDATION|HOMEIMPROVEMENT, "
        "cb_person_default_on_file: Y|N}}. All 8 fields are required. "
        "The model uses ONLY these 8 fields (credit score, savings, age and monthly debts are not inputs). "
        "Only use values the user actually gave; never guess. If any are missing, use ask_user to request them."
    ),
    "search_lending_docs": (
        "Semantic search over public lending articles (credit scores, debt-to-income ratio, "
        "loan types, creditworthiness, how lenders evaluate applications, credit discrimination, "
        "debt consolidation, improving a credit score, general borrowing concepts). "
        "Use for explanations and general guidance. Do NOT use for the demo products' conditions, "
        "required documents, policies, or graph entity/concept relationships: use query_lending_graph. "
        "tool_input = {\"query\": str, \"top_k\": int (optional, default 4)}."
    ),
    "query_lending_graph": (
        "USE FIRST for questions about loan products, eligibility conditions, required documents, "
        "policies, or entity/concept relationships in the graph. "
        "Look up FICTIONAL demo loan products, their eligibility conditions, required documents, "
        "governing policies, and connected financial concepts in the Neo4j graph. "
        "tool_input = {\"intent\": str, \"parameters\": dict}. Intents: "
        "list_products(); list_policies(); concept_relationships(); graph_overview(); "
        "product_conditions(product_id); documents_for_product(product_id); "
        "product_requirements(product_id) [both conditions and documents]; "
        "policy_for_condition(condition_id); explain_condition(condition_id); "
        "product_policy_path(product_id) [full product -> condition/document -> policy path]. "
        "product_id is PROD_PERSONAL or PROD_BUSINESS. condition_id is one of COND_REGULAR_INCOME, "
        "COND_EMPLOYMENT_12M, COND_DTI_40, COND_NO_RECENT_DELAYS, COND_BUSINESS_2Y. "
        "Example: {\"intent\": \"documents_for_product\", \"parameters\": {\"product_id\": \"PROD_PERSONAL\"}}."
    ),
}

DEFAULT_ERROR_CODES = {
    "predict_credit_risk": "INVALID_INPUT",
    "search_lending_docs": "SEARCH_FAILED",
    "query_lending_graph": "TOOL_ERROR",
}

ML_NUMBER_FIELDS = {"person_income", "person_emp_length", "loan_amnt",
                    "loan_int_rate", "cb_person_cred_hist_length"}
ML_CHOICE_FIELDS = {"person_home_ownership", "loan_intent", "cb_person_default_on_file"}


def _envelope(name, status, data, warnings=None):
    return {"tool": name, "status": status, "data": data, "warnings": list(warnings or [])}


def normalize_result(name, raw):
    """Translate one tool's native return value into the common envelope."""
    if not isinstance(raw, dict):
        return _envelope(name, "ok", raw)

    status = str(raw.get("status", "")).lower()
    warnings = [str(w) for w in (raw.get("warnings") or [])]

    if status == "ok":
        if "data" in raw:
            data = raw["data"]
        else:  # ML tool returns its fields at the top level
            data = {k: v for k, v in raw.items() if k not in {"status", "tool", "warnings", "error"}}
        return _envelope(name, "ok", data, warnings)

    if status in {"no_result", "no_match"}:
        data = raw.get("data") or {"matches": []}
        return _envelope(name, "no_result", data, warnings)

    # everything else is an error
    err = raw.get("error")
    if isinstance(err, dict):
        code = str(err.get("code") or DEFAULT_ERROR_CODES.get(name, "TOOL_ERROR")).upper()
        message = err.get("message")
    else:
        code = DEFAULT_ERROR_CODES.get(name, "TOOL_ERROR")
        message = err if isinstance(err, str) else "; ".join(warnings) or None
    data = {"code": code, "message": message}
    if raw.get("missing_fields"):
        data["code"] = "MISSING_FIELDS"
        data["missing"] = list(raw["missing_fields"])
    if status not in {"error", "failed", "fail"}:
        data["code"] = "UNKNOWN_STATUS"
    return _envelope(name, "error", data, warnings)


def clean_ml_features(features):
    """Tidy LLM-written features without inventing anything.

    Drops null/empty values (so they count as missing), turns numeric strings into
    numbers and normalises choice values to the tool's upper-case spelling.
    """
    if not isinstance(features, dict):
        return features
    cleaned = {}
    for key, value in features.items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if key in ML_NUMBER_FIELDS and isinstance(value, str):
            try:
                number = float(value.replace(",", "").strip())
                value = int(number) if number.is_integer() else number
            except ValueError:
                pass
        elif key in ML_CHOICE_FIELDS and isinstance(value, str):
            value = re.sub(r"[\s_-]+", "", value.upper())
        cleaned[key] = value
    return cleaned


def _wrap(name, fn):
    if name == "predict_credit_risk":
        def wrapped(features=None, **flat):
            # accept {"features": {...}} (documented) or the fields passed flat
            return normalize_result(name, fn(clean_ml_features(features if features is not None else flat)))
    else:
        def wrapped(*args, **kwargs):
            return normalize_result(name, fn(*args, **kwargs))
    wrapped.__name__ = name
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


def _not_implemented(name):
    def fn(*args, **kwargs):
        return {"tool": name, "status": "error",
                "data": {"code": "TOOL_NOT_IMPLEMENTED"}, "warnings": []}
    return fn


def load_tools():
    registry = {}
    for name, (module, attr) in TOOL_SOURCES.items():
        try:
            registry[name] = _wrap(name, getattr(importlib.import_module(module), attr))
        except (ImportError, AttributeError) as exc:
            print(f"[tool load] {name} not available: {type(exc).__name__}: {exc}")
            registry[name] = _not_implemented(name)
    return registry
