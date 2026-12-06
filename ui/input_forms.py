"""UI-level input validation and the field schema used to render input forms.

Scope (from the Member 5 task pack): the UI checks *basic types and empty submissions only*.
Authoritative feature validation (ranges, allowed values, missing fields) stays with Member 1's
``predict_credit_risk`` function, which the agent calls. The UI never fills in a value the user
did not type: every field it sends comes from a form input the user filled in.

Form values are turned into a plain-language message and sent to the agent, so the agent's
provenance check (``agent/provenance.py``) can trace every value back to the user's own words.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

MAX_MESSAGE_CHARS = 2000

# The eight model inputs of tools/ml_tool.py, with the labels the UI shows.
FIELD_SPECS: dict[str, dict] = {
    "person_income": {
        "label": "Yearly income", "type": "number", "unit": "per year", "step": "any",
        "placeholder": "e.g. 45000", "help": "Gross yearly income of the applicant.",
        "phrase": "My yearly income is {v}",
    },
    "person_emp_length": {
        "label": "Years employed", "type": "number", "unit": "years", "step": "any",
        "placeholder": "e.g. 3", "help": "Years in current employment.",
        "phrase": "I have been employed for {v} years",
    },
    "loan_amnt": {
        "label": "Loan amount requested", "type": "number", "unit": "", "step": "any",
        "placeholder": "e.g. 12000", "help": "The NEW loan being requested (not existing debt).",
        "phrase": "The new loan amount I am requesting is {v}",
    },
    "loan_int_rate": {
        "label": "Interest rate", "type": "number", "unit": "%", "step": "any",
        "placeholder": "e.g. 13.5", "help": "Annual interest rate in percent.",
        "phrase": "The loan interest rate is {v}%",
    },
    "cb_person_cred_hist_length": {
        "label": "Credit history length", "type": "number", "unit": "years", "step": "any",
        "placeholder": "e.g. 4", "help": "Years of credit history on file.",
        "phrase": "My credit history length is {v} years",
    },
    "person_home_ownership": {
        "label": "Home ownership", "type": "choice",
        "choices": [
            {"value": "RENT", "label": "Rent"},
            {"value": "OWN", "label": "Own"},
            {"value": "MORTGAGE", "label": "Mortgage"},
            {"value": "OTHER", "label": "Other"},
        ],
        "help": "Current housing situation.",
        "phrase": "Home ownership: {v}",
    },
    "loan_intent": {
        "label": "Loan purpose", "type": "choice",
        "choices": [
            {"value": "EDUCATION", "label": "Education"},
            {"value": "MEDICAL", "label": "Medical"},
            {"value": "VENTURE", "label": "Venture"},
            {"value": "PERSONAL", "label": "Personal"},
            {"value": "DEBTCONSOLIDATION", "label": "Debt consolidation"},
            {"value": "HOMEIMPROVEMENT", "label": "Home improvement"},
        ],
        "help": "What the loan is for.",
        "phrase": "The loan purpose is {v}",
    },
    "cb_person_default_on_file": {
        "label": "Previous default on file", "type": "choice",
        "choices": [
            {"value": "N", "label": "No previous default"},
            {"value": "Y", "label": "Yes, a previous default"},
        ],
        "help": "Has the applicant defaulted on credit before?",
        "phrase": "",  # written as a whole sentence, see _default_sentence
    },
}

FIELD_ORDER = list(FIELD_SPECS)

# Words the agent's provenance patterns recognise for each choice value.
_CHOICE_WORDS = {
    "person_home_ownership": {"RENT": "rent", "OWN": "own", "MORTGAGE": "mortgage", "OTHER": "other"},
    "loan_intent": {
        "EDUCATION": "education", "MEDICAL": "medical", "VENTURE": "venture",
        "PERSONAL": "personal", "DEBTCONSOLIDATION": "debt consolidation",
        "HOMEIMPROVEMENT": "home improvement",
    },
}


@dataclass
class ValidationResult:
    ok: bool
    values: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)  # field name -> message

    def as_dict(self):
        return {"ok": self.ok, "values": self.values, "errors": self.errors}


def validate_message(text) -> tuple[bool, str | None, str]:
    """Empty / type / length check for a chat message. Returns (ok, error, cleaned text)."""
    if text is None or not isinstance(text, str):
        return False, "Please type a question before sending.", ""
    cleaned = text.strip()
    if not cleaned:
        return False, "Please type a question before sending.", ""
    if len(cleaned) > MAX_MESSAGE_CHARS:
        return False, f"Messages are limited to {MAX_MESSAGE_CHARS} characters.", cleaned
    return True, None, cleaned


def _parse_number(raw):
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    elif isinstance(raw, str):
        text = raw.strip().replace(",", "").replace("$", "").replace("%", "")
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    else:
        return None
    return value if math.isfinite(value) else None


def _clean_number(value: float):
    return int(value) if float(value).is_integer() else value


def validate_fields(values, required=None) -> ValidationResult:
    """Basic UI checks: every required field present, numbers parse, choices are known.

    ``required`` defaults to all eight model inputs. Unknown keys are ignored (never forwarded).
    Range checks (for example negative numbers) are deliberately left to the ML tool.
    """
    required = list(required) if required else list(FIELD_ORDER)
    values = values if isinstance(values, dict) else {}
    cleaned, errors = {}, {}
    for name in required:
        spec = FIELD_SPECS.get(name)
        if spec is None:
            errors[name] = "Unknown field requested by the agent; it cannot be collected here."
            continue
        raw = values.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors[name] = f"{spec['label']} is required."
            continue
        if spec["type"] == "number":
            number = _parse_number(raw)
            if number is None:
                errors[name] = f"{spec['label']} must be a number."
                continue
            cleaned[name] = _clean_number(number)
        else:
            allowed = [c["value"] for c in spec["choices"]]
            choice = str(raw).strip().upper().replace(" ", "").replace("_", "").replace("-", "")
            if choice not in allowed:
                errors[name] = f"Choose one of: {', '.join(c['label'] for c in spec['choices'])}."
                continue
            cleaned[name] = choice
    return ValidationResult(ok=not errors, values=cleaned, errors=errors)


def _format_number(value):
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _default_sentence(value):
    return ("I have a previous default on file" if value == "Y"
            else "I have no previous default on file")


def field_sentences(values: dict) -> list[str]:
    """One plain sentence per field, in the model's field order."""
    sentences = []
    for name in FIELD_ORDER:
        if name not in values:
            continue
        value = values[name]
        if name == "cb_person_default_on_file":
            sentences.append(_default_sentence(value))
            continue
        spec = FIELD_SPECS[name]
        if spec["type"] == "number":
            shown = _format_number(value)
        else:
            shown = _CHOICE_WORDS[name][value]
        sentences.append(spec["phrase"].format(v=shown))
    return sentences


def compose_field_message(values: dict) -> str:
    """Message sent to the agent when the user answers a clarification request."""
    return "Here are the details you asked for. " + ". ".join(field_sentences(values)) + "."


def compose_applicant_message(values: dict, question: str | None = None) -> str:
    """Message for a full applicant form (assistant form and scenario lab)."""
    ask = (question or "").strip() or "Please estimate the credit risk for this applicant."
    if not ask.endswith((".", "?", "!")):
        ask += "."
    return ask + " " + ". ".join(field_sentences(values)) + "."


def field_schema(names=None) -> list[dict]:
    """The schema the frontend renders, for the requested fields (all by default)."""
    names = names or FIELD_ORDER
    out = []
    for name in names:
        spec = FIELD_SPECS.get(name)
        if spec is None:
            out.append({"name": name, "label": name, "type": "text", "unknown": True,
                        "help": "Requested by the agent but not a known model field."})
            continue
        item = {k: v for k, v in spec.items() if k != "phrase"}
        item["name"] = name
        out.append(item)
    return out


def changed_fields(baseline: dict, scenario: dict) -> list[dict]:
    """Field-by-field difference between two validated applicant dicts (for auditability)."""
    diff = []
    for name in FIELD_ORDER:
        before, after = baseline.get(name), scenario.get(name)
        if before != after:
            diff.append({"field": name, "label": FIELD_SPECS[name]["label"],
                         "baseline": before, "scenario": after})
    return diff
