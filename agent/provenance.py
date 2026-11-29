"""Provenance check for ML inputs: a value may reach the model only if the user stated it.

The decision LLM sometimes fills missing ML fields with plausible guesses. The model is very
sensitive to some of them (home ownership alone moves the default probability from about 1.0
to about 0.005), so a silently invented value produces a confident but meaningless estimate.
Every value that cannot be traced to the user's own words is removed, so the tool reports it as
missing and the agent asks the user. The check is deliberately conservative: when in doubt it
asks, it never guesses.
"""

import math
import re

ML_NUMBER_FIELDS = {"person_income", "person_emp_length", "loan_amnt",
                    "loan_int_rate", "cb_person_cred_hist_length"}

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}

CHOICE_PATTERNS = {
    "person_home_ownership": {
        "RENT": r"\b(rent|rents|renting|rented|renter|tenant)\b",
        "OWN": r"\b(own|owns|owned|owner|homeowner)\b",
        "MORTGAGE": r"\bmortgag\w*",
        "OTHER": r"\b(other|living with (my )?(parents|family))\b",
    },
    "loan_intent": {
        "EDUCATION": r"\b(educat\w*|tuition|college|universit\w*|student|school)\b",
        "MEDICAL": r"\b(medical|health\w*|surger\w*|hospital|treatment)\b",
        "VENTURE": r"\b(venture|startup|start-up|business)\b",
        "PERSONAL": r"\bpersonal\b",
        "DEBTCONSOLIDATION": r"(consolidat\w*|\bpay(ing)? off (my |the )?debts?\b)",
        "HOMEIMPROVEMENT": r"(home\s*improvement|\brenovat\w*|\bremodel\w*|\brepair\w*)",
    },
}

_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(k|m|thousand|million)?\b", re.I)
_DEFAULT_WORD = re.compile(r"\bdefault\w*", re.I)
_NON_HISTORY_DEFAULT = re.compile(
    r"\b(?:default\s+(?:probabilit\w*|risk\w*|rate\w*|categor\w*|predict\w*|estimat\w*)"
    r"|(?:probabilit\w*|chance|risk|estimat\w*|predict\w*)\s+(?:of|that\s+\w+\s+will)\s+default\w*)\b",
    re.I,
)
_NEGATED_DEFAULT = re.compile(
    r"\b(?:no|never|not|without|zero|none|\w+n't)\b(?:\s+\w+){0,3}?\s+default\w*"
    r"|\bdefault\w*(?:\s+(?:status|history|records?|on\s+file)){0,2}\s*(?::|=|\bis|\bare)?\s*(?:none|zero|never|no|false|n)\b",
    re.I,
)


def numbers_in(text):
    """Every number the user wrote: 48,000 / $48k / 11.5% / four."""
    found = set()
    for m in _NUMBER.finditer(text):
        try:
            value = float(m.group(1).rstrip(",").replace(",", ""))
        except ValueError:
            continue
        suffix = (m.group(2) or "").lower()
        if suffix in {"k", "thousand"}:
            value *= 1e3
        elif suffix in {"m", "million"}:
            value *= 1e6
        found.add(value)
    for word, value in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", text, re.I):
            found.add(float(value))
    return found


def _number_stated(field, value, stated):
    """Is the value among the user's numbers, directly or through a unit change?"""
    candidates = [value]
    if field in {"person_income", "person_emp_length", "cb_person_cred_hist_length"}:
        candidates += [value * 12, value / 12]   # yearly <-> monthly, years <-> months
    if field == "loan_int_rate" and value < 1:
        candidates.append(value * 100)           # 0.085 written for 8.5%
    return any(math.isclose(c, x, rel_tol=1e-6, abs_tol=1e-6) for c in candidates for x in stated)


def default_status(text):
    """What the user said about past defaults: yes / no / conflict / none (judged per sentence)."""
    said_yes = said_no = False
    for sentence in re.split(r"(?<=[.?!;])\s+", text):
        cleaned = _NON_HISTORY_DEFAULT.sub(" ", sentence)
        if _DEFAULT_WORD.search(cleaned):
            if _NEGATED_DEFAULT.search(cleaned):
                said_no = True
            else:
                said_yes = True
    return "conflict" if said_yes and said_no else "yes" if said_yes else "no" if said_no else "none"


def _default_flag_stated(value, text):
    return default_status(text) == ("yes" if value == "Y" else "no")


def correct_default_flag(features, user_text):
    """If the LLM wrote N but the user clearly said they had a default, use the user's words.

    Only this one direction is corrected (towards the riskier, user-stated value) and only when
    the user never denied it. Returns (features, corrections) so the change is visible in the log.
    """
    if features.get("cb_person_default_on_file") == "N" and default_status(user_text) == "yes":
        return {**features, "cb_person_default_on_file": "Y"}, {"cb_person_default_on_file": "N -> Y (the user said they had a default)"}
    return features, {}


def verify_ml_features(features, user_text):
    """Return (features the user stated, names of fields that could not be traced)."""
    stated = numbers_in(user_text)
    kept, unverified = {}, []
    for name, value in features.items():
        ok = True
        if name in ML_NUMBER_FIELDS and isinstance(value, (int, float)) and not isinstance(value, bool):
            ok = _number_stated(name, float(value), stated)
        elif name in CHOICE_PATTERNS and value in CHOICE_PATTERNS[name]:
            ok = bool(re.search(CHOICE_PATTERNS[name][value], user_text, re.I))
            if not ok and name == "loan_intent":  # "DEBT_CONSOLIDATION", "Home-Improvement" ...
                ok = value.lower() in re.sub(r"[^a-z]", "", user_text.lower())
        elif name == "cb_person_default_on_file" and value in {"Y", "N"}:
            ok = _default_flag_stated(value, user_text)
        (kept.__setitem__(name, value) if ok else unverified.append(name))
    return kept, unverified
