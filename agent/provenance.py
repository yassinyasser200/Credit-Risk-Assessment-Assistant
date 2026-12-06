import math
import re
from itertools import combinations

ML_NUMBER_FIELDS = {"person_income", "person_emp_length", "loan_amnt",
                    "loan_int_rate", "cb_person_cred_hist_length"}
ML_FIELDS = ML_NUMBER_FIELDS | {"person_home_ownership", "loan_intent", "cb_person_default_on_file"}

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}

_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(k|m|thousand|million)?\b", re.I)


def numbers_in(text):
    """Every number written in the text: 48,000 / $48k / 11.5% / four."""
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
    """Is the value among the numbers in the quote, directly or through a unit change?"""
    candidates = [value]
    if field in {"person_income", "person_emp_length", "cb_person_cred_hist_length"}:
        candidates += [value * 12, value / 12]   # yearly <-> monthly, years <-> months
    if field == "loan_int_rate" and value < 1:
        candidates.append(value * 100)           # 0.085 written for 8.5%
    return any(math.isclose(c, x, rel_tol=1e-6, abs_tol=1e-6) for c in candidates for x in stated)


def _norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _span(quote, text):
    """(start, end) of the quote inside the normalised text, or None."""
    q = _norm(quote)
    start = text.find(q) if q else -1
    return None if start < 0 else (start, start + len(q))


def verify_ml_features(features, evidence, user_text):

    text = _norm(user_text)
    evidence = evidence if isinstance(evidence, dict) else {}
    rejected, spans = {}, {}
    for name, value in features.items():
        if name not in ML_FIELDS:
            continue
        quote = evidence.get(name)
        if not isinstance(quote, str) or not quote.strip():
            rejected[name] = "no evidence quote"
            continue
        span = _span(quote, text)
        if span is None:
            rejected[name] = "quote not found in the user's messages"
            continue
        if name in ML_NUMBER_FIELDS and isinstance(value, (int, float)) and not isinstance(value, bool):
            if not _number_stated(name, float(value), numbers_in(quote)):
                rejected[name] = "value is not in its quote"
                continue
        spans[name] = span
    for a, b in combinations(spans, 2):  # one phrase cannot back two fields: reject both
        (s1, e1), (s2, e2) = spans[a], spans[b]
        if s1 < e2 and s2 < e1:
            rejected.setdefault(a, f"its quote overlaps the quote for {b}")
            rejected.setdefault(b, f"its quote overlaps the quote for {a}")
    kept = {k: v for k, v in features.items() if k not in rejected}
    kept_evidence = {k: evidence[k].strip() for k in kept if k in ML_FIELDS}
    return kept, kept_evidence, rejected
