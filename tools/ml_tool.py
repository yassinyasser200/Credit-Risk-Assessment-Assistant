"""ML tool: predict_credit_risk(features) -> dict.

This is the section 9 function of ml/credit_risk_model.ipynb, copied here unchanged in
behaviour so the agent can import it as `tools.ml_tool.predict_credit_risk`.
The only differences from the notebook cell: the model is loaded lazily from
ml/credit_risk_model.joblib (override with ML_MODEL_PATH) instead of at import time.
"""

import os
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(os.getenv("ML_MODEL_PATH") or Path(__file__).resolve().parents[1] / "ml" / "credit_risk_model.joblib")

NUMBER_FIELDS = ["person_income", "person_emp_length", "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length"]
CHOICE_FIELDS = {
    "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
    "loan_intent": ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
    "cb_person_default_on_file": ["Y", "N"],
}
# Column order used when the model was trained (notebook cell 19).
numeric = NUMBER_FIELDS + ["loan_percent_income"]
categorical = list(CHOICE_FIELDS)

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_credit_risk(features: dict) -> dict:
    """Estimate the credit risk (chance of default) of one loan applicant.

    features must contain:
      person_income (yearly income), person_emp_length (years employed), loan_amnt (loan amount),
      loan_int_rate (interest rate %), cb_person_cred_hist_length (years of credit history),
      person_home_ownership (RENT, OWN, MORTGAGE, OTHER),
      loan_intent (EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT),
      cb_person_default_on_file (Y or N: has the person defaulted before?)
    """
    missing = [f for f in NUMBER_FIELDS + list(CHOICE_FIELDS) if f not in features]
    if missing:
        return {"status": "error", "error": "missing fields - ask the user for them", "missing_fields": missing}

    for f in NUMBER_FIELDS:
        if isinstance(features[f], bool) or not isinstance(features[f], (int, float)) or features[f] < 0:
            return {"status": "error", "error": f"{f} must be a positive number"}
    if features["person_income"] == 0:
        return {"status": "error", "error": "person_income must be greater than 0"}

    for f, allowed in CHOICE_FIELDS.items():
        if features[f] not in allowed:
            return {"status": "error", "error": f"{f} must be one of {allowed}"}

    row = pd.DataFrame([features])
    row["loan_percent_income"] = row["loan_amnt"] / row["person_income"]
    p_default = _get_model().predict_proba(row[numeric + categorical])[0, 1]

    return {
        "status": "ok",
        "risk_label": "high_risk" if p_default >= 0.5 else "low_risk",
        "default_probability": round(float(p_default), 3),
        "note": "Educational estimate from simulated data, not a lending decision.",
    }
