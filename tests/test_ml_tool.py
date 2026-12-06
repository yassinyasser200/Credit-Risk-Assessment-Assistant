import pytest

from tools.ml_tool import MODEL_PATH, predict_credit_risk

GOOD = {
    "person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
    "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
    "loan_intent": "EDUCATION", "cb_person_default_on_file": "N",
}


def test_saved_model_file_exists():
    assert MODEL_PATH.exists()


def test_valid_input_returns_structured_prediction():
    r = predict_credit_risk(GOOD)
    assert r["status"] == "ok"
    assert r["risk_label"] in {"low_risk", "high_risk"}
    assert 0.0 <= r["default_probability"] <= 1.0
    assert "note" in r


def test_prediction_depends_on_the_input():
    risky = {**GOOD, "loan_amnt": 40000, "loan_int_rate": 22.0, "cb_person_default_on_file": "Y"}
    assert predict_credit_risk(risky)["default_probability"] > predict_credit_risk(GOOD)["default_probability"]


def test_missing_fields_are_listed_not_guessed():
    r = predict_credit_risk({"person_income": 45000})
    assert r["status"] == "error"
    assert "loan_amnt" in r["missing_fields"] and "person_income" not in r["missing_fields"]


@pytest.mark.parametrize("bad", [
    {"person_home_ownership": "CASTLE"},
    {"loan_intent": "HOLIDAY"},
    {"cb_person_default_on_file": "maybe"},
    {"loan_amnt": -5},
    {"person_income": 0},
    {"person_emp_length": "three"},
    {"loan_int_rate": True},
])
def test_invalid_values_return_an_error_and_do_not_crash(bad):
    r = predict_credit_risk({**GOOD, **bad})
    assert r["status"] == "error" and "error" in r
