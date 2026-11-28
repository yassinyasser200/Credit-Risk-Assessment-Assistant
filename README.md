# Credit Risk Assessment Assistant: ML Tool

This is the **machine learning tool** for our team's LangGraph agent (Introduction to Data Science, Project 4).
It trains a classifier that estimates a loan applicant's credit risk, saves the model, and provides a `predict_credit_risk()` function the agent calls as a tool.

> ⚠️ Educational prototype trained on **simulated** data. It gives an estimate, not a real lending decision.

## Files

| File | What it is |
|---|---|
| `credit_risk_model.ipynb` | The whole tool: EDA, cleaning, training, evaluation, saving, and the prediction function |
| `credit_risk_dataset.csv` | The dataset |
| `credit_risk_model.joblib` | The saved model (preprocessing and XGBoost together), created by the notebook |
| `requirements.txt` | Python packages |

## Setup

Requires Python 3.10 or later.

```bash
git clone <repo-url>
cd credit-risk-ml
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook credit_risk_model.ipynb
```

Then choose **Run All**. It takes a few seconds and recreates `credit_risk_model.joblib`.

The saved model is already included, so you only need to re-run the notebook if you want to retrain.

> `scikit-learn` and `xgboost` are pinned to exact versions in `requirements.txt`, because the saved model only loads reliably with the versions that created it.

## Dataset

[Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) by Lao Tse on Kaggle. Licence: CC0 (public domain).

- It has 32,581 simulated loan applicants. After cleaning, 32,409 remain.
- The target is `loan_status`: **1 = defaulted**, 0 = did not default. About 22% defaulted.
- Two columns are **not used**:
  - `person_age`: protected attribute.
  - `loan_grade`: the lender assigns it after judging the risk, so a real applicant wouldn't know it.

## Model

Both models use the same pipeline:
- **Numbers:** missing values filled with the median, then scaled.
- **Text columns:** one-hot encoded.
- **Class imbalance:** handled with class weights.

| Test set (20%) | Logistic Regression (baseline) | **XGBoost (saved)** |
|---|---|---|
| ROC AUC | 0.851 | **0.942** |
| Accuracy | 0.777 | **0.903** |
| Recall (defaults) | 0.779 | **0.807** |
| F1 (defaults) | 0.605 | **0.785** |

## Using the tool

`predict_credit_risk(features: dict) -> dict` is defined in section 9 of the notebook.

**Input:** all 8 fields are required.

| Field | Meaning | Allowed values |
|---|---|---|
| `person_income` | Yearly income | number > 0 |
| `person_emp_length` | Years employed | number ≥ 0 |
| `loan_amnt` | Loan amount | number ≥ 0 |
| `loan_int_rate` | Interest rate (%) | number ≥ 0 |
| `cb_person_cred_hist_length` | Years of credit history | number ≥ 0 |
| `person_home_ownership` | Home ownership | `RENT`, `OWN`, `MORTGAGE`, `OTHER` |
| `loan_intent` | Loan purpose | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` |
| `cb_person_default_on_file` | Has defaulted before? | `Y`, `N` |

The function calculates `loan_percent_income` (loan amount ÷ income) itself.

**Example:**

```python
predict_credit_risk({
    "person_income": 45000, "person_emp_length": 3, "loan_amnt": 12000, "loan_int_rate": 13.5,
    "cb_person_cred_hist_length": 4, "person_home_ownership": "RENT",
    "loan_intent": "EDUCATION", "cb_person_default_on_file": "N",
})
# {'status': 'ok', 'risk_label': 'low_risk', 'default_probability': 0.151,
#  'note': 'Educational estimate from simulated data, not a lending decision.'}
```

**Bad input returns an error instead of crashing:**

```python
predict_credit_risk({"person_income": 45000})
# {'status': 'error', 'error': 'missing fields - ask the user for them',
#  'missing_fields': ['person_emp_length', 'loan_amnt', ...]}
```

### As a LangGraph tool

```python
from langchain_core.tools import tool
ml_tool = tool(predict_credit_risk)   # the function's docstring becomes the tool description
```

If the agent is in a different notebook, copy the section 9 cell (it loads `credit_risk_model.joblib`) and keep the `.joblib` file next to it.

## Limitations

- The data is simulated, so the model has not been validated on real lenders or applicants.
- Removing `person_age` doesn't guarantee fairness, because other features can still act as proxies for it.
- `default_probability` is the model's estimate. It is not a guaranteed outcome.
