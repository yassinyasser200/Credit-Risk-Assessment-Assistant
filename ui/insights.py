"""Read-only project overview for the "Insights" view: what each teammate's component holds.

* ML (Member 1): dataset statistics computed from ml/credit_risk_dataset.csv and the evaluation
  table documented in ml/README.md.
* RAG (Member 2): the corpus catalogue in rag/source_register.csv.
* Graph (Member 3): the schema defined in knowledge_graph/seed_graph.py.

This is documentation of the project's data, not an answer to a user question, so it does not
go through the agent and it never runs the model, a vector search or a graph query.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "ml" / "credit_risk_dataset.csv"
REGISTER = ROOT / "rag" / "source_register.csv"

# From ml/README.md ("Model" section): 20% test split.
MODEL_CARD = {
    "source": "ml/README.md",
    "model": "XGBoost classifier in a scikit-learn pipeline (median imputation + scaling, one-hot encoding, class weights)",
    "target": "loan_status (1 = defaulted)",
    "excluded_features": [
        {"name": "person_age", "reason": "protected attribute"},
        {"name": "loan_grade", "reason": "assigned by the lender after judging risk"},
    ],
    "metrics": [
        {"metric": "ROC AUC", "baseline": 0.851, "xgboost": 0.942},
        {"metric": "Accuracy", "baseline": 0.777, "xgboost": 0.903},
        {"metric": "Recall (defaults)", "baseline": 0.779, "xgboost": 0.807},
        {"metric": "F1 (defaults)", "baseline": 0.605, "xgboost": 0.785},
    ],
    "baseline_name": "Logistic Regression",
    "dataset_credit": "Credit Risk Dataset by Lao Tse (Kaggle), CC0",
    "limitations": [
        "Simulated data: not validated on real lenders or applicants.",
        "Removing person_age does not guarantee fairness; other features can act as proxies.",
        "default_probability is an estimate, not a guaranteed outcome.",
    ],
}

_cache: dict = {}
_lock = threading.Lock()


def _rate(rows):
    return round(sum(r for r in rows) / len(rows), 4) if rows else None


def dataset_stats() -> dict:
    import pandas as pd

    df = pd.read_csv(DATASET)
    total = int(len(df))
    out = {
        "source": "ml/credit_risk_dataset.csv",
        "rows": total,
        "columns": list(df.columns),
        "default_rate": round(float(df["loan_status"].mean()), 4),
        "median_income": float(df["person_income"].median()),
        "median_loan": float(df["loan_amnt"].median()),
        "median_rate": round(float(df["loan_int_rate"].median()), 2),
    }

    def by(col):
        g = df.groupby(col)["loan_status"].agg(["mean", "count"]).reset_index()
        g = g.sort_values("mean", ascending=False)
        return [{"group": str(r[col]), "default_rate": round(float(r["mean"]), 4), "count": int(r["count"])}
                for _, r in g.iterrows()]

    out["by_intent"] = by("loan_intent")
    out["by_home_ownership"] = by("person_home_ownership")
    out["by_prior_default"] = by("cb_person_default_on_file")

    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 10]
    labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50%+"]
    cut = pd.cut(df["loan_percent_income"], bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(cut, observed=False)["loan_status"].agg(["mean", "count"]).reset_index()
    out["by_loan_percent_income"] = [
        {"group": str(r["loan_percent_income"]), "default_rate": round(float(r["mean"]), 4) if r["count"] else 0,
         "count": int(r["count"])} for _, r in g.iterrows()]

    rate_bins = [0, 8, 10, 12, 14, 16, 18, 30]
    rate_labels = ["<8%", "8-10%", "10-12%", "12-14%", "14-16%", "16-18%", "18%+"]
    rc = pd.cut(df["loan_int_rate"], bins=rate_bins, labels=rate_labels, include_lowest=True)
    g = df.groupby(rc, observed=False)["loan_status"].agg(["mean", "count"]).reset_index()
    out["by_interest_rate"] = [
        {"group": str(r["loan_int_rate"]), "default_rate": round(float(r["mean"]), 4) if r["count"] else 0,
         "count": int(r["count"])} for _, r in g.iterrows()]
    out["missing_values"] = {k: int(v) for k, v in df.isna().sum().items() if int(v)}
    return out


def corpus_register() -> list[dict]:
    with open(REGISTER, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    corpus_dir = ROOT / "rag" / "corpus"
    for r in rows:
        r["present"] = (corpus_dir / r.get("file_name", "")).exists()
    return rows


def graph_schema() -> dict:
    from knowledge_graph.seed_graph import EDGES, NODES

    rel_counts: dict[str, int] = {}
    for _, rel, _ in EDGES:
        rel_counts[rel] = rel_counts.get(rel, 0) + 1
    return {
        "source": "knowledge_graph/seed_graph.py",
        "labels": [{"label": k, "count": len(v)} for k, v in NODES.items()],
        "relationships": [{"type": k, "count": v} for k, v in rel_counts.items()],
        "node_total": sum(len(v) for v in NODES.values()),
        "edge_total": len(EDGES),
        "note": "Fictional demonstration data, not real lender rules.",
    }


def overview() -> dict:
    with _lock:
        if "overview" in _cache:
            return _cache["overview"]
    data = {"model_card": MODEL_CARD}
    for key, fn in (("dataset", dataset_stats), ("corpus", corpus_register), ("graph_schema", graph_schema)):
        try:
            data[key] = fn()
        except Exception as exc:  # keep the page usable if one part is missing
            data[key] = {"error": f"Could not load ({type(exc).__name__})."}
    with _lock:
        _cache["overview"] = data
    return data
