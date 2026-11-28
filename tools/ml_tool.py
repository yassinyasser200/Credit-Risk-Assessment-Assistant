"""Credit-risk prediction adapter for a saved scikit-learn pipeline."""

import os
from pathlib import Path


TOOL_NAME = "predict_credit_risk"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "ml" / "artifacts" / "credit_risk_pipeline.joblib"


def _result(status, data, warnings=None):
    return {"tool": TOOL_NAME, "status": status, "data": data, "warnings": warnings or []}


def predict_credit_risk(features):
    """Predict a risk label using the configured saved pipeline, if available."""
    if not isinstance(features, dict) or not features:
        return _result("error", {"code": "INVALID_INPUT", "message": "features must be a non-empty object."})

    model_path = Path(os.getenv("CREDIT_RISK_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    if not model_path.is_file():
        return _result("error", {
            "code": "MODEL_NOT_FOUND",
            "message": "No saved credit-risk model is configured.",
            "expected_path": str(model_path),
        })

    try:
        import joblib
        import pandas as pd
    except ImportError:
        return _result("error", {
            "code": "DEPENDENCY_MISSING",
            "message": "Install joblib and pandas to load and use the model.",
        })

    try:
        model = joblib.load(model_path)
    except Exception:
        return _result("error", {"code": "MODEL_LOAD_FAILED", "message": "The saved model could not be loaded."})

    expected = getattr(model, "feature_names_in_", None)
    if expected is not None:
        expected_names = [str(name) for name in expected]
        missing = [name for name in expected_names if name not in features]
        unknown = sorted(set(features) - set(expected_names))
        if missing or unknown:
            return _result("error", {
                "code": "INVALID_FEATURES",
                "message": "Input features do not match the saved model schema.",
                "missing": missing,
                "unknown": unknown,
            })
        row = {name: features[name] for name in expected_names}
    else:
        row = features

    try:
        prediction = model.predict(pd.DataFrame([row]))[0]
    except Exception:
        return _result("error", {
            "code": "PREDICTION_FAILED",
            "message": "The model rejected the supplied features.",
        })

    if hasattr(prediction, "item"):
        prediction = prediction.item()
    version = str(getattr(model, "model_version", model_path.stem))
    return _result("ok", {
        "risk_label": prediction,
        "model_version": version,
        "used_features": row,
    }, ["Educational estimate only; not a lending approval decision."])