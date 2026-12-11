"""Prediction logic for single messages and batches."""
import json

import joblib
import numpy as np
import pandas as pd

from src import config
from src.preprocessing import clean_text


class ModelNotFoundError(Exception):
    """Raised when the trained model file is missing."""


class InputError(ValueError):
    """Raised for invalid user input."""


def load_artifacts() -> dict:
    if not config.MODEL_PATH.exists():
        raise ModelNotFoundError("No trained model found. Run:  python -m src.train_model")
    try:
        return joblib.load(config.MODEL_PATH)
    except Exception as exc:  # corrupt / incompatible file
        raise ModelNotFoundError(f"The saved model could not be loaded ({exc}). Please retrain.") from exc


def load_metrics() -> dict:
    if not config.METRICS_PATH.exists():
        raise ModelNotFoundError("Metrics file not found. Run:  python -m src.train_model")
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def validate_message(text) -> str:
    if text is None or not isinstance(text, str) or not text.strip():
        raise InputError("Please enter a message first.")
    text = text.strip()
    if len(text) > config.MAX_MESSAGE_CHARS:
        raise InputError(f"Message is too long ({len(text)} characters). Maximum is {config.MAX_MESSAGE_CHARS}.")
    return text


def _scores(artifacts: dict, texts):
    """Return (predictions, confidence, score_type) for a list of raw texts."""
    model, tfidf = artifacts["model"], artifacts["tfidf"]
    X = tfidf.transform([clean_text(t) for t in texts])
    preds = model.predict(X)
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(X).max(axis=1)
        return preds, confidence, "probability"
    if hasattr(model, "decision_function"):
        # Not a probability: signed distance from the decision boundary.
        return preds, np.abs(model.decision_function(X)), "margin"
    return preds, np.full(len(preds), np.nan), "none"


def predict_message(artifacts: dict, text) -> dict:
    text = validate_message(text)
    preds, conf, score_type = _scores(artifacts, [text])
    spam_probability = None
    model = artifacts["model"]
    if hasattr(model, "predict_proba"):
        spam_probability = float(model.predict_proba(artifacts["tfidf"].transform([clean_text(text)]))[0][1])
    return {
        "label": config.LABELS[int(preds[0])],
        "confidence": None if np.isnan(conf[0]) else float(conf[0]),
        "score_type": score_type,
        "spam_probability": spam_probability,
        "usable_text": bool(clean_text(text)),
        "model": artifacts.get("name", "model"),
    }


def predict_batch(artifacts: dict, df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Predict every non-empty message in df[column]."""
    if column not in df.columns:
        raise InputError(f"Column '{column}' not found in the file.")
    out = df.copy()
    texts = out[column].fillna("").astype(str).str.strip()
    valid = texts.str.len() > 0
    if not valid.any():
        raise InputError("The selected column has no messages to predict.")

    preds, conf, score_type = _scores(artifacts, texts[valid].tolist())
    out["prediction"] = None
    out["confidence"] = np.nan
    out.loc[valid, "prediction"] = [config.LABELS[int(p)] for p in preds]
    out.loc[valid, "confidence"] = np.round(conf, 4)
    out["prediction"] = out["prediction"].fillna("Skipped (empty)")
    out = out.rename(columns={"confidence": "confidence" if score_type == "probability" else "svm_margin"})
    return out
