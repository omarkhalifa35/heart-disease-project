"""Shared prediction code used by the FastAPI service and the Streamlit app."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import ROOT, RAW_FEATURES

DEFAULT_BUNDLE = ROOT / "artifacts" / "final_model.joblib"


def load_bundle(path=None) -> dict:
    path = Path(path or DEFAULT_BUNDLE)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run `python run_pipeline.py` first.")
    return joblib.load(path)


def predict_dataframe(bundle: dict, df: pd.DataFrame):
    """raw rows (the 17 input columns) -> risk score in [0, 1]"""
    X = bundle["preprocessor"].transform(df[RAW_FEATURES])
    return bundle["model"].predict_proba(X)[:, 1]


def risk_level(score: float, threshold: float) -> str:
    if score >= threshold:
        return "High"
    return "Moderate" if score >= 0.5 * threshold else "Low"


def predict_record(bundle: dict, record: dict) -> dict:
    """One patient (dict with the 17 raw fields) -> prediction dict."""
    score = float(predict_dataframe(bundle, pd.DataFrame([record]))[0])
    thr = float(bundle["threshold"])
    return {"risk_score": round(score, 4), "threshold": round(thr, 4),
            "prediction": int(score >= thr),
            "label": "Heart disease likely" if score >= thr else "Heart disease unlikely",
            "risk_level": risk_level(score, thr)}
