"""Step 2-3 - load the data, clean it, encode the target and split train / test."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (ALLOWED_VALUES, NUMERIC_COLS, RANDOM_STATE, RAW_FEATURES, TARGET, VALID_RANGES)

log = logging.getLogger(__name__)


def load_raw(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download 'heart_2020_cleaned.csv' (Kaggle: 'Personal Key Indicators of Heart Disease') "
            "and put it in data/raw/ (or pass --data path/to/file.csv).")
    df = pd.read_csv(path)
    missing_cols = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"These columns are missing from the file: {sorted(missing_cols)}")
    return df[[TARGET] + RAW_FEATURES]


def clean(df: pd.DataFrame):
    """Missing values -> duplicates -> impossible / inconsistent values -> target encoding.

    Returns (clean_df, report_dict).
    """
    df = df.copy()
    report = {"rows_raw": int(len(df)), "columns": int(df.shape[1])}

    # text columns: remove accidental spaces
    for c in df.columns:
        if c not in NUMERIC_COLS:
            df[c] = df[c].astype(str).str.strip()

    # 1) missing values (the Kaggle file has none, but the pipeline must be safe)
    df = df.replace({"nan": pd.NA, "": pd.NA})
    report["missing_values_found"] = int(df.isna().sum().sum())
    df = df.dropna()
    report["rows_dropped_missing"] = report["rows_raw"] - len(df)

    # 2) duplicates
    n = len(df)
    report["duplicates_found"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report["rows_dropped_duplicates"] = n - len(df)

    # 3) wrong values: impossible numbers and unknown category labels
    bad = pd.Series(False, index=df.index)
    for col, (lo, hi) in VALID_RANGES.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad |= ~df[col].between(lo, hi)
    for col, allowed in ALLOWED_VALUES.items():
        bad |= ~df[col].isin(allowed)
    report["wrong_values_found"] = int(bad.sum())
    df = df[~bad]

    # 4) target: Yes/No -> 1/0 (positive class = heart disease)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    df = df.reset_index(drop=True)

    report["rows_final"] = int(len(df))
    report["positive_rate_pct"] = round(float(df[TARGET].mean() * 100), 2)
    log.info("Cleaning report: %s", report)
    return df, report


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test split. Done BEFORE scaling, oversampling and outlier decisions,
    so the test set stays untouched (no data leakage)."""
    X, y = df[RAW_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)


def outlier_report(X_train: pd.DataFrame) -> pd.DataFrame:
    """IQR rule on the training set. Decision: outliers are KEPT (realistic survey values)."""
    rows = []
    for col in ["BMI", "SleepTime"]:
        q1, q3 = X_train[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((X_train[col] < low) | (X_train[col] > high)).sum())
        rows.append({"feature": col, "lower_bound": round(low, 2), "upper_bound": round(high, 2),
                     "n_outliers": n_out, "pct_outliers": round(n_out / len(X_train) * 100, 2),
                     "min": X_train[col].min(), "max": X_train[col].max(), "decision": "kept"})
    return pd.DataFrame(rows)
