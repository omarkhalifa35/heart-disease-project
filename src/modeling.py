"""Step 7 - model building: 3+ algorithms x 3 ways of handling class imbalance, compared with CV."""
from __future__ import annotations

import logging
import time

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import RANDOM_STATE, Settings

log = logging.getLogger(__name__)

try:                                    # optional - used automatically when installed
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:                     # pragma: no cover
    HAS_XGB = False

STRATEGIES = ["class_weight", "oversampling", "undersampling"]
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def make_models(balanced: bool, settings: Settings, pos_weight: float = 1.0) -> dict:
    """Fresh (unfitted) models. `balanced=True` -> imbalance handled by class weights."""
    cw = "balanced" if balanced else None
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw),
        "Random Forest": RandomForestClassifier(
            n_estimators=settings.rf_trees, max_depth=12, min_samples_leaf=20, max_samples=0.3,
            class_weight="balanced_subsample" if balanced else None, n_jobs=-1, random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, early_stopping=False, class_weight=cw,
            random_state=RANDOM_STATE),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight if balanced else 1, eval_metric="logloss",
            n_jobs=-1, random_state=RANDOM_STATE)
    return models


def make_estimator(model, strategy: str):
    """Resampling is part of an imblearn Pipeline so it happens INSIDE every CV fold, on the
    training part only (never on validation / test data)."""
    if strategy == "oversampling":
        return ImbPipeline([("sampler", RandomOverSampler(random_state=RANDOM_STATE)), ("clf", model)])
    if strategy == "undersampling":
        return ImbPipeline([("sampler", RandomUnderSampler(random_state=RANDOM_STATE)), ("clf", model)])
    return model


def new_estimator(name: str, strategy: str, settings: Settings, pos_weight: float):
    return make_estimator(make_models(strategy == "class_weight", settings, pos_weight)[name], strategy)


def compare_models(X, y, settings: Settings):
    """Cross-validate every (model, strategy) pair on the TRAINING set.

    Returns (cv_results, best_per_model):
      * best strategy per model = highest CV PR-AUC (threshold-free); `class_weight` is preferred
        when it is within 0.002 of the best because it is simpler and does not duplicate / drop rows;
      * best_per_model is sorted by CV ROC-AUC (the ranking used to pick the models to tune).
    """
    cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    rows = []
    for strategy in STRATEGIES:
        for name in make_models(True, settings, pos_weight):
            est = new_estimator(name, strategy, settings, pos_weight)
            t0 = time.time()
            res = cross_validate(est, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
            row = {"model": name, "strategy": strategy}
            row.update({k: float(res[f"test_{k}"].mean()) for k in SCORING})
            row["time_s"] = round(time.time() - t0, 1)
            rows.append(row)
            log.info("%-24s %-14s F1=%.3f PR-AUC=%.3f ROC-AUC=%.3f (%ss)", name, strategy,
                     row["f1"], row["pr_auc"], row["roc_auc"], row["time_s"])
    cv_results = pd.DataFrame(rows)

    picked = []
    for name, g in cv_results.groupby("model", sort=False):
        best = g.sort_values("pr_auc", ascending=False).iloc[0]
        cw = g[g.strategy == "class_weight"].iloc[0]
        picked.append(cw if cw["pr_auc"] >= best["pr_auc"] - 0.002 else best)
    best_per_model = (pd.DataFrame(picked).set_index("model")
                      .sort_values(["roc_auc", "pr_auc"], ascending=False))
    return cv_results, best_per_model, pos_weight
