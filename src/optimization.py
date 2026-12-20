"""Step 9 - hyper-parameter tuning (RandomizedSearchCV) of the best models from step 7."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)

from .config import RANDOM_STATE, Settings
from .modeling import new_estimator

log = logging.getLogger(__name__)

TUNING_SCORING = "roc_auc"


def _plain(v):
    """numpy scalar -> python number (cleaner logs / tables)"""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return round(float(v), 5)
    return v


def param_space(name: str) -> dict:
    if name == "Logistic Regression":
        return {"C": loguniform(1e-3, 1e2)}
    if name == "Random Forest":
        return {"n_estimators": randint(100, 300), "max_depth": randint(6, 20),
                "min_samples_leaf": randint(5, 60), "max_features": ["sqrt", 0.5, 0.8]}
    if name == "Hist Gradient Boosting":
        return {"learning_rate": loguniform(0.03, 0.3), "max_iter": randint(100, 400),
                "max_leaf_nodes": randint(15, 63), "min_samples_leaf": randint(20, 200),
                "l2_regularization": loguniform(1e-3, 10)}
    if name == "XGBoost":
        return {"n_estimators": randint(150, 500), "max_depth": randint(3, 8),
                "learning_rate": loguniform(0.03, 0.3), "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": randint(1, 20)}
    raise ValueError(name)


def tune_models(names, strategies: dict, X, y, settings: Settings, pos_weight: float) -> dict:
    """Tune each model on a stratified sub-sample (speed), compare with the un-tuned version on the
    SAME sub-sample and folds, keep the better one, and refit it on the full training set.

    Returns {name: {"estimator", "strategy", "params", "baseline_cv", "tuned_cv", "used", "cv_score"}}
    """
    if len(X) > settings.tune_rows:
        Xs, _, ys, _ = train_test_split(X, y, train_size=settings.tune_rows, stratify=y,
                                        random_state=RANDOM_STATE)
    else:
        Xs, ys = X, y
    cv = StratifiedKFold(n_splits=settings.tune_cv, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name in names:
        strategy = strategies[name]
        prefix = "" if strategy == "class_weight" else "clf__"
        base = new_estimator(name, strategy, settings, pos_weight)

        baseline = float(cross_val_score(clone(base), Xs, ys, cv=cv, scoring=TUNING_SCORING).mean())
        search = RandomizedSearchCV(
            clone(base), {prefix + k: v for k, v in param_space(name).items()},
            n_iter=settings.tune_iter, scoring=TUNING_SCORING, cv=cv, refit=False,
            random_state=RANDOM_STATE, n_jobs=1, error_score="raise")
        search.fit(Xs, ys)
        tuned = float(search.best_score_)

        use_tuned = tuned > baseline
        final = clone(base)
        if use_tuned:
            final.set_params(**search.best_params_)
        final.fit(X, y)                                   # refit on ALL training rows
        results[name] = {
            "estimator": final, "strategy": strategy,
            "params": {k.replace("clf__", ""): _plain(v) for k, v in search.best_params_.items()},
            "baseline_cv": baseline, "tuned_cv": tuned,
            "used": "tuned" if use_tuned else "baseline", "cv_score": max(baseline, tuned)}
        log.info("%s: baseline %.4f -> tuned %.4f (%s) %s", name, baseline, tuned,
                 results[name]["used"], results[name]["params"])
    return results


def tuning_table(results: dict) -> pd.DataFrame:
    return pd.DataFrame([{"model": n, "strategy": r["strategy"], f"baseline_cv_{TUNING_SCORING}": r["baseline_cv"],
                          f"tuned_cv_{TUNING_SCORING}": r["tuned_cv"], "used": r["used"],
                          "best_params": str(r["params"])} for n, r in results.items()]).set_index("model")
