"""Runs the WHOLE project, step 2 -> step 11, and saves the model + figures + PDF report.

PyCharm: right-click this file -> Run 'run_pipeline'      (or: python run_pipeline.py)
Useful options:
    --data PATH        path of heart_2020_cleaned.csv       (default: data/raw/heart_2020_cleaned.csv)
    --fast             small & quick settings (a few minutes) - good for checking that everything works
    --sample N         use only N random rows (debugging)
    --skip-eda / --skip-tuning / --no-report
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")          # save figures to files, never open windows

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import data_cleaning, eda, evaluation, feature_engineering, modeling, optimization
from src.config import DEFAULT_DATA, RANDOM_STATE, TARGET, Paths, Settings
from src.preprocessing import build_preprocessor

log = logging.getLogger("pipeline")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.round(5).to_dict(orient="index")
    if isinstance(o, pd.Series):
        return o.round(5).to_dict()
    return str(o)


def run(paths: Paths, settings: Settings, sample: int | None = None, skip_eda: bool = False,
        skip_tuning: bool = False, make_report: bool = True) -> dict:
    paths.ensure()
    summary: dict = {"created": datetime.now().isoformat(timespec="seconds"),
                     "sklearn_version": sklearn.__version__, "settings": settings.__dict__}
    t_start = time.time()

    # ------------------------------------------------------------------ steps 2-3: data + cleaning
    log.info("STEP 2-3  load + clean")
    raw = data_cleaning.load_raw(paths.data)
    if sample:
        raw = raw.sample(n=min(sample, len(raw)), random_state=RANDOM_STATE)
    df, clean_report = data_cleaning.clean(raw)
    summary["cleaning"] = clean_report
    X_train, X_test, y_train, y_test = data_cleaning.split_data(df)
    summary["split"] = {"train": len(X_train), "test": len(X_test), "n_features": X_train.shape[1]}
    outliers = data_cleaning.outlier_report(X_train)
    outliers.to_csv(paths.tables / "outliers_iqr.csv", index=False)
    summary["outliers"] = outliers

    # ------------------------------------------------------------------ step 4: EDA
    if not skip_eda:
        log.info("STEP 4    EDA")
        summary["eda"] = eda.run_eda(X_train.assign(**{TARGET: y_train}), paths)

    # ------------------------------------------------------------------ steps 5-6: preprocessing + features
    log.info("STEP 5-6  preprocessing + feature engineering / selection")
    pre_all = build_preprocessor(None).fit(X_train)                 # fitted on TRAIN only
    Xt_all = pre_all.transform(X_train)
    summary["n_features_before_selection"] = Xt_all.shape[1]
    feature_engineering.new_features_effect(X_train, y_train, paths)
    fs = feature_engineering.select_features(Xt_all, y_train, paths, settings)
    summary["feature_selection"] = {k: v for k, v in fs.items() if k != "ranking"}
    selected = fs["selected"]

    preprocessor = build_preprocessor(selected).fit(X_train)        # final preprocessing pipeline
    X_train_sel, X_test_sel = preprocessor.transform(X_train), preprocessor.transform(X_test)
    assert list(X_train_sel.columns) == selected == list(X_test_sel.columns)
    summary["final_features"] = selected

    # ------------------------------------------------------------------ step 7: model building
    log.info("STEP 7    model building (cross-validation: %d folds)", settings.cv_folds)
    cv_results, best_per_model, pos_weight = modeling.compare_models(X_train_sel, y_train, settings)
    cv_results.round(5).to_csv(paths.tables / "step7_cv_results.csv", index=False)
    best_per_model.round(5).to_csv(paths.tables / "step7_best_strategy_per_model.csv")
    strategies = best_per_model["strategy"].to_dict()
    summary["cv_results"] = cv_results
    summary["best_per_model"] = best_per_model

    baseline_models = {}
    for name in best_per_model.index:
        est = modeling.new_estimator(name, strategies[name], settings, pos_weight)
        baseline_models[name] = est.fit(X_train_sel, y_train)

    # ------------------------------------------------------------------ step 8: evaluation (baseline models)
    log.info("STEP 8    evaluation of the baseline models on the test set")
    base_table, _ = evaluation.evaluate_models(baseline_models, X_test_sel, y_test, paths, "step8_baseline",
                                               strategies)
    summary["step8_baseline_test"] = base_table

    # ------------------------------------------------------------------ step 9: optimization
    top2 = list(best_per_model.index[:2])
    if skip_tuning:
        log.info("STEP 9    skipped (--skip-tuning)")
        tuned = {n: {"estimator": baseline_models[n], "strategy": strategies[n], "params": {},
                     "baseline_cv": float(best_per_model.loc[n, "roc_auc"]), "tuned_cv": float("nan"),
                     "used": "baseline", "cv_score": float(best_per_model.loc[n, "roc_auc"])} for n in top2}
    else:
        log.info("STEP 9    hyper-parameter tuning of %s", top2)
        tuned = optimization.tune_models(top2, strategies, X_train_sel, y_train, settings, pos_weight)
        optimization.tuning_table(tuned).to_csv(paths.tables / "step9_tuning.csv")
    summary["tuning"] = optimization.tuning_table(tuned) if not skip_tuning else None
    summary["top2"] = top2

    tuned_models = {n: r["estimator"] for n, r in tuned.items()}
    tuned_table, probas = evaluation.evaluate_models(tuned_models, X_test_sel, y_test, paths, "step9_tuned",
                                                     {n: r["strategy"] for n, r in tuned.items()})
    summary["step9_tuned_test"] = tuned_table

    # best model = best CV score (NOT test score) among the tuned top-2
    best_name = max(tuned, key=lambda n: tuned[n]["cv_score"])
    best_est = tuned[best_name]["estimator"]
    summary["best_model"] = best_name
    summary["best_strategy"] = tuned[best_name]["strategy"]
    summary["best_params"] = tuned[best_name]["params"]
    log.info("Selected model: %s", best_name)

    # decision threshold from out-of-fold predictions of the training set
    cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(clone(best_est), X_train_sel, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = evaluation.choose_threshold(y_train, oof, settings.threshold_beta)
    fin = evaluation.final_evaluation(best_name, probas[best_name], y_test, threshold, oof, y_train, paths,
                                      settings.threshold_beta)
    summary["threshold"] = threshold
    summary["final_comparison"] = fin["comparison"]
    summary["final_report_text"] = fin["report_text"]
    final_metrics = evaluation.metrics_at(y_test, probas[best_name], threshold, settings.threshold_beta)
    summary["final_metrics"] = final_metrics
    summary["permutation_importance"] = evaluation.importance_plot(best_est, X_test_sel, y_test, paths,
                                                                   settings.perm_rows)

    # ------------------------------------------------------------------ step 10: save for deployment
    bundle = {"preprocessor": preprocessor, "model": best_est, "threshold": threshold,
              "model_name": best_name, "strategy": tuned[best_name]["strategy"],
              "selected_features": selected, "test_metrics": final_metrics,
              "sklearn_version": sklearn.__version__, "created": summary["created"]}
    joblib.dump(bundle, paths.bundle, compress=3)
    size_mb = paths.bundle.stat().st_size / 1e6
    summary["bundle_size_mb"] = round(size_mb, 2)
    log.info("Saved %s (%.1f MB)", paths.bundle, size_mb)

    summary["runtime_min"] = round((time.time() - t_start) / 60, 1)
    (paths.artifacts / "run_summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable))

    # ------------------------------------------------------------------ step 11: report
    if make_report:
        from src.report import build_report
        pdf = build_report(paths)
        log.info("Report saved: %s", pdf)

    log.info("DONE in %.1f min", summary["runtime_min"])
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--skip-eda", action="store_true")
    ap.add_argument("--skip-tuning", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--reports-dir", default=None)
    a = ap.parse_args()

    kw = {"data": a.data}
    if a.artifacts_dir:
        kw["artifacts"] = a.artifacts_dir
    if a.reports_dir:
        kw["reports"] = a.reports_dir
    paths = Paths(**kw).ensure()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(paths.reports / "pipeline.log", "w")])
    for noisy in ("matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run(paths, Settings.fast() if a.fast else Settings(), a.sample, a.skip_eda, a.skip_tuning, not a.no_report)


if __name__ == "__main__":
    main()
