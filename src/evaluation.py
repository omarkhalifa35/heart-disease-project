"""Step 8 - evaluation: metrics, confusion matrices, ROC / PR curves, threshold, importance."""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report, f1_score,
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from .config import RANDOM_STATE, Paths

log = logging.getLogger(__name__)


def metrics_at(y_true, proba, threshold: float = 0.5, beta: float = 2.0) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            f"f{int(beta)}": fbeta_score(y_true, pred, beta=beta),
            "roc_auc": roc_auc_score(y_true, proba),
            "pr_auc": average_precision_score(y_true, proba)}


def evaluate_models(estimators: dict, X_test, y_test, paths: Paths, tag: str, strategies: dict | None = None):
    """Metrics table + confusion matrices + ROC / PR curves for several fitted models (threshold 0.5)."""
    probas, rows = {}, []
    for name, est in estimators.items():
        p = est.predict_proba(X_test)[:, 1]
        probas[name] = p
        row = {"model": name, **metrics_at(y_test, p)}
        if strategies:
            row["strategy"] = strategies[name]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    table.round(5).to_csv(paths.tables / f"{tag}_test_metrics.csv")

    n = len(estimators)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2))
    for ax, (name, p) in zip(np.atleast_1d(axes), probas.items()):
        ConfusionMatrixDisplay.from_predictions(y_test, (p >= 0.5).astype(int), display_labels=["No", "Yes"],
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name, fontsize=10)
    fig.tight_layout(); fig.savefig(paths.figures / f"{tag}_confusion_matrices.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, p, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", label="Random"); axes[0].legend(); axes[0].set_title("ROC curves")
    axes[1].axhline(float(np.mean(y_test)), color="k", ls="--", label="Random")
    axes[1].legend(); axes[1].set_title("Precision-Recall curves")
    fig.tight_layout(); fig.savefig(paths.figures / f"{tag}_roc_pr_curves.png", dpi=130); plt.close(fig)
    return table, probas


def choose_threshold(y_true, oof_proba, beta: float = 2.0) -> float:
    """Threshold that maximises F-beta on OUT-OF-FOLD predictions of the training set."""
    prec, rec, thr = precision_recall_curve(y_true, oof_proba)
    fb = (1 + beta ** 2) * prec[:-1] * rec[:-1] / (beta ** 2 * prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(fb))])


def final_evaluation(name: str, proba, y_test, threshold: float, oof_proba, y_train, paths: Paths,
                     beta: float = 2.0) -> dict:
    """Report of the selected model: default vs tuned threshold, report text, plots."""
    comparison = pd.DataFrame({"threshold 0.5": metrics_at(y_test, proba, 0.5, beta),
                               f"threshold {threshold:.2f}": metrics_at(y_test, proba, threshold, beta)}).T
    comparison.round(5).to_csv(paths.tables / "final_threshold_comparison.csv")
    text = classification_report(y_test, (np.asarray(proba) >= threshold).astype(int),
                                 target_names=["No heart disease", "Heart disease"])
    (paths.tables / "final_classification_report.txt").write_text(text)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, t in zip(axes[:2], [0.5, threshold]):
        ConfusionMatrixDisplay.from_predictions(y_test, (np.asarray(proba) >= t).astype(int),
                                                display_labels=["No", "Yes"], cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{name} @ threshold {t:.2f}", fontsize=10)
    prec, rec, thr = precision_recall_curve(y_train, oof_proba)
    axes[2].plot(thr, prec[:-1], label="Precision"); axes[2].plot(thr, rec[:-1], label="Recall")
    axes[2].axvline(threshold, color="red", ls="--", label=f"chosen = {threshold:.2f}")
    axes[2].set_xlabel("Threshold (out-of-fold, training set)"); axes[2].legend()
    axes[2].set_title("Precision / Recall vs threshold")
    fig.tight_layout(); fig.savefig(paths.figures / "final_threshold.png", dpi=130); plt.close(fig)
    return {"comparison": comparison, "report_text": text}


def importance_plot(estimator, X_test, y_test, paths: Paths, n_rows: int) -> pd.Series:
    """Permutation importance of the final model on (a sample of) the test set."""
    Xs = X_test.sample(n=min(n_rows, len(X_test)), random_state=RANDOM_STATE)
    ys = y_test.loc[Xs.index]
    res = permutation_importance(estimator, Xs, ys, scoring="roc_auc", n_repeats=5,
                                 random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.Series(res.importances_mean, index=X_test.columns).sort_values()
    imp.sort_values(ascending=False).round(5).to_csv(paths.tables / "final_permutation_importance.csv",
                                                    header=["roc_auc_drop"])
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax, color="seagreen")
    ax.set_title("Permutation importance of the final model (drop in ROC-AUC)")
    fig.tight_layout(); fig.savefig(paths.figures / "final_feature_importance.png", dpi=130); plt.close(fig)
    return imp.sort_values(ascending=False)
