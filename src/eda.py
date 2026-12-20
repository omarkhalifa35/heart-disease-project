"""Step 4 - Exploratory Data Analysis. Everything is saved to reports/figures and reports/tables."""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (AGE_ORDER, BINARY_COLS, HEALTH_ORDER, NUMERIC_COLS, ONEHOT_COLS, TARGET, Paths)

log = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")
logging.getLogger("matplotlib").setLevel(logging.WARNING)


def _save(fig, paths: Paths, name: str):
    fig.tight_layout()
    fig.savefig(paths.figures / name, dpi=130)
    plt.close(fig)


def run_eda(train_df: pd.DataFrame, paths: Paths) -> dict:
    """`train_df` = training features + target (EDA is done on the training set only)."""
    out = {}

    # --- summary statistics
    num_desc = train_df[NUMERIC_COLS].describe().T.round(2)
    num_desc["skew"] = train_df[NUMERIC_COLS].skew().round(2)
    num_desc["kurtosis"] = train_df[NUMERIC_COLS].kurt().round(2)
    num_desc["pct_zeros"] = ((train_df[NUMERIC_COLS] == 0).mean() * 100).round(1)
    num_desc.to_csv(paths.tables / "eda_numeric_summary.csv")
    cat_cols = [c for c in train_df.columns if c not in NUMERIC_COLS + [TARGET]]
    train_df[cat_cols].describe().T.to_csv(paths.tables / "eda_categorical_summary.csv")
    out["numeric_summary"] = num_desc

    # --- class balance
    counts = train_df[TARGET].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(2)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["No heart disease", "Heart disease"], counts.values, color=["#4C78A8", "#E45756"])
    for b, p in zip(bars, pct.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{p}%", ha="center", va="bottom")
    ax.set_title("Class balance (training set)"); ax.set_ylabel("Samples")
    _save(fig, paths, "eda_class_balance.png")
    out["class_balance_pct"] = {"no": float(pct.get(0, 0)), "yes": float(pct.get(1, 0))}
    out["imbalance_ratio"] = round(float(counts.get(0, 0) / max(counts.get(1, 1), 1)), 1)

    # --- numeric: histograms (by class) and boxplots
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for i, col in enumerate(NUMERIC_COLS):
        sns.histplot(data=train_df, x=col, hue=TARGET, bins=35, stat="density", common_norm=False,
                     element="step", ax=axes[0, i])
        axes[0, i].set_title(f"{col} - histogram by class")
        sns.boxplot(data=train_df, x=TARGET, y=col, ax=axes[1, i])
        axes[1, i].set_title(f"{col} - boxplot by class")
    _save(fig, paths, "eda_numeric_distributions.png")

    # --- categorical: heart-disease rate in every category
    cats = BINARY_COLS + ["Sex", "AgeCategory", "GenHealth"] + ONEHOT_COLS
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    for ax, col in zip(axes.ravel(), cats):
        order = AGE_ORDER if col == "AgeCategory" else HEALTH_ORDER if col == "GenHealth" else None
        rate = train_df.groupby(col)[TARGET].mean().mul(100)
        if order:
            rate = rate.reindex(order)
        rate.plot.bar(ax=ax, color="#E45756")
        ax.set_title(f"% heart disease by {col}"); ax.set_xlabel(""); ax.set_ylabel("%")
        ax.tick_params(axis="x", rotation=45)
    for ax in axes.ravel()[len(cats):]:
        ax.axis("off")
    _save(fig, paths, "eda_categorical_vs_target.png")

    # --- correlation of the encoded features with the target
    enc = pd.DataFrame(index=train_df.index)
    for c in BINARY_COLS:
        enc[c] = (train_df[c] == "Yes").astype(int)
    enc["Sex_Male"] = (train_df["Sex"] == "Male").astype(int)
    enc["AgeCategory"] = train_df["AgeCategory"].map({v: i for i, v in enumerate(AGE_ORDER)})
    enc["GenHealth"] = train_df["GenHealth"].map({v: i for i, v in enumerate(HEALTH_ORDER)})
    enc["Diabetic_Yes"] = (train_df["Diabetic"] == "Yes").astype(int)
    for c in NUMERIC_COLS:
        enc[c] = train_df[c]
    enc[TARGET] = train_df[TARGET]
    corr = enc.corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation matrix (encoded features, training set)")
    _save(fig, paths, "eda_correlation_heatmap.png")
    top = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False).head(8).round(3)
    top.to_csv(paths.tables / "eda_top_correlations_with_target.csv", header=["correlation"])
    out["top_correlations"] = top.to_dict()

    log.info("EDA figures saved to %s", paths.figures)
    return out
