"""Step 6 - feature selection (+ PCA check). The new features themselves are built in transformers.py."""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from .config import NEW_BINARY, NEW_NUMERIC, RANDOM_STATE, Paths, Settings
from .transformers import FeatureAdder

log = logging.getLogger(__name__)


def new_features_effect(X_train_raw: pd.DataFrame, y_train: pd.Series, paths: Paths) -> pd.DataFrame:
    """Heart-disease rate for each value of the new discrete features (shows they carry signal)."""
    tmp = FeatureAdder().transform(X_train_raw)
    rows = []
    for col in ["ChronicCount", "RiskBehaviors", "BMI_Category", "Sleep_Abnormal"]:
        g = y_train.groupby(tmp[col]).agg(["mean", "count"])
        for value, r in g.iterrows():
            rows.append({"feature": col, "value": value, "pct_heart_disease": round(r["mean"] * 100, 1),
                         "n": int(r["count"])})
    df = pd.DataFrame(rows)
    df.to_csv(paths.tables / "new_features_effect.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, col in zip(axes, df.feature.unique()):
        d = df[df.feature == col]
        ax.bar(d.value.astype(int).astype(str), d.pct_heart_disease, color="#E45756")
        ax.set_title(col); ax.set_ylabel("% heart disease")
    fig.tight_layout(); fig.savefig(paths.figures / "fe_new_features_effect.png", dpi=130); plt.close(fig)
    return df


def select_features(Xt: pd.DataFrame, y: pd.Series, paths: Paths, settings: Settings,
                    corr_threshold: float = 0.85, min_rf: float = 0.003, min_mi: float = 0.001) -> dict:
    """Choose features using the TRAINING data only.

    A feature is dropped when
      * it is almost a copy of another one (|corr| > corr_threshold) - the engineered copy goes (or the one with lower MI), or
      * it is weak in BOTH views (RF importance < min_rf AND mutual information < min_mi).
    """
    # 1) correlation with the target / between features
    corr_target = Xt.corrwith(y)
    corr = Xt.corr()
    fig, axes = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw={"width_ratios": [1, 1.5]})
    corr_target.sort_values().plot.barh(ax=axes[0], color="steelblue")
    axes[0].set_title("Correlation with HeartDisease (train)")
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=axes[1], cbar_kws={"shrink": .7})
    axes[1].set_title("Correlation between features (train)")
    fig.tight_layout(); fig.savefig(paths.figures / "fs_correlation.png", dpi=110); plt.close(fig)

    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    high_pairs = upper[upper.abs() > corr_threshold]
    high_pairs = high_pairs.reindex(high_pairs.abs().sort_values(ascending=False).index)

    # 2) mutual information (sample for speed)
    idx = Xt.sample(n=min(settings.mi_rows, len(Xt)), random_state=RANDOM_STATE).index
    discrete = (Xt.nunique() <= 15).values
    Xmi = Xt.loc[idx].copy()
    for c in Xt.columns[discrete]:                       # discrete columns -> integer codes
        Xmi[c] = pd.factorize(Xmi[c])[0]
    mi = pd.Series(mutual_info_classif(Xmi, y.loc[idx], discrete_features=discrete,
                                       random_state=RANDOM_STATE), index=Xt.columns)

    # 3) random-forest importance
    rf = RandomForestClassifier(n_estimators=min(100, settings.rf_trees), max_depth=10, min_samples_leaf=50,
                                max_samples=0.5, class_weight="balanced_subsample", n_jobs=-1,
                                random_state=RANDOM_STATE).fit(Xt, y)
    rf_imp = pd.Series(rf.feature_importances_, index=Xt.columns)

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    mi.sort_values().plot.barh(ax=axes[0], color="darkorange"); axes[0].set_title("Mutual Information")
    rf_imp.sort_values().plot.barh(ax=axes[1], color="seagreen"); axes[1].set_title("Random Forest importance")
    fig.tight_layout(); fig.savefig(paths.figures / "fs_importance.png", dpi=120); plt.close(fig)

    ranking = pd.DataFrame({"abs_corr_target": corr_target.abs(), "MI": mi, "RF_importance": rf_imp})
    ranking = ranking.sort_values("RF_importance", ascending=False)

    # selection rule
    dropped = {}
    for (a, b), r in high_pairs.items():
        if a in dropped or b in dropped:
            continue
        derived = set(NEW_NUMERIC + NEW_BINARY)
        if (a in derived) != (b in derived):             # raw vs engineered copy -> drop the engineered one
            weaker = a if a in derived else b
        else:
            weaker = a if ranking.loc[a, "MI"] < ranking.loc[b, "MI"] else b
        dropped[weaker] = f"redundant with {b if weaker == a else a} (corr={r:.2f})"
    weak = ranking[(ranking.RF_importance < min_rf) & (ranking.MI < min_mi)].index
    for c in weak:
        dropped.setdefault(c, "weak in both Mutual Information and RF importance")
    selected = [c for c in Xt.columns if c not in dropped]
    ranking["selected"] = ranking.index.isin(selected)
    ranking.round(5).to_csv(paths.tables / "feature_ranking.csv")

    # PCA - checked, applied only if it really reduces the dimension
    pca = PCA(random_state=RANDOM_STATE).fit(Xt[selected])
    cum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.argmax(cum >= 0.95)) + 1
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker="o")
    ax.axhline(0.95, color="red", ls="--", label="95% variance"); ax.axvline(n95, color="gray", ls=":")
    ax.set_xlabel("Number of components"); ax.set_ylabel("Cumulative explained variance"); ax.legend()
    ax.set_title("PCA on the selected features")
    fig.tight_layout(); fig.savefig(paths.figures / "fs_pca.png", dpi=130); plt.close(fig)
    pca_used = n95 <= 0.6 * len(selected)       # only worth it if it removes >= 40% of the dimensions

    log.info("Kept %d / %d features. Dropped: %s", len(selected), Xt.shape[1], dropped)
    return {"selected": selected, "dropped": dropped, "ranking": ranking,
            "pca_n95": n95, "pca_total": len(selected), "pca_used": False,
            "pca_would_help": bool(pca_used), "high_corr_pairs": {f"{a} | {b}": round(float(r), 3)
                                                                   for (a, b), r in high_pairs.items()}}
