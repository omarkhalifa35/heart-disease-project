"""Step 5 - encoding + scaling in ONE sklearn Pipeline (fitted on the training set only).

raw dataframe -> FeatureAdder (step 6) -> encode / scale -> ColumnSelector (step 6)

The same fitted object is used in training, evaluation and deployment, so there is no
train/serve mismatch.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

from .config import (AGE_ORDER, BINARY_COLS, HEALTH_ORDER, NEW_BINARY, NEW_NUMERIC,
                     NUMERIC_COLS, ONEHOT_COLS, ORDINAL_COLS, SEX_COL)
from .transformers import ColumnSelector, FeatureAdder


def build_column_transformer() -> ColumnTransformer:
    """Encoders chosen per column type.

    Scaler = RobustScaler: the numeric columns are right-skewed, zero-inflated and the outliers are
    real values that we keep, so median / IQR is safer than mean / std or min / max.
    """
    ct = ColumnTransformer(
        transformers=[
            ("binary", OrdinalEncoder(categories=[["No", "Yes"]] * len(BINARY_COLS)), BINARY_COLS),
            ("sex", OrdinalEncoder(categories=[["Female", "Male"]]), SEX_COL),
            ("ordinal", OrdinalEncoder(categories=[AGE_ORDER, HEALTH_ORDER]), ORDINAL_COLS),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ONEHOT_COLS),
            ("scale", RobustScaler(), NUMERIC_COLS + NEW_NUMERIC),
            ("new_binary", "passthrough", NEW_BINARY),
        ],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def build_preprocessor(selected_features=None) -> Pipeline:
    """Full preprocessing pipeline. `selected_features=None` keeps all columns."""
    return Pipeline([
        ("features", FeatureAdder()),
        ("encode_scale", build_column_transformer()),
        ("select", ColumnSelector(selected_features)),
    ])
