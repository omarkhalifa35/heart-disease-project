"""Custom scikit-learn transformers.

They live in their own module so the saved model can be loaded by the API / Streamlit app
(joblib needs to import the same classes that were used when the model was trained).
"""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import AGE_ORDER, HEALTH_ORDER

_AGE_IDX = {v: i for i, v in enumerate(AGE_ORDER)}
_HEALTH_IDX = {v: i for i, v in enumerate(HEALTH_ORDER)}      # 0 = Poor ... 4 = Excellent


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Step 6 - adds meaningful new features to the RAW dataframe (no fitting needed).

    BadDays_Total   PhysicalHealth + MentalHealth (bad days in the last 30)
    ChronicCount    number of: Stroke, KidneyDisease, Asthma, SkinCancer, Diabetic == Yes
    RiskBehaviors   Smoking + AlcoholDrinking + no physical activity
    BMI_Category    WHO groups: 0 under (<18.5), 1 normal, 2 over (25-30), 3 obese (30+)
    Sleep_Abnormal  1 if sleeping < 6 h or > 9 h
    Age_x_GenHealth age index * (4 - general-health index)  -> old AND in poor health
    """

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]          # marks the transformer as "fitted" for sklearn
        return self

    def transform(self, X):
        X = X.copy()
        yes = lambda c: (X[c] == "Yes").astype(float)

        X["BadDays_Total"] = (X["PhysicalHealth"] + X["MentalHealth"]).astype(float)
        X["ChronicCount"] = (yes("Stroke") + yes("KidneyDisease") + yes("Asthma") + yes("SkinCancer")
                             + (X["Diabetic"] == "Yes").astype(float))
        X["RiskBehaviors"] = yes("Smoking") + yes("AlcoholDrinking") + (X["PhysicalActivity"] == "No").astype(float)
        X["BMI_Category"] = pd.cut(X["BMI"], bins=[0, 18.5, 25, 30, float("inf")],
                                   labels=False, right=False).astype(float)
        X["Sleep_Abnormal"] = ((X["SleepTime"] < 6) | (X["SleepTime"] > 9)).astype(float)
        age = X["AgeCategory"].map(_AGE_IDX).astype(float)
        health = X["GenHealth"].map(_HEALTH_IDX).astype(float)
        X["Age_x_GenHealth"] = age * (4 - health)
        return X


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keeps only the selected columns (the output of the feature-selection step).
    `columns=None` keeps everything (used before the selection is known)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.columns_ = None if self.columns is None else list(self.columns)   # marks it as "fitted"
        return self

    def transform(self, X):
        return X if self.columns is None else X[list(self.columns)]
