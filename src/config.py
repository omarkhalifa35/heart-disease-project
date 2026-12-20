"""Central configuration: paths, column groups, category orders and run settings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET = "HeartDisease"
DEFAULT_DATA = ROOT / "data" / "raw" / "heart_2020_cleaned.csv"

# ----------------------------------------------------------------------------- columns
BINARY_COLS = ["Smoking", "AlcoholDrinking", "Stroke", "DiffWalking",
               "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer"]
SEX_COL = ["Sex"]
ORDINAL_COLS = ["AgeCategory", "GenHealth"]
ONEHOT_COLS = ["Race", "Diabetic"]
NUMERIC_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]

AGE_ORDER = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
             "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older"]
HEALTH_ORDER = ["Poor", "Fair", "Good", "Very good", "Excellent"]
RACE_OPTIONS = ["American Indian/Alaskan Native", "Asian", "Black", "Hispanic", "Other", "White"]
DIABETIC_OPTIONS = ["No", "No, borderline diabetes", "Yes", "Yes (during pregnancy)"]

RAW_FEATURES = BINARY_COLS + SEX_COL + ORDINAL_COLS + ONEHOT_COLS + NUMERIC_COLS  # the 17 inputs

# engineered features (created in src/transformers.py)
NEW_NUMERIC = ["BadDays_Total", "ChronicCount", "RiskBehaviors", "BMI_Category", "Age_x_GenHealth"]
NEW_BINARY = ["Sleep_Abnormal"]

# values allowed in the raw file (anything else is treated as wrong data in the cleaning step)
ALLOWED_VALUES = {c: ["No", "Yes"] for c in BINARY_COLS}
ALLOWED_VALUES.update({TARGET: ["No", "Yes"], "Sex": ["Female", "Male"], "AgeCategory": AGE_ORDER,
                       "GenHealth": HEALTH_ORDER, "Race": RACE_OPTIONS, "Diabetic": DIABETIC_OPTIONS})
# (min, max) inclusive. PhysicalHealth / MentalHealth = bad days in the last 30 days.
VALID_RANGES = {"BMI": (10, 100), "PhysicalHealth": (0, 30), "MentalHealth": (0, 30), "SleepTime": (1, 24)}

FEATURE_DESCRIPTIONS = {
    "HeartDisease": "TARGET - ever reported coronary heart disease (CHD) or myocardial infarction (Yes/No)",
    "BMI": "Body Mass Index",
    "Smoking": "Smoked at least 100 cigarettes in life (Yes/No)",
    "AlcoholDrinking": "Heavy drinker (Yes/No)",
    "Stroke": "Ever had a stroke (Yes/No)",
    "PhysicalHealth": "Days in the last 30 with physical illness or injury (0-30)",
    "MentalHealth": "Days in the last 30 with bad mental health (0-30)",
    "DiffWalking": "Serious difficulty walking or climbing stairs (Yes/No)",
    "Sex": "Female / Male",
    "AgeCategory": "Age group (13 categories, 18-24 ... 80 or older)",
    "Race": "Race / ethnicity (6 groups)",
    "Diabetic": "Diabetes status (4 values)",
    "PhysicalActivity": "Physical activity in the last 30 days outside of work (Yes/No)",
    "GenHealth": "Self-rated general health (Poor ... Excellent)",
    "SleepTime": "Average hours of sleep per 24 hours",
    "Asthma": "Ever had asthma (Yes/No)",
    "KidneyDisease": "Ever had kidney disease (Yes/No)",
    "SkinCancer": "Ever had skin cancer (Yes/No)",
}


# ----------------------------------------------------------------------------- run settings
@dataclass
class Settings:
    """Knobs that trade speed for thoroughness. `Settings.fast()` is for quick tests."""
    cv_folds: int = 3          # CV folds used to compare models / strategies (step 7)
    rf_trees: int = 150        # trees of the baseline Random Forest
    mi_rows: int = 60000       # rows used for Mutual Information (step 6)
    tune_iter: int = 12        # random-search iterations per model (step 9)
    tune_rows: int = 80000     # rows used during the search (final model is refit on all rows)
    tune_cv: int = 3
    perm_rows: int = 10000     # rows used for permutation importance
    threshold_beta: float = 2.0  # F-beta used to choose the decision threshold (2 = recall matters more)

    @classmethod
    def fast(cls) -> "Settings":
        return cls(cv_folds=2, rf_trees=40, mi_rows=10000, tune_iter=3, tune_rows=15000,
                   tune_cv=2, perm_rows=3000)


@dataclass
class Paths:
    data: Path = DEFAULT_DATA
    artifacts: Path = ROOT / "artifacts"
    reports: Path = ROOT / "reports"

    def __post_init__(self):
        self.data, self.artifacts, self.reports = Path(self.data), Path(self.artifacts), Path(self.reports)

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def tables(self) -> Path:
        return self.reports / "tables"

    @property
    def bundle(self) -> Path:
        return self.artifacts / "final_model.joblib"

    def ensure(self) -> "Paths":
        for p in (self.artifacts, self.figures, self.tables):
            p.mkdir(parents=True, exist_ok=True)
        return self
