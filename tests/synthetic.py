"""Small fake dataset with the same columns as heart_2020_cleaned.csv - ONLY for smoke tests."""
import numpy as np
import pandas as pd

from src.config import AGE_ORDER, DIABETIC_OPTIONS, HEALTH_ORDER, RACE_OPTIONS


def make_fake_heart_data(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yn = lambda p: np.where(rng.random(n) < p, "Yes", "No")
    df = pd.DataFrame({
        "BMI": np.clip(rng.lognormal(3.3, .22, n), 12, 95).round(2),
        "Smoking": yn(.4), "AlcoholDrinking": yn(.07), "Stroke": yn(.04),
        "PhysicalHealth": np.where(rng.random(n) < .65, 0, rng.integers(1, 31, n)).astype(float),
        "MentalHealth": np.where(rng.random(n) < .6, 0, rng.integers(1, 31, n)).astype(float),
        "DiffWalking": yn(.14), "Sex": rng.choice(["Female", "Male"], n),
        "AgeCategory": rng.choice(AGE_ORDER, n), "Race": rng.choice(RACE_OPTIONS, n),
        "Diabetic": rng.choice(DIABETIC_OPTIONS, n, p=[.83, .03, .13, .01]),
        "PhysicalActivity": yn(.77), "GenHealth": rng.choice(HEALTH_ORDER, n),
        "SleepTime": np.clip(rng.normal(7, 1.4, n).round(), 1, 24).astype(float),
        "Asthma": yn(.14), "KidneyDisease": yn(.04), "SkinCancer": yn(.09)})
    a = df.AgeCategory.map({k: i for i, k in enumerate(AGE_ORDER)})
    g = df.GenHealth.map({k: i for i, k in enumerate(HEALTH_ORDER)})
    z = (-5.2 + .28 * a + .5 * (df.Smoking == "Yes") + 1.2 * (df.Stroke == "Yes") + .6 * (df.DiffWalking == "Yes")
         + .5 * (df.Sex == "Male") + .3 * (4 - g) + .5 * (df.Diabetic == "Yes") + .6 * (df.KidneyDisease == "Yes"))
    df.insert(0, "HeartDisease", np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No"))
    return df
