"""Smoke test: runs the whole pipeline (fast settings) on fake data and checks the saved model.
Run with:  pytest -q"""
import pandas as pd
import pytest

from run_pipeline import run
from src.config import Paths, Settings
from src.inference import load_bundle, predict_record
from tests.synthetic import make_fake_heart_data


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    csv = root / "fake.csv"
    make_fake_heart_data(6000).to_csv(csv, index=False)
    p = Paths(data=csv, artifacts=root / "artifacts", reports=root / "reports").ensure()
    run(p, Settings.fast(), skip_eda=False, skip_tuning=False, make_report=True)
    return p


def test_outputs_exist(paths):
    assert paths.bundle.exists()
    assert (paths.reports / "Heart_Disease_ML_Report.pdf").exists()
    assert (paths.tables / "step7_cv_results.csv").exists()


def test_prediction(paths):
    bundle = load_bundle(paths.bundle)
    rec = make_fake_heart_data(5, seed=1).drop(columns="HeartDisease").iloc[0].to_dict()
    out = predict_record(bundle, rec)
    assert 0 <= out["risk_score"] <= 1 and out["risk_level"] in {"Low", "Moderate", "High"}
