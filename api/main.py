"""FastAPI service.   Run from the project root:   uvicorn api.main:app --reload
Docs (Swagger UI): http://127.0.0.1:8000/docs
Set MODEL_PATH to use a model file other than artifacts/final_model.joblib.
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # so `import src` works from anywhere

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.inference import load_bundle, predict_dataframe, predict_record, risk_level

YesNo = Literal["Yes", "No"]
AgeCat = Literal["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
                 "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older"]
GenHealth = Literal["Poor", "Fair", "Good", "Very good", "Excellent"]
Race = Literal["American Indian/Alaskan Native", "Asian", "Black", "Hispanic", "Other", "White"]
Diabetic = Literal["No", "No, borderline diabetes", "Yes", "Yes (during pregnancy)"]


class Patient(BaseModel):
    """The 17 questionnaire answers (same names as the training data)."""
    BMI: float = Field(..., ge=10, le=100, description="Body Mass Index")
    Smoking: YesNo
    AlcoholDrinking: YesNo
    Stroke: YesNo
    PhysicalHealth: float = Field(..., ge=0, le=30, description="Bad physical-health days in the last 30")
    MentalHealth: float = Field(..., ge=0, le=30, description="Bad mental-health days in the last 30")
    DiffWalking: YesNo
    Sex: Literal["Female", "Male"]
    AgeCategory: AgeCat
    Race: Race
    Diabetic: Diabetic
    PhysicalActivity: YesNo
    GenHealth: GenHealth
    SleepTime: float = Field(..., ge=1, le=24, description="Hours of sleep per day")
    Asthma: YesNo
    KidneyDisease: YesNo
    SkinCancer: YesNo

    model_config = ConfigDict(json_schema_extra={"example": {
        "BMI": 28.5, "Smoking": "Yes", "AlcoholDrinking": "No", "Stroke": "No", "PhysicalHealth": 3,
        "MentalHealth": 0, "DiffWalking": "No", "Sex": "Male", "AgeCategory": "65-69", "Race": "White",
        "Diabetic": "Yes", "PhysicalActivity": "No", "GenHealth": "Fair", "SleepTime": 7,
        "Asthma": "No", "KidneyDisease": "No", "SkinCancer": "No"}})


class Prediction(BaseModel):
    risk_score: float = Field(..., description="model score in [0, 1] (a risk ranking, not a calibrated probability)")
    threshold: float
    prediction: int = Field(..., description="1 = heart disease likely, 0 = unlikely")
    label: str
    risk_level: Literal["Low", "Moderate", "High"]


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["bundle"] = load_bundle(os.getenv("MODEL_PATH"))
    yield
    state.clear()


app = FastAPI(title="Heart Disease Prediction API", version="1.0.0", lifespan=lifespan,
              description="Educational screening model trained on the CDC BRFSS 2020 survey. "
                          "Not a medical diagnosis.")


@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API - see /docs", "endpoints": ["/health", "/predict", "/predict/batch"]}


@app.get("/health")
def health():
    b = state["bundle"]
    return {"status": "ok", "model": b["model_name"], "imbalance_strategy": b["strategy"],
            "threshold": round(float(b["threshold"]), 4), "n_model_features": len(b["selected_features"]),
            "test_metrics": {k: round(float(v), 4) for k, v in b["test_metrics"].items()}}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    return predict_record(state["bundle"], patient.model_dump())


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(patients: List[Patient]):
    if not 0 < len(patients) <= 1000:
        raise HTTPException(status_code=422, detail="Send between 1 and 1000 patients.")
    b = state["bundle"]
    scores = predict_dataframe(b, pd.DataFrame([p.model_dump() for p in patients]))
    thr = float(b["threshold"])
    return [{"risk_score": round(float(s), 4), "threshold": round(thr, 4), "prediction": int(s >= thr),
             "label": "Heart disease likely" if s >= thr else "Heart disease unlikely",
             "risk_level": risk_level(float(s), thr)} for s in scores]
