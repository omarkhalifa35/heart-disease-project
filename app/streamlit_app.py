"""Streamlit web app.   Run from the project root:   streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.config import (AGE_ORDER, DIABETIC_OPTIONS, HEALTH_ORDER, RACE_OPTIONS)
from src.inference import load_bundle, predict_record

st.set_page_config(page_title="Heart Disease Risk Screening", page_icon="❤️", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return load_bundle()


try:
    bundle = get_bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.title("❤️ Heart Disease Risk Screening")
st.caption("Educational demo - a machine-learning model trained on the CDC BRFSS 2020 survey. "
           "It is NOT a medical diagnosis. Please see a doctor for any health concern.")

tab_predict, tab_perf, tab_about = st.tabs(["🩺 Predict", "📊 Model performance", "ℹ️ About"])

# ------------------------------------------------------------------------------------- predict
with tab_predict:
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Profile")
            age = st.selectbox("Age category", AGE_ORDER, index=AGE_ORDER.index("55-59"))
            sex = st.selectbox("Sex", ["Female", "Male"])
            race = st.selectbox("Race", RACE_OPTIONS, index=RACE_OPTIONS.index("White"))
            bmi = st.number_input("BMI", min_value=10.0, max_value=100.0, value=27.0, step=0.1)
            sleep = st.slider("Sleep (hours per day)", 1, 24, 7)
            genh = st.selectbox("General health", HEALTH_ORDER, index=2)
        with c2:
            st.subheader("History")
            diabetic = st.selectbox("Diabetes", DIABETIC_OPTIONS)
            stroke = st.toggle("Ever had a stroke")
            kidney = st.toggle("Kidney disease")
            asthma = st.toggle("Asthma")
            skin = st.toggle("Skin cancer")
            diffw = st.toggle("Serious difficulty walking / climbing stairs")
        with c3:
            st.subheader("Lifestyle & last 30 days")
            smoking = st.toggle("Smoked at least 100 cigarettes in life")
            alcohol = st.toggle("Heavy alcohol drinking")
            active = st.toggle("Physical activity in the last 30 days", value=True)
            phys = st.slider("Days of bad PHYSICAL health", 0, 30, 0)
            ment = st.slider("Days of bad MENTAL health", 0, 30, 0)
        go = st.form_submit_button("Predict", type="primary")

    if go:
        yn = lambda b: "Yes" if b else "No"
        record = {"BMI": bmi, "Smoking": yn(smoking), "AlcoholDrinking": yn(alcohol), "Stroke": yn(stroke),
                  "PhysicalHealth": float(phys), "MentalHealth": float(ment), "DiffWalking": yn(diffw),
                  "Sex": sex, "AgeCategory": age, "Race": race, "Diabetic": diabetic,
                  "PhysicalActivity": yn(active), "GenHealth": genh, "SleepTime": float(sleep),
                  "Asthma": yn(asthma), "KidneyDisease": yn(kidney), "SkinCancer": yn(skin)}
        res = predict_record(bundle, record)

        left, right = st.columns([1, 2])
        left.metric("Risk score", f"{res['risk_score']:.2f}", help="Model score between 0 and 1. It ranks risk; "
                    "it is not a calibrated probability.")
        left.metric("Decision threshold", f"{res['threshold']:.2f}")
        right.progress(min(res["risk_score"], 1.0), text=f"Risk level: {res['risk_level']}")
        msg = f"**{res['label']}** (risk level: {res['risk_level']})"
        {"High": st.error, "Moderate": st.warning, "Low": st.success}[res["risk_level"]](msg)
        st.caption("Screening result only. The threshold was chosen to catch most real cases, so false alarms are "
                   "expected. This is not medical advice.")
        with st.expander("Data sent to the model"):
            st.dataframe(pd.DataFrame([record]).T.rename(columns={0: "value"}))

# ------------------------------------------------------------------------------------- performance
with tab_perf:
    m = bundle["test_metrics"]
    st.subheader(f"Final model: {bundle['model_name']}  ({bundle['strategy'].replace('_', ' ')})")
    cols = st.columns(5)
    for col, (k, label) in zip(cols, [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall", "Recall"),
                                      ("precision", "Precision"), ("f1", "F1")]):
        col.metric(label, f"{m[k]:.3f}")
    st.caption("Measured once on a held-out test set, at the decision threshold "
               f"{bundle['threshold']:.2f}.")

    tables, figs = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
    for csv, title in [("step8_baseline_test_metrics.csv", "Baseline models (threshold 0.5)"),
                       ("step9_tuned_test_metrics.csv", "Tuned models (threshold 0.5)"),
                       ("final_threshold_comparison.csv", "Final model: default vs chosen threshold")]:
        if (tables / csv).exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(tables / csv).round(4), hide_index=True)
    for img, cap in [("step9_tuned_roc_pr_curves.png", "ROC and Precision-Recall curves"),
                     ("final_threshold.png", "Confusion matrices and threshold choice"),
                     ("final_feature_importance.png", "What drives the model")]:
        if (figs / img).exists():
            st.image(str(figs / img), caption=cap)

# ------------------------------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Data:** CDC Behavioral Risk Factor Surveillance System 2020 (about 300,000 adults, 17 questionnaire answers).

**Pipeline:** cleaning -> encoding + robust scaling -> 6 engineered features -> feature selection
({len(bundle['selected_features'])} features kept) -> imbalance handling -> model comparison with
cross-validation -> hyper-parameter tuning -> decision threshold tuned for recall.

**Limitations:** self-reported survey data from one country and one year; the target means *ever reported* heart
disease; the score is not a calibrated probability; features such as race can cause unfair behaviour if the tool
were used for real decisions.

Model trained on {bundle['created']} with scikit-learn {bundle['sklearn_version']}.
""")
