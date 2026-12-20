"""Step 11 - builds reports/Heart_Disease_ML_Report.pdf from the real results of the pipeline.

Run automatically at the end of run_pipeline.py, or alone:  python -m src.report
Only ASCII characters are used on purpose (the built-in PDF fonts have no special glyphs).
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .config import FEATURE_DESCRIPTIONS, Paths

_ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=_ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=8,
                    textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1F3A5F"))
CELL = ParagraphStyle("cell", parent=_ss["BodyText"], fontSize=7.5, leading=9.5)
CELLH = ParagraphStyle("cellh", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
CAP = ParagraphStyle("cap", parent=_ss["BodyText"], fontSize=8, textColor=colors.grey, alignment=1)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
MONO = ParagraphStyle("mono", fontName="Courier", fontSize=8, leading=10)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(i, BULLET, bulletText="-") for i in items]


def fmt(v):
    if isinstance(v, float):
        if v.is_integer() and abs(v) >= 100:
            return f"{int(v):,}"
        return f"{v:.4f}" if abs(v) < 100 else f"{v:,.1f}"
    return escape(str(v))


def table(df: pd.DataFrame, index=True, col_widths=None):
    d = df.reset_index() if index else df
    data = [[Paragraph(escape(str(c)), CELLH) for c in d.columns]]
    for _, row in d.iterrows():
        data.append([Paragraph(fmt(v), CELL) for v in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F7")]),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def figure(path: Path, caption: str, width_cm: float = 17):
    if not Path(path).exists():
        return []
    w, h = ImageReader(str(path)).getSize()
    width = width_cm * cm
    return [KeepTogether([Image(str(path), width=width, height=width * h / w), P(escape(caption), CAP)]),
            Spacer(1, 6)]


def _csv(path, **kw):
    return pd.read_csv(path, **kw) if Path(path).exists() else None


def build_report(paths: Paths, out_name: str = "Heart_Disease_ML_Report.pdf") -> Path:
    paths = Paths(paths.data, paths.artifacts, paths.reports)
    S = json.loads((paths.artifacts / "run_summary.json").read_text())
    T, F = paths.tables, paths.figures
    clean, split = S["cleaning"], S["split"]
    story = []

    # ------------------------------------------------------------------ title
    story += [Spacer(1, 3 * cm),
              P("Heart Disease Prediction", ParagraphStyle("t", parent=_ss["Title"], fontSize=28)),
              P("An end-to-end Machine Learning project", ParagraphStyle("s", parent=_ss["Title"], fontSize=15)),
              Spacer(1, 1 * cm),
              P("Machine Learning  - November 2026",
                ParagraphStyle("c", parent=BODY, alignment=1, fontSize=11)),
              Spacer(1, 1.2 * cm),
              P(f"Dataset: {clean['rows_raw']:,} survey records, 17 input features, binary target.<br/>"
                f"Selected model: <b>{escape(S['best_model'])}</b> &nbsp; | &nbsp; test ROC-AUC = "
                f"<b>{S['final_metrics']['roc_auc']:.3f}</b> &nbsp; | &nbsp; recall = "
                f"<b>{S['final_metrics']['recall']:.3f}</b>",
                ParagraphStyle("k", parent=BODY, alignment=1, fontSize=11, leading=16)),
              Spacer(1, 6 * cm),
              P("Team members: ______________________________________________",
                ParagraphStyle("m", parent=BODY, alignment=1)),
              P("This report was generated automatically from the results of run_pipeline.py "
                f"({S['created']}).", CAP),
              PageBreak()]

    # ------------------------------------------------------------------ 1 introduction
    story += [P("1. Introduction", H1),
              P("<b>Problem.</b> Heart disease is one of the leading causes of death worldwide, and many cases are "
                "found late. Several of its risk factors (age, smoking, diabetes, previous stroke, general health, "
                "physical activity, BMI) can be collected with a simple questionnaire, without any laboratory test."),
              P("<b>Goal.</b> Build a <b>binary classification</b> model that, from the answers to 17 questionnaire "
                "items, predicts whether a person has (or had) coronary heart disease / myocardial infarction. "
                "The output is a risk score and a Yes/No decision."),
              P("<b>Why it matters.</b> A cheap screening tool can flag people who should see a doctor earlier. "
                "Because the disease is rare in the data and a missed patient is more costly than a false alarm, "
                "the project focuses on <b>Recall, F1, ROC-AUC and PR-AUC</b> instead of plain accuracy."),
              P("<b>Important:</b> the model is an educational screening aid trained on self-reported survey data. "
                "It is not a medical diagnosis.")]

    # ------------------------------------------------------------------ 2 dataset
    desc = pd.DataFrame({"Feature": list(FEATURE_DESCRIPTIONS), "Description": list(FEATURE_DESCRIPTIONS.values())})
    story += [P("2. Dataset", H1),
              P(f"The dataset is the CDC <i>Behavioral Risk Factor Surveillance System</i> 2020 survey "
                f"(Kaggle: 'Personal Key Indicators of Heart Disease', file heart_2020_cleaned.csv): "
                f"<b>{clean['rows_raw']:,} samples</b> and <b>{clean['columns'] - 1} features</b> + 1 target, "
                f"far above the required minimum (10,000 samples, 12 features). It is real survey data, not a toy "
                f"dataset. Features: 4 numeric, 8 Yes/No, 1 sex, 2 ordered categories, 2 nominal categories."),
              table(desc, index=False, col_widths=[3.5 * cm, 13.5 * cm])]

    # ------------------------------------------------------------------ 3 cleaning
    rep = pd.DataFrame({"Check": ["Rows in the raw file", "Missing values found", "Duplicate rows found (removed)",
                                  "Wrong / impossible values found (removed)", "Rows after cleaning",
                                  "Positive class (heart disease) %"],
                        "Result": [f"{clean['rows_raw']:,}", clean["missing_values_found"],
                                   f"{clean['duplicates_found']:,}", clean["wrong_values_found"],
                                   f"{clean['rows_final']:,}", clean["positive_rate_pct"]]})
    story += [PageBreak(), P("3. Data Cleaning", H1),
              P("Order of the work (to avoid data leakage): clean -> encode the target -> stratified 80/20 split -> "
                "everything that is learned from the data (outlier bounds, encoders, scalers, feature selection, "
                "resampling) is fitted on the <b>training set only</b>."),
              table(rep, index=False, col_widths=[10 * cm, 4 * cm]), Spacer(1, 6),
              P("<b>Missing values:</b> none in this file; the code still drops incomplete rows so the pipeline is "
                "safe. <b>Duplicates:</b> removed (they also prevent identical rows from appearing in both the train "
                "and the test set). <b>Wrong values:</b> BMI must be 10-100, PhysicalHealth / MentalHealth 0-30 days, "
                "SleepTime 1-24 h and every category label must be a known one."),
              P(f"<b>Split:</b> {split['train']:,} training rows / {split['test']:,} test rows (stratified).")]
    out = _csv(T / "outliers_iqr.csv")
    if out is not None:
        story += [P("Outliers (IQR rule on the training set)", H2), table(out, index=False),
                  P("<b>Decision: outliers are kept.</b> The extreme values are realistic survey answers "
                    "(for example a very high BMI), so removing them would delete real, rare patients. Their effect "
                    "is handled by using a robust scaler (median / IQR).")]

    # ------------------------------------------------------------------ 4 EDA
    story += [PageBreak(), P("4. Exploratory Data Analysis", H1)]
    num = _csv(T / "eda_numeric_summary.csv")
    if num is not None:
        num = num.rename(columns={"Unnamed: 0": "feature"})
        story += [P("Summary statistics of the numeric features (training set)", H2), table(num, index=False)]
    cb = S.get("eda", {}).get("class_balance_pct", {})
    story += [P("Class balance", H2),
              P(f"Only <b>{cb.get('yes', '?')}%</b> of the samples have heart disease (imbalance ratio about "
                f"1 : {S.get('eda', {}).get('imbalance_ratio', '?')}). A model that always answers 'No' would "
                f"already reach about {cb.get('no', '?')}% accuracy, so accuracy alone is misleading and the "
                f"imbalance has to be handled.")]
    story += figure(F / "eda_class_balance.png", "Figure 1 - Class balance", 8)
    story += figure(F / "eda_numeric_distributions.png", "Figure 2 - Numeric features: histograms and boxplots by class")
    story += figure(F / "eda_categorical_vs_target.png", "Figure 3 - Heart-disease rate in every category")
    top = S.get("eda", {}).get("top_correlations", {})
    if top:
        story += [P("Strongest correlations with the target: " +
                    ", ".join(f"<b>{escape(k)}</b> ({v:+.2f})" for k, v in top.items()) + ".")]
    story += figure(F / "eda_correlation_heatmap.png", "Figure 4 - Correlation matrix", 15)

    # ------------------------------------------------------------------ 5 preprocessing
    enc = pd.DataFrame({
        "Group": ["Yes/No columns (8)", "Sex", "AgeCategory, GenHealth", "Race, Diabetic", "Numeric (4 + 5 new)"],
        "Method": ["Ordinal 0/1", "Ordinal Female=0, Male=1", "Ordinal with explicit natural order",
                   "One-hot encoding (drop first)", "RobustScaler (median / IQR)"]})
    story += [PageBreak(), P("5. Data Preprocessing", H1),
              table(enc, index=False, col_widths=[5 * cm, 10 * cm]), Spacer(1, 6),
              P("<b>Why RobustScaler:</b> the numeric columns are right-skewed with heavy tails and some are "
                "zero-inflated, and the outliers were kept. StandardScaler would be pulled by the extreme values and "
                "MinMaxScaler would squeeze most BMI values into a very small range. All transformations are in one "
                "scikit-learn Pipeline fitted on the training set, and the same object is used by the web app."),
              P("<b>Imbalanced data.</b> Three strategies are compared inside cross-validation: (1) class weights, "
                "(2) random oversampling of the minority class and (3) random undersampling of the majority class. "
                "Resampling is placed inside an imblearn Pipeline so it only touches the training part of each fold "
                "(resampling before cross-validation would leak copies of the same row into the validation fold). "
                "SMOTE was not used because most features are binary / categorical, where interpolating between "
                "samples creates meaningless values.")]

    # ------------------------------------------------------------------ 6 feature engineering
    new = pd.DataFrame({
        "New feature": ["BadDays_Total", "ChronicCount", "RiskBehaviors", "BMI_Category", "Sleep_Abnormal",
                        "Age_x_GenHealth"],
        "Definition": ["PhysicalHealth + MentalHealth", "Stroke + KidneyDisease + Asthma + SkinCancer + Diabetic(Yes)",
                       "Smoking + AlcoholDrinking + no physical activity", "WHO BMI groups (0-3)",
                       "1 if sleep < 6 h or > 9 h", "age index x (4 - general-health index)"]})
    fsel = S["feature_selection"]
    story += [PageBreak(), P("6. Feature Engineering", H1), P("New features", H2),
              table(new, index=False, col_widths=[4 * cm, 13 * cm])]
    story += figure(F / "fe_new_features_effect.png", "Figure 5 - Heart-disease rate for the new features", 16)
    story += [P("Feature selection", H2),
              P(f"Three views were used on the training set: correlation, Mutual Information and Random Forest "
                f"importance. A feature is dropped if it is almost a copy of another one (|corr| > 0.85) or weak in "
                f"both Mutual Information and RF importance. Result: <b>{len(S['final_features'])}</b> of "
                f"{S['n_features_before_selection']} features kept.")]
    story += figure(F / "fs_importance.png", "Figure 6 - Mutual Information and Random Forest importance", 15)
    if fsel["dropped"]:
        dd = pd.DataFrame({"Dropped feature": list(fsel["dropped"]), "Reason": list(fsel["dropped"].values())})
        story += [table(dd, index=False, col_widths=[5.5 * cm, 11.5 * cm])]
    story += [P(f"<b>PCA:</b> {fsel['pca_n95']} components are needed to keep 95% of the variance of the "
                f"{fsel['pca_total']} selected features, so PCA gives "
                f"{'a useful reduction' if fsel['pca_would_help'] else 'almost no reduction'}. "
                f"It was therefore <b>not applied</b>: the data are mostly binary / ordinal, the components would not "
                f"be interpretable, and the app would need an extra transformation.")]
    story += figure(F / "fs_pca.png", "Figure 7 - PCA cumulative explained variance", 9)

    # ------------------------------------------------------------------ 7 model building
    cvr = _csv(T / "step7_cv_results.csv")
    story += [PageBreak(), P("7. Model Building", H1),
              P("Algorithms: <b>Logistic Regression</b> (interpretable baseline), <b>Random Forest</b> (bagged trees) "
                "and <b>Histogram Gradient Boosting</b> (boosted trees)" +
                (" and <b>XGBoost</b>" if cvr is not None and "XGBoost" in set(cvr.model) else "") +
                f". Each one was evaluated with {S['settings']['cv_folds']}-fold stratified cross-validation on the "
                "training set, for each imbalance strategy.")]
    if cvr is not None:
        story += [table(cvr.drop(columns=["time_s"]).round(4), index=False)]
    bpm = _csv(T / "step7_best_strategy_per_model.csv")
    if bpm is not None:
        story += [P("Best strategy per model (highest CV PR-AUC; class weights preferred when the difference is "
                    "below 0.002) and ranking by CV ROC-AUC", H2),
                  table(bpm[["model", "strategy", "roc_auc", "pr_auc", "f1", "recall", "precision"]], index=False)]

    # ------------------------------------------------------------------ 8 evaluation
    base = _csv(T / "step8_baseline_test_metrics.csv")
    story += [PageBreak(), P("8. Model Evaluation", H1),
              P(f"All models were evaluated once on the untouched test set ({split['test']:,} rows) with the default "
                f"threshold 0.5. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC. Reference: always "
                f"predicting 'No' gives accuracy {cb.get('no', 0) / 100:.3f}.")]
    if base is not None:
        story += [table(base.round(4), index=False)]
    story += figure(F / "step8_baseline_confusion_matrices.png", "Figure 8 - Confusion matrices", 17)
    story += figure(F / "step8_baseline_roc_pr_curves.png", "Figure 9 - ROC and Precision-Recall curves", 16)
    bm = S["best_model"]
    story += [P("Choosing the best model", H2),
              P(f"The model was chosen with <b>cross-validation on the training data</b> (never on the test set), "
                f"using ROC-AUC as the main threshold-independent metric and PR-AUC / Recall because the positive "
                f"class is rare and a missed patient is expensive. The selected model is <b>{escape(bm)}</b> "
                f"(imbalance strategy: {escape(S['best_strategy'])}).")]

    # ------------------------------------------------------------------ 9 optimization
    tun = _csv(T / "step9_tuning.csv")
    story += [PageBreak(), P("9. Model Optimization", H1),
              P(f"The best two models ({escape(', '.join(S['top2']))}) were tuned with RandomizedSearchCV "
                f"({S['settings']['tune_iter']} iterations, {S['settings']['tune_cv']}-fold CV, scoring = ROC-AUC) on a "
                f"stratified sub-sample. The tuned model is kept only if it beats the default one on the same "
                f"folds, and it is then refit on the whole training set.")]
    if tun is not None:
        story += [table(tun, index=False, col_widths=[3 * cm, 2.4 * cm, 2.3 * cm, 2.3 * cm, 1.6 * cm, 5.4 * cm])]
    tt = _csv(T / "step9_tuned_test_metrics.csv")
    if tt is not None:
        story += [P("Test-set metrics after tuning (threshold 0.5)", H2), table(tt.round(4), index=False)]
    story += figure(F / "step9_tuned_roc_pr_curves.png", "Figure 10 - ROC and PR curves after tuning", 16)

    # ------------------------------------------------------------------ 10 final model
    comp = _csv(T / "final_threshold_comparison.csv")
    fm = S["final_metrics"]
    story += [PageBreak(), P("10. Final Model and Decision Threshold", H1),
              P(f"<b>{escape(bm)}</b>. With a screening problem it is better to find more patients and accept more "
                f"false alarms than to miss patients, so the decision threshold was chosen to maximise "
                f"F{int(S['settings']['threshold_beta'])} (recall counts "
                f"{int(S['settings']['threshold_beta'])}x more than precision) on <i>out-of-fold training "
                f"predictions</i>, giving <b>{S['threshold']:.3f}</b>. It was then applied once to the test set.")]
    if comp is not None:
        comp = comp.rename(columns={"Unnamed: 0": "threshold"})
        story += [table(comp.round(4), index=False)]
    story += [P(f"<b>Final result on the test set:</b> ROC-AUC {fm['roc_auc']:.3f}, PR-AUC {fm['pr_auc']:.3f}, "
                f"Recall {fm['recall']:.3f}, Precision {fm['precision']:.3f}, F1 {fm['f1']:.3f}.")]
    story += figure(F / "final_threshold.png", "Figure 11 - Confusion matrices and the threshold choice", 17)
    txt = S.get("final_report_text")
    if txt:
        story += [P("Classification report (test set, chosen threshold)", H2), Preformatted(txt, MONO)]
    story += figure(F / "final_feature_importance.png", "Figure 12 - What drives the final model", 11)

    # ------------------------------------------------------------------ 11 deployment
    story += [PageBreak(), P("11. Deployment", H1),
              P("The trained preprocessing pipeline, the model and the threshold are saved together in "
                "<b>artifacts/final_model.joblib</b>. Two interfaces use exactly the same object:"),
              *bullets(["<b>REST API (FastAPI)</b> - api/main.py. Endpoints: GET /health, POST /predict, "
                        "POST /predict/batch. Inputs are validated (allowed categories and numeric ranges). "
                        "Interactive docs at /docs.",
                        "<b>Web app (Streamlit)</b> - app/streamlit_app.py: a form with the 17 questions that "
                        "returns the risk score, the risk level and the decision, plus a page with the model results.",
                        "<b>Hosting</b> - code on GitHub; the Streamlit app on Streamlit Community Cloud and the API "
                        "on Render (steps are in README.md)."]),
              P("12. Conclusions and Limitations", H1),
              *bullets([f"The pipeline processes {clean['rows_final']:,} cleaned records and keeps every "
                        f"transformation inside a leakage-free Pipeline.",
                        f"The final {escape(bm)} reaches ROC-AUC {fm['roc_auc']:.3f} on unseen data and finds "
                        f"{fm['recall'] * 100:.0f}% of the patients, with a precision of {fm['precision'] * 100:.0f}% "
                        f"(many false alarms - expected for a screening tool on rare data).",
                        "The data are self-reported survey answers from one year and one country: results may not "
                        "transfer to other populations, and the target means 'ever reported', not a clinical test.",
                        "The score is not a calibrated probability because class weighting / resampling shifts it "
                        "upwards; it should be read as a risk ranking.",
                        "Features such as Race can lead to unfair behaviour if the tool is used for real decisions.",
                        "Future work: probability calibration, SHAP explanations, more clinical features, external "
                        "validation."]),
              P(f"Pipeline runtime: {S['runtime_min']} minutes. scikit-learn {escape(S['sklearn_version'])}.", CAP)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(A4[0] / 2, 1 * cm, f"Heart Disease Prediction - page {doc.page}")
        canvas.restoreState()

    out_path = paths.reports / out_name
    SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="Heart Disease Prediction").build(
        story, onFirstPage=footer, onLaterPages=footer)
    return out_path


if __name__ == "__main__":
    print(build_report(Paths()))
