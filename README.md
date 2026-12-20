# ❤️ Heart Disease Prediction

An end-to-end Machine Learning project that predicts whether a person has coronary heart disease from **17 simple
questionnaire answers** (age, BMI, smoking, diabetes, general health ...).
It covers the full workflow: data cleaning, EDA, preprocessing, feature engineering, model comparison, tuning,
evaluation, a **REST API (FastAPI)** and a **web app (Streamlit)**.

> ⚠️ Educational project. It is **not** a medical diagnosis.

---

## 🖼️ Screenshots

### Web app (Streamlit)

**Predict tab**

![Predict](screenshots/predict.png)

| Low-risk example | High-risk example |
|---|---|
| ![Low risk](screenshots/05_streamlit_low_risk.png) | ![High risk](screenshots/06_streamlit_high_risk.png) |

**Model performance tab**

![Performance 1](screenshots/1.png)
![Performance 2](screenshots/2.png)
![Performance 3](screenshots/3.png)
![Performance 4](screenshots/4.png)
![Performance 5](screenshots/5.png)

**About tab**

![About](screenshots/About.png)

### REST API (FastAPI)

**Swagger UI (`/docs`)**

![API docs](screenshots/08_api_docs.png)

**Requests and responses**

![API 1](screenshots/01.png)
![API 2](screenshots/02.png)
![API 3](screenshots/03.png)
![API 4](screenshots/04.png)

### Training pipeline

**Project structure in PyCharm**

![Project structure](screenshots/01_pycharm_project_structure.png)

**Running the pipeline**

![Pipeline run](screenshots/02_pipeline_run.png)

**Generated PDF report**

![PDF report](screenshots/04_report_pdf.png)

---

## 🎯 The problem

Heart disease is one of the leading causes of death worldwide, and many cases are found late. Most of its risk
factors can be collected with a questionnaire, without any lab test.
**Goal:** a binary classifier that returns a risk score and a Yes / No decision, to flag people who should see a
doctor earlier.

Only about 9% of the people in the data have heart disease, and missing a patient is more costly than a false alarm.
So the project focuses on **Recall, F1, ROC-AUC and PR-AUC**, not on plain accuracy (a model that always says "No"
already gets ~91% accuracy).

## 📊 Dataset

CDC *Behavioral Risk Factor Surveillance System* 2020 survey -
Kaggle: **Personal Key Indicators of Heart Disease** (`heart_2020_cleaned.csv`).
About 300k real records, 17 features (4 numeric, 8 Yes/No, 5 categorical) and the target `HeartDisease`.
The CSV is not stored in this repo: download it and put it in `data/raw/`.

## 🔄 Pipeline

```mermaid
flowchart LR
    A[Raw CSV] --> B[Cleaning<br/>duplicates, wrong values]
    B --> C[Stratified<br/>train / test split]
    C --> D[EDA]
    C --> E[Preprocessing Pipeline<br/>encode + RobustScaler]
    E --> F[Feature engineering<br/>+ selection]
    F --> G[Models + CV<br/>3 imbalance strategies]
    G --> H[Tuning<br/>RandomizedSearchCV]
    H --> I[Evaluation +<br/>decision threshold]
    I --> J[(final_model.joblib)]
    J --> K[FastAPI]
    J --> L[Streamlit]
    I --> M[PDF report]
```

| Step | What was done |
|---|---|
| Cleaning | missing values, duplicates and impossible values removed; outliers checked with IQR and kept (real values) |
| EDA | summary statistics, histograms, boxplots, correlations, class balance |
| Preprocessing | ordinal / one-hot encoding, `RobustScaler`, everything inside one scikit-learn `Pipeline` fitted on train only |
| Imbalance | class weights vs random over-sampling vs under-sampling, **inside the CV folds** (no leakage) |
| Feature engineering | 6 new features (`ChronicCount`, `RiskBehaviors`, `BadDays_Total`, `BMI_Category`, `Sleep_Abnormal`, `Age_x_GenHealth`), selection with correlation + Mutual Information + Random Forest importance, PCA checked |
| Models | Logistic Regression, Random Forest, Histogram Gradient Boosting (+ XGBoost if installed) |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrices, ROC / PR curves |
| Optimization | `RandomizedSearchCV` on the best two models; decision threshold tuned for recall (F2) |
| Deployment | one saved bundle (preprocessing + model + threshold) used by the API and the web app |

Full explanation with all figures and tables: **`reports/Heart_Disease_ML_Report.pdf`**

## 🗂️ Project structure

```
heart-disease-project/
├── run_pipeline.py          # runs everything: cleaning -> ... -> model -> PDF report
├── src/
│   ├── config.py            # paths, columns, settings
│   ├── data_cleaning.py     # load + clean + split
│   ├── eda.py               # exploratory data analysis
│   ├── preprocessing.py     # encoding + scaling pipeline
│   ├── transformers.py      # new features + column selector
│   ├── feature_engineering.py  # feature selection, PCA check
│   ├── modeling.py          # models + cross-validation
│   ├── evaluation.py        # metrics, curves, threshold
│   ├── optimization.py      # hyper-parameter tuning
│   ├── inference.py         # shared prediction code
│   └── report.py            # PDF report
├── api/main.py              # FastAPI service
├── app/streamlit_app.py     # Streamlit web app
├── artifacts/final_model.joblib
├── reports/                 # figures, tables, PDF report
├── screenshots/
├── notebooks/               # exploration notebook
├── tests/                   # smoke test on fake data
└── requirements.txt
```

## 🚀 Run it

```bash
pip install -r requirements.txt
# put heart_2020_cleaned.csv in data/raw/
python run_pipeline.py            # add --fast for a quick test run
uvicorn api.main:app --reload     # API docs: http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

### API example
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "BMI": 28.5, "Smoking": "Yes", "AlcoholDrinking": "No", "Stroke": "No", "PhysicalHealth": 3,
  "MentalHealth": 0, "DiffWalking": "No", "Sex": "Male", "AgeCategory": "65-69", "Race": "White",
  "Diabetic": "Yes", "PhysicalActivity": "No", "GenHealth": "Fair", "SleepTime": 7,
  "Asthma": "No", "KidneyDisease": "No", "SkinCancer": "No"}'
```
Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch`.
Wrong categories or out-of-range numbers return HTTP 422.

## ⚠️ Limitations
- Self-reported survey data from one country and one year; the target means "ever reported" heart disease.
- The output is a **risk score**, not a calibrated probability (class weighting shifts it up).
- The threshold favours recall, so false alarms are expected.
- Features such as race can cause unfair behaviour if used for real decisions.

## 🛠️ Tech stack
Python · pandas · scikit-learn · imbalanced-learn · matplotlib / seaborn · FastAPI · Streamlit · ReportLab
