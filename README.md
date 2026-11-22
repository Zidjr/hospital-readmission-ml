# 30-Day Diabetic Hospital Readmission Risk Engine

Clinical readmission risk modeling, probability calibration, CMS HRRP expected-cost optimization, SHAP explainability, and serving stack trained on the **UCI #296 Diabetes 130-US Hospitals (1999 to 2008)** dataset (`101,766` inpatient encounters across `130` US hospitals).

## Business & Clinical Problem

Under the CMS Hospital Readmissions Reduction Program (HRRP), preventable 30-day hospital readmissions carry direct financial penalties on top of an average Medicare readmission cost of **$15,556** per event. Standard hospital scoring rules like the **LACE Index** miss nonlinear risk patterns across discharge disposition, past inpatient utilization, medication changes, and comorbid ICD-9 diagnosis groups.

This project builds a leakage-free, calibrated risk model that:
1. Stops patient-level train/test leakage by deduplicating to each patient's earliest eligible encounter (`69,990` unique patients) and removing expired or hospice discharges (`discharge_disposition_id ∈ {11, 13, 14, 19, 20, 21}`).
2. Fixes **4 real bugs** found in the MIT open-source clinical baseline (`uncanny-valley/diabetes-readmission`) plus unpadded `<100` UCI ICD-9 codes (`"42"` to `"042"`), pinned with automated regression tests.
3. Tunes the discharge intervention cutoff against expected hospital net savings (`Re-Engineered Discharge` cost `$400`, efficacy `30%`, readmission cost `$15,556`).
4. Serves per-patient risk scores and **top-5 local SHAP drivers** through **FastAPI** (non-root Docker container) and an interactive **Streamlit** clinical triage simulator.

## Architecture

```mermaid
flowchart TD
    UCI["UCI #296 Raw Zip\ndiabetic_data.csv (101,766 rows)"] --> CLEAN["Cohort Cleaning & Eligibility\n• '?' -> NaN, drop >96% missing / zero-var\n• Exclude expired & hospice discharges\n• Deduplicate to first encounter per patient (69,990)"]
    CLEAN --> SPLIT["Stratified Patient Split (60 / 20 / 20)\n41,994 train · 13,998 val · 13,998 test\nZero overlapping patient_nbr"]
    SPLIT --> FE["Clinical Feature Engineering\n• Strack et al. 9-group ICD-9 mapping + 3-digit padding\n• 17 Charlson predicates + fixed weighted index\n• Fixed LACE baseline (0..19) · Nominal IDs OHE · Med changes"]
    FE --> CV["Leakage-Safe Pipelines (5-Fold Stratified CV)\nLACE · LogReg · RandomForest · LightGBM · XGBoost · XGBoost+SMOTE"]
    CV --> CAL["Platt Calibration & CMS HRRP Cost Optimization\nBrier 0.2098 -> 0.0790 · Threshold tuned on val (t=0.100)"]
    CAL --> SERVE["Serving & Clinical Interfaces\n• FastAPI (/health, /predict + cached SHAP) + Docker\n• Streamlit Clinical Triage & Cost Simulator"]
```

## Experimental Results

### 1. Patient-Leakage & Cohort-Shift Ablation (`src/data/preprocess.py`, `HistGradientBoostingClassifier`)

| Split Strategy | Eligible Rows | Overlapping Patients (Train ∩ Test) | ROC-AUC |
| :--- | ---: | ---: | ---: |
| Naive Row-Level Split (80/20, all encounters) | 99,343 | **6,798** | 0.6664 |
| `GroupShuffleSplit` (80/20, identical rows) | 99,343 | **0** | 0.6588 |
| **Deduplicated First-Encounter Split (80/20)** | **69,990** | **0** | **0.6424** |

- **Pure patient-overlap leakage** on identical rows (`99,343`): **+0.0076 ROC-AUC** (`6,798` patients leaked across splits).
- **Cohort composition shift** (all repeat encounters vs. earliest encounter per patient): **+0.0164 ROC-AUC** (total combined gap **+0.0241**).

### 2. Candidate Model Comparison (5-Fold Stratified CV + Validation Cohort, `n = 13,998`, `8.98%` Prevalence)

| Model | 5-Fold CV PR-AUC | 5-Fold CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Weighted)** *(Champion)* | `0.1830 ± 0.0067` | `0.6615 ± 0.0137` | **0.1766** | **0.6573** | 0.2142 |
| LightGBM (Weighted) | `0.1773 ± 0.0052` | `0.6589 ± 0.0111` | 0.1707 | 0.6540 | 0.2027 |
| Random Forest | `0.1778 ± 0.0062` | `0.6610 ± 0.0094` | 0.1653 | 0.6516 | 0.2047 |
| XGBoost + SMOTE *(In-Fold Ablation)* | `0.1748 ± 0.0058` | `0.6512 ± 0.0113` | 0.1610 | 0.6441 | 0.0799 |
| Logistic Regression (Balanced) | `0.1707 ± 0.0042` | `0.6503 ± 0.0118` | 0.1606 | 0.6464 | 0.2300 |
| LACE Index *(Clinical Baseline, Fixed)* | `0.1092 ± 0.0038` | `0.5622 ± 0.0110` | 0.1048 | 0.5525 | 0.1443 |

### 3. Held-Out Test Set Evaluation (`n = 13,998` Unseen Patients)

| Model / Operating Point | Test PR-AUC | Test ROC-AUC | Test Brier | Test Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| Clinical LACE Index Baseline | 0.1100 | 0.5649 | 0.1413 | 0.4563 |
| Raw Weighted XGBoost | 0.1744 | 0.6498 | 0.2098 | 0.6092 |
| **Platt-Calibrated XGBoost (Champion)** | **0.1761 (+60.0% vs LACE)** | **0.6532** | **0.0790 (-62% Brier)** | **0.2886** |

- **CMS HRRP Expected Economics (`t = 0.100` tuned on validation; analytical Bayes `p* = 0.086`):**
  - Intervening on **31.4%** of discharges (`4,391 / 13,998` patients) catches **51.4%** of 30-day readmissions (`646` TP, `611` FN, `3,745` FP, `8,996` TN).
  - Baseline no-intervention readmission cost drops from **$19,553,892** to **$18,295,539** under RED triage.
  - **Expected Net Hospital Savings:** **$1,258,353** (**$89.90** per discharged patient).

## Diagnostic Charts & Explainability

![Precision-Recall and ROC Curves](reports/figures/pr_roc_curves.png)

![Platt Calibration and CMS Net Savings Curve](reports/figures/calibration_and_cost_curve.png)

![Global Clinical Risk Drivers (SHAP Beeswarm)](reports/figures/shap_beeswarm.png)

![Single High-Risk Discharge SHAP Waterfall](reports/figures/shap_waterfall_high_risk.png)

## Application & API Screenshots

### Streamlit Clinical Discharge Triage & Cost Simulator
![Streamlit Clinical Discharge Triage](docs/screenshots/streamlit_triage_ui.png)

### Cohort Audit & Model Benchmark View
![Streamlit Cohort Audit and Benchmarks](docs/screenshots/streamlit_benchmarks_ui.png)

### FastAPI OpenAPI / Swagger Documentation (`GET /health`, `POST /predict`)
![FastAPI Swagger UI](docs/screenshots/fastapi_swagger.png)

## Quick Start

> **macOS ARM64 prerequisite:** `xgboost` and `lightgbm` require OpenMP (`brew install libomp`).

```bash
# 1. Install dependencies with uv (Python 3.11)
make setup

# 2. Download & verify official UCI #296 dataset (101,766 rows x 50 cols)
make data

# 3. Run all 44 unit, clinical math, parity, and FastAPI contract tests + ruff lint
make test
make lint

# 4. Train all 6 models, run Platt calibration, export SHAP figures & model bundle
make train

# 5. Execute EDA & patient-leakage audit notebook
make notebook

# 6. Launch FastAPI risk API (http://127.0.0.1:8001/docs)
make api

# 7. Launch Streamlit clinical triage UI (http://127.0.0.1:8501)
make app
```

### Example API Request

```bash
curl -s -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "race": "Caucasian", "gender": "Female", "age": "[70-80)",
    "admission_type_id": 1, "discharge_disposition_id": 3, "admission_source_id": 7,
    "time_in_hospital": 6, "medical_specialty": "InternalMedicine",
    "num_lab_procedures": 54, "num_procedures": 1, "num_medications": 19,
    "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 2,
    "diag_1": "428", "diag_2": "250.40", "diag_3": "585", "number_diagnoses": 9,
    "max_glu_serum": "None", "A1Cresult": ">8", "insulin": "Up",
    "metformin": "Steady", "change": "Ch", "diabetesMed": "Yes"
  }'
```

### Docker Serving (`Dockerfile`)

> Because `artifacts/model_bundle.joblib` is in `.gitignore`, run `make data && make train` first so the bundle exists before building the container image.

```bash
make data && make train
make docker-build
make docker-run
# Verify: curl http://127.0.0.1:8001/health
```

## References & Extensions

- **Clinical ICD-9 / Charlson / LACE baseline:** Adapted from [`uncanny-valley/diabetes-readmission`](https://github.com/uncanny-valley/diabetes-readmission) (MIT License) with upstream bug fixes pinned by regression tests in `tests/test_icd9_lace_cost.py` (full breakdown in [`DECISIONS.md`](DECISIONS.md)).
- **Clinical framing & cohort methodology:** Strack et al. (2014), *"Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records"*, *BioMed Research International*; [`kihtrakinam/Diabetes-Readmission`](https://github.com/kihtrakinam/Diabetes-Readmission) (MIT License).
- **Dataset:** UCI Machine Learning Repository: [Diabetes 130-US Hospitals for Years 1999 to 2008 (#296)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (CC BY 4.0).
