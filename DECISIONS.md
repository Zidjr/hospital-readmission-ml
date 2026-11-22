# Technical Decisions & Notes (`hospital-readmission-ml`)

Design notes behind the cohort filtering, clinical feature engineering, upstream bug fixes, class imbalance tests, probability calibration, and serving setup in this repository.

## 1. Why Deduplicate to First Encounter per `patient_nbr`?

- **Problem:** UCI #296 has **101,766 encounters** across only **71,518 unique patients** (`69,990` after removing `2,423` expired or hospice discharges). A naive row-level 80/20 split puts **6,798 of the same patients** in both training and test sets.
- **Measured impact (`src/data/preprocess.py:run_leakage_ablation`):** Running `HistGradientBoostingClassifier` across three arms separates two distinct effects:
  - **Pure patient-overlap leakage** (naive random 80/20 vs. `GroupShuffleSplit` on the same `99,343` eligible rows): **+0.0076 ROC-AUC** (`0.6664` vs. `0.6588`, `6,798` vs. `0` overlapping patients).
  - **First-encounter cohort shift** (`GroupShuffleSplit` on all `99,343` encounters vs. deduplicated `69,990` earliest encounters): **+0.0164 ROC-AUC** (`0.6588` vs. `0.6424`), driven by higher acuity in repeat admissions.
- **Decision:** Keep each patient's earliest encounter (`sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")`) and assert `train ∩ val = ∅`, `train ∩ test = ∅`, and `val ∩ test = ∅` inside `tests/test_preprocessing.py`.

## 2. Why Exclude `discharge_disposition_id ∈ {11, 13, 14, 19, 20, 21}`?

According to `IDS_mapping.csv` and Strack et al. (2014), codes `11, 19, 20, 21` indicate expired patients and `13, 14` indicate hospice discharges. None of those patients can be readmitted within 30 days. Leaving them labeled `0` artificially lowers estimated risk for the sickest patients and feeds the model inverted clinical signals. FastAPI `/predict` also rejects these codes with HTTP `422` so expired encounters never receive discharge follow-up plans.

## 3. Clinical & Upstream Bugs Caught and Fixed

While auditing the MIT reference utilities (`uncanny-valley/diabetes-readmission`) and raw UCI #296 values, I found five bugs and locked each fix with a regression test in `tests/test_icd9_lace_cost.py`:

| Defect | Upstream / Raw Behavior | Effect | Fix |
| :--- | :--- | :--- | :--- |
| Charlson Tier-2 weighting typo | `2 * tier_one_factors.sum()` | Triple-counted Tier-1 comorbidities (`1 + 2 = 3`) and gave Tier-2 comorbidities (renal disease, malignancy, chronic diabetes complications, hemiplegia) weight `0`. | Corrected to `1*T1 + 2*T2 + 3*T3 + 6*T6` (`src/models/lace_index.py`). |
| Missing membership check | `if 'has_diabetes_with_chronic_complications'` | Bare non-empty string always evaluated `True`, raising `AttributeError` on sparse Series. | Check `col in row.index and pd.notna(row[col])` for all 17 keys. |
| Missing trailing tuple comma | `MALIGNANCY_CODES = ('238.6')` | Python parsed a string instead of a 1-tuple. | Fixed to `MALIGNANCY_CODES = ("238.6",)` + exact/decimal prefix matching. |
| LACE normalization denominator | `lace_scores / 33.` | Max LACE score is `19` (`L:7 + A:3 + C:5 + E:4`), not `33`, capping max probability at `0.576`. | Normalized cleanly by `MAX_LACE_SCORE = 19` and fixed `ClassifierMixin` MRO for scikit-learn 1.6 `cross_validate`. |
| Unpadded UCI `<100` ICD-9 strings | Raw CSV strips leading zeros (`"42"`, `"70.6"`) | Silent miss on `AIDS_HIV_CODES=("042", ...)` (+6 Charlson) and `<100` liver/vascular predicates. | Zero-pad numeric integer prefixes to 3 digits and uppercase `E`/`V` in `_normalize_icd9_code`. |

In addition, 5th-digit ICD-9-CM decimal subcodes (`250.33`, `250.73`) match using half-open bounds `[250.0, 250.4)` and `[250.4, 250.8)`.

## 4. Training and Serving Parity & Nominal ID Encoding

- **`"None"` lab sentinel parity:** `pd.read_csv()` parses literal `None` values in `A1Cresult` and `max_glu_serum` as `NaN` during training (becoming `"Missing"`), while live API and UI JSON payloads send the string `"None"`. `engineer_clinical_features()` normalizes `{"None", "?", ""}` to `np.nan` before encoding, backed by a CSV round-trip parity test in `tests/test_pipeline_and_api.py`.
- **Nominal IDs as categoricals:** `discharge_disposition_id`, `admission_type_id`, and `admission_source_id` are cast to strings and one-hot encoded (`min_frequency=20`) instead of treated as continuous numbers. That removes artificial linear slopes in `LogisticRegression`, invalid synthetic IDs under `SMOTE`, and misleading continuous SHAP gradients. It lifted Logistic Regression Val PR-AUC from `0.1481` to `0.1606` and pushed `XGBoost (Weighted)` to `0.1766` Val PR-AUC.

## 5. Why PR-AUC, Class Weighting Over SMOTE, and Platt Calibration?

- **Class imbalance:** Only **8.98%** of eligible patients are readmitted within 30 days (`6,285 / 69,990`). **PR-AUC** directly measures precision across recall thresholds on that rare positive class.
- **SMOTE ablation:** Inside-fold `SMOTE` (`imblearn.pipeline.Pipeline`) reached **0.1610 Val PR-AUC** compared to **0.1766** for `XGBoost (Weighted)` and **0.1707** for `LightGBM (Weighted)`. Synthetic interpolation across sparse one-hot clinical codes degraded ranking compared to class weighting.
- **Platt scaling before expected-cost tuning:** Weighted `XGBoost` ranks well (`ROC-AUC 0.6498`, `PR-AUC 0.1744`) but outputs overconfident probabilities (`Brier = 0.2098`). Running 5-fold CV **Platt scaling** strictly inside `X_train` cuts held-out **Brier score by 62%** (`0.2098` to `0.0790`) and brings PR-AUC to `0.1761`.
- **CMS HRRP decision rule:** Intervene whenever calibrated risk exceeds $p^* = C_{\text{int}} / (r \cdot C_{\text{readmit}}) = \$400 / (0.30 \times \$15{,}556) = 8.57\%$. The validation-selected cutoff $t = 0.100$ produces **$1,258,353 expected net savings ($89.90 per patient)** on the untouched 13,998-patient test set (`51.4%` recall while intervening on `31.4%` of discharges).

## 6. Deployment & Explainability Choices

- **Cached local SHAP (`src/models/explain.py`, `src/serving/api.py`):** `TreeExplainer` initializes once at startup (FastAPI `app.state.explainer`, Streamlit `@st.cache_resource`) so each discharge triage request returns top local SHAP risk drivers with low latency.
- **Non-root Docker serving:** `Dockerfile` runs Uvicorn as non-root `appuser`; `make data && make train` builds the gitignored `artifacts/model_bundle.joblib` before building the container image.
