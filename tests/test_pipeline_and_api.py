import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.preprocess import clean_cohort, stratified_patient_split
from src.features.clinical import engineer_clinical_features
from src.models.explain import compute_local_shap_drivers
from src.models.train import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_candidate_pipelines,
    fit_platt_calibrated_bundle,
)
from src.serving.api import create_app


def _make_synthetic_cohort(n: int = 240, seed: int = 123) -> pd.DataFrame:
    """Small realistic UCI #296-shaped cohort purely for fast unit/integration tests."""
    rng = np.random.default_rng(seed)
    ages = ["[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)"]
    races = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "?"]
    genders = ["Female", "Male"]
    diags = ["428", "414", "250.02", "250.40", "486", "585", "540", "715", "162", "238.6"]
    a1c_vals = ["None", "Norm", ">7", ">8"]
    glu_vals = ["None", "Norm", ">200", ">300"]
    med_vals = ["No", "Steady", "Up", "Down"]

    inpatient = rng.poisson(0.7, size=n)
    emergency = rng.poisson(0.4, size=n)
    los = rng.integers(1, 14, size=n)
    logits = -2.0 + 0.65 * inpatient + 0.35 * emergency + 0.08 * los
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_bin = (rng.random(n) < probs).astype(int)

    data = {
        "encounter_id": np.arange(1000, 1000 + n),
        "patient_nbr": np.arange(5000, 5000 + n),
        "race": rng.choice(races, size=n),
        "gender": rng.choice(genders, size=n),
        "age": rng.choice(ages, size=n),
        "weight": ["?"] * n,
        "admission_type_id": rng.choice([1, 2, 3], size=n, p=[0.6, 0.2, 0.2]),
        "discharge_disposition_id": rng.choice([1, 3, 6], size=n, p=[0.65, 0.2, 0.15]),
        "admission_source_id": rng.choice([1, 7], size=n, p=[0.35, 0.65]),
        "time_in_hospital": los,
        "payer_code": rng.choice(["MC", "BC", "SP", "?"], size=n),
        "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "Emergency/Trauma", "?"], size=n),
        "num_lab_procedures": rng.integers(10, 90, size=n),
        "num_procedures": rng.integers(0, 6, size=n),
        "num_medications": rng.integers(5, 35, size=n),
        "number_outpatient": rng.poisson(0.5, size=n),
        "number_emergency": emergency,
        "number_inpatient": inpatient,
        "diag_1": rng.choice(diags, size=n),
        "diag_2": rng.choice(diags + ["?"], size=n),
        "diag_3": rng.choice(diags + ["?"], size=n),
        "number_diagnoses": rng.integers(3, 10, size=n),
        "max_glu_serum": rng.choice(glu_vals, size=n),
        "A1Cresult": rng.choice(a1c_vals, size=n),
        "metformin": rng.choice(med_vals, size=n),
        "repaglinide": ["No"] * n,
        "nateglinide": ["No"] * n,
        "chlorpropamide": ["No"] * n,
        "glimepiride": rng.choice(med_vals, size=n),
        "acetohexamide": ["No"] * n,
        "glipizide": rng.choice(med_vals, size=n),
        "glyburide": rng.choice(med_vals, size=n),
        "tolbutamide": ["No"] * n,
        "pioglitazone": rng.choice(med_vals, size=n),
        "rosiglitazone": ["No"] * n,
        "acarbose": ["No"] * n,
        "miglitol": ["No"] * n,
        "troglitazone": ["No"] * n,
        "tolazamide": ["No"] * n,
        "examide": ["No"] * n,
        "citoglipton": ["No"] * n,
        "insulin": rng.choice(med_vals, size=n),
        "glyburide-metformin": ["No"] * n,
        "glipizide-metformin": ["No"] * n,
        "glimepiride-pioglitazone": ["No"] * n,
        "metformin-rosiglitazone": ["No"] * n,
        "metformin-pioglitazone": ["No"] * n,
        "change": rng.choice(["Ch", "No"], size=n),
        "diabetesMed": rng.choice(["Yes", "No"], size=n, p=[0.8, 0.2]),
        "readmitted": np.where(y_bin == 1, "<30", "NO"),
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def fitted_test_bundle() -> dict:
    raw = _make_synthetic_cohort(n=240)
    cleaned = clean_cohort(raw)
    featured = engineer_clinical_features(cleaned)
    train_df, val_df, _ = stratified_patient_split(featured, random_state=42)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = train_df[feature_cols]
    y_train = train_df["readmitted_30d"].to_numpy()
    X_val = val_df[feature_cols]
    y_val = val_df["readmitted_30d"].to_numpy()

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    candidates = build_candidate_pipelines(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        pos_weight=pos_weight,
        random_state=42,
    )
    bundle = fit_platt_calibrated_bundle(
        model_name="lightgbm",
        pipeline=candidates["lightgbm"],
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cv_folds=3,
        random_state=42,
    )
    return bundle


def test_candidate_pipelines_fit_and_predict_valid_probabilities(fitted_test_bundle: dict) -> None:
    raw = _make_synthetic_cohort(n=150, seed=99)
    featured = engineer_clinical_features(clean_cohort(raw))
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = featured[feature_cols]
    y = featured["readmitted_30d"].to_numpy()

    candidates = build_candidate_pipelines(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        pos_weight=3.0,
        random_state=42,
    )
    expected_models = {
        "lace_index",
        "logistic_regression",
        "random_forest",
        "lightgbm",
        "xgboost_weighted",
        "xgboost_smote",
    }
    assert expected_models.issubset(candidates.keys())

    for name, pipe in candidates.items():
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)
        assert probs.shape == (len(X), 2), f"Unexpected shape for {name}"
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Calibrated bundle produces top-5 SHAP drivers on single row
    drivers = compute_local_shap_drivers(fitted_test_bundle["raw_pipeline"], X.iloc[[0]], top_k=5)
    assert len(drivers) == 5
    for d in drivers:
        assert "feature" in d and "shap_value" in d and d["direction"] in {"increases_risk", "decreases_risk"}


def test_fastapi_health_and_predict_contract(fitted_test_bundle: dict) -> None:
    app = create_app(bundle=fitted_test_bundle)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    health_body = health.json()
    assert health_body["status"] == "ok"
    assert health_body["model_loaded"] is True
    assert health_body["champion_model"] == "lightgbm"

    valid_payload = {
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "admission_type_id": 1,
        "discharge_disposition_id": 3,
        "admission_source_id": 7,
        "time_in_hospital": 6,
        "medical_specialty": "InternalMedicine",
        "num_lab_procedures": 52,
        "num_procedures": 1,
        "num_medications": 18,
        "number_outpatient": 1,
        "number_emergency": 2,
        "number_inpatient": 3,
        "diag_1": "428",
        "diag_2": "250.40",
        "diag_3": "585",
        "number_diagnoses": 8,
        "max_glu_serum": ">200",
        "A1Cresult": ">8",
        "insulin": "Up",
        "metformin": "Steady",
        "change": "Ch",
        "diabetesMed": "Yes",
    }
    resp = client.post("/predict", json=valid_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["readmission_probability"] <= 1.0
    assert body["risk_tier"] in {"Low", "Moderate", "High"}
    assert 0 <= body["lace_score"] <= 19
    assert body["charlson_index"] >= 0
    assert len(body["top_risk_drivers"]) == 5

    # Malformed payload (negative time_in_hospital & invalid age bracket) must return 422
    bad_payload = dict(valid_payload, time_in_hospital=-3, age="invalid")
    bad_resp = client.post("/predict", json=bad_payload)
    assert bad_resp.status_code == 422

    # Expired and hospice discharge codes excluded from training should return 422
    for excluded_code in (11, 13, 14, 19, 20, 21):
        exp_resp = client.post("/predict", json=dict(valid_payload, discharge_disposition_id=excluded_code))
        assert exp_resp.status_code == 422

    # Valid live discharge code 30 (from IDS_mapping.csv) must be accepted
    valid_30 = client.post("/predict", json=dict(valid_payload, discharge_disposition_id=30))
    assert valid_30.status_code == 200


def test_fastapi_returns_503_when_model_artifact_missing(tmp_path) -> None:
    app = create_app(bundle=None, bundle_path=tmp_path / "nonexistent.joblib")
    client = TestClient(app)
    assert client.get("/health").json()["model_loaded"] is False
    resp = client.post(
        "/predict",
        json={
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 3,
            "num_lab_procedures": 40,
            "num_procedures": 0,
            "num_medications": 10,
            "number_diagnoses": 5,
        },
    )
    assert resp.status_code == 503


def test_training_serving_parity_on_csv_none_labs_and_nominal_id_encoding(
    fitted_test_bundle: dict,
    tmp_path,
) -> None:
    # Nominal ID codes must be categorical, never scaled/interpolated as continuous numerics
    for nominal_id in ("discharge_disposition_id", "admission_type_id", "admission_source_id"):
        assert nominal_id in CATEGORICAL_FEATURES
        assert nominal_id not in NUMERIC_FEATURES

    # In-memory string "None" (serving) must score identically to CSV-parsed NaN (training)
    serving_row = pd.DataFrame(
        [
            {
                "race": "Caucasian",
                "gender": "Female",
                "age": "[70-80)",
                "admission_type_id": 1,
                "discharge_disposition_id": 1,
                "admission_source_id": 7,
                "time_in_hospital": 4,
                "medical_specialty": "InternalMedicine",
                "num_lab_procedures": 42,
                "num_procedures": 1,
                "num_medications": 14,
                "number_outpatient": 0,
                "number_emergency": 1,
                "number_inpatient": 1,
                "diag_1": "428",
                "diag_2": "42",
                "diag_3": "?",
                "number_diagnoses": 6,
                "max_glu_serum": "None",
                "A1Cresult": "None",
                "insulin": "Steady",
                "metformin": "No",
                "change": "No",
                "diabetesMed": "Yes",
            }
        ]
    )
    csv_path = tmp_path / "roundtrip.csv"
    serving_row.to_csv(csv_path, index=False)
    csv_row = pd.read_csv(csv_path)

    feat_serving = engineer_clinical_features(serving_row)
    feat_csv = engineer_clinical_features(csv_row)
    cols = fitted_test_bundle["feature_columns"]

    p_serving = fitted_test_bundle["calibrated_model"].predict_proba(feat_serving[cols])[0, 1]
    p_csv = fitted_test_bundle["calibrated_model"].predict_proba(feat_csv[cols])[0, 1]
    assert p_serving == pytest.approx(p_csv, abs=1e-12)

    # Serialized bundle should never depend on __main__ symbols when loaded by FastAPI or Streamlit
    import joblib

    bundle_file = tmp_path / "bundle.joblib"
    joblib.dump(fitted_test_bundle, bundle_file, compress=0)
    assert b"__main__" not in bundle_file.read_bytes()
    reloaded = joblib.load(bundle_file)
    p_reloaded = reloaded["calibrated_model"].predict_proba(feat_serving[cols])[0, 1]
    assert p_reloaded == pytest.approx(p_serving, abs=1e-12)
