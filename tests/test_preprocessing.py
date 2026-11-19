import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.download import extract_and_verify_uci_zip
from src.data.preprocess import (
    EXCLUDED_DISCHARGE_DISPOSITION_IDS,
    clean_cohort,
    run_leakage_ablation,
    stratified_patient_split,
)


def _make_sample_raw_df() -> pd.DataFrame:
    """Minimal realistic slice mirroring UCI #296 diabetic_data.csv schema."""
    return pd.DataFrame(
        {
            "encounter_id": [200, 100, 300, 400, 500, 600, 700, 800],
            "patient_nbr": [10, 10, 20, 30, 40, 50, 60, 70],
            "race": ["Caucasian", "?", "AfricanAmerican", "Caucasian", "Hispanic", "Asian", "Caucasian", "Other"],
            "gender": ["Female", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
            "age": ["[70-80)", "[70-80)", "[50-60)", "[60-70)", "[80-90)", "[40-50)", "[70-80)", "[60-70)"],
            "weight": ["?", "[75-100)", "?", "?", "?", "?", "?", "?"],
            "admission_type_id": [1, 1, 2, 3, 1, 1, 2, 1],
            "discharge_disposition_id": [1, 1, 11, 13, 14, 19, 20, 21],
            "admission_source_id": [7, 7, 1, 7, 7, 7, 1, 7],
            "time_in_hospital": [4, 3, 5, 2, 6, 3, 4, 5],
            "payer_code": ["MC", "?", "SP", "MC", "?", "HM", "MC", "BC"],
            "medical_specialty": ["InternalMedicine", "?", "Cardiology", "?", "?", "?", "?", "?"],
            "num_lab_procedures": [45, 40, 50, 30, 55, 42, 48, 39],
            "num_procedures": [1, 0, 2, 0, 1, 1, 0, 2],
            "num_medications": [15, 12, 18, 10, 20, 14, 16, 11],
            "number_outpatient": [0, 0, 1, 0, 0, 2, 0, 1],
            "number_emergency": [1, 0, 0, 1, 2, 0, 0, 1],
            "number_inpatient": [2, 1, 0, 0, 1, 0, 1, 0],
            "diag_1": ["428", "250.02", "410", "486", "585", "414", "786", "?"],
            "diag_2": ["250.4", "?", "428", "250", "403.01", "?", "250.8", "428"],
            "diag_3": ["?", "401", "?", "?", "?", "414", "?", "?"],
            "number_diagnoses": [7, 5, 8, 6, 9, 4, 6, 5],
            "max_glu_serum": ["None", ">200", "Norm", "None", ">300", "None", "None", "Norm"],
            "A1Cresult": [">8", "None", "Norm", ">7", "None", "None", ">8", "None"],
            "metformin": ["Steady", "No", "Up", "No", "Down", "Steady", "No", "No"],
            "insulin": ["Up", "Steady", "No", "Down", "Up", "No", "Steady", "No"],
            "examide": ["No"] * 8,
            "citoglipton": ["No"] * 8,
            "change": ["Ch", "No", "Ch", "Ch", "Ch", "No", "No", "No"],
            "diabetesMed": ["Yes", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes", "No"],
            "readmitted": ["<30", ">30", "NO", "NO", "<30", "NO", "NO", "NO"],
        }
    )


def test_extract_and_verify_uci_zip_extracts_valid_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "uci296.zip"
    out_dir = tmp_path / "extracted"
    sample = _make_sample_raw_df()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("diabetic_data.csv", sample.to_csv(index=False))
        zf.writestr("IDS_mapping.csv", "admission_type_id,description\n1,Emergency\n")

    info = extract_and_verify_uci_zip(zip_path, out_dir)

    assert (out_dir / "diabetic_data.csv").exists()
    assert (out_dir / "IDS_mapping.csv").exists()
    assert info["rows"] == len(sample)
    assert info["columns"] == len(sample.columns)


def test_extract_and_verify_uci_zip_rejects_missing_required_file(tmp_path: Path) -> None:
    zip_path = tmp_path / "bad.zip"
    out_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("other.csv", "a,b\n1,2\n")

    with pytest.raises(ValueError, match="diabetic_data.csv"):
        extract_and_verify_uci_zip(zip_path, out_dir)


def test_extract_and_verify_uci_zip_ignores_macosx_and_blocks_traversal(tmp_path: Path) -> None:
    zip_path = tmp_path / "macosx.zip"
    out_dir = tmp_path / "extracted"
    sample = _make_sample_raw_df()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("__MACOSX/._diabetic_data.csv", "garbage")
        zf.writestr("__MACOSX/diabetic_data.csv", "corrupt,header\n")
        zf.writestr("diabetic_data.csv", sample.to_csv(index=False))

    info = extract_and_verify_uci_zip(zip_path, out_dir)
    assert info["rows"] == len(sample)

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../diabetic_data.csv", sample.to_csv(index=False))
    with pytest.raises(ValueError, match="Unsafe"):
        extract_and_verify_uci_zip(evil_zip, tmp_path / "evil_out")


def test_clean_cohort_drops_dead_columns_maps_sentinels_excludes_expired_and_deduplicates() -> None:
    raw = _make_sample_raw_df()
    # Add two eligible patients to verify both deduplication and target mapping
    extra = raw.iloc[[0, 1]].copy()
    extra["encounter_id"] = [900, 950]
    extra["patient_nbr"] = [80, 90]
    extra["discharge_disposition_id"] = [1, 6]
    extra["readmitted"] = ["<30", "NO"]
    combined = pd.concat([raw, extra], ignore_index=True)

    cleaned = clean_cohort(combined)

    # Dead / >95% missing / zero-variance columns removed
    for col in ("weight", "examide", "citoglipton", "readmitted"):
        assert col not in cleaned.columns

    # No '?' sentinel anywhere in cleaned dataframe
    assert not (cleaned == "?").any().any()

    # Expired / hospice discharges strictly excluded
    assert not cleaned["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_DISPOSITION_IDS).any()
    assert set(cleaned["patient_nbr"]) == {10, 80, 90}

    # Patient 10 has encounters 200 (<30) and 100 (>30); earliest encounter_id=100 must stay
    p10 = cleaned.loc[cleaned["patient_nbr"] == 10].iloc[0]
    assert p10["time_in_hospital"] == 3
    assert p10["readmitted_30d"] == 0
    assert pd.isna(p10["race"])
    assert pd.isna(p10["diag_2"])

    # Binary target values are strictly {0, 1}
    assert set(cleaned["readmitted_30d"].unique()).issubset({0, 1})
    assert cleaned.loc[cleaned["patient_nbr"] == 80, "readmitted_30d"].iloc[0] == 1
    assert cleaned["patient_nbr"].is_unique


def test_stratified_patient_split_has_zero_patient_overlap_and_exact_proportions() -> None:
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame(
        {
            "patient_nbr": np.arange(1, n + 1),
            "feature_a": rng.normal(size=n),
            "readmitted_30d": (rng.random(n) < 0.10).astype(int),
        }
    )

    train_df, val_df, test_df = stratified_patient_split(df, random_state=42)

    assert len(train_df) + len(val_df) + len(test_df) == n
    assert abs(len(train_df) / n - 0.60) <= 0.02
    assert abs(len(val_df) / n - 0.20) <= 0.02
    assert abs(len(test_df) / n - 0.20) <= 0.02

    train_ids = set(train_df["patient_nbr"])
    val_ids = set(val_df["patient_nbr"])
    test_ids = set(test_df["patient_nbr"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    overall_rate = df["readmitted_30d"].mean()
    for split in (train_df, val_df, test_df):
        assert abs(split["readmitted_30d"].mean() - overall_rate) < 0.03


def test_run_leakage_ablation_detects_patient_overlap_in_naive_split() -> None:
    rng = np.random.default_rng(7)
    # 120 distinct patients, each with 3 repeat encounters sharing a strong patient-level signal
    rows = []
    enc_id = 1
    for pid in range(1, 121):
        patient_risk = rng.normal()
        prob = 1.0 / (1.0 + np.exp(-(patient_risk * 1.8 - 1.5)))
        for visit in range(3):
            rows.append(
                {
                    "encounter_id": enc_id,
                    "patient_nbr": pid,
                    "discharge_disposition_id": 1,
                    "admission_type_id": 1,
                    "time_in_hospital": int(np.clip(round(4 + patient_risk), 1, 14)),
                    "num_lab_procedures": int(np.clip(round(45 + patient_risk * 10), 1, 100)),
                    "num_procedures": visit,
                    "num_medications": int(np.clip(round(15 + patient_risk * 4), 1, 50)),
                    "number_outpatient": 0,
                    "number_emergency": int(patient_risk > 0.5),
                    "number_inpatient": visit,
                    "number_diagnoses": 6,
                    "weight": "?",
                    "examide": "No",
                    "citoglipton": "No",
                    "readmitted": "<30" if rng.random() < prob else "NO",
                }
            )
            enc_id += 1

    raw_df = pd.DataFrame(rows)
    ablation = run_leakage_ablation(raw_df, random_state=42)

    assert ablation["overlapping_patients_in_naive_split"] > 0
    assert ablation["overlapping_patients_in_dedup_split"] == 0
    assert ablation["overlapping_patients_in_group_split"] == 0
    assert 0.0 <= ablation["naive_row_split_roc_auc"] <= 1.0
    assert 0.0 <= ablation["group_split_same_rows_roc_auc"] <= 1.0
    assert 0.0 <= ablation["patient_dedup_roc_auc"] <= 1.0
    assert np.isclose(
        ablation["pure_patient_leakage_auc_delta"],
        ablation["naive_row_split_roc_auc"] - ablation["group_split_same_rows_roc_auc"],
    )
    assert np.isclose(
        ablation["auc_inflation"],
        ablation["naive_row_split_roc_auc"] - ablation["patient_dedup_roc_auc"],
    )
