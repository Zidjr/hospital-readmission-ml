"""Cohort cleaning, patient-level deduplication, splitting, and leakage ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# Discharge disposition codes for expired / hospice encounters (cannot be readmitted).
EXCLUDED_DISCHARGE_DISPOSITION_IDS: frozenset[int] = frozenset({11, 13, 14, 19, 20, 21})

# >96% missing (weight) and zero-variance across all 101,766 encounters (examide, citoglipton).
DROPPED_COLUMNS: tuple[str, ...] = ("weight", "examide", "citoglipton")

ABLATION_NUMERIC_COLS: tuple[str, ...] = (
    "admission_type_id",
    "discharge_disposition_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)


def clean_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw UCI #296 encounters into a leakage-free patient-level modeling dataset.

    Steps:
    1. Replace '?' sentinels with NaN.
    2. Remove >96%-missing and zero-variance columns (weight, examide, citoglipton).
    3. Drop expired and hospice discharges (discharge_disposition_id in {11,13,14,19,20,21}).
    4. Convert target to binary: readmitted_30d = 1 if readmitted == '<30' else 0.
    5. Deduplicate to the earliest encounter per patient_nbr to stop patient leakage.
    """
    cleaned = df.copy()

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].mask(cleaned[col] == "?", np.nan)

    cleaned = cleaned.drop(columns=list(DROPPED_COLUMNS), errors="ignore")
    cleaned = cleaned.loc[
        ~cleaned["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_DISPOSITION_IDS)
    ].copy()

    if "readmitted" in cleaned.columns:
        cleaned["readmitted_30d"] = (cleaned["readmitted"] == "<30").astype(int)
        cleaned = cleaned.drop(columns=["readmitted"])

    if "encounter_id" in cleaned.columns:
        cleaned = cleaned.sort_values("encounter_id", ascending=True, kind="mergesort")

    cleaned = cleaned.drop_duplicates(subset=["patient_nbr"], keep="first")
    return cleaned.reset_index(drop=True)


def stratified_patient_split(
    df: pd.DataFrame,
    train_size: float = 0.60,
    val_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split patient-deduplicated cohort into 60/20/20 stratified train/val/test sets."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must sum to 1.0")
    if not df["patient_nbr"].is_unique:
        raise ValueError("Input dataframe must contain unique patient_nbr rows before splitting.")

    y = df["readmitted_30d"]
    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        stratify=y,
        random_state=random_state,
    )
    relative_val_size = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val_size,
        stratify=temp_df["readmitted_30d"],
        random_state=random_state,
    )

    train_ids = set(train_df["patient_nbr"])
    val_ids = set(val_df["patient_nbr"])
    test_ids = set(test_df["patient_nbr"])
    if not (train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)):
        raise RuntimeError("Patient overlap detected across train/val/test splits.")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def run_leakage_ablation(raw_df: pd.DataFrame, random_state: int = 42) -> dict[str, float | int]:
    """Separate patient-overlap leakage (random vs GroupShuffleSplit on the same rows)
    from first-encounter cohort shift on the deduplicated dataset."""
    eligible = raw_df.copy()
    for col in eligible.select_dtypes(include=["object", "string"]).columns:
        eligible[col] = eligible[col].mask(eligible[col] == "?", np.nan)
    eligible = eligible.loc[
        ~eligible["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_DISPOSITION_IDS)
    ].copy()
    eligible["readmitted_30d"] = (eligible["readmitted"] == "<30").astype(int)

    feature_cols = [c for c in ABLATION_NUMERIC_COLS if c in eligible.columns]

    def _fit_and_auc(train_part: pd.DataFrame, test_part: pd.DataFrame) -> float:
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=6,
            random_state=random_state,
        )
        clf.fit(train_part[feature_cols].fillna(0), train_part["readmitted_30d"])
        probs = clf.predict_proba(test_part[feature_cols].fillna(0))[:, 1]
        return float(roc_auc_score(test_part["readmitted_30d"], probs))

    # 1. Naive row-level split (keeps repeated encounters across train & test)
    naive_train, naive_test = train_test_split(
        eligible,
        test_size=0.20,
        stratify=eligible["readmitted_30d"],
        random_state=random_state,
    )
    naive_overlap = len(set(naive_train["patient_nbr"]).intersection(set(naive_test["patient_nbr"])))
    naive_auc = _fit_and_auc(naive_train, naive_test)

    # 2. GroupShuffleSplit on the same all-encounter rows (zero patient overlap, same population)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    grp_tr_idx, grp_te_idx = next(gss.split(eligible, eligible["readmitted_30d"], groups=eligible["patient_nbr"]))
    grp_train, grp_test = eligible.iloc[grp_tr_idx], eligible.iloc[grp_te_idx]
    grp_overlap = len(set(grp_train["patient_nbr"]).intersection(set(grp_test["patient_nbr"])))
    grp_auc = _fit_and_auc(grp_train, grp_test)

    # 3. Deduplicated first-encounter split (zero patient overlap + independent first-encounter cohort)
    dedup = clean_cohort(raw_df)
    dedup_train, dedup_test = train_test_split(
        dedup,
        test_size=0.20,
        stratify=dedup["readmitted_30d"],
        random_state=random_state,
    )
    dedup_overlap = len(set(dedup_train["patient_nbr"]).intersection(set(dedup_test["patient_nbr"])))
    dedup_auc = _fit_and_auc(dedup_train, dedup_test)

    return {
        "naive_rows": int(len(eligible)),
        "dedup_rows": int(len(dedup)),
        "overlapping_patients_in_naive_split": int(naive_overlap),
        "overlapping_patients_in_group_split": int(grp_overlap),
        "overlapping_patients_in_dedup_split": int(dedup_overlap),
        "naive_row_split_roc_auc": naive_auc,
        "group_split_same_rows_roc_auc": grp_auc,
        "patient_dedup_roc_auc": dedup_auc,
        "pure_patient_leakage_auc_delta": naive_auc - grp_auc,
        "cohort_shift_auc_delta": grp_auc - dedup_auc,
        "auc_inflation": naive_auc - dedup_auc,
    }
