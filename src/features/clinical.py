"""Clinical domain feature engineering on cleaned UCI #296 encounters."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.features.icd9 import (
    compute_charlson_score,
    generate_comorbidity_predicates,
    icd9_to_strack_group,
)
from src.models.lace_index import LACEIndexClassifier

AGE_BRACKET_RE = re.compile(r"^\[(\d+)-(\d+)\)$")

DIABETES_MED_COLUMNS: tuple[str, ...] = (
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
)


def cast_categoricals_to_str(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Cast nominal categorical columns (including integer ID codes) to strings with Missing fill."""
    df = pd.DataFrame(X)
    return df.map(lambda v: "Missing" if (v is None or pd.isna(v)) else str(v))


def parse_age_midpoint(age_bracket: object) -> float:
    """Convert UCI age brackets like '[70-80)' to their numeric midpoint (75.0)."""
    if age_bracket is None or (isinstance(age_bracket, float) and np.isnan(age_bracket)):
        return np.nan
    match = AGE_BRACKET_RE.match(str(age_bracket).strip())
    if not match:
        return np.nan
    low, high = float(match.group(1)), float(match.group(2))
    return (low + high) / 2.0


def _map_admission_type(series: pd.Series) -> pd.Series:
    mapping = {1: "Emergency", 2: "Urgent", 3: "Elective"}
    return series.map(mapping).fillna("Other")


def _map_discharge_group(series: pd.Series) -> pd.Series:
    def _bucket(val: object) -> str:
        if pd.isna(val):
            return "Other"
        code = int(val)
        if code == 1:
            return "Home"
        if code in (3, 4, 5, 22, 23, 24):
            return "SNF_Rehab"
        if code in (6, 8):
            return "Home_Health"
        return "Other"

    return series.map(_bucket)


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build Strack ICD-9 groups, Charlson comorbidity flags, LACE score, and utilization counts."""
    out = df.copy()

    if "age" in out.columns:
        out["age_midpoint"] = out["age"].map(parse_age_midpoint)

    outpatient = out["number_outpatient"].fillna(0) if "number_outpatient" in out.columns else 0
    emergency = out["number_emergency"].fillna(0) if "number_emergency" in out.columns else 0
    inpatient = out["number_inpatient"].fillna(0) if "number_inpatient" in out.columns else 0

    out["total_prior_visits"] = (outpatient + emergency + inpatient).astype(int)
    out["has_prior_inpatient"] = (pd.Series(inpatient, index=out.index) > 0).astype(int)

    present_meds = [c for c in DIABETES_MED_COLUMNS if c in out.columns]
    if present_meds:
        med_df = out[present_meds]
        out["num_med_changes"] = med_df.isin(["Up", "Down"]).sum(axis=1).astype(int)
        out["num_active_diabetes_meds"] = med_df.isin(["Steady", "Up", "Down"]).sum(axis=1).astype(int)
    else:
        out["num_med_changes"] = 0
        out["num_active_diabetes_meds"] = 0

    # Map unmeasured lab sentinels ('None', '?', '') to NaN so live serving matches pd.read_csv training
    for lab_col in ("A1Cresult", "max_glu_serum"):
        if lab_col in out.columns:
            norm = out[lab_col].astype("object").map(
                lambda v: np.nan if (v is None or pd.isna(v) or str(v).strip() in {"", "?", "None", "nan"}) else str(v).strip()
            )
            out[lab_col] = norm

    for cat_col in ("race", "gender", "medical_specialty"):
        if cat_col in out.columns:
            out[cat_col] = out[cat_col].astype("object").map(
                lambda v: np.nan if (v is None or pd.isna(v) or str(v).strip() in {"", "?", "nan"}) else str(v).strip()
            )

    if "A1Cresult" in out.columns:
        a1c = out["A1Cresult"].astype("string").str.strip()
        out["a1c_measured"] = (~a1c.isna()).astype(int)
        out["a1c_abnormal"] = a1c.isin([">7", ">8"]).fillna(False).astype(int)
    else:
        out["a1c_measured"] = 0
        out["a1c_abnormal"] = 0

    if "max_glu_serum" in out.columns:
        glu = out["max_glu_serum"].astype("string").str.strip()
        out["glu_measured"] = (~glu.isna()).astype(int)
        out["glu_abnormal"] = glu.isin([">200", ">300"]).fillna(False).astype(int)
    else:
        out["glu_measured"] = 0
        out["glu_abnormal"] = 0

    for col in ("diag_1", "diag_2", "diag_3"):
        if col in out.columns:
            out[f"{col}_group"] = out[col].map(icd9_to_strack_group)

    preds = generate_comorbidity_predicates(out)
    for col in preds.columns:
        out[col] = preds[col]

    out["charlson_index"] = compute_charlson_score(out)

    if "admission_type_id" in out.columns:
        out["admission_type_grouped"] = _map_admission_type(out["admission_type_id"])
    if "discharge_disposition_id" in out.columns:
        out["discharge_group"] = _map_discharge_group(out["discharge_disposition_id"])

    if {"time_in_hospital", "admission_type_id", "number_emergency"}.issubset(out.columns):
        out["lace_score"] = LACEIndexClassifier().score_lace(out)

    return out
