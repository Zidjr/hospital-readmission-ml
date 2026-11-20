"""ICD-9-CM diagnosis grouping (Strack et al. 2014) and Charlson Comorbidity predicates.

Adapted from uncanny-valley/diabetes-readmission (MIT License) with fixes for:
1. MALIGNANCY_CODES defined as a proper 1-tuple ('238.6',) instead of bare string '238.6'.
2. 5th-digit ICD-9-CM decimal subcodes (e.g. 250.33, 250.73) handled via half-open bounds.
3. Missing values ('?', NaN, None) handled safely without ValueError.
"""

from __future__ import annotations

import pandas as pd

MYOCARDIAL_INFARCTION_CODES: tuple[str, ...] = ("410", "412")
CONGESTIVE_HEART_FAILURE_CODES: tuple[str, ...] = (
    "428",
    "398.91",
    "402.01",
    "402.11",
    "402.91",
    "404.01",
    "404.03",
    "404.11",
    "404.13",
    "404.91",
    "404.93",
)
PERIPHERAL_VASCULAR_DISEASE_CODES: tuple[str, ...] = (
    "093.0",
    "437.3",
    "447.1",
    "557.1",
    "557.9",
    "443.2",
    "443.8",
    "V43.4",
    "440",
    "441",
)
CEREBROVASCULAR_DISEASE_CODES: tuple[str, ...] = (
    "362.34",
    "430",
    "431",
    "432",
    "433",
    "434",
    "435",
    "436",
    "437",
    "438",
)
DEMENTIA_CODES: tuple[str, ...] = ("290", "294.1", "331.2")
CHRONIC_PULMONARY_DISEASE_CODES: tuple[str, ...] = (
    "416.8",
    "416.9",
    "506.4",
    "508.1",
    "508.8",
    "490",
    "491",
    "492",
    "493",
    "494",
    "495",
    "496",
    "500",
    "501",
    "502",
    "503",
    "504",
    "505",
)
RHEUMATIC_DISEASE_CODES: tuple[str, ...] = (
    "446.5",
    "710.0",
    "710.1",
    "710.2",
    "710.3",
    "710.4",
    "714.0",
    "714.1",
    "714.2",
    "714.8",
    "725",
)
PEPTIC_ULCER_DISEASE_CODES: tuple[str, ...] = ("531", "532", "533", "534")
MILD_LIVER_DISEASE_CODES: tuple[str, ...] = (
    "070.22",
    "070.23",
    "070.32",
    "070.33",
    "070.44",
    "070.54",
    "070.6",
    "070.9",
    "573.3",
    "573.4",
    "573.8",
    "573.9",
    "570",
    "571",
    "V42.7",
)
DIABETES_WITHOUT_COMPLICATIONS_CODES: tuple[str, ...] = ("250.8", "250.9")
HEMIPLEGIA_OR_PARAPLEGIA_CODES: tuple[str, ...] = ("342", "343", "334.1")
MALIGNANCY_CODES: tuple[str, ...] = ("238.6",)
RENAL_DISEASE_CODES: tuple[str, ...] = (
    "403.01",
    "403.11",
    "403.91",
    "404.02",
    "404.03",
    "404.12",
    "404.13",
    "404.92",
    "404.93",
    "582",
    "585",
    "586",
    "588.0",
    "V42.0",
    "V45.1",
    "V56",
)
AIDS_HIV_CODES: tuple[str, ...] = ("042", "043", "044")
METASTATIC_SOLID_TUMOR_CODES: tuple[str, ...] = ("196", "197", "198", "199")

CHARLSON_TIER_1_COLS: tuple[str, ...] = (
    "has_myocardial_infarction",
    "has_congestive_heart_failure",
    "has_peripheral_vascular_disease",
    "has_cerebrovascular_disease",
    "has_dementia",
    "has_chronic_pulmonary_disease",
    "has_rheumatic_disease",
    "has_peptic_ulcer_disease",
    "has_mild_liver_disease",
    "has_diabetes_without_complications",
)
CHARLSON_TIER_2_COLS: tuple[str, ...] = (
    "has_diabetes_with_chronic_complications",
    "has_hemiplegia_or_paraplegia",
    "has_malignancy",
    "has_renal_disease",
)
CHARLSON_TIER_3_COLS: tuple[str, ...] = ("has_severe_liver_disease",)
CHARLSON_TIER_6_COLS: tuple[str, ...] = ("has_metastatic_solid_tumor", "has_aids_hiv")
ALL_CHARLSON_COLS: tuple[str, ...] = (
    *CHARLSON_TIER_1_COLS,
    *CHARLSON_TIER_2_COLS,
    *CHARLSON_TIER_3_COLS,
    *CHARLSON_TIER_6_COLS,
)


def icd9_to_strack_group(code: object) -> str:
    """Map an ICD-9-CM code into the 9 clinical groups from Strack et al. (2014) plus Missing."""
    if code is None or pd.isna(code):
        return "Missing"
    text = str(code).strip()
    if not text or text == "?" or text.lower() == "nan":
        return "Missing"
    if text[0] in ("E", "V", "e", "v"):
        return "Other"

    try:
        val = float(text)
    except ValueError:
        return "Other"

    if (390.0 <= val < 460.0) or (785.0 <= val < 786.0):
        return "Circulatory"
    if (460.0 <= val < 520.0) or (786.0 <= val < 787.0):
        return "Respiratory"
    if (520.0 <= val < 580.0) or (787.0 <= val < 788.0):
        return "Digestive"
    if 250.0 <= val < 251.0:
        return "Diabetes"
    if 800.0 <= val < 1000.0:
        return "Injury"
    if 710.0 <= val < 740.0:
        return "Musculoskeletal"
    if (580.0 <= val < 630.0) or (788.0 <= val < 789.0):
        return "Genitourinary"
    if 140.0 <= val < 240.0:
        return "Neoplasms"
    return "Other"


def _normalize_icd9_code(val: object) -> object:
    """Uppercase E/V codes and zero-pad numeric ICD-9 integer prefixes to 3 digits (e.g. '42' becomes '042')."""
    if val is None or pd.isna(val):
        return pd.NA
    text = str(val).strip()
    if not text or text == "?" or text.lower() in {"nan", "none"}:
        return pd.NA
    if text[0] in ("e", "v", "E", "V"):
        return text[0].upper() + text[1:]
    if "." in text:
        head, tail = text.split(".", 1)
        if head.isdigit():
            return f"{head.zfill(3)}.{tail}"
        return text
    if text.isdigit():
        return text.zfill(3)
    return text


def _clean_diag_series(series: pd.Series) -> pd.Series:
    return series.map(_normalize_icd9_code).astype("string")


def _parse_numeric_diag(clean_series: pd.Series) -> pd.Series:
    # Pure numeric ICD-9 codes only (keep E/V supplemental codes out of numeric ranges)
    return pd.to_numeric(clean_series, errors="coerce")


def _matches_prefixes(clean_cols: list[pd.Series], prefixes: tuple[str, ...]) -> pd.Series:
    # Match exact codes or decimal children (e.g. '428' matches '428' and '428.0', never '4280').
    mask = pd.Series(False, index=clean_cols[0].index)
    dotted_prefixes = tuple(f"{p}." for p in prefixes if "." not in p)
    decimal_prefixes = tuple(p for p in prefixes if "." in p)
    exact_set = set(prefixes)

    for col in clean_cols:
        col_mask = col.isin(exact_set).fillna(False)
        if dotted_prefixes:
            col_mask = col_mask | col.str.startswith(dotted_prefixes).fillna(False)
        if decimal_prefixes:
            col_mask = col_mask | col.str.startswith(decimal_prefixes).fillna(False)
        mask = mask | col_mask
    return mask


def _matches_intervals(
    num_cols: list[pd.Series],
    intervals: list[tuple[float, float]],
) -> pd.Series:
    mask = pd.Series(False, index=num_cols[0].index)
    for col in num_cols:
        for low, high_exclusive in intervals:
            mask = mask | ((col >= low) & (col < high_exclusive)).fillna(False)
    return mask


def generate_comorbidity_predicates(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 17 binary Charlson comorbidity predicates across diag_1, diag_2, diag_3."""
    diag_names = [c for c in ("diag_1", "diag_2", "diag_3") if c in df.columns]
    if not diag_names:
        raise ValueError("Dataframe must include at least one of diag_1, diag_2, diag_3.")

    clean_cols = [_clean_diag_series(df[c]) for c in diag_names]
    num_cols = [_parse_numeric_diag(s) for s in clean_cols]

    out = pd.DataFrame(index=df.index)
    out["has_myocardial_infarction"] = _matches_prefixes(
        clean_cols, MYOCARDIAL_INFARCTION_CODES
    ).astype(int)
    out["has_congestive_heart_failure"] = (
        _matches_prefixes(clean_cols, CONGESTIVE_HEART_FAILURE_CODES)
        | _matches_intervals(num_cols, [(425.4, 426.0)])
    ).astype(int)
    out["has_peripheral_vascular_disease"] = (
        _matches_prefixes(clean_cols, PERIPHERAL_VASCULAR_DISEASE_CODES)
        | _matches_intervals(num_cols, [(443.1, 444.0)])
    ).astype(int)
    out["has_cerebrovascular_disease"] = _matches_prefixes(
        clean_cols, CEREBROVASCULAR_DISEASE_CODES
    ).astype(int)
    out["has_dementia"] = _matches_prefixes(clean_cols, DEMENTIA_CODES).astype(int)
    out["has_chronic_pulmonary_disease"] = _matches_prefixes(
        clean_cols, CHRONIC_PULMONARY_DISEASE_CODES
    ).astype(int)
    out["has_rheumatic_disease"] = (
        _matches_prefixes(clean_cols, RHEUMATIC_DISEASE_CODES)
        | _matches_intervals(num_cols, [(714.0, 714.3)])
    ).astype(int)
    out["has_peptic_ulcer_disease"] = _matches_prefixes(
        clean_cols, PEPTIC_ULCER_DISEASE_CODES
    ).astype(int)
    out["has_mild_liver_disease"] = _matches_prefixes(
        clean_cols, MILD_LIVER_DISEASE_CODES
    ).astype(int)
    out["has_diabetes_without_complications"] = (
        _matches_prefixes(clean_cols, DIABETES_WITHOUT_COMPLICATIONS_CODES)
        | _matches_intervals(num_cols, [(250.0, 250.4)])
    ).astype(int)
    out["has_diabetes_with_chronic_complications"] = _matches_intervals(
        num_cols, [(250.4, 250.8)]
    ).astype(int)
    out["has_hemiplegia_or_paraplegia"] = (
        _matches_prefixes(clean_cols, HEMIPLEGIA_OR_PARAPLEGIA_CODES)
        | _matches_intervals(num_cols, [(344.0, 344.7)])
    ).astype(int)
    out["has_malignancy"] = (
        _matches_prefixes(clean_cols, MALIGNANCY_CODES)
        | _matches_intervals(num_cols, [(140.0, 173.0), (174.0, 195.9), (200.0, 209.0)])
    ).astype(int)
    out["has_severe_liver_disease"] = _matches_intervals(
        num_cols, [(456.0, 456.3), (572.2, 572.9)]
    ).astype(int)
    out["has_renal_disease"] = (
        _matches_prefixes(clean_cols, RENAL_DISEASE_CODES)
        | _matches_intervals(num_cols, [(583.0, 583.8)])
    ).astype(int)
    out["has_metastatic_solid_tumor"] = _matches_prefixes(
        clean_cols, METASTATIC_SOLID_TUMOR_CODES
    ).astype(int)
    out["has_aids_hiv"] = _matches_prefixes(clean_cols, AIDS_HIV_CODES).astype(int)
    return out


def compute_charlson_score(df: pd.DataFrame) -> pd.Series:
    """Compute weighted Charlson Comorbidity Index (1*T1 + 2*T2 + 3*T3 + 6*T6)."""
    def _sum_cols(cols: tuple[str, ...]) -> pd.Series:
        total = pd.Series(0, index=df.index, dtype=int)
        for col in cols:
            if col in df.columns:
                total = total + df[col].fillna(0).astype(int)
        return total

    return (
        _sum_cols(CHARLSON_TIER_1_COLS)
        + 2 * _sum_cols(CHARLSON_TIER_2_COLS)
        + 3 * _sum_cols(CHARLSON_TIER_3_COLS)
        + 6 * _sum_cols(CHARLSON_TIER_6_COLS)
    )
