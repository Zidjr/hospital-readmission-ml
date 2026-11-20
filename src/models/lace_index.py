"""Clinical LACE Index baseline classifier with corrected Charlson tier weighting.

Adapted from uncanny-valley/diabetes-readmission (MIT License) with fixes for:
1. Tier-2 Charlson weights multiplied by tier_two_factors (upstream mistakenly multiplied tier_one_factors).
2. Row lookup checks `<key> in row` for all 17 Charlson predicates (upstream omitted `in row` for chronic diabetes).
3. Normalized LACE probability divides by MAX_LACE_SCORE = 19 (L:7 + A:3 + C:5 + E:4) rather than 33.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_curve
from sklearn.utils.multiclass import unique_labels

from src.features.icd9 import ALL_CHARLSON_COLS, compute_charlson_score

MAX_LACE_SCORE: int = 19


def lace_length_of_stay_score(length_of_stay_in_days: int | float) -> int:
    """Map inpatient length of stay (days) to LACE L-component points (0..7)."""
    days = int(max(0, length_of_stay_in_days))
    if days < 4:
        return days
    if days < 7:
        return 4
    if days < 14:
        return 5
    return 7


def lace_comorbidity_score(
    has_myocardial_infarction: bool = False,
    has_congestive_heart_failure: bool = False,
    has_peripheral_vascular_disease: bool = False,
    has_cerebrovascular_disease: bool = False,
    has_dementia: bool = False,
    has_chronic_pulmonary_disease: bool = False,
    has_rheumatic_disease: bool = False,
    has_peptic_ulcer_disease: bool = False,
    has_mild_liver_disease: bool = False,
    has_diabetes_without_complications: bool = False,
    has_diabetes_with_chronic_complications: bool = False,
    has_hemiplegia_or_paraplegia: bool = False,
    has_malignancy: bool = False,
    has_severe_liver_disease: bool = False,
    has_renal_disease: bool = False,
    has_metastatic_solid_tumor: bool = False,
    has_aids_hiv: bool = False,
) -> int:
    """Weighted Charlson comorbidity sum (1*T1 + 2*T2 + 3*T3 + 6*T6)."""
    tier_one = int(
        sum(
            bool(x)
            for x in (
                has_myocardial_infarction,
                has_congestive_heart_failure,
                has_peripheral_vascular_disease,
                has_cerebrovascular_disease,
                has_dementia,
                has_chronic_pulmonary_disease,
                has_rheumatic_disease,
                has_peptic_ulcer_disease,
                has_mild_liver_disease,
                has_diabetes_without_complications,
            )
        )
    )
    tier_two = int(
        sum(
            bool(x)
            for x in (
                has_diabetes_with_chronic_complications,
                has_hemiplegia_or_paraplegia,
                has_malignancy,
                has_renal_disease,
            )
        )
    )
    tier_three = int(bool(has_severe_liver_disease))
    tier_six = int(sum(bool(x) for x in (has_metastatic_solid_tumor, has_aids_hiv)))
    return tier_one + 2 * tier_two + 3 * tier_three + 6 * tier_six


def lace_comorbidity_score_by_row(row: pd.Series) -> int:
    """Safely calculate Charlson comorbidity score for a Series with optional predicate columns."""
    kwargs = {col: bool(row[col]) if col in row.index and pd.notna(row[col]) else False for col in ALL_CHARLSON_COLS}
    return lace_comorbidity_score(**kwargs)


class LACEIndexClassifier(ClassifierMixin, BaseEstimator):
    """Clinical LACE index (Length of stay, Acuity, Comorbidity, ED visits) baseline."""

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold

    def score_lace(self, X: pd.DataFrame) -> np.ndarray:
        """Return integer LACE scores bounded in [0, 19]."""
        los_col = "time_in_hospital" if "time_in_hospital" in X.columns else "days_in_hospital"
        l_pts = pd.to_numeric(X[los_col], errors="coerce").fillna(0).map(lace_length_of_stay_score).to_numpy(dtype=int)
        a_pts = np.where(pd.to_numeric(X["admission_type_id"], errors="coerce").fillna(0).to_numpy() == 1, 3, 0)

        charlson = compute_charlson_score(X).to_numpy(dtype=int)
        c_pts = np.where(charlson >= 4, 5, np.clip(charlson, 0, 3))

        e_pts = np.clip(X["number_emergency"].fillna(0).to_numpy(dtype=int), 0, 4)
        return (l_pts + a_pts + c_pts + e_pts).astype(int)

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> LACEIndexClassifier:
        self.classes_ = unique_labels(y)
        if self.threshold is None:
            y_prob = self.predict_proba(X)[:, 1]
            fpr, tpr, thresholds = roc_curve(y, y_prob)
            g_means = np.sqrt(np.clip(tpr * (1.0 - fpr), 0.0, 1.0))
            self.threshold_ = float(thresholds[int(np.argmax(g_means))])
        else:
            self.threshold_ = float(self.threshold)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.clip(self.score_lace(X) / float(MAX_LACE_SCORE), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        threshold = getattr(self, "threshold_", 0.5 if self.threshold is None else self.threshold)
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
