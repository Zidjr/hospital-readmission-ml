import numpy as np
import pandas as pd
import pytest

from src.features.clinical import engineer_clinical_features, parse_age_midpoint
from src.features.icd9 import (
    MALIGNANCY_CODES,
    compute_charlson_score,
    generate_comorbidity_predicates,
    icd9_to_strack_group,
)
from src.models.cost import (
    AVERAGE_READMISSION_COST,
    bayes_optimal_threshold,
    compute_expected_cost_metrics,
    evaluate_threshold_savings_curve,
)
from src.models.lace_index import (
    MAX_LACE_SCORE,
    LACEIndexClassifier,
    lace_comorbidity_score,
    lace_comorbidity_score_by_row,
    lace_length_of_stay_score,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("428", "Circulatory"),
        ("414.01", "Circulatory"),
        ("785", "Circulatory"),
        ("486", "Respiratory"),
        ("786.50", "Respiratory"),
        ("540", "Digestive"),
        ("787", "Digestive"),
        ("250", "Diabetes"),
        ("250.02", "Diabetes"),
        ("250.83", "Diabetes"),
        ("820", "Injury"),
        ("996", "Injury"),
        ("715", "Musculoskeletal"),
        ("585", "Genitourinary"),
        ("788", "Genitourinary"),
        ("162", "Neoplasms"),
        ("238.6", "Neoplasms"),
        ("V45", "Other"),
        ("E888", "Other"),
        ("276", "Other"),
        ("780", "Other"),
        (None, "Missing"),
        (np.nan, "Missing"),
        (pd.NA, "Missing"),
        ("?", "Missing"),
    ],
)
def test_icd9_to_strack_group_maps_all_9_groups_and_missing(code, expected: str) -> None:
    assert icd9_to_strack_group(code) == expected


def test_unpadded_icd9_codes_under_100_and_lowercase_v_codes_match_charlson() -> None:
    """Regression test: UCI #296 strips leading zeros from numeric codes < 100 (e.g. '42', '70.6')."""
    df = pd.DataFrame(
        {
            "diag_1": ["42", "70.6", "93.0", "v43.4"],
            "diag_2": [np.nan, np.nan, np.nan, np.nan],
            "diag_3": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    preds = generate_comorbidity_predicates(df)
    assert preds["has_aids_hiv"].tolist() == [1, 0, 0, 0]
    assert preds["has_mild_liver_disease"].tolist() == [0, 1, 0, 0]
    assert preds["has_peripheral_vascular_disease"].tolist() == [0, 0, 1, 1]
    assert compute_charlson_score(preds).tolist() == [6, 1, 1, 1]


def test_malignancy_codes_is_proper_tuple_fixing_upstream_bug() -> None:
    """Regression test for uncanny-valley/src/features/icd9.py:130 missing trailing comma."""
    assert isinstance(MALIGNANCY_CODES, tuple)
    assert MALIGNANCY_CODES == ("238.6",)

    df = pd.DataFrame(
        {
            "diag_1": ["238.6", "238.5", "2", "162", np.nan],
            "diag_2": [np.nan, np.nan, np.nan, np.nan, "204"],
            "diag_3": [np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    preds = generate_comorbidity_predicates(df)
    assert preds["has_malignancy"].tolist() == [1, 0, 0, 1, 1]


def test_charlson_predicates_handle_decimal_diabetes_subcodes_and_missing_values() -> None:
    df = pd.DataFrame(
        {
            "diag_1": ["250.02", "250.33", "250.40", "250.73", "250.82", "?"],
            "diag_2": [np.nan, None, "428", "585", "197", np.nan],
            "diag_3": ["?", np.nan, np.nan, "572.4", "042", np.nan],
        }
    )
    preds = generate_comorbidity_predicates(df)

    assert preds["has_diabetes_without_complications"].tolist() == [1, 1, 0, 0, 1, 0]
    assert preds["has_diabetes_with_chronic_complications"].tolist() == [0, 0, 1, 1, 0, 0]
    assert preds["has_congestive_heart_failure"].tolist() == [0, 0, 1, 0, 0, 0]
    assert preds["has_renal_disease"].tolist() == [0, 0, 0, 1, 0, 0]
    assert preds["has_severe_liver_disease"].tolist() == [0, 0, 0, 1, 0, 0]
    assert preds["has_metastatic_solid_tumor"].tolist() == [0, 0, 0, 0, 1, 0]
    assert preds["has_aids_hiv"].tolist() == [0, 0, 0, 0, 1, 0]


def test_charlson_tier_weights_fix_upstream_tier2_bug() -> None:
    """Regression test for uncanny-valley/src/models/lace_index.py:49 (2*tier1 instead of 2*tier2)."""
    # Single Tier-1 factor must weigh 1 (upstream erroneously returned 3)
    assert lace_comorbidity_score(has_congestive_heart_failure=True) == 1
    assert lace_comorbidity_score(has_diabetes_without_complications=True) == 1

    # Single Tier-2 factor must weigh 2 (upstream erroneously returned 0)
    assert lace_comorbidity_score(has_diabetes_with_chronic_complications=True) == 2
    assert lace_comorbidity_score(has_renal_disease=True) == 2
    assert lace_comorbidity_score(has_malignancy=True) == 2
    assert lace_comorbidity_score(has_hemiplegia_or_paraplegia=True) == 2

    # Tier-3 and Tier-6 weights
    assert lace_comorbidity_score(has_severe_liver_disease=True) == 3
    assert lace_comorbidity_score(has_metastatic_solid_tumor=True) == 6
    assert lace_comorbidity_score(has_aids_hiv=True) == 6

    # Combined sum: 1 + 2 + 3 + 6 = 12
    assert (
        lace_comorbidity_score(
            has_myocardial_infarction=True,
            has_renal_disease=True,
            has_severe_liver_disease=True,
            has_metastatic_solid_tumor=True,
        )
        == 12
    )


def test_lace_comorbidity_score_by_row_fixes_upstream_truthy_string_bug() -> None:
    """Regression test for uncanny-valley/src/models/lace_index.py:63 missing 'in row'."""
    sparse_row = pd.Series({"has_congestive_heart_failure": 1})
    assert lace_comorbidity_score_by_row(sparse_row) == 1

    empty_row = pd.Series(dtype=float)
    assert lace_comorbidity_score_by_row(empty_row) == 0


def test_lace_length_of_stay_and_classifier_bounds() -> None:
    expected_los = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 4, 7: 5, 13: 5, 14: 7, 25: 7}
    for days, score in expected_los.items():
        assert lace_length_of_stay_score(days) == score

    assert MAX_LACE_SCORE == 19

    # Min-risk row (L=0, A=0, C=0, E=0 gives 0) and max-risk row (L=7, A=3, C=5, E=4 gives 19)
    X = pd.DataFrame(
        {
            "time_in_hospital": [0, 14, 5],
            "admission_type_id": [3, 1, 1],
            "number_emergency": [0, 6, 2],
            "has_congestive_heart_failure": [0, 0, 1],
            "has_renal_disease": [0, 0, 1],
            "has_metastatic_solid_tumor": [0, 1, 0],
        }
    )
    y = np.array([0, 1, 0])

    clf = LACEIndexClassifier().fit(X, y)
    raw_scores = clf.score_lace(X)
    assert raw_scores.tolist() == [0, 19, 4 + 3 + 3 + 2]  # L=4, A=3, C=1+2=3, E=2 -> 12

    probs = clf.predict_proba(X)
    assert probs.shape == (3, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 1] == pytest.approx(0.0)
    assert probs[1, 1] == pytest.approx(1.0)
    assert probs[2, 1] == pytest.approx(12.0 / 19.0)


def test_lace_classifier_is_sklearn_classifier_compatible_with_cross_validate() -> None:
    from sklearn.base import is_classifier
    from sklearn.model_selection import StratifiedKFold, cross_validate

    assert is_classifier(LACEIndexClassifier())
    X = pd.DataFrame(
        {
            "time_in_hospital": [1, 3, 5, 8, 12, 14, 2, 6, 4, 10],
            "admission_type_id": [3, 1, 1, 1, 1, 1, 3, 2, 1, 1],
            "number_emergency": [0, 0, 1, 2, 3, 4, 0, 1, 0, 2],
            "has_congestive_heart_failure": [0, 0, 1, 1, 1, 1, 0, 1, 0, 1],
        }
    )
    y = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 1])
    scores = cross_validate(
        LACEIndexClassifier(),
        X,
        y,
        cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
    )
    assert np.all(np.isfinite(scores["test_pr_auc"]))
    assert np.all(np.isfinite(scores["test_roc_auc"]))


def test_clinical_feature_engineering_creates_expected_domain_features() -> None:
    assert parse_age_midpoint("[70-80)") == 75.0
    assert parse_age_midpoint("[0-10)") == 5.0
    assert pd.isna(parse_age_midpoint(np.nan))

    df = pd.DataFrame(
        {
            "age": ["[70-80)", "[40-50)"],
            "admission_type_id": [1, 3],
            "discharge_disposition_id": [1, 3],
            "time_in_hospital": [6, 2],
            "number_outpatient": [1, 0],
            "number_emergency": [2, 0],
            "number_inpatient": [3, 0],
            "diag_1": ["428", "250.02"],
            "diag_2": ["585", np.nan],
            "diag_3": [np.nan, np.nan],
            "A1Cresult": [">8", "None"],
            "max_glu_serum": ["Norm", ">300"],
            "metformin": ["Steady", "No"],
            "insulin": ["Up", "Down"],
            "glipizide": ["No", "Steady"],
        }
    )

    feats = engineer_clinical_features(df)

    assert feats["age_midpoint"].tolist() == [75.0, 45.0]
    assert feats["total_prior_visits"].tolist() == [6, 0]
    assert feats["has_prior_inpatient"].tolist() == [1, 0]
    assert feats["num_med_changes"].tolist() == [1, 1]
    assert feats["num_active_diabetes_meds"].tolist() == [2, 2]
    assert feats["a1c_measured"].tolist() == [1, 0]
    assert feats["a1c_abnormal"].tolist() == [1, 0]
    assert feats["glu_measured"].tolist() == [1, 1]
    assert feats["glu_abnormal"].tolist() == [0, 1]
    assert feats["diag_1_group"].tolist() == ["Circulatory", "Diabetes"]
    assert feats["charlson_index"].tolist() == [3, 1]  # CHF(1)+Renal(2)=3; DM no comp(1)=1
    assert compute_charlson_score(feats).tolist() == [3, 1]


def test_cms_cost_model_exact_accounting_and_threshold_curve() -> None:
    c_readmit = AVERAGE_READMISSION_COST  # $15,556
    c_int = 400.0
    r = 0.30

    # All TN -> $0 cost, $0 savings
    m_tn = compute_expected_cost_metrics([0, 0], [0, 0], c_readmit, c_int, r)
    assert m_tn["total_cost"] == pytest.approx(0.0)
    assert m_tn["net_savings"] == pytest.approx(0.0)

    # Single FP -> pays intervention cost, negative net savings
    m_fp = compute_expected_cost_metrics([0], [1], c_readmit, c_int, r)
    assert m_fp["total_cost"] == pytest.approx(c_int)
    assert m_fp["net_savings"] == pytest.approx(-c_int)

    # Single FN pays full readmission cost with zero net savings vs. do-nothing baseline
    m_fn = compute_expected_cost_metrics([1], [0], c_readmit, c_int, r)
    assert m_fn["total_cost"] == pytest.approx(c_readmit)
    assert m_fn["baseline_cost"] == pytest.approx(c_readmit)
    assert m_fn["net_savings"] == pytest.approx(0.0)

    # Single TP pays intervention + (1-r)*readmission, so net savings = r*readmission - c_int
    m_tp = compute_expected_cost_metrics([1], [1], c_readmit, c_int, r)
    assert m_tp["total_cost"] == pytest.approx(c_int + (1.0 - r) * c_readmit)
    assert m_tp["net_savings"] == pytest.approx(r * c_readmit - c_int)

    # Bayes-optimal threshold p* = c_int / (r * c_readmit)
    assert bayes_optimal_threshold(c_readmit, c_int, r) == pytest.approx(400.0 / (0.30 * 15556.0))

    # Curve sweep finds positive savings on calibrated synthetic probabilities
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.45, 0.35, 0.25, 0.20, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01])
    curve_df, best = evaluate_threshold_savings_curve(y_true, y_prob, c_readmit, c_int, r)
    assert best["net_savings"] > 0.0
    assert 0.0 < best["threshold"] < 1.0
    assert len(curve_df) > 10

    with pytest.raises(ValueError):
        compute_expected_cost_metrics([1, 0], [1], c_readmit, c_int, r)
    with pytest.raises(ValueError):
        compute_expected_cost_metrics([1], [1], c_readmit, c_int, efficacy=0.0)
