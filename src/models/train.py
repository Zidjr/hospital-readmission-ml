"""Leakage-safe model comparison, Platt calibration, threshold tuning, and artifact export."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data.preprocess import clean_cohort, run_leakage_ablation, stratified_patient_split
from src.features.clinical import cast_categoricals_to_str, engineer_clinical_features
from src.features.icd9 import ALL_CHARLSON_COLS
from src.models.cost import (
    AVERAGE_READMISSION_COST,
    DEFAULT_INTERVENTION_COST,
    DEFAULT_INTERVENTION_EFFICACY,
    bayes_optimal_threshold,
    compute_expected_cost_metrics,
    evaluate_threshold_savings_curve,
)
from src.models.evaluate import (
    compute_classification_metrics,
    find_f1_optimal_threshold,
    format_model_name,
    plot_calibration_and_cost_curve,
    plot_model_pr_roc_curves,
)
from src.models.explain import generate_global_shap_plots
from src.models.lace_index import LACEIndexClassifier

logger = logging.getLogger(__name__)

NUMERIC_FEATURES: list[str] = [
    "age_midpoint",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "total_prior_visits",
    "has_prior_inpatient",
    "num_med_changes",
    "num_active_diabetes_meds",
    "a1c_measured",
    "a1c_abnormal",
    "glu_measured",
    "glu_abnormal",
    "charlson_index",
    "lace_score",
    *ALL_CHARLSON_COLS,
]

CATEGORICAL_FEATURES: list[str] = [
    "race",
    "gender",
    "medical_specialty",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "admission_type_grouped",
    "discharge_group",
    "A1Cresult",
    "max_glu_serum",
    "insulin",
    "metformin",
    "change",
    "diabetesMed",
]


def _make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("to_str", FunctionTransformer(cast_categoricals_to_str, feature_names_out="one-to-one")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=20,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def build_candidate_pipelines(
    numeric_cols: list[str],
    categorical_cols: list[str],
    pos_weight: float,
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Build the 6 leakage-safe candidate pipelines (LACE baseline + 5 ML models)."""
    prep_linear = _make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
    prep_tree = _make_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)

    return {
        "lace_index": LACEIndexClassifier(),
        "logistic_regression": Pipeline(
            [
                ("prep", clone(prep_linear)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.5,
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", clone(prep_tree)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("prep", clone(prep_tree)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=40,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,
                        random_state=random_state,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "xgboost_weighted": Pipeline(
            [
                ("prep", clone(prep_tree)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.03,
                        max_depth=5,
                        min_child_weight=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_smote": ImbPipeline(
            [
                ("prep", clone(prep_tree)),
                ("smote", SMOTE(sampling_strategy="auto", random_state=random_state)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=220,
                        learning_rate=0.04,
                        max_depth=5,
                        min_child_weight=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def fit_platt_calibrated_bundle(
    model_name: str,
    pipeline: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, object]:
    """Fit raw pipeline for SHAP plus CV Platt-calibrated wrapper, then tune cutoffs on validation."""
    raw_pipeline = clone(pipeline).fit(X_train, y_train)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(pipeline),
        method="sigmoid",
        cv=cv,
    )
    calibrated_model.fit(X_train, y_train)

    val_raw_probs = raw_pipeline.predict_proba(X_val)[:, 1]
    val_cal_probs = calibrated_model.predict_proba(X_val)[:, 1]

    f1_threshold, val_best_f1 = find_f1_optimal_threshold(y_val, val_cal_probs)
    _, val_best_cost = evaluate_threshold_savings_curve(
        y_val,
        val_cal_probs,
        readmission_cost=AVERAGE_READMISSION_COST,
        intervention_cost=DEFAULT_INTERVENTION_COST,
        efficacy=DEFAULT_INTERVENTION_EFFICACY,
    )
    cost_threshold = float(val_best_cost["threshold"])

    return {
        "model_name": model_name,
        "raw_pipeline": raw_pipeline,
        "calibrated_model": calibrated_model,
        "numeric_features": list(X_train.columns.intersection(NUMERIC_FEATURES, sort=False)),
        "categorical_features": list(X_train.columns.intersection(CATEGORICAL_FEATURES, sort=False)),
        "feature_columns": list(X_train.columns),
        "f1_threshold": float(f1_threshold),
        "cost_threshold": cost_threshold,
        "bayes_threshold": bayes_optimal_threshold(),
        "val_raw_metrics": compute_classification_metrics(y_val, val_raw_probs, threshold=cost_threshold),
        "val_calibrated_metrics": compute_classification_metrics(y_val, val_cal_probs, threshold=cost_threshold),
        "val_best_f1": float(val_best_f1),
        "val_cost_metrics": val_best_cost,
        "readmission_cost": AVERAGE_READMISSION_COST,
        "intervention_cost": DEFAULT_INTERVENTION_COST,
        "intervention_efficacy": DEFAULT_INTERVENTION_EFFICACY,
    }


def run_training(
    data_path: Path = Path("data/raw/diabetic_data.csv"),
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    random_state: int = 42,
) -> dict[str, object]:
    """Run cohort build, 5-fold CV benchmark, champion calibration, SHAP plots, and bundle export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw UCI #296 dataset from %s", data_path)
    raw_df = pd.read_csv(data_path, low_memory=False)
    ablation = run_leakage_ablation(raw_df, random_state=random_state)

    cleaned = clean_cohort(raw_df)
    featured = engineer_clinical_features(cleaned)
    train_df, val_df, test_df = stratified_patient_split(featured, random_state=random_state)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["readmitted_30d"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["readmitted_30d"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["readmitted_30d"].to_numpy()

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    candidates = build_candidate_pipelines(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        pos_weight=pos_weight,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    comparison_rows: list[dict[str, object]] = []
    val_prob_map: dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        logger.info("Running 5-fold CV and validation benchmark for %s...", name)
        cv_scores = cross_validate(
            clone(pipe),
            X_train,
            y_train,
            cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            n_jobs=1,
        )
        fitted = clone(pipe).fit(X_train, y_train)
        val_probs = fitted.predict_proba(X_val)[:, 1]
        val_prob_map[name] = val_probs
        val_m = compute_classification_metrics(y_val, val_probs, threshold=0.5)
        comparison_rows.append(
            {
                "model": name,
                "cv_pr_auc_mean": float(np.mean(cv_scores["test_pr_auc"])),
                "cv_pr_auc_std": float(np.std(cv_scores["test_pr_auc"])),
                "cv_roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
                "cv_roc_auc_std": float(np.std(cv_scores["test_roc_auc"])),
                "val_pr_auc": val_m["pr_auc"],
                "val_roc_auc": val_m["roc_auc"],
                "val_brier_score": val_m["brier_score"],
            }
        )

    comparison_rows.sort(key=lambda r: float(r["val_pr_auc"]), reverse=True)
    # Pick champion strictly by validation PR-AUC across ML pipelines (excluding LACE baseline)
    champion_name = next(r["model"] for r in comparison_rows if r["model"] != "lace_index")
    logger.info("Champion selected on validation PR-AUC: %s", champion_name)

    bundle = fit_platt_calibrated_bundle(
        model_name=str(champion_name),
        pipeline=candidates[str(champion_name)],
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cv_folds=5,
        random_state=random_state,
    )

    # Single untouched held-out test evaluation
    test_raw_probs = bundle["raw_pipeline"].predict_proba(X_test)[:, 1]
    test_cal_probs = bundle["calibrated_model"].predict_proba(X_test)[:, 1]
    cost_threshold = float(bundle["cost_threshold"])
    f1_threshold = float(bundle["f1_threshold"])

    test_raw_metrics = compute_classification_metrics(y_test, test_raw_probs, threshold=cost_threshold)
    test_cal_metrics = compute_classification_metrics(y_test, test_cal_probs, threshold=cost_threshold)
    test_f1_metrics = compute_classification_metrics(y_test, test_cal_probs, threshold=f1_threshold)
    test_cost_at_val_threshold = compute_expected_cost_metrics(
        y_test,
        (test_cal_probs >= cost_threshold).astype(int),
        readmission_cost=AVERAGE_READMISSION_COST,
        intervention_cost=DEFAULT_INTERVENTION_COST,
        efficacy=DEFAULT_INTERVENTION_EFFICACY,
    )
    lace_fitted = clone(candidates["lace_index"]).fit(X_train, y_train)
    lace_test_probs = lace_fitted.predict_proba(X_test)[:, 1]
    lace_test_metrics = compute_classification_metrics(
        y_test,
        lace_test_probs,
        threshold=float(getattr(lace_fitted, "threshold_", 0.5)),
    )

    # Generate diagnostic and SHAP figures using the validation-tuned threshold (zero test leakage)
    pr_roc_path = plot_model_pr_roc_curves(y_val, val_prob_map, figures_dir / "pr_roc_curves.png")
    cal_cost_path = plot_calibration_and_cost_curve(
        y_test,
        test_raw_probs,
        test_cal_probs,
        model_label=format_model_name(str(champion_name)),
        output_path=figures_dir / "calibration_and_cost_curve.png",
        selected_threshold=cost_threshold,
    )
    shap_paths = generate_global_shap_plots(
        bundle["raw_pipeline"],
        X_test,
        test_cal_probs,
        output_dir=figures_dir,
        max_rows=2000,
        random_state=random_state,
    )

    # Save versioned joblib bundle and JSON metrics report
    bundle["test_metrics"] = test_cal_metrics
    bundle["test_cost_metrics"] = test_cost_at_val_threshold
    bundle["comparison"] = comparison_rows
    bundle_path = artifacts_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    metrics_payload = {
        "cohort": {
            "raw_rows": int(len(raw_df)),
            "raw_columns": int(len(raw_df.columns)),
            "dedup_eligible_patients": int(len(cleaned)),
            "readmission_30d_rate": float(cleaned["readmitted_30d"].mean()),
            "train_patients": int(len(train_df)),
            "val_patients": int(len(val_df)),
            "test_patients": int(len(test_df)),
            "train_val_patient_overlap": 0,
            "train_test_patient_overlap": 0,
            "val_test_patient_overlap": 0,
        },
        "leakage_ablation": ablation,
        "model_comparison_val": comparison_rows,
        "champion_model": champion_name,
        "thresholds": {
            "cost_optimal_val": cost_threshold,
            "f1_optimal_val": f1_threshold,
            "bayes_analytical": float(bundle["bayes_threshold"]),
        },
        "held_out_test": {
            "lace_baseline": lace_test_metrics,
            "champion_raw": test_raw_metrics,
            "champion_calibrated": test_cal_metrics,
            "champion_at_f1_threshold": test_f1_metrics,
            "cms_cost_at_val_threshold": test_cost_at_val_threshold,
        },
        "figures": {
            "pr_roc_curves": str(pr_roc_path),
            "calibration_and_cost_curve": str(cal_cost_path),
            **shap_paths,
        },
    }

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))
    logger.info("Saved model bundle to %s and metrics to %s", bundle_path, metrics_path)
    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_training()
    print(json.dumps(result["held_out_test"], indent=2))
