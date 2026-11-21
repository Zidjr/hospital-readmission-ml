"""Clinical Discharge Triage & CMS HRRP Cost Simulator (Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.features.clinical import engineer_clinical_features
from src.models.cost import (
    AVERAGE_READMISSION_COST,
    DEFAULT_INTERVENTION_COST,
    DEFAULT_INTERVENTION_EFFICACY,
    bayes_optimal_threshold,
)
from src.models.explain import build_shap_explainer, compute_local_shap_drivers

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
FIGURES_DIR = ROOT / "reports" / "figures"

st.set_page_config(
    page_title="Diabetic 30-Day Readmission Clinical Triage",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
      }
      .risk-banner {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 1rem;
        border-left: 5px solid;
      }
      .risk-high { background: #fef2f2; border-color: #dc2626; color: #7f1d1d; }
      .risk-mod  { background: #fffbeb; border-color: #d97706; color: #78350f; }
      .risk-low  { background: #f0fdf4; border-color: #16a34a; color: #14532d; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle() -> dict | None:
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)


@st.cache_resource
def load_explainer(_raw_pipeline):
    return build_shap_explainer(_raw_pipeline)


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())


bundle = load_bundle()
metrics = load_metrics()

st.title("30-Day Diabetic Readmission Risk & Discharge Triage")
st.caption(
    "UCI 130-US Hospitals (1999 to 2008) · Patient-Deduplicated Cohort · Fixed ICD-9/Charlson/LACE Clinical Baseline · CMS HRRP Cost Optimization"
)

if bundle is None or metrics is None:
    st.error("Model artifacts not found. Run `make data && make train` first.")
    st.stop()

with st.sidebar:
    st.header("CMS HRRP Cost Parameters")
    readmit_cost = st.number_input(
        "Avg. 30-Day Readmission Cost ($)",
        min_value=5000,
        max_value=40000,
        value=int(AVERAGE_READMISSION_COST),
        step=500,
    )
    int_cost = st.slider(
        "Transitional Care (RED) Cost ($)",
        min_value=100,
        max_value=2000,
        value=int(DEFAULT_INTERVENTION_COST),
        step=50,
    )
    efficacy_pct = st.slider(
        "Intervention Efficacy (Readmissions Prevented)",
        min_value=10,
        max_value=60,
        value=int(round(DEFAULT_INTERVENTION_EFFICACY * 100)),
        step=5,
        format="%d%%",
    )
    efficacy = efficacy_pct / 100.0
    p_star = bayes_optimal_threshold(readmit_cost, int_cost, efficacy)
    val_t = float(bundle["cost_threshold"])
    st.metric("Live Bayes Threshold (p*)", f"{p_star:.1%}", delta=f"API val-tuned: {val_t:.1%}", delta_color="off")
    st.caption(
        f"Interactive simulator applies Bayes p* = ${int_cost} / ({efficacy_pct}% × ${readmit_cost:,}); FastAPI /predict uses validation-tuned t={val_t:.1%}."
    )

tab_triage, tab_bench = st.tabs(["Clinical Discharge Triage", "Cohort Audit & Model Benchmarks"])

with tab_triage:
    col_form, col_result = st.columns([1.05, 1.25], gap="large")

    with col_form:
        st.subheader("Patient Encounter Profile")
        c1, c2 = st.columns(2)
        age = c1.selectbox(
            "Age Bracket",
            ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"],
            index=7,
        )
        gender = c2.selectbox("Gender", ["Female", "Male"], index=0)
        race = c1.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"], index=0)
        specialty = c2.selectbox(
            "Medical Specialty",
            ["InternalMedicine", "Cardiology", "Emergency/Trauma", "Family/GeneralPractice", "Surgery-General", "Missing"],
            index=0,
        )

        c3, c4, c5 = st.columns(3)
        los = c3.number_input("LOS (days)", min_value=1, max_value=30, value=6)
        adm_type = c4.selectbox("Admission Type", [(1, "Emergency"), (2, "Urgent"), (3, "Elective")], format_func=lambda x: x[1])[0]
        disch_id = c5.selectbox(
            "Discharge To",
            [(1, "Home"), (3, "SNF / Nursing"), (6, "Home Health"), (22, "Rehab Facility")],
            index=1,
            format_func=lambda x: x[1],
        )[0]

        c6, c7, c8 = st.columns(3)
        n_inpat = c6.number_input("Prior Inpatient", min_value=0, max_value=20, value=2)
        n_emerg = c7.number_input("Prior ER Visits", min_value=0, max_value=20, value=2)
        n_outpat = c8.number_input("Prior Outpatient", min_value=0, max_value=20, value=1)

        c9, c10, c11 = st.columns(3)
        diag_1 = c9.text_input("Primary ICD-9", value="428")
        diag_2 = c10.text_input("Secondary ICD-9", value="250.40")
        diag_3 = c11.text_input("Tertiary ICD-9", value="585")

        c12, c13, c14 = st.columns(3)
        num_meds = c12.number_input("Medications", min_value=1, max_value=80, value=19)
        num_labs = c13.number_input("Lab Procedures", min_value=0, max_value=150, value=54)
        num_procs = c14.number_input("Procedures", min_value=0, max_value=10, value=1)

        c15, c16, c17 = st.columns(3)
        num_diags = c15.number_input("Total Diagnoses", min_value=1, max_value=16, value=9)
        a1c = c16.selectbox("HbA1c Result", ["None", "Norm", ">7", ">8"], index=3)
        max_glu = c17.selectbox("Max Glucose", ["None", "Norm", ">200", ">300"], index=0)

        c18, c19, c20 = st.columns(3)
        insulin = c18.selectbox("Insulin", ["No", "Steady", "Up", "Down"], index=2)
        metformin = c19.selectbox("Metformin", ["No", "Steady", "Up", "Down"], index=1)
        med_change = c20.selectbox("Med Changed", ["Ch", "No"], index=0)

    diabetes_med = "Yes" if (insulin != "No" or metformin != "No" or med_change == "Ch") else "No"

    encounter_df = pd.DataFrame(
        [
            {
                "race": race,
                "gender": gender,
                "age": age,
                "admission_type_id": adm_type,
                "discharge_disposition_id": disch_id,
                "admission_source_id": 7 if adm_type == 1 else 1,
                "time_in_hospital": los,
                "medical_specialty": None if specialty == "Missing" else specialty,
                "num_lab_procedures": num_labs,
                "num_procedures": num_procs,
                "num_medications": num_meds,
                "number_outpatient": n_outpat,
                "number_emergency": n_emerg,
                "number_inpatient": n_inpat,
                "diag_1": diag_1.strip() or None,
                "diag_2": diag_2.strip() or None,
                "diag_3": diag_3.strip() or None,
                "number_diagnoses": num_diags,
                "max_glu_serum": max_glu,
                "A1Cresult": a1c,
                "insulin": insulin,
                "metformin": metformin,
                "change": med_change,
                "diabetesMed": diabetes_med,
            }
        ]
    )

    featured = engineer_clinical_features(encounter_df)
    X_row = featured[bundle["feature_columns"]]
    prob = float(bundle["calibrated_model"].predict_proba(X_row)[0, 1])
    lace = int(featured["lace_score"].iloc[0])
    charlson = int(featured["charlson_index"].iloc[0])
    expected_benefit = prob * efficacy * readmit_cost - int_cost

    with col_result:
        st.subheader("Risk Assessment & Intervention Decision")
        if prob >= p_star:
            tier, cls, msg = (
                "HIGH RISK: INTERVENE",
                "risk-high",
                "Enroll patient in Re-Engineered Discharge (RED): pharmacist med reconciliation, 48h nurse outreach, 7-day PCP visit.",
            )
        elif prob >= p_star * 0.65:
            tier, cls, msg = (
                "MODERATE RISK: MONITOR",
                "risk-mod",
                "Schedule 7 to 14 day outpatient follow-up and verify insulin / diabetes medication adherence.",
            )
        else:
            tier, cls, msg = (
                "LOW RISK: STANDARD DISCHARGE",
                "risk-low",
                "Proceed with standard discharge protocol and routine primary care follow-up.",
            )

        st.markdown(f'<div class="risk-banner {cls}"><strong>{tier}</strong><br/>{msg}</div>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("30-Day Readmission Risk", f"{prob:.1%}", delta=f"{(prob - p_star):+.1%} vs p*")
        m2.metric("Expected Net Value (RED)", f"${expected_benefit:+,.0f}")
        m3, m4 = st.columns(2)
        m3.metric("Clinical LACE Index", f"{lace} / 19")
        m4.metric("Charlson Comorbidity Index", f"{charlson}")

        drivers = compute_local_shap_drivers(
            bundle["raw_pipeline"],
            X_row,
            top_k=8,
            explainer=load_explainer(bundle["raw_pipeline"]),
        )
        st.markdown("#### Local SHAP Risk Drivers (Top 8)")
        drv_df = pd.DataFrame(drivers).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=140)
        colors = ["#dc2626" if v >= 0 else "#0f766e" for v in drv_df["shap_value"]]
        ax.barh(drv_df["feature"], drv_df["shap_value"], color=colors)
        ax.axvline(0.0, color="#64748b", linewidth=1.0)
        ax.set_xlabel("SHAP Contribution to Log-Odds (Red = Increases Risk, Teal = Decreases Risk)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with tab_bench:
    cohort = metrics["cohort"]
    ablation = metrics["leakage_ablation"]
    held = metrics["held_out_test"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Deduplicated Cohort", f"{cohort['dedup_eligible_patients']:,}", delta=f"from {cohort['raw_rows']:,} encounters")
    k2.metric("30-Day Prevalence", f"{cohort['readmission_30d_rate']:.2%}")
    k3.metric("Test PR-AUC (Champion)", f"{held['champion_calibrated']['pr_auc']:.3f}", delta=f"LACE: {held['lace_baseline']['pr_auc']:.3f}")
    k4.metric(
        "Held-Out Net Savings",
        f"${held['cms_cost_at_val_threshold']['net_savings']:,.0f}",
        delta=f"${held['cms_cost_at_val_threshold']['savings_per_patient']:.0f} / patient",
    )

    st.subheader("Validation Model Comparison (5-Fold Stratified CV + Validation)")
    display_names = {
        "lightgbm": "LightGBM (Weighted)",
        "xgboost_weighted": "XGBoost (Weighted)",
        "xgboost_smote": "XGBoost + SMOTE (In-Fold)",
        "random_forest": "Random Forest",
        "logistic_regression": "Logistic Regression",
        "lace_index": "LACE Index (Clinical Baseline)",
    }
    comp_df = pd.DataFrame(
        [
            {
                "Model": display_names.get(r["model"], r["model"]),
                "5-Fold CV PR-AUC": f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}",
                "5-Fold CV ROC-AUC": f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}",
                "Val PR-AUC": round(r["val_pr_auc"], 4),
                "Val ROC-AUC": round(r["val_roc_auc"], 4),
                "Val Brier": round(r["val_brier_score"], 4),
            }
            for r in metrics["model_comparison_val"]
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.info(
        f"**Patient Leakage Ablation:** On identical all-encounter rows (`n={ablation['naive_rows']:,}`), naive row-level splitting leaked "
        f"**{ablation['overlapping_patients_in_naive_split']:,}** patients across train/test "
        f"(ROC-AUC `{ablation['naive_row_split_roc_auc']:.4f}` vs `GroupShuffleSplit` `{ablation['group_split_same_rows_roc_auc']:.4f}`, "
        f"pure overlap delta `{ablation['pure_patient_leakage_auc_delta']:+.4f}`). Deduplicating to earliest encounter (`n={ablation['dedup_rows']:,}`) "
        f"enforces **0 overlapping patients** (`{ablation['patient_dedup_roc_auc']:.4f}` ROC-AUC)."
    )

    p1, p2 = st.columns(2)
    if (FIGURES_DIR / "pr_roc_curves.png").exists():
        p1.image(str(FIGURES_DIR / "pr_roc_curves.png"), caption="Validation PR & ROC Comparison")
    if (FIGURES_DIR / "calibration_and_cost_curve.png").exists():
        p2.image(str(FIGURES_DIR / "calibration_and_cost_curve.png"), caption="Platt Calibration & CMS Net-Savings Curve")
    if (FIGURES_DIR / "shap_beeswarm.png").exists():
        st.image(str(FIGURES_DIR / "shap_beeswarm.png"), caption="Global SHAP Beeswarm (Held-Out Test Cohort)")
