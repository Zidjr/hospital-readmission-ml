"""FastAPI clinical 30-day readmission risk scoring service with local SHAP explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.data.preprocess import EXCLUDED_DISCHARGE_DISPOSITION_IDS
from src.features.clinical import engineer_clinical_features
from src.models.explain import build_shap_explainer, compute_local_shap_drivers

AGE_BRACKET = Literal[
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
MED_STATUS = Literal["No", "Steady", "Up", "Down"]


class EncounterInput(BaseModel):
    race: str | None = Field(default="Caucasian")
    gender: Literal["Female", "Male", "Unknown/Invalid"] = Field(default="Female")
    age: AGE_BRACKET = Field(default="[70-80)")
    admission_type_id: int = Field(..., ge=1, le=8)
    discharge_disposition_id: int = Field(..., ge=1, le=30)
    admission_source_id: int = Field(..., ge=1, le=26)

    @field_validator("discharge_disposition_id")
    @classmethod
    def _reject_expired_or_hospice(cls, value: int) -> int:
        if value in EXCLUDED_DISCHARGE_DISPOSITION_IDS:
            raise ValueError(
                f"discharge_disposition_id={value} corresponds to an expired or hospice discharge "
                "and is ineligible for 30-day readmission triage."
            )
        return value
    time_in_hospital: int = Field(..., ge=0, le=365)
    medical_specialty: str | None = Field(default="InternalMedicine")
    num_lab_procedures: int = Field(..., ge=0, le=500)
    num_procedures: int = Field(..., ge=0, le=50)
    num_medications: int = Field(..., ge=0, le=200)
    number_outpatient: int = Field(default=0, ge=0, le=100)
    number_emergency: int = Field(default=0, ge=0, le=100)
    number_inpatient: int = Field(default=0, ge=0, le=100)
    diag_1: str | None = Field(default="428")
    diag_2: str | None = Field(default=None)
    diag_3: str | None = Field(default=None)
    number_diagnoses: int = Field(..., ge=1, le=30)
    max_glu_serum: Literal["None", "Norm", ">200", ">300"] = Field(default="None")
    A1Cresult: Literal["None", "Norm", ">7", ">8"] = Field(default="None")
    insulin: MED_STATUS = Field(default="No")
    metformin: MED_STATUS = Field(default="No")
    change: Literal["Ch", "No"] = Field(default="No")
    diabetesMed: Literal["Yes", "No"] = Field(default="Yes")


class RiskDriver(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    champion_model: str
    readmission_probability: float
    decision_threshold: float
    risk_tier: Literal["Low", "Moderate", "High"]
    recommended_action: str
    lace_score: int
    charlson_index: int
    top_risk_drivers: list[RiskDriver]


def _classify_risk_tier(prob: float, cost_threshold: float) -> tuple[Literal["Low", "Moderate", "High"], str]:
    if prob >= cost_threshold:
        return (
            "High",
            "Enroll in Re-Engineered Discharge (RED): pharmacist med-reconciliation + 48h nurse call + 7-day PCP follow-up.",
        )
    if prob >= cost_threshold * 0.65:
        return (
            "Moderate",
            "Schedule 7-14 day outpatient follow-up and confirm discharge medication adherence.",
        )
    return ("Low", "Standard discharge instructions and routine primary care follow-up.")


def create_app(
    bundle: dict | None = None,
    bundle_path: Path = Path("artifacts/model_bundle.joblib"),
) -> FastAPI:
    """Build the FastAPI app from an injected test bundle or saved joblib artifact."""
    app = FastAPI(
        title="30-Day Diabetic Readmission Risk API",
        version="1.0.0",
        description="Calibrated 30-day hospital readmission probability, LACE/Charlson indices, and local SHAP risk drivers.",
    )

    app.state.bundle = bundle
    app.state.bundle_path = bundle_path
    app.state.bundle_loaded = bundle is not None
    app.state.explainer = (
        build_shap_explainer(bundle["raw_pipeline"])
        if bundle is not None
        else None
    )

    def _ensure_loaded() -> dict | None:
        if not app.state.bundle_loaded:
            app.state.bundle_loaded = True
            if app.state.bundle_path.exists():
                loaded = joblib.load(app.state.bundle_path)
                app.state.bundle = loaded
                app.state.explainer = build_shap_explainer(loaded["raw_pipeline"])
        return app.state.bundle

    @app.get("/health")
    def health() -> dict[str, object]:
        active = _ensure_loaded()
        return {
            "status": "ok",
            "model_loaded": active is not None,
            "champion_model": active["model_name"] if active is not None else None,
            "cost_threshold": active["cost_threshold"] if active is not None else None,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(encounter: EncounterInput) -> PredictionResponse:
        active = _ensure_loaded()
        if active is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact not loaded. Run `make train` to generate artifacts/model_bundle.joblib.",
            )

        raw_df = pd.DataFrame([encounter.model_dump()])
        featured = engineer_clinical_features(raw_df)
        feature_cols = active["feature_columns"]
        X_infer = featured[feature_cols]

        prob = float(active["calibrated_model"].predict_proba(X_infer)[0, 1])
        threshold = float(active["cost_threshold"])
        risk_tier, action = _classify_risk_tier(prob, threshold)
        drivers = compute_local_shap_drivers(
            active["raw_pipeline"],
            X_infer,
            top_k=5,
            explainer=app.state.explainer,
        )

        return PredictionResponse(
            champion_model=str(active["model_name"]),
            readmission_probability=round(prob, 4),
            decision_threshold=round(threshold, 4),
            risk_tier=risk_tier,
            recommended_action=action,
            lace_score=int(featured["lace_score"].iloc[0]),
            charlson_index=int(featured["charlson_index"].iloc[0]),
            top_risk_drivers=[RiskDriver(**d) for d in drivers],
        )

    return app


app = create_app()
