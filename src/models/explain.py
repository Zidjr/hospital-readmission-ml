"""SHAP global and per-patient clinical risk explainability utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse


def _clean_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefixes ('num__', 'cat__') for clinician-friendly display."""
    for prefix in ("num__", "cat__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def _extract_positive_class_shap(
    shap_values: np.ndarray | list[np.ndarray],
    expected_value: float | np.ndarray | list[float],
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across binary TreeExplainer / LinearExplainer shapes."""
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[-1], dtype=float)
    else:
        vals = np.asarray(shap_values, dtype=float)
        if vals.ndim == 3:
            vals = vals[:, :, -1]

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base = float(ev_arr[-1])
    else:
        base = float(expected_value)
    return vals, base


def _transform_for_shap(raw_pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str], object]:
    prep = raw_pipeline.named_steps["prep"]
    clf = raw_pipeline.named_steps["clf"]
    Xt = prep.transform(X)
    if sparse.issparse(Xt):
        Xt = Xt.toarray()
    Xt_arr = np.asarray(Xt, dtype=float)
    names = [_clean_feature_name(n) for n in prep.get_feature_names_out()]
    return Xt_arr, names, clf


def build_shap_explainer(raw_pipeline):
    """Build a reusable TreeExplainer once per loaded tree pipeline."""
    clf = raw_pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return None
    return shap.TreeExplainer(clf)


def compute_local_shap_drivers(
    raw_pipeline,
    X_row: pd.DataFrame,
    top_k: int = 5,
    explainer=None,
) -> list[dict[str, float | str]]:
    """Return top-k local SHAP drivers explaining a single patient encounter prediction."""
    Xt_arr, feature_names, clf = _transform_for_shap(raw_pipeline, X_row.iloc[[0]])

    if hasattr(clf, "coef_"):
        coefs = np.asarray(clf.coef_, dtype=float).ravel()
        vals = Xt_arr[0] * coefs
    else:
        active_explainer = explainer if explainer is not None else shap.TreeExplainer(clf)
        raw_sv = active_explainer.shap_values(Xt_arr)
        sv_2d, _ = _extract_positive_class_shap(raw_sv, active_explainer.expected_value)
        vals = sv_2d[0]

    order = np.argsort(np.abs(vals))[::-1][:top_k]
    drivers: list[dict[str, float | str]] = []
    for idx in order:
        val = float(vals[int(idx)])
        drivers.append(
            {
                "feature": feature_names[int(idx)],
                "shap_value": round(val, 6),
                "direction": "increases_risk" if val >= 0.0 else "decreases_risk",
            }
        )
    return drivers


def generate_global_shap_plots(
    raw_pipeline,
    X_sample: pd.DataFrame,
    y_prob_sample: np.ndarray,
    output_dir: Path,
    max_rows: int = 2000,
    random_state: int = 42,
) -> dict[str, str]:
    """Export global SHAP beeswarm, bar importance, and high-risk patient waterfall PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(X_sample) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_sample), size=max_rows, replace=False)
        X_use = X_sample.iloc[idx].reset_index(drop=True)
        probs_use = np.asarray(y_prob_sample)[idx]
    else:
        X_use = X_sample.reset_index(drop=True)
        probs_use = np.asarray(y_prob_sample)

    Xt_arr, feature_names, clf = _transform_for_shap(raw_pipeline, X_use)
    explainer = shap.TreeExplainer(clf)
    raw_sv = explainer.shap_values(Xt_arr)
    sv_2d, base_val = _extract_positive_class_shap(raw_sv, explainer.expected_value)

    explanation = shap.Explanation(
        values=sv_2d,
        base_values=np.full(len(Xt_arr), base_val),
        data=Xt_arr,
        feature_names=feature_names,
    )

    # 1. Global SHAP beeswarm
    beeswarm_path = output_dir / "shap_beeswarm.png"
    plt.figure(figsize=(10.5, 6.2), dpi=160)
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("Global Clinical Risk Drivers (SHAP Beeswarm, Held-Out Test Cohort)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(beeswarm_path, bbox_inches="tight", facecolor="white")
    plt.close()

    # 2. Mean |SHAP| bar chart
    bar_path = output_dir / "shap_importance.png"
    mean_abs = np.abs(sv_2d).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=160)
    ax.barh([feature_names[i] for i in top_idx], mean_abs[top_idx], color="#0f766e")
    ax.set_xlabel("Mean |SHAP value| (Impact on Log-Odds of 30-Day Readmission)")
    ax.set_title("Top 15 Predictors of 30-Day Diabetic Readmission", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(bar_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Single high-risk patient waterfall explanation
    high_risk_idx = int(np.argmax(probs_use))
    waterfall_path = output_dir / "shap_waterfall_high_risk.png"
    plt.figure(figsize=(10.0, 5.8), dpi=160)
    shap.plots.waterfall(explanation[high_risk_idx], max_display=12, show=False)
    plt.title(
        f"Local Patient Explanation (Calibrated p={probs_use[high_risk_idx]:.1%}; SHAP on Pre-Calibration Log-Odds)",
        fontweight="bold",
        fontsize=10.0,
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(waterfall_path, bbox_inches="tight", facecolor="white")
    plt.close()

    return {
        "beeswarm": str(beeswarm_path),
        "importance": str(bar_path),
        "waterfall": str(waterfall_path),
    }
