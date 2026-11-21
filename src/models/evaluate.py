"""Statistical evaluation metrics and publication-ready diagnostic plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.models.cost import (
    AVERAGE_READMISSION_COST,
    DEFAULT_INTERVENTION_COST,
    DEFAULT_INTERVENTION_EFFICACY,
    bayes_optimal_threshold,
    compute_expected_cost_metrics,
    evaluate_threshold_savings_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calculate PR-AUC, ROC-AUC, Brier score, log loss, and F1 at the given cutoff."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    preds = (yp >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "brier_score": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, yp)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
    }


def find_f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Return (threshold, f1) maximizing F1 on the supplied probability predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1s = 2.0 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lace_index": "LACE Index (Clinical)",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost_weighted": "XGBoost (Weighted)",
    "xgboost_smote": "XGBoost (SMOTE)",
}


def format_model_name(name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(name, name.replace("_", " ").title())


def plot_model_pr_roc_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save side-by-side Precision-Recall and ROC curves across candidate models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    prevalence = float(np.mean(y_true))
    palette = ["#64748b", "#0f766e", "#2563eb", "#7c3aed", "#d97706", "#dc2626"]

    for (name, probs), color in zip(model_probs.items(), palette, strict=False):
        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_auc = average_precision_score(y_true, probs)
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = roc_auc_score(y_true, probs)
        lw = 2.4 if name != "lace_index" else 1.8
        ls = "--" if name == "lace_index" else "-"
        label_name = format_model_name(name)

        axes[0].plot(rec, prec, color=color, linewidth=lw, linestyle=ls, label=f"{label_name} (AP={pr_auc:.3f})")
        axes[1].plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls, label=f"{label_name} (AUC={roc_auc:.3f})")

    axes[0].axhline(prevalence, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"Prevalence ({prevalence:.3f})")
    axes[0].set_title("Precision-Recall Curves (Validation Cohort)", fontweight="bold")
    axes[0].set_xlabel("Recall (Sensitivity)")
    axes[0].set_ylabel("Precision (PPV)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 0.55)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)

    axes[1].plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.2, label="Random (0.500)")
    axes[1].set_title("ROC Curves (Validation Cohort)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_calibration_and_cost_curve(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    model_label: str,
    output_path: Path,
    readmission_cost: float = AVERAGE_READMISSION_COST,
    intervention_cost: float = DEFAULT_INTERVENTION_COST,
    efficacy: float = DEFAULT_INTERVENTION_EFFICACY,
    selected_threshold: float | None = None,
) -> Path:
    """Save Platt calibration reliability diagram alongside CMS HRRP net-savings threshold curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    # Panel 1: Calibration curve
    raw_brier = brier_score_loss(y_true, raw_probs)
    cal_brier = brier_score_loss(y_true, calibrated_probs)
    prob_true_raw, prob_pred_raw = calibration_curve(y_true, raw_probs, n_bins=10, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, calibrated_probs, n_bins=10, strategy="quantile")

    axes[0].plot([0, 0.5], [0, 0.5], linestyle=":", color="#94a3b8", label="Perfect Calibration")
    axes[0].plot(
        prob_pred_raw,
        prob_true_raw,
        marker="o",
        color="#d97706",
        linewidth=1.8,
        label=f"Raw {model_label} (Brier={raw_brier:.4f})",
    )
    axes[0].plot(
        prob_pred_cal,
        prob_true_cal,
        marker="s",
        color="#0f766e",
        linewidth=2.3,
        label=f"Platt Calibrated (Brier={cal_brier:.4f})",
    )
    axes[0].set_title("Probability Calibration (Held-Out Test Set)", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted 30-Day Readmission Probability")
    axes[0].set_ylabel("Observed 30-Day Readmission Rate")
    axes[0].set_xlim(0.0, 0.45)
    axes[0].set_ylim(0.0, 0.45)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel 2: CMS HRRP expected net savings curve on the held-out test set
    curve_df, best = evaluate_threshold_savings_curve(
        y_true,
        calibrated_probs,
        readmission_cost=readmission_cost,
        intervention_cost=intervention_cost,
        efficacy=efficacy,
    )
    p_bayes = bayes_optimal_threshold(readmission_cost, intervention_cost, efficacy)
    bayes_metrics = compute_expected_cost_metrics(
        y_true,
        (calibrated_probs >= p_bayes).astype(int),
        readmission_cost=readmission_cost,
        intervention_cost=intervention_cost,
        efficacy=efficacy,
    )

    chosen_t = float(selected_threshold) if selected_threshold is not None else float(best["threshold"])
    chosen_metrics = compute_expected_cost_metrics(
        y_true,
        (calibrated_probs >= chosen_t).astype(int),
        readmission_cost=readmission_cost,
        intervention_cost=intervention_cost,
        efficacy=efficacy,
    )
    chosen_label = (
        f"Val-Tuned t={chosen_t:.3f} (${chosen_metrics['net_savings'] / 1e6:.2f}M)"
        if selected_threshold is not None
        else f"Optimal t={chosen_t:.3f} (${chosen_metrics['net_savings'] / 1e6:.2f}M)"
    )

    axes[1].plot(curve_df["threshold"], curve_df["net_savings"] / 1e6, color="#2563eb", linewidth=2.4, label="Held-Out Net Savings")
    axes[1].axhline(0.0, color="#94a3b8", linestyle="--", linewidth=1.1)
    axes[1].axvline(
        chosen_t,
        color="#0f766e",
        linestyle="-.",
        linewidth=1.8,
        label=chosen_label,
    )
    axes[1].scatter(
        [p_bayes],
        [bayes_metrics["net_savings"] / 1e6],
        color="#dc2626",
        zorder=5,
        s=55,
        label=f"Bayes p*={p_bayes:.3f} (${bayes_metrics['net_savings'] / 1e6:.2f}M)",
    )
    axes[1].set_title(
        f"CMS HRRP Net Savings Curve (\\${readmission_cost / 1000:.1f}k readmit · \\${intervention_cost:.0f} RED · r={efficacy:.0%})",
        fontweight="bold",
        fontsize=9.6,
    )
    axes[1].set_xlabel("Decision Threshold (Predicted 30-Day Readmission Risk)")
    axes[1].set_ylabel("Expected Net Hospital Savings ($ Millions)")
    axes[1].set_xlim(0.0, 0.50)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
