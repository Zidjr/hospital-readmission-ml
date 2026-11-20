"""CMS HRRP 30-day readmission expected-cost model and threshold optimization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# Average US Medicare 30-day diabetic readmission cost (AHRQ/CMS HRRP benchmark, USD).
AVERAGE_READMISSION_COST: float = 15556.0
DEFAULT_INTERVENTION_COST: float = 400.0
DEFAULT_INTERVENTION_EFFICACY: float = 0.30


def _validate_cost_params(
    readmission_cost: float,
    intervention_cost: float,
    efficacy: float,
) -> None:
    if readmission_cost <= 0:
        raise ValueError("readmission_cost must be positive.")
    if intervention_cost < 0:
        raise ValueError("intervention_cost must be non-negative.")
    if not (0.0 < efficacy <= 1.0):
        raise ValueError("efficacy must be in (0, 1].")


def bayes_optimal_threshold(
    readmission_cost: float = AVERAGE_READMISSION_COST,
    intervention_cost: float = DEFAULT_INTERVENTION_COST,
    efficacy: float = DEFAULT_INTERVENTION_EFFICACY,
) -> float:
    """Analytical Bayes-optimal cutoff p* = C_int / (r * C_readmit) for calibrated probabilities."""
    _validate_cost_params(readmission_cost, intervention_cost, efficacy)
    return float(np.clip(intervention_cost / (efficacy * readmission_cost), 0.0, 1.0))


def compute_expected_cost_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    readmission_cost: float = AVERAGE_READMISSION_COST,
    intervention_cost: float = DEFAULT_INTERVENTION_COST,
    efficacy: float = DEFAULT_INTERVENTION_EFFICACY,
) -> dict[str, float | int]:
    """Calculate confusion counts, total expected hospital cost, and net savings vs. no intervention."""
    _validate_cost_params(readmission_cost, intervention_cost, efficacy)

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with identical shapes.")

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    n = int(yt.size)

    baseline_cost = float((tp + fn) * readmission_cost)
    total_cost = float(
        fp * intervention_cost
        + fn * readmission_cost
        + tp * (intervention_cost + (1.0 - efficacy) * readmission_cost)
    )
    net_savings = baseline_cost - total_cost

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_patients": n,
        "intervention_rate": float((tp + fp) / n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "baseline_cost": baseline_cost,
        "total_cost": total_cost,
        "net_savings": net_savings,
        "savings_per_patient": float(net_savings / n),
    }


def evaluate_threshold_savings_curve(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    readmission_cost: float = AVERAGE_READMISSION_COST,
    intervention_cost: float = DEFAULT_INTERVENTION_COST,
    efficacy: float = DEFAULT_INTERVENTION_EFFICACY,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Sweep decision thresholds and return (curve_df, optimal_row_dict) maximizing net savings."""
    _validate_cost_params(readmission_cost, intervention_cost, efficacy)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays with identical shapes.")

    if thresholds is None:
        grid = np.unique(
            np.concatenate(
                [
                    np.linspace(0.01, 0.95, 95),
                    np.array([bayes_optimal_threshold(readmission_cost, intervention_cost, efficacy)]),
                ]
            )
        )
    else:
        grid = np.asarray(thresholds, dtype=float)

    rows = []
    for t in grid:
        preds = (yp >= t).astype(int)
        metrics = compute_expected_cost_metrics(
            yt,
            preds,
            readmission_cost=readmission_cost,
            intervention_cost=intervention_cost,
            efficacy=efficacy,
        )
        metrics["threshold"] = float(t)
        rows.append(metrics)

    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["net_savings"].idxmax())
    best = curve_df.iloc[best_idx].to_dict()
    return curve_df, best
