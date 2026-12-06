"""Regression accuracy and conformal uncertainty calibration evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data_generator import CREDIT_RATINGS
from src.uncertainty import ConformalPredictionResult, validate_coverage_level


@dataclass(frozen=True)
class RegressionMetrics:
    """Point-prediction regression performance metrics."""

    mae: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class CalibrationMetrics:
    """Conformal prediction interval calibration and sharpness metrics."""

    nominal_coverage: float
    empirical_coverage: float
    calibration_error: float
    abs_calibration_error: float
    conformal_quantile: float
    average_width: float
    relative_width_pct: float


def evaluate_regression(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> RegressionMetrics:
    """Compute MAE, RMSE, and R^2 for regression point predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot evaluate regression metrics on empty arrays.")

    return RegressionMetrics(
        mae=float(mean_absolute_error(yt, yp)),
        rmse=float(root_mean_squared_error(yt, yp)),
        r2=float(r2_score(yt, yp)),
    )


def evaluate_conformal_calibration(
    y_true: np.ndarray | pd.Series,
    prediction_result: ConformalPredictionResult,
) -> Dict[float, CalibrationMetrics]:
    """Compute empirical coverage, interval width, and calibration error per level."""
    yt = np.asarray(y_true, dtype=float)
    if yt.shape != prediction_result.point_predictions.shape:
        raise ValueError("y_true length does not match prediction_result.")

    metrics_by_level: Dict[float, CalibrationMetrics] = {}
    for level, interval in sorted(prediction_result.intervals.items()):
        covered = (yt >= interval.lower) & (yt <= interval.upper)
        empirical = float(np.mean(covered))
        cal_error = empirical - interval.coverage
        avg_width = float(np.mean(interval.width))
        rel_width_pct = float(
            np.mean(interval.width / np.maximum(np.abs(yt), 1e-6)) * 100.0
        )

        metrics_by_level[level] = CalibrationMetrics(
            nominal_coverage=interval.coverage,
            empirical_coverage=empirical,
            calibration_error=cal_error,
            abs_calibration_error=abs(cal_error),
            conformal_quantile=interval.quantile,
            average_width=avg_width,
            relative_width_pct=rel_width_pct,
        )

    return metrics_by_level


def evaluate_subgroup_coverage(
    test_df: pd.DataFrame,
    prediction_result: ConformalPredictionResult,
    coverage: float = 0.95,
) -> pd.DataFrame:
    """Evaluate empirical coverage broken down by credit rating subgroup.

    This diagnostic illustrates that split conformal prediction guarantees
    marginal coverage across the distribution, while conditional coverage
    across individual risk ratings can vary under heteroscedastic noise.
    """
    cov = validate_coverage_level(coverage)
    if cov not in prediction_result.intervals:
        raise ValueError(f"Coverage {cov} missing from prediction_result.intervals.")

    yt = test_df["fair_value"].to_numpy(dtype=float)
    interval = prediction_result.intervals[cov]
    covered = (yt >= interval.lower) & (yt <= interval.upper)
    abs_err = np.abs(yt - prediction_result.point_predictions)

    rows = []
    for rating in CREDIT_RATINGS:
        mask = (test_df["credit_rating"] == rating).to_numpy()
        count = int(np.sum(mask))
        if count == 0:
            continue
        rows.append(
            {
                "credit_rating": rating,
                "count": count,
                "empirical_coverage": float(np.mean(covered[mask])),
                "mae": float(np.mean(abs_err[mask])),
            }
        )

    return pd.DataFrame(rows)
