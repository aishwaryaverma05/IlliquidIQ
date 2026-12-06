"""Split conformal prediction for calibrated fixed-income valuation intervals.

Theoretical Foundation & Assumptions:
    Split conformal prediction wraps any pre-trained point estimator mu_hat
    trained on D_train and calibrates finite-sample prediction intervals using
    disjoint calibration observations D_cal = {(X_i, Y_i)}_{i=1}^{n_cal}.

    Let R_i = |Y_i - mu_hat(X_i)| be the absolute nonconformity residuals on D_cal.
    For nominal coverage (1 - alpha) in (0, 1), let:
        k = ceil((n_cal + 1) * (1 - alpha))
    and let q_hat = R_{(k)} be the k-th smallest calibration residual.
    For an unseen test instrument X_{new}, the symmetric conformal interval is:
        [mu_hat(X_{new}) - q_hat,  mu_hat(X_{new}) + q_hat]

    Guarantee & Limitations:
        1. Marginal Coverage Guarantee: If (D_cal, (X_{new}, Y_{new})) are
           exchangeable, then:
               P(Y_{new} in [mu_hat(X_{new}) - q_hat, mu_hat(X_{new}) + q_hat]) >= 1 - alpha
           (and <= 1 - alpha + 1 / (n_cal + 1) when residuals have no ties).
        2. No Conditional Coverage Guarantee: Unweighted split conformal
           prediction guarantees MARGINAL coverage averaged over the joint
           distribution, NOT conditional coverage P(Y in C(X) | X = x) >= 1 - alpha
           for every individual rating, maturity, or liquidity subgroup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.data_generator import validate_instruments_df
from src.valuation_model import ValuationModel


def validate_coverage_level(coverage: float) -> float:
    """Validate that a nominal coverage probability lies strictly in (0, 1)."""
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float, np.floating, np.integer)):
        raise ValueError(f"Coverage level must be a float in (0, 1), got {coverage!r}.")
    value = float(coverage)
    if not math.isfinite(value) or value <= 0.0 or value >= 1.0:
        raise ValueError(
            f"Coverage level must lie strictly inside (0.0, 1.0), got {coverage!r}."
        )
    return value


@dataclass(frozen=True)
class PredictionInterval:
    """Symmetric conformal prediction interval for a specific nominal coverage."""

    coverage: float
    quantile: float
    lower: np.ndarray
    upper: np.ndarray

    @property
    def width(self) -> np.ndarray:
        """Return interval width (upper - lower) per instrument."""
        return self.upper - self.lower


@dataclass(frozen=True)
class ConformalPredictionResult:
    """Container holding point valuations and multi-level prediction intervals."""

    point_predictions: np.ndarray
    intervals: Dict[float, PredictionInterval]


class SplitConformalCalibrator:
    """Finite-sample split conformal calibrator for regression point estimators."""

    def __init__(self, model: ValuationModel) -> None:
        if not model.is_fitted:
            raise RuntimeError(
                "SplitConformalCalibrator requires an already-fitted ValuationModel."
            )
        self.model = model
        self.residuals_: np.ndarray | None = None
        self.n_cal_: int = 0

    def calibrate(self, cal_df: pd.DataFrame) -> np.ndarray:
        """Compute and store absolute residuals on the disjoint calibration dataset.

        Note: The underlying regression model is NEVER refitted or modified here.
        """
        validated = validate_instruments_df(cal_df, require_target=True)
        y_cal = validated["fair_value"].to_numpy(dtype=float)
        y_pred = self.model.predict(validated)

        residuals = np.abs(y_cal - y_pred)
        if not np.all(np.isfinite(residuals)):
            raise RuntimeError("Non-finite calibration residuals encountered.")

        self.residuals_ = residuals
        self.n_cal_ = len(residuals)
        return residuals.copy()

    def compute_quantile(self, coverage: float) -> float:
        """Compute the exact finite-sample conformal order statistic quantile q_hat."""
        cov = validate_coverage_level(coverage)
        if self.residuals_ is None or self.n_cal_ == 0:
            raise RuntimeError(
                "Calibrator must be calibrated via calibrate() before computing quantiles."
            )

        n = self.n_cal_
        # Round to 12 decimal places before ceil to prevent binary float representation
        # overshoot (e.g., 10 * 0.3 == 3.0000000000000004) from inflating rank k by 1.
        k = math.ceil(round((n + 1) * cov, 12))
        if k > n:
            min_required = math.ceil(cov / (1.0 - cov))
            raise ValueError(
                f"Calibration set size ({n}) is too small for finite conformal "
                f"quantile at coverage={cov:.4f}. At least {min_required} calibration "
                f"samples are required."
            )
        if k < 1:
            k = 1

        sorted_residuals = np.sort(self.residuals_)
        return float(sorted_residuals[k - 1])

    def predict_intervals(
        self,
        X: pd.DataFrame,
        coverage_levels: Sequence[float] = (0.90, 0.95),
    ) -> ConformalPredictionResult:
        """Generate point estimates and conformal lower/upper bounds for unseen data."""
        if not coverage_levels:
            raise ValueError("coverage_levels must contain at least one coverage level.")

        validated_levels = [validate_coverage_level(level) for level in coverage_levels]
        point_preds = self.model.predict(X)

        intervals: Dict[float, PredictionInterval] = {}
        for level in validated_levels:
            q_hat = self.compute_quantile(level)
            lower = point_preds - q_hat
            upper = point_preds + q_hat
            intervals[level] = PredictionInterval(
                coverage=level,
                quantile=q_hat,
                lower=lower,
                upper=upper,
            )

        return ConformalPredictionResult(
            point_predictions=point_preds,
            intervals=intervals,
        )


def interpret_valuation_uncertainty(
    instruments_df: pd.DataFrame,
    prediction_result: ConformalPredictionResult,
    primary_coverage: float = 0.95,
) -> List[Dict[str, Any]]:
    """Produce human-readable financial risk and uncertainty interpretations per bond."""
    cov = validate_coverage_level(primary_coverage)
    if cov not in prediction_result.intervals:
        raise ValueError(
            f"Coverage {cov} not found in prediction_result.intervals "
            f"({list(prediction_result.intervals.keys())})."
        )

    validated = validate_instruments_df(instruments_df, require_target=False)
    interval = prediction_result.intervals[cov]
    preds = prediction_result.point_predictions

    interpretations: List[Dict[str, Any]] = []
    for idx in range(len(validated)):
        row = validated.iloc[idx]
        est = float(preds[idx])
        lo = float(interval.lower[idx])
        hi = float(interval.upper[idx])
        width = hi - lo
        rel_width_pct = (width / max(abs(est), 1e-6)) * 100.0
        par_width_pct = (width / float(row["face_value"])) * 100.0

        liq_disc = float(row["liquidity_discount"])
        vol = float(row["market_volatility"])
        rating = str(row["credit_rating"])

        if par_width_pct <= 8.5 and liq_disc < 0.03 and rating in ("AAA", "AA", "A"):
            tier = "LOW"
            rationale = (
                f"Tight interval relative to par ({par_width_pct:.1f}%) with high credit "
                f"quality ({rating}) and low liquidity haircut ({liq_disc * 100:.1f}%)."
            )
        elif par_width_pct <= 15.0 and liq_disc < 0.07 and rating in ("AAA", "AA", "A", "BBB"):
            tier = "MODERATE"
            rationale = (
                f"Moderate mark-to-model dispersion ({rel_width_pct:.1f}% of estimate); "
                f"{rating} credit with {liq_disc * 100:.1f}% illiquidity discount."
            )
        elif rel_width_pct < 20.0 and liq_disc < 0.11:
            tier = "ELEVATED"
            rationale = (
                f"Elevated valuation dispersion ({rel_width_pct:.1f}% of estimate) driven by "
                f"{rating} credit tier, {liq_disc * 100:.1f}% liquidity discount, and "
                f"{vol * 100:.1f}% market volatility."
            )
        else:
            tier = "HIGH"
            rationale = (
                f"High valuation uncertainty ({rel_width_pct:.1f}% relative interval width, "
                f"{rating} rating, {liq_disc * 100:.1f}% illiquidity discount); recommend "
                "independent dealer quotes or valuation reserve."
            )

        interpretations.append(
            {
                "instrument_index": idx,
                "credit_rating": rating,
                "face_value": float(row["face_value"]),
                "point_estimate": est,
                "lower_bound": lo,
                "upper_bound": hi,
                "interval_width": width,
                "relative_width_pct": rel_width_pct,
                "par_width_pct": par_width_pct,
                "uncertainty_tier": tier,
                "rationale": rationale,
            }
        )

    return interpretations
