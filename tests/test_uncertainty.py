"""Tests for split conformal prediction mathematics and calibration metrics."""

import numpy as np
import pytest

from src.data_generator import (
    FEATURE_COLUMNS,
    generate_synthetic_bond_data,
    split_dataset,
)
from src.evaluation import evaluate_conformal_calibration, evaluate_subgroup_coverage
from src.uncertainty import SplitConformalCalibrator, validate_coverage_level
from src.valuation_model import ValuationModel


def test_conformal_quantile_exact_order_statistic() -> None:
    df = generate_synthetic_bond_data(n_samples=120, seed=10)
    train_df, cal_df, _ = split_dataset(df, seed=10)
    model = ValuationModel(seed=10).fit(train_df[list(FEATURE_COLUMNS)], train_df["fair_value"])

    calibrator = SplitConformalCalibrator(model)
    calibrator.calibrate(cal_df)

    # Manually inject 19 known residuals [1.0, 2.0, ..., 19.0] to verify exact order statistic.
    calibrator.residuals_ = np.arange(1.0, 20.0)
    calibrator.n_cal_ = 19

    # For n=19, coverage=0.95: ceil((19+1)*0.95) = ceil(19.0) = 19 -> 19th smallest = 19.0
    assert calibrator.compute_quantile(0.95) == pytest.approx(19.0)
    # For n=19, coverage=0.90: ceil((19+1)*0.90) = ceil(18.0) = 18 -> 18th smallest = 18.0
    assert calibrator.compute_quantile(0.90) == pytest.approx(18.0)

    # Check binary float edge case: n=9, coverage=0.90 -> (9+1)*0.90 = 9.0 -> 9th smallest.
    calibrator.residuals_ = np.arange(1.0, 10.0)
    calibrator.n_cal_ = 9
    assert calibrator.compute_quantile(0.90) == pytest.approx(9.0)


@pytest.mark.parametrize("bad_cov", [0.0, 1.0, -0.5, 1.05, np.nan, np.inf, True, False, "0.95"])
def test_invalid_coverage_levels_rejected(bad_cov) -> None:
    with pytest.raises(ValueError):
        validate_coverage_level(bad_cov)


def test_small_calibration_set_rejects_high_coverage() -> None:
    df = generate_synthetic_bond_data(n_samples=60, seed=21)
    train_df, cal_df, _ = split_dataset(df, seed=21)
    model = ValuationModel(seed=21).fit(train_df[list(FEATURE_COLUMNS)], train_df["fair_value"])
    calibrator = SplitConformalCalibrator(model)
    calibrator.calibrate(cal_df.iloc[:10])  # n_cal = 10 < 19 required for 95%

    with pytest.raises(ValueError, match="too small"):
        calibrator.compute_quantile(0.95)


def test_empirical_coverage_close_to_nominal() -> None:
    df = generate_synthetic_bond_data(n_samples=2000, seed=42)
    train_df, cal_df, test_df = split_dataset(df, seed=42)
    model = ValuationModel(seed=42).fit(train_df[list(FEATURE_COLUMNS)], train_df["fair_value"])

    calibrator = SplitConformalCalibrator(model)
    calibrator.calibrate(cal_df)
    result = calibrator.predict_intervals(
        test_df[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95)
    )

    cal_metrics = evaluate_conformal_calibration(test_df["fair_value"], result)
    assert abs(cal_metrics[0.90].calibration_error) < 0.05
    assert abs(cal_metrics[0.95].calibration_error) < 0.05
    assert cal_metrics[0.95].average_width >= cal_metrics[0.90].average_width

    subgroup = evaluate_subgroup_coverage(test_df, result, coverage=0.95)
    assert not subgroup.empty
    assert set(subgroup.columns) == {"credit_rating", "count", "empirical_coverage", "mae"}
