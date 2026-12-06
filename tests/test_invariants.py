"""System invariant, leakage-isolation, batching, and edge-case tests."""

import numpy as np
import pandas as pd
import pytest

from src.data_generator import (
    FEATURE_COLUMNS,
    generate_synthetic_bond_data,
    split_dataset,
)
from src.uncertainty import SplitConformalCalibrator, interpret_valuation_uncertainty
from src.valuation_model import ValuationModel


@pytest.fixture(scope="module")
def fitted_system():
    df = generate_synthetic_bond_data(n_samples=800, seed=77)
    train_df, cal_df, test_df = split_dataset(df, seed=77)
    model = ValuationModel(seed=77).fit(
        train_df[list(FEATURE_COLUMNS)], train_df["fair_value"]
    )
    calibrator = SplitConformalCalibrator(model)
    calibrator.calibrate(cal_df)
    return train_df, cal_df, test_df, model, calibrator


def test_reproducibility_identical_inputs_and_seed() -> None:
    df_a = generate_synthetic_bond_data(n_samples=400, seed=101)
    tr_a, cal_a, te_a = split_dataset(df_a, seed=101)
    m_a = ValuationModel(seed=101).fit(tr_a[list(FEATURE_COLUMNS)], tr_a["fair_value"])
    c_a = SplitConformalCalibrator(m_a)
    c_a.calibrate(cal_a)
    res_a = c_a.predict_intervals(te_a[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95))

    df_b = generate_synthetic_bond_data(n_samples=400, seed=101)
    tr_b, cal_b, te_b = split_dataset(df_b, seed=101)
    m_b = ValuationModel(seed=101).fit(tr_b[list(FEATURE_COLUMNS)], tr_b["fair_value"])
    c_b = SplitConformalCalibrator(m_b)
    c_b.calibrate(cal_b)
    res_b = c_b.predict_intervals(te_b[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95))

    np.testing.assert_allclose(res_a.point_predictions, res_b.point_predictions)
    for cov in (0.90, 0.95):
        np.testing.assert_allclose(res_a.intervals[cov].lower, res_b.intervals[cov].lower)
        np.testing.assert_allclose(res_a.intervals[cov].upper, res_b.intervals[cov].upper)


def test_interval_ordering_containment_and_finiteness(fitted_system) -> None:
    _, _, test_df, _, calibrator = fitted_system
    res = calibrator.predict_intervals(
        test_df[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95)
    )

    preds = res.point_predictions
    assert np.all(np.isfinite(preds))

    i90 = res.intervals[0.90]
    i95 = res.intervals[0.95]

    for interval in (i90, i95):
        assert np.all(np.isfinite(interval.lower))
        assert np.all(np.isfinite(interval.upper))
        assert np.all(interval.lower <= interval.upper)
        assert np.all(interval.lower <= preds)
        assert np.all(preds <= interval.upper)

    # Monotonicity across coverage levels: 95% interval encloses 90% interval.
    assert np.all(i95.lower <= i90.lower)
    assert np.all(i95.upper >= i90.upper)


def test_calibration_data_never_modifies_underlying_model() -> None:
    df = generate_synthetic_bond_data(n_samples=400, seed=55)
    train_df, cal_df, test_df = split_dataset(df, seed=55)
    model = ValuationModel(seed=55).fit(
        train_df[list(FEATURE_COLUMNS)], train_df["fair_value"]
    )

    X_test = test_df[list(FEATURE_COLUMNS)]
    preds_before = model.predict(X_test)
    assert model.n_train_samples == len(train_df)

    # Calibrate on heavily perturbed calibration targets; underlying model must stay unchanged.
    corrupted_cal = cal_df.copy()
    corrupted_cal["fair_value"] = corrupted_cal["fair_value"] * 5.0
    calibrator = SplitConformalCalibrator(model)
    calibrator.calibrate(corrupted_cal)

    preds_after = model.predict(X_test)
    np.testing.assert_array_equal(preds_before, preds_after)
    assert model.n_train_samples == len(train_df)


def test_test_data_not_used_in_fitting_or_calibration(fitted_system) -> None:
    _, _, test_df, model, calibrator = fitted_system
    X_test = test_df[list(FEATURE_COLUMNS)]

    q90_before = calibrator.compute_quantile(0.90)
    q95_before = calibrator.compute_quantile(0.95)
    preds_before = model.predict(X_test)

    # Mutate test targets wildly; predictions and calibrated quantiles must be unaffected.
    mutated_test = test_df.copy()
    mutated_test["fair_value"] = 999999.0
    res_after = calibrator.predict_intervals(
        mutated_test[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95)
    )

    np.testing.assert_array_equal(preds_before, res_after.point_predictions)
    assert res_after.intervals[0.90].quantile == q90_before
    assert res_after.intervals[0.95].quantile == q95_before


def test_batch_and_single_instrument_equivalence(fitted_system) -> None:
    _, _, test_df, _, calibrator = fitted_system
    batch = test_df[list(FEATURE_COLUMNS)].iloc[:12]
    batch_res = calibrator.predict_intervals(batch, coverage_levels=(0.90, 0.95))

    assert len(batch_res.point_predictions) == 12
    for i in range(3):
        single_res = calibrator.predict_intervals(
            batch.iloc[[i]], coverage_levels=(0.90, 0.95)
        )
        assert single_res.point_predictions[0] == pytest.approx(
            batch_res.point_predictions[i]
        )
        assert single_res.intervals[0.95].lower[0] == pytest.approx(
            batch_res.intervals[0.95].lower[i]
        )
        assert single_res.intervals[0.95].upper[0] == pytest.approx(
            batch_res.intervals[0.95].upper[i]
        )


def test_financial_edge_cases_do_not_crash(fitted_system) -> None:
    _, _, _, _, calibrator = fitted_system
    edge_df = pd.DataFrame(
        [
            {
                # Zero-coupon, zero-volatility, near-zero rate, short maturity.
                "face_value": 1000.0,
                "coupon_rate": 0.0,
                "years_to_maturity": 0.05,
                "benchmark_rate": 0.0,
                "credit_spread": 0.0,
                "credit_rating": " aaa ",  # whitespace + lowercase normalization
                "liquidity_discount": 0.0,
                "recovery_rate": 1.0,
                "market_volatility": 0.0,
            },
            {
                # Slightly negative benchmark rate, ultra-long 50y maturity, distressed rating.
                "face_value": 5000.0,
                "coupon_rate": 0.14,
                "years_to_maturity": 50.0,
                "benchmark_rate": -0.01,
                "credit_spread": 0.20,
                "credit_rating": "CCC",
                "liquidity_discount": 0.25,
                "recovery_rate": 0.0,
                "market_volatility": 0.60,
            },
        ]
    )

    res = calibrator.predict_intervals(edge_df, coverage_levels=(0.90, 0.95))
    assert len(res.point_predictions) == 2
    assert np.all(np.isfinite(res.point_predictions))
    assert np.all(res.intervals[0.95].lower <= res.point_predictions)
    assert np.all(res.point_predictions <= res.intervals[0.95].upper)

    interpretations = interpret_valuation_uncertainty(edge_df, res, primary_coverage=0.95)
    assert len(interpretations) == 2
    assert interpretations[0]["credit_rating"] == "AAA"
