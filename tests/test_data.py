"""Tests for synthetic fixed-income data generation, validation, and splitting."""

import numpy as np
import pandas as pd
import pytest

from src.data_generator import (
    CREDIT_RATINGS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DataValidationError,
    compute_synthetic_fair_value,
    generate_synthetic_bond_data,
    split_dataset,
    validate_instruments_df,
)


def test_synthetic_generation_schema_and_reproducibility() -> None:
    df1 = generate_synthetic_bond_data(n_samples=250, seed=123)
    df2 = generate_synthetic_bond_data(n_samples=250, seed=123)
    df3 = generate_synthetic_bond_data(n_samples=250, seed=999)

    pd.testing.assert_frame_equal(df1, df2)
    assert not df1.equals(df3)
    assert len(df1) == 250
    assert list(df1.columns) == list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    assert set(df1["credit_rating"]).issubset(set(CREDIT_RATINGS))
    assert np.all(np.isfinite(df1[TARGET_COLUMN].to_numpy()))
    assert (df1[TARGET_COLUMN] > 0.0).all()


def test_pricing_mechanism_financial_monotonicity() -> None:
    base = dict(
        face_value=np.array([1000.0]),
        coupon_rate=np.array([0.05]),
        years_to_maturity=np.array([10.0]),
        benchmark_rate=np.array([0.03]),
        credit_spread=np.array([0.02]),
        liquidity_discount=np.array([0.03]),
        recovery_rate=np.array([0.45]),
        market_volatility=np.array([0.20]),
        add_noise=False,
    )
    v_base = compute_synthetic_fair_value(**base)[0]

    # Higher credit spread -> lower fair value.
    v_high_spread = compute_synthetic_fair_value(
        **{**base, "credit_spread": np.array([0.06])}
    )[0]
    assert v_high_spread < v_base

    # Higher liquidity discount -> lower fair value.
    v_high_liq = compute_synthetic_fair_value(
        **{**base, "liquidity_discount": np.array([0.12])}
    )[0]
    assert v_high_liq < v_base

    # Higher coupon rate -> higher fair value.
    v_high_cpn = compute_synthetic_fair_value(
        **{**base, "coupon_rate": np.array([0.08])}
    )[0]
    assert v_high_cpn > v_base


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"face_value": -1000.0},
        {"face_value": 0.0},
        {"years_to_maturity": 0.0},
        {"years_to_maturity": -2.5},
        {"coupon_rate": -0.01},
        {"coupon_rate": 1.5},
        {"liquidity_discount": -0.05},
        {"liquidity_discount": 1.0},
        {"recovery_rate": -0.1},
        {"recovery_rate": 1.1},
        {"credit_spread": -0.005},
        {"market_volatility": -0.1},
        {"credit_rating": "DEFAULT"},
        {"face_value": np.nan},
        {"benchmark_rate": np.inf},
    ],
)
def test_validation_rejects_invalid_financial_inputs(bad_patch: dict) -> None:
    df = generate_synthetic_bond_data(n_samples=15, seed=7)
    for key, val in bad_patch.items():
        df.loc[0, key] = val

    with pytest.raises(DataValidationError):
        validate_instruments_df(df, require_target=True)


def test_validation_rejects_missing_columns_and_empty_dataframe() -> None:
    df = generate_synthetic_bond_data(n_samples=10, seed=7)
    with pytest.raises(DataValidationError):
        validate_instruments_df(df.drop(columns=["credit_spread"]), require_target=False)

    with pytest.raises(DataValidationError):
        validate_instruments_df(df.iloc[0:0], require_target=False)


def test_split_dataset_sizes_and_disjointness() -> None:
    df = generate_synthetic_bond_data(n_samples=500, seed=42)
    # Tag rows uniquely via face_value perturbation to verify exact disjointness.
    df_tagged = df.copy()
    df_tagged["face_value"] = 1000.0 + np.arange(len(df_tagged)) * 0.01

    train_df, cal_df, test_df = split_dataset(
        df_tagged, train_ratio=0.6, cal_ratio=0.2, test_ratio=0.2, seed=42
    )
    assert len(train_df) == 300
    assert len(cal_df) == 100
    assert len(test_df) == 100

    train_ids = set(train_df["face_value"].round(4))
    cal_ids = set(cal_df["face_value"].round(4))
    test_ids = set(test_df["face_value"].round(4))
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert len(train_ids | cal_ids | test_ids) == 500
