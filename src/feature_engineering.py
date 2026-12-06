"""Financial feature engineering and leakage-free preprocessing pipeline."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_generator import (
    CATEGORICAL_FEATURE_COLUMNS,
    CREDIT_RATINGS,
    NUMERIC_FEATURE_COLUMNS,
    validate_instruments_df,
)

RATING_ORDINAL_MAP = {rating: idx + 1 for idx, rating in enumerate(CREDIT_RATINGS)}

ENGINEERED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "total_yield",
    "spread_to_benchmark_ratio",
    "annual_coupon_amount",
    "coupon_to_yield_ratio",
    "approx_macaulay_duration",
    "approx_modified_duration",
    "approx_dv01",
    "discount_factor_approx",
    "liquidity_haircut_dollars",
    "loss_given_default",
    "expected_loss_proxy",
    "vol_duration_interaction",
    "rating_ordinal",
)

ALL_MODEL_NUMERIC_COLUMNS: tuple[str, ...] = (
    NUMERIC_FEATURE_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
)


def _compute_macaulay_duration(
    coupon_rate: np.ndarray,
    total_yield: np.ndarray,
    years_to_maturity: np.ndarray,
) -> np.ndarray:
    """Compute semi-annual closed-form Macaulay duration in years."""
    semi_yield = total_yield / 2.0
    semi_coupon = coupon_rate / 2.0
    n_periods = 2.0 * years_to_maturity

    near_zero = np.abs(semi_yield) < 1e-6
    safe_r = np.where(near_zero, 1e-6, semi_yield)

    disc = np.power(1.0 + safe_r, -n_periods)
    annuity = (1.0 - disc) / safe_r
    price_unit = semi_coupon * annuity + disc
    pv_time_periods = (
        semi_coupon * (((1.0 + safe_r) / (safe_r**2)) * annuity - (n_periods * disc) / safe_r)
        + n_periods * disc
    )
    dur_standard = 0.5 * pv_time_periods / np.maximum(price_unit, 1e-12)

    # Smooth zero-yield fallback: weighted average cash-flow time.
    zero_price = semi_coupon * n_periods + 1.0
    zero_weighted_years = semi_coupon * (n_periods * (n_periods + 1.0) / 4.0) + years_to_maturity
    dur_zero = zero_weighted_years / np.maximum(zero_price, 1e-12)

    duration = np.where(near_zero, dur_zero, dur_standard)
    return np.clip(duration, 0.0, years_to_maturity)


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive deterministic fixed-income risk and valuation features per instrument.

    All features are computed purely from row-level instrument attributes
    without inspecting the target variable or dataset-level statistics,
    ensuring zero data leakage across train/calibration/test splits.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "FinancialFeatureEngineer":
        """Validate schema on fit; no dataset statistics are learned."""
        validate_instruments_df(X, require_target=False)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Validate inputs and append fixed-income engineered features."""
        df = validate_instruments_df(X, require_target=False)

        face_value = df["face_value"].to_numpy(dtype=float)
        coupon_rate = df["coupon_rate"].to_numpy(dtype=float)
        years_to_maturity = df["years_to_maturity"].to_numpy(dtype=float)
        benchmark_rate = df["benchmark_rate"].to_numpy(dtype=float)
        credit_spread = df["credit_spread"].to_numpy(dtype=float)
        liquidity_discount = df["liquidity_discount"].to_numpy(dtype=float)
        recovery_rate = df["recovery_rate"].to_numpy(dtype=float)
        market_volatility = df["market_volatility"].to_numpy(dtype=float)

        total_yield = benchmark_rate + credit_spread
        spread_to_benchmark_ratio = credit_spread / np.maximum(
            np.abs(benchmark_rate), 1e-4
        )
        annual_coupon_amount = face_value * coupon_rate
        coupon_to_yield_ratio = coupon_rate / np.maximum(total_yield, 1e-4)

        macaulay_dur = _compute_macaulay_duration(
            coupon_rate=coupon_rate,
            total_yield=total_yield,
            years_to_maturity=years_to_maturity,
        )
        modified_dur = macaulay_dur / np.maximum(1.0 + total_yield / 2.0, 1e-6)
        dv01 = face_value * modified_dur * 1e-4
        discount_factor_approx = np.power(
            np.maximum(1.0 + total_yield / 2.0, 1e-6), -2.0 * years_to_maturity
        )
        liquidity_haircut_dollars = face_value * liquidity_discount
        loss_given_default = 1.0 - recovery_rate
        expected_loss_proxy = (
            credit_spread * loss_given_default * np.sqrt(years_to_maturity)
        )
        vol_duration_interaction = market_volatility * np.sqrt(years_to_maturity)
        rating_ordinal = df["credit_rating"].map(RATING_ORDINAL_MAP).astype(float)

        engineered = pd.DataFrame(
            {
                "total_yield": total_yield,
                "spread_to_benchmark_ratio": spread_to_benchmark_ratio,
                "annual_coupon_amount": annual_coupon_amount,
                "coupon_to_yield_ratio": coupon_to_yield_ratio,
                "approx_macaulay_duration": macaulay_dur,
                "approx_modified_duration": modified_dur,
                "approx_dv01": dv01,
                "discount_factor_approx": discount_factor_approx,
                "liquidity_haircut_dollars": liquidity_haircut_dollars,
                "loss_given_default": loss_given_default,
                "expected_loss_proxy": expected_loss_proxy,
                "vol_duration_interaction": vol_duration_interaction,
                "rating_ordinal": rating_ordinal.to_numpy(dtype=float),
            },
            index=df.index,
        )

        return pd.concat([df, engineered], axis=1)


def build_preprocessing_pipeline() -> Pipeline:
    """Build a scikit-learn preprocessing pipeline fitted solely on training data."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(ALL_MODEL_NUMERIC_COLUMNS)),
            (
                "rating_ohe",
                OneHotEncoder(
                    categories=[list(CREDIT_RATINGS)],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(CATEGORICAL_FEATURE_COLUMNS),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("feature_engineer", FinancialFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names() -> List[str]:
    """Return ordered output feature names produced by `build_preprocessing_pipeline`."""
    rating_names = [f"credit_rating_{rating}" for rating in CREDIT_RATINGS]
    return list(ALL_MODEL_NUMERIC_COLUMNS) + rating_names
