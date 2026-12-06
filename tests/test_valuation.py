"""Tests for feature engineering, model selection, training, and persistence."""

from pathlib import Path

import numpy as np
import pytest

from src.data_generator import (
    FEATURE_COLUMNS,
    generate_synthetic_bond_data,
    split_dataset,
)
from src.evaluation import evaluate_regression
from src.feature_engineering import FinancialFeatureEngineer, build_preprocessing_pipeline
from src.valuation_model import ValuationModel, select_and_train_models


def test_feature_engineering_adds_expected_features_without_mutation() -> None:
    df = generate_synthetic_bond_data(n_samples=40, seed=11)
    original = df.copy()
    eng = FinancialFeatureEngineer()
    transformed = eng.fit(df).transform(df)

    # Original DataFrame must remain untouched.
    assert list(df.columns) == list(original.columns)
    for col in ("total_yield", "approx_macaulay_duration", "approx_dv01", "loss_given_default"):
        assert col in transformed.columns
        assert np.all(np.isfinite(transformed[col].to_numpy()))

    # Preprocessing pipeline produces finite matrix.
    pipe = build_preprocessing_pipeline()
    mat = pipe.fit_transform(df[list(FEATURE_COLUMNS)])
    assert mat.shape[0] == 40
    assert np.all(np.isfinite(mat))


def test_model_selection_beats_baseline_and_persists(tmp_path: Path) -> None:
    df = generate_synthetic_bond_data(n_samples=900, seed=42)
    train_df, _, test_df = split_dataset(df, seed=42)

    best_model, baseline_model, comparison = select_and_train_models(
        train_df=train_df, seed=42, n_folds=3
    )

    assert len(comparison) >= 2
    assert best_model.is_fitted
    assert baseline_model.is_fitted

    X_test = test_df[list(FEATURE_COLUMNS)]
    y_test = test_df["fair_value"].to_numpy()
    best_metrics = evaluate_regression(y_test, best_model.predict(X_test))
    base_metrics = evaluate_regression(y_test, baseline_model.predict(X_test))

    assert best_metrics.r2 > 0.95
    assert best_metrics.rmse < base_metrics.rmse

    model_file = tmp_path / "valuation_model.joblib"
    meta_file = tmp_path / "model_metadata.json"
    best_model.save(model_file, meta_file)
    assert model_file.exists()
    assert meta_file.exists()

    loaded = ValuationModel.load(model_file)
    np.testing.assert_allclose(best_model.predict(X_test), loaded.predict(X_test))


def test_predict_before_fit_raises() -> None:
    df = generate_synthetic_bond_data(n_samples=20, seed=5)
    model = ValuationModel()
    with pytest.raises(RuntimeError):
        model.predict(df[list(FEATURE_COLUMNS)])
