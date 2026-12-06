"""ML regression valuation models, leakage-free model selection, and persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.data_generator import FEATURE_COLUMNS, validate_instruments_df
from src.feature_engineering import build_preprocessing_pipeline


@dataclass(frozen=True)
class ModelComparisonEntry:
    """Cross-validation benchmark record for a candidate valuation model."""

    model_name: str
    is_baseline: bool
    cv_mae: float
    cv_rmse: float
    cv_r2: float


def get_candidate_models(seed: int = 42) -> Dict[str, Tuple[Any, bool]]:
    """Return candidate scikit-learn regressors mapped to (estimator, is_baseline)."""
    return {
        "RidgeBaseline": (Ridge(alpha=1.0), True),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=1,
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(
                n_estimators=220,
                learning_rate=0.06,
                max_depth=4,
                subsample=0.85,
                random_state=seed,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.06,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                random_state=seed,
            ),
            False,
        ),
    }


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Wrap preprocessing and regression estimator in a single sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("regressor", clone(estimator)),
        ]
    )


class ValuationModel:
    """Fixed-income fair value estimator with leakage-free training and selection."""

    def __init__(
        self,
        estimator: Any | None = None,
        model_name: str = "GradientBoosting",
        seed: int = 42,
    ) -> None:
        self.seed = int(seed)
        self.model_name = model_name
        if estimator is None:
            estimator = get_candidate_models(self.seed)["GradientBoosting"][0]
        self.pipeline: Pipeline = build_model_pipeline(estimator)
        self.is_fitted: bool = False
        self.n_train_samples: int = 0
        self.selection_history: List[ModelComparisonEntry] = []

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray) -> "ValuationModel":
        """Fit the preprocessing and regression pipeline strictly on training data."""
        validated_X = validate_instruments_df(X_train, require_target=False)
        features = validated_X[list(FEATURE_COLUMNS)]
        targets = np.asarray(y_train, dtype=float)

        if len(features) != len(targets):
            raise ValueError(
                f"X_train ({len(features)}) and y_train ({len(targets)}) length mismatch."
            )
        if not np.all(np.isfinite(targets)):
            raise ValueError("y_train contains NaN or infinite values.")

        self.pipeline.fit(features, targets)
        self.is_fitted = True
        self.n_train_samples = len(features)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict fair value point estimates for one or more validated instruments."""
        if not self.is_fitted:
            raise RuntimeError("ValuationModel must be fitted before calling predict().")

        validated_X = validate_instruments_df(X, require_target=False)
        features = validated_X[list(FEATURE_COLUMNS)]
        preds = np.asarray(self.pipeline.predict(features), dtype=float)

        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Model produced non-finite predictions.")
        return preds

    def save(self, model_path: Path | str, metadata_path: Path | str | None = None) -> None:
        """Persist fitted valuation pipeline and optional JSON metadata."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted ValuationModel.")

        model_file = Path(model_path)
        model_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "model_name": self.model_name,
                "seed": self.seed,
                "n_train_samples": self.n_train_samples,
                "selection_history": [asdict(entry) for entry in self.selection_history],
            },
            model_file,
        )

        if metadata_path is not None:
            meta_file = Path(metadata_path)
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            meta = {
                "model_name": self.model_name,
                "seed": self.seed,
                "n_train_samples": self.n_train_samples,
                "feature_columns": list(FEATURE_COLUMNS),
                "selection_history": [asdict(entry) for entry in self.selection_history],
            }
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_path: Path | str) -> "ValuationModel":
        """Load a persisted ValuationModel from disk."""
        payload = joblib.load(Path(model_path))
        instance = cls(model_name=payload["model_name"], seed=payload["seed"])
        instance.pipeline = payload["pipeline"]
        instance.n_train_samples = int(payload["n_train_samples"])
        instance.selection_history = [
            ModelComparisonEntry(**entry) for entry in payload.get("selection_history", [])
        ]
        instance.is_fitted = True
        return instance


def select_and_train_models(
    train_df: pd.DataFrame,
    seed: int = 42,
    n_folds: int = 5,
) -> Tuple[ValuationModel, ValuationModel, List[ModelComparisonEntry]]:
    """Compare baseline and candidate ML models using train-only cross-validation.

    Neither calibration nor test data is accessed during model comparison or fitting.

    Returns:
        (best_model, baseline_model, comparison_entries)
    """
    validated = validate_instruments_df(train_df, require_target=True)
    X_train = validated[list(FEATURE_COLUMNS)]
    y_train = validated["fair_value"].to_numpy(dtype=float)

    effective_folds = min(n_folds, len(validated))
    if effective_folds < 2:
        raise ValueError("Need at least 2 training samples for cross-validation.")

    kf = KFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    candidates = get_candidate_models(seed=seed)

    comparison: List[ModelComparisonEntry] = []
    for name, (estimator, is_baseline) in candidates.items():
        oof_preds = np.empty(len(X_train), dtype=float)
        for fold_train_idx, fold_val_idx in kf.split(X_train):
            fold_pipe = build_model_pipeline(estimator)
            fold_pipe.fit(X_train.iloc[fold_train_idx], y_train[fold_train_idx])
            oof_preds[fold_val_idx] = fold_pipe.predict(X_train.iloc[fold_val_idx])

        comparison.append(
            ModelComparisonEntry(
                model_name=name,
                is_baseline=is_baseline,
                cv_mae=float(mean_absolute_error(y_train, oof_preds)),
                cv_rmse=float(root_mean_squared_error(y_train, oof_preds)),
                cv_r2=float(r2_score(y_train, oof_preds)),
            )
        )

    comparison.sort(key=lambda entry: entry.cv_rmse)
    best_entry = comparison[0]

    best_estimator, _ = candidates[best_entry.model_name]
    best_model = ValuationModel(
        estimator=best_estimator,
        model_name=best_entry.model_name,
        seed=seed,
    )
    best_model.selection_history = comparison
    best_model.fit(X_train, y_train)

    baseline_estimator, _ = candidates["RidgeBaseline"]
    baseline_model = ValuationModel(
        estimator=baseline_estimator,
        model_name="RidgeBaseline",
        seed=seed,
    )
    baseline_model.fit(X_train, y_train)

    return best_model, baseline_model, comparison
