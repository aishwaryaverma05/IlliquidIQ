"""Empirical performance and calibration benchmark suite across dataset sizes."""

from __future__ import annotations

import os
import platform
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import sklearn

from src.data_generator import (
    FEATURE_COLUMNS,
    generate_synthetic_bond_data,
    split_dataset,
)
from src.evaluation import evaluate_conformal_calibration, evaluate_regression
from src.uncertainty import SplitConformalCalibrator
from src.valuation_model import ValuationModel, get_candidate_models


@dataclass(frozen=True)
class BenchmarkRecord:
    """Observed empirical performance and uncertainty metrics for a dataset size."""

    dataset_size: int
    train_size: int
    cal_size: int
    test_size: int
    train_time_s: float
    single_latency_ms: float
    batch_latency_ms: float
    batch_throughput_ips: float
    mae: float
    rmse: float
    r2: float
    cov_90: float
    width_90: float
    cov_95: float
    width_95: float


def get_environment_details() -> Dict[str, str]:
    """Collect host runtime details for transparent benchmark reporting."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine() or "unknown",
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or "unknown"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }


def run_benchmark_suite(
    dataset_sizes: Sequence[int] = (500, 2000, 5000),
    model_name: str = "GradientBoosting",
    seed: int = 42,
    single_repeats: int = 25,
) -> List[BenchmarkRecord]:
    """Benchmark training, single/batch inference latency, throughput, and calibration."""
    candidates = get_candidate_models(seed=seed)
    if model_name not in candidates:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Available: {list(candidates.keys())}"
        )

    records: List[BenchmarkRecord] = []
    for size in dataset_sizes:
        df = generate_synthetic_bond_data(n_samples=int(size), seed=seed)
        train_df, cal_df, test_df = split_dataset(df, seed=seed)

        estimator, _ = candidates[model_name]
        model = ValuationModel(estimator=estimator, model_name=model_name, seed=seed)

        t0 = time.perf_counter()
        model.fit(train_df[list(FEATURE_COLUMNS)], train_df["fair_value"])
        calibrator = SplitConformalCalibrator(model)
        calibrator.calibrate(cal_df)
        train_time_s = time.perf_counter() - t0

        X_test = test_df[list(FEATURE_COLUMNS)]
        y_test = test_df["fair_value"].to_numpy(dtype=float)

        # Warm-up one single call before timing single-instrument inference.
        _ = calibrator.predict_intervals(X_test.iloc[[0]], coverage_levels=(0.90, 0.95))

        single_times: List[float] = []
        n_single = min(single_repeats, len(X_test))
        for i in range(n_single):
            row_df = X_test.iloc[[i]]
            ts = time.perf_counter()
            _ = calibrator.predict_intervals(row_df, coverage_levels=(0.90, 0.95))
            single_times.append(time.perf_counter() - ts)
        single_latency_ms = float(np.mean(single_times) * 1000.0)

        tb = time.perf_counter()
        batch_result = calibrator.predict_intervals(X_test, coverage_levels=(0.90, 0.95))
        batch_elapsed_s = max(time.perf_counter() - tb, 1e-9)
        batch_latency_ms = batch_elapsed_s * 1000.0
        batch_throughput_ips = len(X_test) / batch_elapsed_s

        reg_metrics = evaluate_regression(y_test, batch_result.point_predictions)
        cal_metrics = evaluate_conformal_calibration(y_test, batch_result)

        records.append(
            BenchmarkRecord(
                dataset_size=int(size),
                train_size=len(train_df),
                cal_size=len(cal_df),
                test_size=len(test_df),
                train_time_s=train_time_s,
                single_latency_ms=single_latency_ms,
                batch_latency_ms=batch_latency_ms,
                batch_throughput_ips=batch_throughput_ips,
                mae=reg_metrics.mae,
                rmse=reg_metrics.rmse,
                r2=reg_metrics.r2,
                cov_90=cal_metrics[0.90].empirical_coverage,
                width_90=cal_metrics[0.90].average_width,
                cov_95=cal_metrics[0.95].empirical_coverage,
                width_95=cal_metrics[0.95].average_width,
            )
        )

    return records
