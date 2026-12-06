"""End-to-end execution entrypoint for IlliquidIQ."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from src.benchmark import get_environment_details, run_benchmark_suite
from src.data_generator import (
    FEATURE_COLUMNS,
    generate_synthetic_bond_data,
    split_dataset,
)
from src.evaluation import (
    evaluate_conformal_calibration,
    evaluate_regression,
    evaluate_subgroup_coverage,
)
from src.report_generator import (
    build_valuation_results_df,
    export_valuation_results,
    format_full_report,
)
from src.uncertainty import (
    SplitConformalCalibrator,
    interpret_valuation_uncertainty,
)
from src.valuation_model import select_and_train_models


def _select_diverse_sample(test_df: pd.DataFrame, max_rows: int = 6) -> pd.DataFrame:
    """Pick representative sample instruments spanning different credit ratings."""
    chosen_indices = []
    for rating in ("AAA", "A", "BBB", "BB", "B", "CCC"):
        matches = test_df.index[test_df["credit_rating"] == rating]
        if len(matches) > 0:
            chosen_indices.append(int(matches[0]))
        if len(chosen_indices) >= max_rows:
            break
    if not chosen_indices:
        chosen_indices = list(test_df.index[:max_rows])
    return test_df.loc[chosen_indices].reset_index(drop=True)


def run_pipeline(
    n_samples: int = 3000,
    seed: int = 42,
    project_root: Path | None = None,
    run_benchmarks: bool = True,
) -> Dict[str, Any]:
    """Execute the full IlliquidIQ valuation, calibration, and benchmarking pipeline."""
    root = project_root if project_root is not None else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    models_dir = root / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate and persist reproducible synthetic fixed-income dataset.
    dataset = generate_synthetic_bond_data(n_samples=n_samples, seed=seed)
    sample_csv_path = data_dir / "sample_data.csv"
    dataset.to_csv(sample_csv_path, index=False)

    # 2. Strictly separate train, calibration, and test splits.
    train_df, cal_df, test_df = split_dataset(dataset, seed=seed)

    # 3. Leakage-free train-only CV model comparison and selection.
    best_model, baseline_model, cv_comparison = select_and_train_models(
        train_df=train_df, seed=seed
    )
    model_path = models_dir / "valuation_model.joblib"
    meta_path = models_dir / "model_metadata.json"
    best_model.save(model_path=model_path, metadata_path=meta_path)

    # 4. Split conformal uncertainty calibration on disjoint calibration set.
    calibrator = SplitConformalCalibrator(best_model)
    calibrator.calibrate(cal_df)

    # 5. Predict and evaluate on unseen test set.
    X_test = test_df[list(FEATURE_COLUMNS)]
    y_test = test_df["fair_value"].to_numpy(dtype=float)

    baseline_test_preds = baseline_model.predict(X_test)
    baseline_test_metrics = evaluate_regression(y_test, baseline_test_preds)

    test_result = calibrator.predict_intervals(X_test, coverage_levels=(0.90, 0.95))
    selected_test_metrics = evaluate_regression(y_test, test_result.point_predictions)
    calibration_metrics = evaluate_conformal_calibration(y_test, test_result)
    subgroup_df = evaluate_subgroup_coverage(test_df, test_result, coverage=0.95)

    # 6. Interpret uncertainty and export valuation results CSV.
    test_interpretations = interpret_valuation_uncertainty(
        test_df, test_result, primary_coverage=0.95
    )
    results_df = build_valuation_results_df(test_df, test_result, test_interpretations)
    results_csv_path = export_valuation_results(
        results_df, data_dir / "valuation_results.csv"
    )

    # 7. Sample valuations for human-readable report.
    sample_rows = _select_diverse_sample(test_df, max_rows=6)
    sample_result = calibrator.predict_intervals(
        sample_rows[list(FEATURE_COLUMNS)], coverage_levels=(0.90, 0.95)
    )
    sample_interpretations = interpret_valuation_uncertainty(
        sample_rows, sample_result, primary_coverage=0.95
    )

    # 8. Performance benchmarking across dataset sizes.
    env_details = get_environment_details()
    benchmark_records = (
        run_benchmark_suite(
            dataset_sizes=(500, 2000, 5000),
            model_name=best_model.model_name,
            seed=seed,
        )
        if run_benchmarks
        else []
    )

    report_text = format_full_report(
        seed=seed,
        n_total=len(dataset),
        n_train=len(train_df),
        n_cal=len(cal_df),
        n_test=len(test_df),
        cv_comparison=cv_comparison,
        selected_model_name=best_model.model_name,
        baseline_test_metrics=baseline_test_metrics,
        selected_test_metrics=selected_test_metrics,
        calibration_metrics=calibration_metrics,
        subgroup_df=subgroup_df,
        sample_rows=sample_rows,
        sample_interpretations=sample_interpretations,
        sample_result=sample_result,
        benchmark_records=benchmark_records,
        env_details=env_details,
    )

    return {
        "report_text": report_text,
        "sample_csv_path": sample_csv_path,
        "results_csv_path": results_csv_path,
        "model_path": model_path,
        "selected_model_name": best_model.model_name,
        "baseline_test_metrics": baseline_test_metrics,
        "selected_test_metrics": selected_test_metrics,
        "calibration_metrics": calibration_metrics,
        "benchmark_records": benchmark_records,
        "env_details": env_details,
    }


def main() -> None:
    """CLI entrypoint for IlliquidIQ."""
    parser = argparse.ArgumentParser(
        description="IlliquidIQ: Fixed-Income Valuation & Conformal Calibration Engine"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=3000,
        help="Number of synthetic fixed-income instruments to generate (default: 3000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Reproducible random seed (default: 42).",
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Skip multi-size latency and throughput benchmarking.",
    )
    args = parser.parse_args()

    output = run_pipeline(
        n_samples=args.n_samples,
        seed=args.seed,
        run_benchmarks=not args.skip_benchmarks,
    )
    print(output["report_text"])
    print(f"\nArtifacts written:")
    print(f"  Synthetic dataset : {output['sample_csv_path']}")
    print(f"  Valuation results : {output['results_csv_path']}")
    print(f"  Saved model       : {output['model_path']}")


if __name__ == "__main__":
    main()
