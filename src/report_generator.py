"""Readable valuation, calibration, and benchmark report formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.benchmark import BenchmarkRecord
from src.evaluation import CalibrationMetrics, RegressionMetrics
from src.uncertainty import ConformalPredictionResult
from src.valuation_model import ModelComparisonEntry


def build_valuation_results_df(
    test_df: pd.DataFrame,
    prediction_result: ConformalPredictionResult,
    interpretations: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Assemble a tabular DataFrame of test valuations, intervals, and diagnostics."""
    out = test_df.copy().reset_index(drop=True)
    out["predicted_fair_value"] = prediction_result.point_predictions
    out["abs_error"] = (out["fair_value"] - out["predicted_fair_value"]).abs()

    for level, interval in sorted(prediction_result.intervals.items()):
        pct = int(round(level * 100))
        out[f"lower_{pct}"] = interval.lower
        out[f"upper_{pct}"] = interval.upper
        out[f"width_{pct}"] = interval.width
        out[f"covered_{pct}"] = (
            (out["fair_value"] >= interval.lower)
            & (out["fair_value"] <= interval.upper)
        )

    out["uncertainty_tier"] = [item["uncertainty_tier"] for item in interpretations]
    out["uncertainty_rationale"] = [item["rationale"] for item in interpretations]
    return out


def export_valuation_results(
    results_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Write valuation predictions and prediction intervals to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(path, index=False)
    return path


def format_full_report(
    *,
    seed: int,
    n_total: int,
    n_train: int,
    n_cal: int,
    n_test: int,
    cv_comparison: List[ModelComparisonEntry],
    selected_model_name: str,
    baseline_test_metrics: RegressionMetrics,
    selected_test_metrics: RegressionMetrics,
    calibration_metrics: Dict[float, CalibrationMetrics],
    subgroup_df: pd.DataFrame,
    sample_rows: pd.DataFrame,
    sample_interpretations: List[Dict[str, Any]],
    sample_result: ConformalPredictionResult,
    benchmark_records: List[BenchmarkRecord],
    env_details: Dict[str, str],
) -> str:
    """Format the complete IlliquidIQ terminal valuation and calibration report."""
    lines: List[str] = []
    sep = "=" * 88
    subsep = "-" * 88

    lines.append(sep)
    lines.append("IlliquidIQ - Illiquid Fixed-Income Valuation & Uncertainty Calibration Engine")
    lines.append(sep)
    lines.append(
        "NOTE: All instruments and fair values in this run are SYNTHETIC, generated from\n"
        "documented financial approximations with controlled noise (not market quotes)."
    )
    lines.append(
        f"Seed: {seed} | Total Instruments: {n_total} | "
        f"Train: {n_train} | Calibration: {n_cal} | Test: {n_test}"
    )

    lines.append("")
    lines.append("1. TRAIN-ONLY 5-FOLD CROSS-VALIDATION MODEL SELECTION")
    lines.append(subsep)
    lines.append(
        f"{'Model':<24} {'Role':<12} {'CV MAE ($)':>12} {'CV RMSE ($)':>13} {'CV R^2':>10}"
    )
    for entry in cv_comparison:
        role = "Baseline" if entry.is_baseline else (
            "Selected" if entry.model_name == selected_model_name else "Candidate"
        )
        lines.append(
            f"{entry.model_name:<24} {role:<12} "
            f"{entry.cv_mae:>12.2f} {entry.cv_rmse:>13.2f} {entry.cv_r2:>10.4f}"
        )

    lines.append("")
    lines.append("2. HELD-OUT TEST EVALUATION (UNSEEN BY TRAINING & CALIBRATION)")
    lines.append(subsep)
    lines.append(
        f"{'Model':<24} {'MAE ($)':>12} {'RMSE ($)':>13} {'R^2':>10}"
    )
    lines.append(
        f"{'RidgeBaseline':<24} {baseline_test_metrics.mae:>12.2f} "
        f"{baseline_test_metrics.rmse:>13.2f} {baseline_test_metrics.r2:>10.4f}"
    )
    lines.append(
        f"{selected_model_name:<24} {selected_test_metrics.mae:>12.2f} "
        f"{selected_test_metrics.rmse:>13.2f} {selected_test_metrics.r2:>10.4f}"
    )

    lines.append("")
    lines.append("3. SPLIT CONFORMAL UNCERTAINTY CALIBRATION (TEST SET)")
    lines.append(subsep)
    lines.append(
        f"{'Nominal':>9} {'Empirical':>11} {'Cal Error':>11} "
        f"{'Quantile q ($)':>15} {'Avg Width ($)':>14} {'Rel Width (%)':>14}"
    )
    for level, m in sorted(calibration_metrics.items()):
        lines.append(
            f"{m.nominal_coverage * 100:>8.1f}% "
            f"{m.empirical_coverage * 100:>10.2f}% "
            f"{m.calibration_error * 100:>+10.2f}% "
            f"{m.conformal_quantile:>15.2f} "
            f"{m.average_width:>14.2f} "
            f"{m.relative_width_pct:>13.2f}%"
        )
    lines.append(
        "Assumption: Split conformal guarantees finite-sample MARGINAL coverage under\n"
        "exchangeability of (calibration, test); conditional coverage per subgroup is not guaranteed."
    )

    lines.append("")
    lines.append("4. SUBGROUP COVERAGE DIAGNOSTIC AT 95% NOMINAL LEVEL (BY CREDIT RATING)")
    lines.append(subsep)
    lines.append(f"{'Rating':<8} {'Count':>8} {'Empirical Cov':>16} {'MAE ($)':>12}")
    for _, row in subgroup_df.iterrows():
        lines.append(
            f"{row['credit_rating']:<8} {int(row['count']):>8d} "
            f"{row['empirical_coverage'] * 100:>15.2f}% {row['mae']:>12.2f}"
        )

    lines.append("")
    lines.append("5. SAMPLE INSTRUMENT VALUATION REPORT")
    lines.append(subsep)
    i90 = sample_result.intervals[0.90]
    i95 = sample_result.intervals[0.95]
    for idx in range(len(sample_rows)):
        row = sample_rows.iloc[idx]
        interp = sample_interpretations[idx]
        est = float(sample_result.point_predictions[idx])
        actual = float(row["fair_value"])
        lines.append(
            f"Bond #{idx + 1} | Rating: {row['credit_rating']:<3} | "
            f"Face: ${row['face_value']:.0f} | Cpn: {row['coupon_rate'] * 100:.2f}% | "
            f"Mat: {row['years_to_maturity']:.1f}y | LiqDisc: {row['liquidity_discount'] * 100:.2f}%"
        )
        lines.append(
            f"  Point Est: ${est:.2f} (Synthetic True: ${actual:.2f}) | "
            f"90% PI: [${i90.lower[idx]:.2f}, ${i90.upper[idx]:.2f}] | "
            f"95% PI: [${i95.lower[idx]:.2f}, ${i95.upper[idx]:.2f}]"
        )
        lines.append(
            f"  Risk Tier: {interp['uncertainty_tier']} ({interp['relative_width_pct']:.2f}% width) - "
            f"{interp['rationale']}"
        )

    lines.append("")
    lines.append("6. PERFORMANCE BENCHMARK ACROSS DATASET SIZES")
    lines.append(subsep)
    lines.append(
        f"Environment: {env_details['os']} | Python {env_details['python_version']} | "
        f"scikit-learn {env_details['scikit_learn_version']} | CPUs: {env_details['cpu_count']}"
    )
    lines.append(
        f"{'N':>6} {'Train(s)':>9} {'1-Obs(ms)':>10} {'Batch(ms)':>10} "
        f"{'Thru(ips)':>11} {'MAE($)':>8} {'RMSE($)':>9} {'Cov90':>7} {'Cov95':>7}"
    )
    for rec in benchmark_records:
        lines.append(
            f"{rec.dataset_size:>6d} {rec.train_time_s:>9.3f} "
            f"{rec.single_latency_ms:>10.3f} {rec.batch_latency_ms:>10.3f} "
            f"{rec.batch_throughput_ips:>11.1f} {rec.mae:>8.2f} "
            f"{rec.rmse:>9.2f} {rec.cov_90 * 100:>6.1f}% {rec.cov_95 * 100:>6.1f}%"
        )

    lines.append(sep)
    return "\n".join(lines)
