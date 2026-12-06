# IlliquidIQ – Yubi Engineering Campus Challenge Submission

**Candidate Name:** `Aishwarya Verma`  
**Institution:** `Vellore Institute of Technology, Bhopal`  
**Email:** `aishwaryaverma706@gmail.com`  
**Repository:** `[GitHub Repository URL]`  
**Problem Statement:** 2 – Illiquid Asset Valuation & Uncertainty Calibration

---

## 1. Problem Definition
Illiquid fixed-income instruments (private credit, off-the-run corporate bonds, structured notes) lack continuous secondary-market trading. Risk and valuation desks rely on mark-to-model estimates, yet bare point predictions hide dispersion caused by sparse trades, wide bid-ask spreads, duration convexity, and market volatility. **IlliquidIQ** estimates fair instrument value while providing finite-sample calibrated lower and upper prediction bounds.

## 2. Solution Approach with Use Case
**Use Case:** A portfolio risk analyst values an inventory of illiquid bonds (e.g., `AAA` through `CCC`) for daily mark-to-model reporting and haircut sizing.
1. Generate a reproducible synthetic bond dataset (`seed=42`, clearly documented as non-market data) using semi-annual DCF modified by recovery cushion, liquidity discount, volatility haircut, and heteroscedastic noise.
2. Perform strict stratified 60%/20%/20% splitting into disjoint train, calibration, and test sets.
3. Compare `RidgeBaseline` against tree ensembles via train-only 5-fold cross-validation (`select_and_train_models`), selecting `GradientBoostingRegressor`.
4. Calibrate finite-sample prediction intervals via **split conformal prediction** on the disjoint calibration split without touching the trained model or test data.
5. Output point estimates, 90%/95% intervals, risk-tier rationales, CSV exports, and benchmark tables via `python -m src.main`.

## 3. User Interface Design
No web UI or LLM wrapper was added, keeping execution deterministic and lightweight. IlliquidIQ exposes a clean CLI (`python -m src.main`) printing structured valuation tables, calibration diagnostics, and benchmark metrics, alongside machine-readable exports (`data/valuation_results.csv`, `models/model_metadata.json`).

## 4. System Architecture & Technical Approach
Modular Python architecture (`src/`):
- `data_generator.py`: Synthetic pricing generator, `DataValidationError` schema/domain checks, stratified disjoint splitting.
- `feature_engineering.py`: Row-level deterministic `FinancialFeatureEngineer` (total yield, spread-to-benchmark ratio, semi-annual closed-form Macaulay/modified duration, DV01, discount factor, expected-loss proxy, volatility-duration interaction) paired with `StandardScaler` and `OneHotEncoder` fitted strictly on `train`.
- `valuation_model.py`: Train-only 5-fold CV comparing `RidgeBaseline`, `RandomForest`, `GradientBoosting`, and `HistGradientBoosting`; saves `models/valuation_model.joblib`.
- `uncertainty.py`: `SplitConformalCalibrator` computing absolute calibration residuals $R_i = |Y_i - \hat{\mu}(X_i)|$ and exact order-statistic quantile $\hat{q} = R_{(\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil)}$ with bounds $\hat{\mu}(X) \pm \hat{q}$.
- `evaluation.py`, `benchmark.py`, `report_generator.py`, `main.py`: Metrics, multi-size latency/throughput benchmarking, and reporting.

## 5. Invariants, Concurrency & Edge Conditions
Verified by `40` passing `pytest` tests (`tests/`):
- Reproducibility under identical seeds; finite point and interval outputs; `lower <= point_estimate <= upper`; 95% intervals enclose 90% intervals.
- Rejection of missing columns, empty DataFrames, `NaN`/`Inf`, negative face value/maturity, invalid ratings, invalid coverage levels (`<=0`, `>=1`, booleans, non-numeric), and undersized calibration sets ($k > n_{\text{cal}}$).
- Strict data isolation: perturbing calibration or test targets never alters underlying model predictions or calibrated quantiles.
- Edge cases verified: zero coupon, zero volatility, zero/negative benchmark rates, 50-year maturity, lowercase/padded ratings, single-row vs. batch prediction equivalence.
- Stateless inference pipeline; `n_jobs=1` avoids Windows multiprocessing variance.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11, Python 3.14.6, scikit-learn 1.9.1, 8 CPUs (`seed=42`):
- **Test Accuracy (`N=3000`, `train=1800`, `cal=600`, `test=600`):**
  - `RidgeBaseline`: MAE `$39.71`, RMSE `$55.07`, $R^2=0.9783$
  - `GradientBoosting`: MAE `$25.99`, RMSE `$34.91`, $R^2=0.9913$
- **Conformal Calibration (`test=600`):**
  - 90% nominal: `89.33%` empirical (error `-0.67%`), $\hat{q}=\$54.76$, avg width `$109.52`
  - 95% nominal: `94.83%` empirical (error `-0.17%`), $\hat{q}=\$74.11$, avg width `$148.22`
- **Scaling Benchmark (`GradientBoosting`):**
  - `N=500`: train `1.311s`, 1-obs `54.55 ms`, batch `69.22 ms` (`1444.7 ips`), RMSE `$52.87`
  - `N=2000`: train `4.563s`, 1-obs `37.42 ms`, batch `46.15 ms` (`8667.2 ips`), RMSE `$41.78`
  - `N=5000`: train `10.992s`, 1-obs `55.78 ms`, batch `70.06 ms` (`14274.6 ips`), RMSE `$34.52`, Cov90 `90.2%`, Cov95 `95.4%`

*(Note: A `Dockerfile` is included; container execution was not run locally because Docker CLI is not installed on the host.)*

## 7. Trade-Off Analysis & Scalability Limits
- **Marginal vs. Conditional Coverage:** Unweighted split conformal guarantees finite-sample marginal coverage under exchangeability, not subgroup coverage. Test diagnostics at 95% nominal show `97.78%` for `AAA` (MAE `$22.82`) versus `83.87%` for `CCC` (MAE `$41.87`), motivating future Conformalized Quantile Regression (CQR) or heteroscedastic residual scaling.
- **Single-Row vs. Batch Latency:** Per-call pandas validation and `ColumnTransformer` overhead yields ~37–56 ms single-bond latency versus `14,274.6 ips` batched throughput; low-latency APIs would add a lightweight NumPy fast-path.
- **Exchangeability Limit:** Regime shifts in live credit markets violate exchangeability and require rolling recalibration.

## 8. AI Assistance Audit Log
**Tools Used:** Antigravity AI coding assistant (Gemini) for modular code drafting, test generation, and verification.  
**Genuine Bug Caught & Fixed:** During initial implementation, `generate_synthetic_bond_data()` constructed `credit_rating` at column index 5 while `FEATURE_COLUMNS` placed numeric columns before categorical columns (`index 8`), causing `test_synthetic_generation_schema_and_reproducibility` to fail on schema order mismatch. Reordering DataFrame columns to canonical `FEATURE_COLUMNS + [TARGET_COLUMN]` resolved the failure. Additionally, initial risk-tier thresholds in `interpret_valuation_uncertainty()` misclassified `AAA` bonds as `ELEVATED`; recalibrating tiers against par-normalized width and rating/liquidity bounds fixed the diagnostic output.
