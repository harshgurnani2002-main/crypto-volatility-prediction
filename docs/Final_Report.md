# Final Project Report: Cryptocurrency Volatility Forecasting

## 1. Executive Summary
This project builds an end-to-end machine learning pipeline to forecast **7-day forward realized volatility** across a multi-asset cryptocurrency panel (48 primary coins, excluding Shiba Inu and 4 stablecoins). Using strict chronological partitioning (`Train ≤ 2019-08-07`, `Val: 2019-08-08 to 2020-12-09`, `Test ≥ 2020-12-10`) with a **7-day boundary purge** to eliminate label leakage, we evaluate regularized linear models and gradient-boosted trees against causal baselines.

On the **3,045 Option A evaluable test rows** (covering 68 dates across 6 calendar months from December 2020 to July 2021), **HistGradientBoostingRegressor (HGB)** achieves the lowest test RMSE (**0.7566**, MAE **0.5067**, R² **0.0335**), outperforming the Persistence baseline (RMSE **0.9879**, MAE **0.7065**) and Constant baseline (RMSE **0.9250**, MAE **0.6267**). Ridge Regression ($\alpha=100$) achieves comparable performance (RMSE **0.7662**, MAE **0.5067**, R² **0.0088**).

---

## 2. Dataset & Preprocessing Summary
- **Source Data**: Historical daily OHLC, volume, and market capitalization (`data/raw/dataset.csv`, 72,946 raw rows across 55 assets; 48 primary coins retained for modeling).
- **Data Hygiene (`src/data_preprocessing.py`)**:
  - Standardized schema, parsed dates, and enforced `['crypto_name', 'date']` panel sorting.
  - Replaced non-positive prices/market caps with `NaN` and applied group-isolated forward-fill (`max_ffill_limit = 3`).
  - Filtered illiquid micro-histories (`min_contiguous_days = 60`).
- **Leakage Prevention**:
  - Chronological date splits (70% Train / 15% Val / 15% Test) with hard non-overlapping assertions.
  - **7-Day Boundary Purge**: Dropped 245 training rows (`date >= 2019-08-01`) and 308 validation rows (`date >= 2020-12-03`) whose 7-day forward target windows overlapped the next split.
  - `RobustScaler` fitted strictly on the 23,249 clean training rows (`models/feature_scaler.joblib`).

---

## 3. Feature Engineering (`src/feature_engineering.py`)
27 causal features computed strictly per `crypto_name`:
- **Volatility & Range Estimators**: Rolling realized volatility (`rv_7`, `rv_14`, `rv_30`), Parkinson volatility, Garman-Klass volatility, Average True Range (ATR), and Normalized ATR (NATR).
- **Trend & Microstructure**: Log returns, Bollinger Band Width (BBW) & %B, downside semi-volatility.
- **Liquidity**: Liquidity turnover ratio (`volume / (market_cap + eps)`) and 20-day volume Z-score.
- **Target Variable**: Forward 7-day annualized realized volatility ($y_t = \sigma_{t+7, 7}$).

---

## 4. Model Benchmark & Evaluation (`docs/Model_Results.md`)

### Validation Split (12,314 rows)
| Model | RMSE | MAE | Standard R² |
|---|---|---|---|
| **Constant Baseline** | 0.6564 | 0.4265 | -0.0051 |
| **Persistence Baseline** | 0.7651 | 0.4605 | -0.3656 |
| **LR(`rv_7`)** | 0.6233 | 0.4152 | 0.0937 |
| **Ridge Regression** ($\alpha=100$) | 0.5995 | 0.3751 | 0.1614 |
| **HistGradientBoostingRegressor** | **0.5880** | **0.3770** | **0.1934** |

### Test Split (Option A Evaluable: 3,045 rows)
| Model | RMSE | MAE | Standard R² | Test Variance Explained |
|---|---|---|---|---|
| **Constant Baseline** | 0.9250 | 0.6267 | -0.4447 | 0.00% |
| **Persistence Baseline** | 0.9879 | 0.7065 | -0.6478 | -14.06% |
| **LR(`rv_7`)** | 0.8159 | 0.5560 | -0.1238 | 22.21% |
| **Ridge Regression** | 0.7662 | **0.5067** | 0.0088 | 31.39% |
| **HistGradientBoostingRegressor** | **0.7566** | **0.5067** | **0.0335** | **33.10%** |

---

## 5. Key Insights & Limitations
1. **Outperformance Over Baselines**: Both HGB and Ridge significantly outperform Persistence ($\Delta\text{RMSE} = -0.2313$ for HGB, $-0.2217$ for Ridge) and Constant baselines, with 95% run-based and month-based block bootstrap confidence intervals strictly below zero.
2. **Bias-Variance Decomposition**: 80.4%–83.4% of the MSE reduction over the Constant baseline comes from correcting level bias during the higher-volatility 2020–2021 test regime, while 16.6%–19.6% comes from variance reduction.
3. **Coverage Boundary**: Headline test results apply strictly to the 68 evaluable dates (3,045 rows) across Dec 2020–Jul 2021; May 2021 and Aug 2021–Apr 2022 have zero evaluable rows due to upstream missingness in required 27 features.

---

## 6. Deployment & Reproducibility
- **Interactive Risk Terminal**: Deployed via Streamlit (`app/app.py`) with 7 interactive pages (Overview, Model Comparison, Predictions Explorer, Coverage Calendar, Coins, Data Integrity, Limitations).
- **Reproducibility**: Full reproduction instructions, Makefile targets (`make eda`, `make test`, `make app`), and audit logs are documented in `docs/REPRODUCTION.md`.
