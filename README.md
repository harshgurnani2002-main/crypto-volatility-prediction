# 🏛️ Institutional Cryptocurrency Volatility Forecasting

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Google](https://img.shields.io/badge/code%20style-google-blueviolet.svg)](https://google.github.io/styleguide/pyguide.html)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-green.svg)](https://docs.pytest.org/)

An institutional-grade Quantitative Machine Learning framework designed to forecast forward-looking multi-day cryptocurrency volatility, detect financial risk regimes, and provide interpretable risk metrics via SHAP game-theoretic attribution and an interactive Streamlit Risk Terminal.

---

## 📌 Project Architecture

```text
crypto-volatility-prediction/
├── data/
│   ├── raw/
│   │   └── dataset.csv                  # Immutable raw multi-asset crypto panel dataset
│   └── processed/
│       ├── gap_log.csv                  # Audit log of all in-regime sampling gaps (> 1 day)
│       ├── cleaned_crypto_data.parquet  # Reindexed, 3-day capped daily panel (73,971 rows)
│       └── featured_crypto_data.parquet # Engineered features and forward volatility targets
├── notebooks/
│   └── 01_EDA_and_Statistical_Analysis.ipynb
├── src/
│   ├── __init__.py                      # Package initialization
│   ├── config.py                        # Centralized constants, paths, horizons, SEED=88
│   ├── data_preprocessing.py            # Regime truncation, 3-day calendar ffill, temporal split
│   ├── feature_engineering.py           # Feature transformer stubs (Garman-Klass, Parkinson, ATR)
│   ├── model_trainer.py                 # Out-of-sample RobustScaler & trainer stubs
│   ├── evaluator.py                     # Metric calculation stubs (RMSE, MAE, R2, MAPE)
│   └── utils.py                         # Structured logging, set_seed(88), parquet I/O
├── models/                              # Serialized model and scaler artifacts
├── app/app.py                           # Multi-tab Streamlit & Plotly Quantitative Terminal
├── docs/
│   ├── Data_Audit.md                    # In-depth dataset audit, threshold rules & NaN report
│   ├── Cadence_Audit.md                 # Sampling frequency audit, regime bounds & limitations
│   ├── HLD.md                           # High-Level System Architecture (Mermaid.js)
│   ├── LLD.md                           # Low-Level Component Specifications
│   ├── Pipeline_Architecture.md         # Zero-leakage temporal pipeline design
│   ├── EDA_Report.md                    # Statistical distribution & clustering findings
│   └── Final_Report.md                  # Model benchmark comparison and executive summary
├── tests/
│   ├── __init__.py
│   └── test_data_preprocessing.py       # 11 unit, temporal leakage, and calendar fill tests
├── Makefile                             # Automated build, test, and pipeline execution
├── requirements.txt                     # Pinned production dependencies
├── AGENT_RULES.md                       # Non-negotiable engineering constraints
└── README.md
```

---

## ⚡ Quick Start

### 1. Environment Setup
```bash
# Set up virtual environment and install dependencies
make setup
```

### 2. Run Data Preprocessing
```bash
# Truncate to daily regime, reindex to daily grid, forward-fill with 3-day cap, export parquet
make preprocess
```

### 3. Run Test Suite
```bash
# Execute unit, temporal leakage prevention, and calendar fill tests
make test
```

---

## 📊 Temporal Partitioning: Dates vs. Rows Distribution

To eliminate lookahead bias and future-information leakage, the panel dataset is partitioned **strictly by unique chronological dates** rather than randomized row shuffling (`train_test_split(shuffle=True)` is prohibited):

| Partition | Unique Dates (Calendar) | Date Range | Total Rows | Row Share | Rationale & Market Context |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train Set** | **2,286 dates (70.0%)** | `2013-05-05` to `2019-08-07` | **28,139** | **38.0%** | In-sample model fitting & feature scaling. Early crypto market expansion. |
| **Validation Set** | **490 dates (15.0%)** | `2019-08-08` to `2020-12-09` | **20,473** | **27.7%** | Out-of-time hyperparameter optimization (Optuna) and early stopping. Includes COVID crash. |
| **Test Set** | **490 dates (15.0%)** | `2020-12-10` to `2022-04-13` | **25,359** | **34.3%** | Completely unseen out-of-time evaluation. Under strict 7-return target rules, actual usable test window is `2020-12-10` to `2021-12-02` (7,141 valid targets across 141 dates; estimated ESS ~33–36 independent observations). |

*Boundary Purge Applied:* 7-day boundary purge drops 259 rows from Train and 343 rows from Validation to eliminate label leakage into subsequent splits. Retained rows: Train = 27,880 (27,575 valid targets); Val = 20,130 (17,307 valid targets); Test = 25,359 (7,141 valid targets).

### Why Row Shares (38.0% / 27.7% / 34.3%) Differ from Date Shares (70.0% / 15.0% / 15.0%)
Cryptocurrency panels are intrinsically **unbalanced over time**:
- In the early years (2013–2016), only 2 to 6 assets traded (e.g. Bitcoin, Litecoin, XRP, Dogecoin), producing few rows per calendar date.
- As the market matured between 2017 and 2021, over 45 new major assets launched (Ethereum, BNB, Cardano, Solana, Polkadot, Avalanche, etc.).
- Consequently, the final 30% of calendar dates (Validation and Test) contain 50+ simultaneous assets per day, concentrating ~62% of total panel rows in the most recent, liquid, and representative market epochs.

---

## 🔬 Core Engineering Principles
1. **Strict Panel Time-Series Grouping:** Every time-series operator (`shift`, `diff`, `rolling`, `pct_change`) is partitioned strictly by `df.groupby('crypto_name')` after sorting by `['crypto_name', 'date']` to prevent cross-asset contamination.
2. **True Daily Calendar Reindexing with 3-Day Cap:** In-regime data dropouts are resolved by reindexing each asset to a daily calendar grid and forward-filling prices and market capitalization capped strictly at **3 calendar days** (`is_imputed = True`). Volume is **never** forward-filled.
3. **Daily Regime Truncation (`<= 2022-04-13`):** To avoid corrupted rolling volatility from upstream weekly sampling dropouts in late 2022, the modeling window terminates at `2022-04-13` (Option A). Assets with $< 60$ observations in this window (`Aptos`, `ApeCoin`, `Chain`) are pruned.
4. **Out-of-Sample Scaler Isolation:** `RobustScaler` is fitted solely on the training partition and applied out-of-sample to validation and test sets.
5. **Numerical Stability:** All ratio denominators incorporate $\epsilon = 10^{-8}$; infinities are converted to `NaN`.
