# Low-Level Design (LLD): Cryptocurrency Volatility Forecasting

## 1. Module Specifications

### 1.1 `src/config.py`
Defines all system-wide constants, file paths, column aliases, numerical tolerances, and hyperparameter grids:
- `SEED = 88`
- `TRAIN_SPLIT_RATIO = 0.70`, `VAL_SPLIT_RATIO = 0.15`, `TEST_SPLIT_RATIO = 0.15`
- `TARGET_HORIZON_DAYS = 7`, `ANNUALIZATION_FACTOR = sqrt(365)`
- `EPSILON = 1e-8`
- `MIN_CONTIGUOUS_DAYS = 60`, `MAX_FFILL_LIMIT = 3`

### 1.2 `src/data_preprocessing.py`
- `load_raw_dataset(file_path: Path) -> pd.DataFrame`: Reads raw CSV.
- `standardize_columns(df: pd.DataFrame) -> pd.DataFrame`: Drops index/timestamp and maps columns.
- `clean_dataset(df: pd.DataFrame, min_contiguous_days: int, max_ffill_limit: int) -> pd.DataFrame`: Implements group-wise cleaning and drops illiquid assets.
- `split_chronologically(df: pd.DataFrame, ...) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`: Splits unique dates chronologically and asserts non-overlapping boundaries.
- `save_cleaned_data(df: pd.DataFrame, output_path: Path) -> None`: Exports to Parquet.

### 1.3 `src/feature_engineering.py`
- Group-wise computation of log returns: $r_t = \ln(C_t / C_{t-1})$.
- Parkinson Volatility: $\sigma_{\text{Parkinson}} = \sqrt{\frac{1}{4 W \ln 2} \sum \ln^2(H/L)}$.
- Garman-Klass Volatility: $\sigma_{\text{GK}} = \sqrt{\frac{1}{W} \sum [0.5 \ln^2(H/L) - (2\ln 2 - 1)\ln^2(C/O)]}$.
- Normalized ATR, Bollinger Band Width, Liquidity Turnover ($Volume / (MarketCap + \epsilon)$).
- Forward-looking target variable: $y_t = \sigma_{t+7, 7}$ shifted backward by 7 days.

### 1.4 `src/model_trainer.py`
- Scaler fitting: `RobustScaler.fit()` on train partition only.
- Model registry: Naive Historical Persistence, Ridge/Lasso, Random Forest, LightGBM, XGBoost.
- Optuna Bayesian Search: 30 trials minimizing out-of-time validation RMSE.

### 1.5 `src/evaluator.py`
- Error metrics: RMSE, MAE, R², MAPE.
- Regime segmentation: Categorization into Low, Moderate, High, and Extreme volatility bins.
- TreeExplainer SHAP integration.

### 1.6 `src/utils.py`
- `get_logger(name: str) -> logging.Logger`: Structured timestamped logging.
- `set_seed(seed: int) -> None`: Global pseudo-random number synchronization.
- Parquet serialization helpers.
