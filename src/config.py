"""Central Configuration Module for Cryptocurrency Volatility Prediction.

Holds all project constants, directory paths, column mappings, time horizons,
window sizes, and numerical stability parameters.
"""

from pathlib import Path
from typing import Dict, List

# -------------------------------------------------------------------------
# REPRODUCIBILITY
# -------------------------------------------------------------------------
SEED: int = 88

# -------------------------------------------------------------------------
# DIRECTORY PATHS
# -------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RAW_DATA_PATH: Path = RAW_DATA_DIR / "dataset.csv"
EXTERNAL_DATA_DIR: Path = RAW_DATA_DIR / "external"
EXTERNAL_MANIFEST_PATH: Path = EXTERNAL_DATA_DIR / "MANIFEST.csv"
EXTERNAL_RAW_DATA_PATH: Path = EXTERNAL_DATA_DIR / "external_dataset_raw.csv"

# Primary Frozen Baseline Dataset (v1) - AUTHORIZED MODELING INPUT
CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_crypto_data.parquet"
MANIFEST_V1_PATH: Path = PROCESSED_DATA_DIR / "MANIFEST_v1.csv"

# External Data Expansion (v2) - PROHIBITED FROM MODELING INPUTS (AUDIT / EVALUATION ONLY)
USE_V2_IN_MODELING: bool = False
CLEANED_DATA_V2_PATH: Path = PROCESSED_DATA_DIR / "cleaned_crypto_data_v2.parquet"

FEATURED_DATA_PATH: Path = PROCESSED_DATA_DIR / "featured_crypto_data.parquet"
GAP_LOG_PATH: Path = PROCESSED_DATA_DIR / "gap_log.csv"
COIN_SEGMENTS_PATH: Path = PROCESSED_DATA_DIR / "coin_segments.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_volatility_model.joblib"
FEATURE_SCALER_PATH: Path = MODELS_DIR / "feature_scaler.joblib"
SHAP_EXPLAINER_PATH: Path = MODELS_DIR / "shap_explainer.joblib"

DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# -------------------------------------------------------------------------
# SCHEMA & COLUMN MAPPINGS
# -------------------------------------------------------------------------
RAW_TO_CANONICAL_COLUMNS: Dict[str, str] = {
    "Unnamed: 0": "raw_index",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "marketCap": "market_cap",
    "timestamp": "timestamp",
    "crypto_name": "crypto_name",
    "date": "date",
}

COLUMNS_TO_DROP: List[str] = ["raw_index", "timestamp", "Unnamed: 0"]

CANONICAL_COLUMNS: List[str] = [
    "crypto_name",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "market_cap",
    "is_observed",
    "is_imputed",
    "is_gap_unfilled",
    "is_interpolated_mcap",
    "is_quantized_price",
]

PRICE_COLUMNS: List[str] = ["open", "high", "low", "close"]
NUMERIC_COLUMNS: List[str] = ["open", "high", "low", "close", "volume", "market_cap"]

# -------------------------------------------------------------------------
# DATA PREPROCESSING & CADENCE CONSTRAINTS (Option A: Daily Regime)
# -------------------------------------------------------------------------
REGIME_CUTOFF_DATE: str = "2022-04-13"
MIN_OBSERVATIONS_THRESHOLD: int = 60
MAX_CALENDAR_FILL_DAYS: int = 3

# -------------------------------------------------------------------------
# CHRONOLOGICAL SPLIT RATIOS (Zero Leakage)
# -------------------------------------------------------------------------
TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15

# Canonical Chronological Split Boundaries (Fixed Daily Grid Dates)
SPLIT_TRAIN_END_DATE: str = "2019-08-07"
SPLIT_VAL_END_DATE: str = "2020-12-09"
SPLIT_TEST_START_DATE: str = "2020-12-10"
SPLIT_TEST_END_DATE: str = "2022-04-13"

# -------------------------------------------------------------------------
# QUANTITATIVE HORIZONS & WINDOW SIZES
# -------------------------------------------------------------------------
TARGET_HORIZON_DAYS: int = 7
ANNUALIZATION_FACTOR: float = 365.0 ** 0.5  # sqrt(365) for 24/7/365 crypto markets

VOLATILITY_WINDOWS: List[int] = [7, 14, 21, 30]
MOMENTUM_WINDOWS: List[int] = [7, 14, 30]
VOLUME_SMA_WINDOW: int = 20
BOLLINGER_WINDOW: int = 20
BOLLINGER_STD_DEV: float = 2.0
ATR_WINDOW: int = 14

# -------------------------------------------------------------------------
# NUMERICAL STABILITY
# -------------------------------------------------------------------------
EPSILON: float = 1e-8
