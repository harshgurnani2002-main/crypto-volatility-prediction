"""Model Training and Hyperparameter Tuning Module.

Implements baseline persistence, Ridge/Lasso, Random Forest, LightGBM, and
XGBoost regressors with Optuna optimization.
(Detailed implementation to be completed in Phase 4).
"""

from typing import Any, Dict, Optional, Tuple
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.config import FEATURE_SCALER_PATH, SEED
from src.utils import get_logger

logger = get_logger(__name__)


def fit_feature_scaler(
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> Tuple[RobustScaler, pd.DataFrame]:
    """Fits RobustScaler strictly on the training partition and transforms it.

    Ensures zero leakage into validation or test sets.

    Args:
        train_df: Chronological training partition.
        feature_cols: List of numerical feature column names to scale.

    Returns:
        Tuple of (fitted RobustScaler instance, scaled training DataFrame).
    """
    logger.info("Fitting RobustScaler on %d training rows", len(train_df))
    scaler = RobustScaler()
    train_scaled = train_df.copy()
    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    return scaler, train_scaled


def transform_features(
    df: pd.DataFrame,
    scaler: RobustScaler,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Transforms out-of-sample data using an already-fitted feature scaler.

    Args:
        df: Validation or test partition.
        scaler: Already-fitted RobustScaler from training split.
        feature_cols: List of numerical feature column names to scale.

    Returns:
        DataFrame with scaled features.
    """
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.transform(df[feature_cols])
    return df_scaled
