"""Model Evaluation and Explainability Module.

Computes RMSE, MAE, R2, MAPE, regime accuracy, and generates SHAP explanations.
(Detailed implementation to be completed in Phase 5).
"""

from typing import Dict
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import get_logger

logger = get_logger(__name__)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Calculates core quantitative regression metrics.

    Args:
        y_true: Ground truth target values.
        y_pred: Model predictions.

    Returns:
        Dictionary containing RMSE, MAE, R2, and MAPE metrics.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100.0)

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
    }
    logger.info("Evaluation metrics: %s", metrics)
    return metrics
