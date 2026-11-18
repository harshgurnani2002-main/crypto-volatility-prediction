"""Model training and evaluation pipeline for primary coin group.

Quantitative Contracts:
- Strictly primary coin group (48 assets).
- Chronological train (<= 2019-08-07) purged of rows whose 7-day target window reaches validation.
- Chronological val (2019-08-08 to 2020-12-09) purged of rows whose 7-day target window reaches test.
- Strict non-NaN subsetting on features and target.
- RobustScaler fitted on training features only.
- Hyperparameter selection strictly on validation set.
- Evaluation strictly on 3,045 Option A evaluable test rows.
- Contiguous date run block bootstrap (1,000 resamples, seed 88).
"""

from __future__ import annotations

import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

from src.config import (
    FEATURES_PRIMARY_PATH,
    FEATURE_SCALER_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    SPLIT_TRAIN_END_DATE,
    SPLIT_VAL_END_DATE,
    TARGET_HORIZON_DAYS,
)
from src.feature_engineering import FEATURE_COLUMNS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

PREDICTIONS_TEST_PATH = PROCESSED_DATA_DIR / "predictions_test_primary.csv"
RIDGE_MODEL_PATH = MODELS_DIR / "ridge_model.joblib"
HGB_MODEL_PATH = MODELS_DIR / "hgb_model.joblib"


def get_modeling_splits(
    parquet_path: Path | str = FEATURES_PRIMARY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Loads features_primary.parquet and returns clean, purged train, val, and test DataFrames."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])

    cols_needed = FEATURE_COLUMNS + ["target"]

    # 1. Train
    train_mask = (df["split"] == "train") & (df["date"] <= SPLIT_TRAIN_END_DATE)
    train_raw = df[train_mask].copy()
    n_train_initial = len(train_raw)

    min_val_date = pd.Timestamp("2019-08-08")
    train_purge_mask = (train_raw["date"] + pd.Timedelta(days=TARGET_HORIZON_DAYS)) >= min_val_date
    n_train_purged = int(train_purge_mask.sum())
    train_after_purge = train_raw[~train_purge_mask].copy()
    n_train_post_purge = len(train_after_purge)

    train_clean = train_after_purge.dropna(subset=cols_needed).reset_index(drop=True)
    n_train_clean = len(train_clean)

    # 2. Val
    val_raw = df[df["split"] == "val"].copy()
    n_val_initial = len(val_raw)

    min_test_date = pd.Timestamp("2020-12-10")
    val_purge_mask = (val_raw["date"] + pd.Timedelta(days=TARGET_HORIZON_DAYS)) >= min_test_date
    n_val_purged = int(val_purge_mask.sum())
    val_after_purge = val_raw[~val_purge_mask].copy()
    n_val_post_purge = len(val_after_purge)

    val_clean = val_after_purge.dropna(subset=cols_needed).reset_index(drop=True)
    n_val_clean = len(val_clean)

    # 3. Test
    test_raw = df[df["split"] == "test"].copy()
    test_clean = test_raw.dropna(subset=cols_needed).reset_index(drop=True)
    n_test_clean = len(test_clean)

    counts = {
        "train_initial": n_train_initial,
        "train_purged": n_train_purged,
        "train_post_purge": n_train_post_purge,
        "train_clean": n_train_clean,
        "val_initial": n_val_initial,
        "val_purged": n_val_purged,
        "val_post_purge": n_val_post_purge,
        "val_clean": n_val_clean,
        "test_clean": n_test_clean,
    }
    return train_clean, val_clean, test_clean, counts


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def run_block_bootstrap(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_pers: np.ndarray,
    pred_ridge: np.ndarray,
    pred_hgb: np.ndarray,
    n_boot: int = 1000,
    seed: int = 88,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Block bootstrap resampling contiguous calendar date runs."""
    dates = sorted(test_df["date"].unique())
    runs: list[list[pd.Timestamp]] = []
    cur_run = [dates[0]]
    for d in dates[1:]:
        if (d - cur_run[-1]).days == 1:
            cur_run.append(d)
        else:
            runs.append(cur_run)
            cur_run = [d]
    runs.append(cur_run)

    run_indices = [np.where(test_df["date"].isin(r))[0] for r in runs]
    rng = np.random.RandomState(seed)

    boot_rmse: dict[str, list[float]] = {k: [] for k in ["pers", "ridge", "hgb", "diff_ridge", "diff_hgb"]}
    boot_mae: dict[str, list[float]] = {k: [] for k in ["pers", "ridge", "hgb", "diff_ridge", "diff_hgb"]}

    for _ in range(n_boot):
        sample_run_idx = rng.choice(len(runs), size=len(runs), replace=True)
        sample_idx = np.concatenate([run_indices[i] for i in sample_run_idx])

        yt = y_true[sample_idx]
        p_p = pred_pers[sample_idx]
        p_r = pred_ridge[sample_idx]
        p_h = pred_hgb[sample_idx]

        r_p = float(np.sqrt(mean_squared_error(yt, p_p)))
        r_r = float(np.sqrt(mean_squared_error(yt, p_r)))
        r_h = float(np.sqrt(mean_squared_error(yt, p_h)))

        m_p = float(mean_absolute_error(yt, p_p))
        m_r = float(mean_absolute_error(yt, p_r))
        m_h = float(mean_absolute_error(yt, p_h))

        boot_rmse["pers"].append(r_p)
        boot_rmse["ridge"].append(r_r)
        boot_rmse["hgb"].append(r_h)
        boot_rmse["diff_ridge"].append(r_r - r_p)
        boot_rmse["diff_hgb"].append(r_h - r_p)

        boot_mae["pers"].append(m_p)
        boot_mae["ridge"].append(m_r)
        boot_mae["hgb"].append(m_h)
        boot_mae["diff_ridge"].append(m_r - m_p)
        boot_mae["diff_hgb"].append(m_h - m_p)

    out: dict[str, dict[str, tuple[float, float]]] = {}
    for k in boot_rmse:
        r_ci = np.percentile(boot_rmse[k], [2.5, 97.5])
        m_ci = np.percentile(boot_mae[k], [2.5, 97.5])
        out[k] = {
            "RMSE_95CI": (float(r_ci[0]), float(r_ci[1])),
            "MAE_95CI": (float(m_ci[0]), float(m_ci[1])),
        }
    return out


def train_and_evaluate() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, counts = get_modeling_splits()
    logger.info("Split counts: %s", counts)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"].values
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["target"].values
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"].values

    # Fit RobustScaler on training only
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, FEATURE_SCALER_PATH)
    logger.info("Saved feature scaler to %s", FEATURE_SCALER_PATH)

    # 1. Persistence Baseline
    pred_pers_val = val_df["rv_7"].values
    pred_pers_test = test_df["rv_7"].values

    # 2. Ridge Regression
    best_alpha = 1.0
    best_ridge_val_rmse = float("inf")
    alpha_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    for alpha in alpha_grid:
        r = Ridge(alpha=alpha, random_state=88)
        r.fit(X_train_scaled, y_train)
        preds = r.predict(X_val_scaled)
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        if rmse < best_ridge_val_rmse:
            best_ridge_val_rmse = rmse
            best_alpha = alpha

    ridge_model = Ridge(alpha=best_alpha, random_state=88)
    ridge_model.fit(X_train_scaled, y_train)
    joblib.dump(ridge_model, RIDGE_MODEL_PATH)
    pred_ridge_val = ridge_model.predict(X_val_scaled)
    pred_ridge_test = ridge_model.predict(X_test_scaled)
    logger.info("Ridge selected alpha=%.1f (val RMSE=%.4f)", best_alpha, best_ridge_val_rmse)

    # 3. HistGradientBoostingRegressor
    best_hgb_params = {}
    best_hgb_val_rmse = float("inf")
    for lr in [0.03, 0.05, 0.1]:
        for max_iter in [50, 100]:
            for max_leaf_nodes in [15, 31]:
                for min_samples_leaf in [20, 50]:
                    h = HistGradientBoostingRegressor(
                        learning_rate=lr, max_iter=max_iter,
                        max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                        random_state=88
                    )
                    h.fit(X_train, y_train)
                    preds = h.predict(X_val)
                    rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
                    if rmse < best_hgb_val_rmse:
                        best_hgb_val_rmse = rmse
                        best_hgb_params = {
                            "learning_rate": lr, "max_iter": max_iter,
                            "max_leaf_nodes": max_leaf_nodes, "min_samples_leaf": min_samples_leaf
                        }

    hgb_model = HistGradientBoostingRegressor(**best_hgb_params, random_state=88)
    hgb_model.fit(X_train, y_train)
    joblib.dump(hgb_model, HGB_MODEL_PATH)
    pred_hgb_val = hgb_model.predict(X_val)
    pred_hgb_test = hgb_model.predict(X_test)
    logger.info("HGB selected params=%s (val RMSE=%.4f)", best_hgb_params, best_hgb_val_rmse)

    # Metrics
    val_metrics = {
        "Persistence": compute_metrics(y_val, pred_pers_val),
        "Ridge": compute_metrics(y_val, pred_ridge_val),
        "HistGradientBoosting": compute_metrics(y_val, pred_hgb_val),
    }
    test_metrics = {
        "Persistence": compute_metrics(y_test, pred_pers_test),
        "Ridge": compute_metrics(y_test, pred_ridge_test),
        "HistGradientBoosting": compute_metrics(y_test, pred_hgb_test),
    }

    # Block Bootstrap
    bootstrap_results = run_block_bootstrap(
        test_df, y_test, pred_pers_test, pred_ridge_test, pred_hgb_test,
        n_boot=1000, seed=88
    )

    # Save predictions
    preds_df = pd.DataFrame({
        "crypto_name": test_df["crypto_name"],
        "date": test_df["date"].dt.strftime("%Y-%m-%d"),
        "actual": y_test,
        "pred_persistence": pred_pers_test,
        "pred_ridge": pred_ridge_test,
        "pred_hist_gradient_boosting": pred_hgb_test,
    })
    preds_df.to_csv(PREDICTIONS_TEST_PATH, index=False)
    logger.info("Saved test predictions to %s (%d rows)", PREDICTIONS_TEST_PATH, len(preds_df))

    return {
        "counts": counts,
        "best_ridge_alpha": best_alpha,
        "best_hgb_params": best_hgb_params,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "bootstrap": bootstrap_results,
    }


if __name__ == "__main__":
    train_and_evaluate()
