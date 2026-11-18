"""Unit tests for baseline modeling pipeline integrity (M7).

Validates:
1. Test rows used in evaluation match evaluable_test_primary.csv keys exactly.
2. Feature scaler statistics match training-only median and IQR.
3. No training row's forward target window reaches any validation date.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    FEATURES_PRIMARY_PATH,
    FEATURE_SCALER_PATH,
    TARGET_HORIZON_DAYS,
)
from src.feature_engineering import FEATURE_COLUMNS
from src.model_training import PREDICTIONS_TEST_PATH, get_modeling_splits


@pytest.fixture(scope="module")
def modeling_splits():
    return get_modeling_splits()


def test_evaluable_test_rows_match_predictions_keys(
    modeling_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]],
) -> None:
    """M7-1: Test rows used in M4 evaluation must match evaluable_test_primary.csv on keys."""
    _, _, test_df, _ = modeling_splits
    eval_csv = pd.read_csv("data/processed/evaluable_test_primary.csv")
    preds_csv = pd.read_csv(PREDICTIONS_TEST_PATH)

    assert len(test_df) == 3045, f"Expected 3045 test rows, got {len(test_df)}"
    assert len(eval_csv) == 3045, f"Expected 3045 eval rows, got {len(eval_csv)}"
    assert len(preds_csv) == 3045, f"Expected 3045 pred rows, got {len(preds_csv)}"

    test_keys = set(zip(test_df["crypto_name"], test_df["date"].dt.strftime("%Y-%m-%d")))
    eval_keys = set(zip(eval_csv["crypto_name"], eval_csv["date"]))
    pred_keys = set(zip(preds_csv["crypto_name"], preds_csv["date"]))

    assert test_keys == eval_keys, "Mismatch between model test split and evaluable_test_primary.csv"
    assert test_keys == pred_keys, "Mismatch between model test split and predictions_test_primary.csv"


def test_scaler_statistics_fitted_on_training_rows_only(
    modeling_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]],
) -> None:
    """M7-2: RobustScaler center and scale must strictly match training-only median and IQR."""
    train_df, _, _, _ = modeling_splits
    scaler = joblib.load(FEATURE_SCALER_PATH)

    X_train = train_df[FEATURE_COLUMNS]
    expected_center = X_train.median(axis=0).values
    q75 = X_train.quantile(0.75, axis=0).values
    q25 = X_train.quantile(0.25, axis=0).values
    expected_scale = q75 - q25

    assert np.allclose(scaler.center_, expected_center, rtol=1e-5), (
        "Scaler center_ does not match training-only median"
    )
    assert np.allclose(scaler.scale_, expected_scale, rtol=1e-5), (
        "Scaler scale_ does not match training-only IQR"
    )


def test_no_training_row_target_window_reaches_validation_date(
    modeling_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]],
) -> None:
    """M7-3: No training row's target window (t + 7d) may reach or cross min_val_date."""
    train_df, _, _, _ = modeling_splits
    min_val_date = pd.Timestamp("2019-08-08")

    horizon_dates = train_df["date"] + pd.Timedelta(days=TARGET_HORIZON_DAYS)
    violating = train_df[horizon_dates >= min_val_date]

    assert len(violating) == 0, (
        f"{len(violating)} training rows have forward target horizon reaching validation date {min_val_date}"
    )


def test_no_forbidden_columns_in_feature_list() -> None:
    """X8-1: Forbidden columns must never appear in FEATURE_COLUMNS."""
    forbidden_exact = {
        "segment_id",
        "split",
        "coin_group",
        "all_evaluable",
        "target",
        "target_sens",
        "ym",
        "date",
        "crypto_name",
        "source",
    }
    violating = [
        c for c in FEATURE_COLUMNS if c in forbidden_exact or c.startswith("is_")
    ]
    assert not violating, f"Forbidden columns present in FEATURE_COLUMNS: {violating}"


def test_evaluable_run_count_matches_docs() -> None:
    """X8-2: Contiguous date run count in evaluable_test_primary.csv must match documentation."""
    eval_csv = pd.read_csv("data/processed/evaluable_test_primary.csv")
    eval_dates = sorted(pd.to_datetime(eval_csv["date"]).unique())
    runs = []
    cur_run = [eval_dates[0]]
    for d in eval_dates[1:]:
        if (d - cur_run[-1]).days == 1:
            cur_run.append(d)
        else:
            runs.append(cur_run)
            cur_run = [d]
    runs.append(cur_run)
    computed_run_count = len(runs)
    assert computed_run_count == 9, f"Expected 9 contiguous runs, got {computed_run_count}"

    # Documentation check
    from pathlib import Path
    doc_path = Path("docs/Model_Results.md")
    assert doc_path.exists(), "docs/Model_Results.md does not exist"
    doc_text = doc_path.read_text()
    assert "9 contiguous runs" in doc_text or "9 contiguous date runs" in doc_text, (
        "docs/Model_Results.md does not document 9 contiguous runs"
    )
