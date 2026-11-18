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


def test_y1_evaluable_subset_bias_matches_docs() -> None:
    """Y6: Volatility comparison between full target-valid rows and evaluable rows matches docs."""
    from pathlib import Path
    features_df = pd.read_parquet(FEATURES_PRIMARY_PATH)
    test_primary = features_df[features_df["split"] == "test"]
    all_tgt = test_primary[test_primary["target"].notna()]
    eval_df = pd.read_csv("data/processed/evaluable_test_primary.csv")

    assert len(all_tgt) == 6436, f"Expected 6436 target-valid test rows, got {len(all_tgt)}"
    assert len(eval_df) == 3045, f"Expected 3045 evaluable rows, got {len(eval_df)}"

    med_all = float(all_tgt["target"].median())
    q90_all = float(all_tgt["target"].quantile(0.90))
    rv7_all = float(all_tgt["rv_7"].dropna().mean())

    med_eval = float(eval_df["target"].median())
    q90_eval = float(eval_df["target"].quantile(0.90))
    rv7_eval = float(eval_df["rv_7"].dropna().mean())

    assert np.isclose(med_all, 1.194860, atol=1e-4)
    assert np.isclose(q90_all, 2.386449, atol=1e-4)
    assert np.isclose(rv7_all, 1.320217, atol=1e-4)

    assert np.isclose(med_eval, 1.272110, atol=1e-4)
    assert np.isclose(q90_eval, 2.239431, atol=1e-4)
    assert np.isclose(rv7_eval, 1.345061, atol=1e-4)

    # Documentation check
    doc_text = Path("docs/Model_Results.md").read_text()
    assert "1.1949" in doc_text
    assert "1.2721" in doc_text
    assert "2.3864" in doc_text
    assert "2.2394" in doc_text


def test_y1_direction_statements_match_computed_differences() -> None:
    """Z6: Asserts that target median and rv_7 mean are higher in evaluable than all-target-valid, while 90th percentile is lower."""
    from pathlib import Path
    features_df = pd.read_parquet(FEATURES_PRIMARY_PATH)
    test_primary = features_df[features_df["split"] == "test"]
    all_tgt = test_primary[test_primary["target"].notna()]
    eval_df = pd.read_csv("data/processed/evaluable_test_primary.csv")

    diff_med = eval_df["target"].median() - all_tgt["target"].median()
    diff_mean_rv7 = eval_df["rv_7"].mean() - all_tgt["rv_7"].dropna().mean()
    diff_q90 = eval_df["target"].quantile(0.90) - all_tgt["target"].quantile(0.90)

    assert diff_med > 0, f"Expected evaluable target median to be higher, got diff={diff_med}"
    assert diff_mean_rv7 > 0, f"Expected evaluable rv_7 mean to be higher, got diff={diff_mean_rv7}"
    assert diff_q90 < 0, f"Expected evaluable target 90th percentile to be lower, got diff={diff_q90}"

    # Verify docs contain exact direction wording
    doc_text = Path("docs/Model_Results.md").read_text()
    assert "median and mean are higher" in doc_text
    assert "90th percentile is lower" in doc_text


def test_z2_effective_block_rule_verdicts_in_docs() -> None:
    """AA6: Asserts that block-length sensitivity verdicts in docs match the >=5 effective block rule."""
    from pathlib import Path
    doc_text = Path("docs/Model_Results.md").read_text()

    # L=7 is informative (9.7 effective blocks >= 5)
    assert "9.7" in doc_text
    assert "Informative" in doc_text

    # L=14 is uninformative (4.9 effective blocks < 5)
    assert "4.9" in doc_text
    assert "Uninformative" in doc_text

    # L=30 is uninformative (2.3 effective blocks < 5)
    assert "2.3" in doc_text
