"""Unit and Temporal Integrity Tests for Preprocessing and Engineering Rules.

Enforces zero data leakage, chronological partitioning, panel grouping isolation,
calendar-day forward fill caps, volume non-imputation, observation thresholding,
and mutually exclusive status flags (is_observed, is_imputed, is_gap_unfilled).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler

from src.config import SEED
from src.data_preprocessing import (
    clean_dataset,
    compute_clean_forward_target,
    compute_clean_log_returns,
    compute_turnover,
    filter_by_observation_threshold,
    purge_split_boundaries,
    reindex_and_impute_daily_grid,
    split_chronologically,
    standardize_columns,
    truncate_to_daily_regime,
)
from src.model_trainer import fit_feature_scaler, transform_features
from src.utils import set_seed


def test_sorting_and_grouping_prevents_cross_asset_leakage() -> None:
    """Verifies that time-series operations within one coin never read another coin's data."""
    dates = pd.date_range("2021-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "crypto_name": ["CoinA"] * 5 + ["CoinB"] * 5,
        "date": list(dates) + list(dates),
        "open": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0, 110.0, 120.0, 130.0, 140.0],
        "high": [11.0, 12.0, 13.0, 14.0, 15.0, 105.0, 115.0, 125.0, 135.0, 145.0],
        "low": [9.0, 10.0, 11.0, 12.0, 13.0, 95.0, 105.0, 115.0, 125.0, 135.0],
        "close": [10.5, 11.5, 12.5, 13.5, 14.5, 102.0, 112.0, 122.0, 132.0, 142.0],
        "volume": [1000.0] * 10,
        "market_cap": [50000.0] * 10,
    })

    # Naive shift (without grouping) causes cross-asset contamination
    naive_shifted = df["close"].shift(1)
    assert naive_shifted.iloc[5] == 14.5, "Expected naive shift to exhibit cross-asset leakage"

    # Strict panel grouped shift
    grouped_shifted = df.groupby("crypto_name")["close"].shift(1)
    assert pd.isna(grouped_shifted.iloc[5]), (
        "Grouped shift leaked across asset boundary! CoinB index 0 must be NaN."
    )


def test_chronological_split_no_overlap_and_no_shuffling() -> None:
    """Verifies chronological splitting has zero date overlap and preserves temporal order."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "crypto_name": ["Bitcoin"] * 100,
        "date": dates,
        "open": np.linspace(100, 200, 100),
        "high": np.linspace(105, 205, 100),
        "low": np.linspace(95, 195, 100),
        "close": np.linspace(102, 202, 100),
        "volume": [1000.0] * 100,
        "market_cap": [100000.0] * 100,
        "is_observed": [True] * 100,
        "is_imputed": [False] * 100,
        "is_gap_unfilled": [False] * 100,
    })

    train_df, val_df, test_df = split_chronologically(df, 0.70, 0.15, 0.15)

    # Date disjointness
    train_dates = set(train_df["date"])
    val_dates = set(val_df["date"])
    test_dates = set(test_df["date"])

    assert train_dates.isdisjoint(val_dates), "Train and Validation date sets intersect!"
    assert val_dates.isdisjoint(test_dates), "Validation and Test date sets intersect!"
    assert train_dates.isdisjoint(test_dates), "Train and Test date sets intersect!"

    # Strict temporal ordering
    assert train_df["date"].max() < val_df["date"].min(), (
        f"Train max date {train_df['date'].max()} >= Val min date {val_df['date'].min()}"
    )
    assert val_df["date"].max() < test_df["date"].min(), (
        f"Val max date {val_df['date'].max()} >= Test min date {test_df['date'].min()}"
    )

    # Monotonicity check (no shuffling)
    assert train_df["date"].is_monotonic_increasing, "Train split was shuffled!"
    assert val_df["date"].is_monotonic_increasing, "Val split was shuffled!"
    assert test_df["date"].is_monotonic_increasing, "Test split was shuffled!"


def test_zero_and_negative_price_and_inf_handling() -> None:
    """Verifies that non-positive prices/market-caps and infinities are converted to NaN."""
    dates = pd.date_range("2021-01-01", periods=65, freq="D")
    df = pd.DataFrame({
        "crypto_name": ["AssetX"] * 65,
        "date": dates,
        "open": [10.0] * 60 + [0.0, -2.0, 10.0, 10.0, 10.0],
        "high": [12.0] * 65,
        "low": [8.0] * 60 + [-1.0, 0.0, 8.0, 8.0, 8.0],
        "close": [11.0] * 65,
        "volume": [500.0] * 65,
        "market_cap": [10000.0] * 60 + [0.0, -100.0, np.inf, 10000.0, 10000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=0)

    # Indices 60 and 61 for open and low must be NaN
    assert pd.isna(cleaned.loc[60, "open"]), "Zero open price was not replaced with NaN"
    assert pd.isna(cleaned.loc[61, "open"]), "Negative open price was not replaced with NaN"
    assert pd.isna(cleaned.loc[60, "low"]), "Negative low price was not replaced with NaN"
    assert pd.isna(cleaned.loc[61, "low"]), "Zero low price was not replaced with NaN"
    # Market cap zeros, negatives, and infs must be NaN
    assert pd.isna(cleaned.loc[60, "market_cap"]), "Zero market cap was not replaced with NaN"
    assert pd.isna(cleaned.loc[61, "market_cap"]), "Negative market cap was not replaced with NaN"
    assert pd.isna(cleaned.loc[62, "market_cap"]), "Infinite market cap was not replaced with NaN"


def test_forward_fill_never_crosses_coin_boundaries() -> None:
    """Verifies that group forward-filling never bleeds values from one coin into another."""
    dates = pd.date_range("2021-01-01", periods=65, freq="D")
    df = pd.DataFrame({
        "crypto_name": ["CoinOne"] * 65 + ["CoinTwo"] * 65,
        "date": list(dates) + list(dates),
        "open": [50.0] * 64 + [999.0] + [0.0] + [50.0] * 64,  # CoinTwo starts with 0.0 -> NaN
        "high": [60.0] * 130,
        "low": [40.0] * 130,
        "close": [55.0] * 130,
        "volume": [1000.0] * 130,
        "market_cap": [100000.0] * 130,
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)

    # CoinTwo row 0 had 0.0 open price, which becomes NaN.
    # It must NOT be forward-filled with CoinOne's last open price (999.0)!
    cointwo_first_row = cleaned[cleaned["crypto_name"] == "CoinTwo"].iloc[0]
    assert pd.isna(cointwo_first_row["open"]), (
        f"Forward-fill leaked across coin boundaries! "
        f"CoinTwo open was filled with {cointwo_first_row['open']} instead of remaining NaN."
    )


def test_scaler_not_fitted_on_validation_or_test_data() -> None:
    """Verifies RobustScaler statistics are computed ONLY on training split using sentinel test value."""
    train_df = pd.DataFrame({
        "feature_a": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        "feature_b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })

    # Test partition with an extreme sentinel outlier (1,000,000.0)
    test_df = pd.DataFrame({
        "feature_a": [1000000.0, 2000000.0],
        "feature_b": [500000.0, 900000.0],
    })

    scaler, train_scaled = fit_feature_scaler(train_df, ["feature_a", "feature_b"])

    # Center must equal median of training distribution (15.0 for feature_a, 3.5 for feature_b)
    expected_median_a = float(np.median(train_df["feature_a"]))
    expected_median_b = float(np.median(train_df["feature_b"]))

    assert np.isclose(scaler.center_[0], expected_median_a), (
        f"Scaler center {scaler.center_[0]} does not match train median {expected_median_a}"
    )
    assert np.isclose(scaler.center_[1], expected_median_b), (
        f"Scaler center {scaler.center_[1]} does not match train median {expected_median_b}"
    )

    # Transform test without fitting
    test_scaled = transform_features(test_df, scaler, ["feature_a", "feature_b"])
    assert np.isclose(scaler.center_[0], expected_median_a), "Scaler was contaminated by test data!"
    assert test_scaled["feature_a"].iloc[0] > 1000.0, "Test data was not scaled using train parameters"


def test_fixed_seed_reproducibility() -> None:
    """Verifies that fixing SEED produces bitwise identical pseudo-random outputs across runs."""
    set_seed(SEED)
    sample_run1 = np.random.normal(loc=0.0, scale=1.0, size=1000)

    set_seed(SEED)
    sample_run2 = np.random.normal(loc=0.0, scale=1.0, size=1000)

    np.testing.assert_array_equal(
        sample_run1,
        sample_run2,
        err_msg="Seed 88 did not produce identical arrays across identical runs",
    )


def test_illiquid_micro_history_asset_filtering() -> None:
    """Verifies that cryptocurrencies with fewer than 60 observations are pruned."""
    dates_short = pd.date_range("2022-01-01", periods=10, freq="D")
    dates_long = pd.date_range("2021-01-01", periods=75, freq="D")

    df = pd.DataFrame({
        "crypto_name": ["ShortCoin"] * 10 + ["LongCoin"] * 75,
        "date": list(dates_short) + list(dates_long),
        "open": [10.0] * 85,
        "high": [11.0] * 85,
        "low": [9.0] * 85,
        "close": [10.5] * 85,
        "volume": [1000.0] * 85,
        "market_cap": [50000.0] * 85,
    })

    filtered, dropped = filter_by_observation_threshold(df, min_observations=60)

    assert "ShortCoin" in dropped, "ShortCoin (<60 days) was not identified as dropped!"
    assert "ShortCoin" not in filtered["crypto_name"].unique(), "ShortCoin was not removed!"
    assert "LongCoin" in filtered["crypto_name"].unique(), "LongCoin was incorrectly removed!"
    assert len(filtered) == 75, f"Expected 75 rows, got {len(filtered)}"


def test_calendar_day_cap_respected_on_irregular_gap_fixture() -> None:
    """Verifies that forward-fill respects the 3-calendar-day cap on irregular gap fixtures."""
    df = pd.DataFrame({
        "crypto_name": ["IrregularCoin"] * 3,
        "date": pd.to_datetime(["2021-01-01", "2021-01-03", "2021-01-08"]),
        "open": [100.0, 110.0, 150.0],
        "high": [105.0, 115.0, 155.0],
        "low": [95.0, 105.0, 145.0],
        "close": [102.0, 112.0, 152.0],
        "volume": [1000.0, 2000.0, 3000.0],
        "market_cap": [50000.0, 60000.0, 70000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    cleaned = cleaned.set_index("date")

    # 2021-01-02 (Day 1 after 01-01): <= 3 days -> MUST be filled, is_imputed = True
    assert cleaned.loc["2021-01-02", "close"] == 102.0
    assert cleaned.loc["2021-01-02", "is_imputed"] == True
    assert cleaned.loc["2021-01-02", "is_observed"] == False
    assert cleaned.loc["2021-01-02", "is_gap_unfilled"] == False

    # 2021-01-04 (Day 1 after 01-03): <= 3 days -> filled with 112.0, is_imputed = True
    assert cleaned.loc["2021-01-04", "close"] == 112.0
    assert cleaned.loc["2021-01-04", "is_imputed"] == True

    # 2021-01-05 (Day 2 after 01-03): <= 3 days -> filled with 112.0, is_imputed = True
    assert cleaned.loc["2021-01-05", "close"] == 112.0
    assert cleaned.loc["2021-01-05", "is_imputed"] == True

    # 2021-01-06 (Day 3 after 01-03): <= 3 days -> filled with 112.0, is_imputed = True
    assert cleaned.loc["2021-01-06", "close"] == 112.0
    assert cleaned.loc["2021-01-06", "is_imputed"] == True

    # 2021-01-07 (Day 4 after 01-03): > 3 days -> MUST BE NaN, is_gap_unfilled = True
    assert pd.isna(cleaned.loc["2021-01-07", "close"]), (
        "Forward fill exceeded 3 calendar days! 2021-01-07 should be NaN."
    )
    assert cleaned.loc["2021-01-07", "is_imputed"] == False
    assert cleaned.loc["2021-01-07", "is_gap_unfilled"] == True
    assert cleaned.loc["2021-01-07", "is_observed"] == False

    # 2021-01-08 (Original row): is_observed = True
    assert cleaned.loc["2021-01-08", "close"] == 152.0
    assert cleaned.loc["2021-01-08", "is_observed"] == True
    assert cleaned.loc["2021-01-08", "is_imputed"] == False
    assert cleaned.loc["2021-01-08", "is_gap_unfilled"] == False


def test_volume_never_forward_filled() -> None:
    """Verifies that volume is NEVER forward-filled on newly inserted/imputed rows."""
    df = pd.DataFrame({
        "crypto_name": ["VolCoin"] * 2,
        "date": pd.to_datetime(["2021-01-01", "2021-01-03"]),
        "open": [10.0, 20.0],
        "high": [12.0, 22.0],
        "low": [8.0, 18.0],
        "close": [11.0, 21.0],
        "volume": [5000.0, 9000.0],
        "market_cap": [100000.0, 200000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    imputed_rows = cleaned[cleaned["is_imputed"]]

    assert len(imputed_rows) == 1, f"Expected 1 imputed row, got {len(imputed_rows)}"
    assert imputed_rows["volume"].isna().all(), (
        "Volume was forward-filled on imputed rows! Volume must strictly remain NaN."
    )


def test_no_imputed_row_has_nan_filled_close() -> None:
    """Verifies that every row flagged with is_imputed=True has a valid non-NaN close price."""
    dates = pd.to_datetime(["2021-01-01", "2021-01-03", "2021-01-10"])
    df = pd.DataFrame({
        "crypto_name": ["GapCoin"] * 3,
        "date": dates,
        "open": [10.0, 12.0, 15.0],
        "high": [11.0, 13.0, 16.0],
        "low": [9.0, 11.0, 14.0],
        "close": [10.5, 12.5, 15.5],
        "volume": [100.0, 200.0, 300.0],
        "market_cap": [1000.0, 2000.0, 3000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    imputed_rows = cleaned[cleaned["is_imputed"]]

    assert len(imputed_rows) > 0, "Expected imputed rows in test fixture"
    assert imputed_rows["close"].notna().all(), (
        "Found imputed rows with NaN close price! is_imputed must only be True for filled rows."
    )


def test_every_coin_in_output_has_at_least_60_observations() -> None:
    """Verifies that every single cryptocurrency in the cleaned output panel has >= 60 observations."""
    from src.config import RAW_DATA_PATH
    from src.data_preprocessing import load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned = clean_dataset(raw_df)

    counts = cleaned.groupby("crypto_name").size()
    min_count = counts.min()
    min_coin = counts.idxmin()

    assert min_count >= 60, (
        f"Cryptocurrency '{min_coin}' has only {min_count} observations (< 60 threshold)!"
    )
    assert "Aptos" not in cleaned["crypto_name"].unique(), "Aptos was not dropped!"
    assert "ApeCoin" not in cleaned["crypto_name"].unique(), "ApeCoin (<60 in window) was not dropped!"
    assert "Chain" not in cleaned["crypto_name"].unique(), "Chain (<60 in window) was not dropped!"
    assert cleaned["crypto_name"].nunique() == 53, f"Expected 53 coins, got {cleaned['crypto_name'].nunique()}"


# -------------------------------------------------------------------------
# NEW STEP C7 FLAG & UNFILLED GAP TESTS
# -------------------------------------------------------------------------

def test_is_observed_flag_distinction() -> None:
    """Verifies that is_observed is True on every original dataset row and False on grid-created rows."""
    df = pd.DataFrame({
        "crypto_name": ["ObsCoin"] * 2,
        "date": pd.to_datetime(["2021-01-01", "2021-01-04"]),  # 2 missing days: 02, 03
        "open": [10.0, 20.0],
        "high": [11.0, 21.0],
        "low": [9.0, 19.0],
        "close": [10.5, 20.5],
        "volume": [100.0, 200.0],
        "market_cap": [1000.0, 2000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    cleaned = cleaned.set_index("date")

    # Original dates
    assert cleaned.loc["2021-01-01", "is_observed"] == True
    assert cleaned.loc["2021-01-04", "is_observed"] == True

    # Grid-inserted dates
    assert cleaned.loc["2021-01-02", "is_observed"] == False
    assert cleaned.loc["2021-01-03", "is_observed"] == False

    # Mutual exclusivity
    flags_sum = cleaned["is_observed"].astype(int) + cleaned["is_imputed"].astype(int) + cleaned["is_gap_unfilled"].astype(int)
    assert (flags_sum == 1).all(), "Status flags are not mutually exclusive and exhaustive!"


def test_no_forward_fill_crosses_gap_longer_than_3_calendar_days() -> None:
    """Verifies that no forward fill crosses an interval longer than 3 calendar days."""
    # 5-day gap between Day 0 and Day 5 -> 4 missing days: 02, 03, 04, 05
    df = pd.DataFrame({
        "crypto_name": ["GapCheckCoin"] * 2,
        "date": pd.to_datetime(["2021-01-01", "2021-01-06"]),
        "open": [10.0, 20.0],
        "high": [11.0, 21.0],
        "low": [9.0, 19.0],
        "close": [10.5, 20.5],
        "volume": [100.0, 200.0],
        "market_cap": [1000.0, 2000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    cleaned = cleaned.set_index("date")

    # Day 1, 2, 3: filled
    assert cleaned.loc["2021-01-02", "close"] == 10.5
    assert cleaned.loc["2021-01-03", "close"] == 10.5
    assert cleaned.loc["2021-01-04", "close"] == 10.5

    # Day 4 (2021-01-05): NOT filled (exceeds 3 calendar days)
    assert pd.isna(cleaned.loc["2021-01-05", "close"]), "Forward fill crossed a 3-day gap!"
    assert cleaned.loc["2021-01-05", "is_gap_unfilled"] == True
    assert cleaned.loc["2021-01-05", "is_imputed"] == False

    # Day 5 (2021-01-06): observed original value
    assert cleaned.loc["2021-01-06", "close"] == 20.5
    assert cleaned.loc["2021-01-06", "is_observed"] == True


def test_is_gap_unfilled_rows_have_all_nan_prices_and_mcap() -> None:
    """Verifies that is_gap_unfilled rows have NaN in open, high, low, close, and market_cap."""
    df = pd.DataFrame({
        "crypto_name": ["UnfilledCoin"] * 2,
        "date": pd.to_datetime(["2021-01-01", "2021-01-07"]),  # 5 missing days: 02, 03, 04, 05, 06
        "open": [100.0, 200.0],
        "high": [110.0, 210.0],
        "low": [90.0, 190.0],
        "close": [105.0, 205.0],
        "volume": [1000.0, 2000.0],
        "market_cap": [50000.0, 60000.0],
    })

    cleaned = reindex_and_impute_daily_grid(df, max_fill_days=3)
    unfilled = cleaned[cleaned["is_gap_unfilled"]]

    assert len(unfilled) == 2, f"Expected 2 unfilled rows (days 05 and 06), got {len(unfilled)}"
    for col in ["open", "high", "low", "close", "market_cap"]:
        assert unfilled[col].isna().all(), (
            f"Expected {col} to be strictly NaN on is_gap_unfilled rows!"
        )


# -------------------------------------------------------------------------
# STEP D7 TESTS: IMPUTATION CONTAMINATION & RETURN/TARGET INTEGRITY
# -------------------------------------------------------------------------

def test_no_return_computed_touching_imputed_or_unfilled_rows() -> None:
    """Verifies that returns touching imputed or unfilled rows are strictly NaN.

    Specifically tests:
    - Genesis row return is NaN (no t-1).
    - Consecutive observed rows have valid log return.
    - Imputed row return is NaN.
    - Unfilled row return is NaN.
    - Observed row immediately following an imputed/unfilled sequence (touching) is NaN.
    """
    df = pd.DataFrame({
        "crypto_name": ["TouchCoin"] * 7,
        "date": pd.date_range("2021-01-01", periods=7, freq="D"),
        "open": [10.0, 11.0, 11.0, 11.0, np.nan, 20.0, 22.0],
        "high": [11.0, 12.0, 12.0, 12.0, np.nan, 21.0, 23.0],
        "low": [9.0, 10.0, 10.0, 10.0, np.nan, 19.0, 21.0],
        "close": [10.0, 11.0, 11.0, 11.0, np.nan, 20.0, 22.0],
        "volume": [100.0, 110.0, np.nan, np.nan, np.nan, 200.0, 220.0],
        "market_cap": [1000.0, 1100.0, 1100.0, 1100.0, np.nan, 2000.0, 2200.0],
        "is_observed":     [True,  True,  False, False, False, True,  True],
        "is_imputed":      [False, False, True,  True,  False, False, False],
        "is_gap_unfilled": [False, False, False, False, True,  False, False],
    })

    result = compute_clean_log_returns(df)
    r = result["log_return"]

    # Row 0: Genesis row -> NaN
    assert pd.isna(r.iloc[0]), "Genesis row return must be NaN"

    # Row 1: Both row 0 and 1 observed -> valid return ln(11/10)
    assert np.isclose(r.iloc[1], np.log(11.0 / 10.0)), "Row 1 valid return mismatch"

    # Row 2: Imputed row -> NaN
    assert pd.isna(r.iloc[2]), "Imputed row return must be NaN"

    # Row 3: Imputed row -> NaN
    assert pd.isna(r.iloc[3]), "Imputed row return must be NaN"

    # Row 4: Unfilled row -> NaN
    assert pd.isna(r.iloc[4]), "Unfilled row return must be NaN"

    # Row 5: Observed row, but row 4 was unfilled (touches unfilled run) -> NaN
    assert pd.isna(r.iloc[5]), "Observed row touching unfilled run must be NaN"

    # Row 6: Both row 5 and 6 observed -> valid return ln(22/20)
    assert np.isclose(r.iloc[6], np.log(22.0 / 20.0)), "Row 6 valid return mismatch"


def test_target_volatility_strict_seven_forward_returns() -> None:
    """Verifies that forward target volatility requires strictly all 7 returns to be valid."""
    # 15 days of returns
    # Day 0 to 14
    returns = [0.01, 0.02, -0.01, 0.015, -0.02, 0.005, 0.03, 0.01, 0.02, -0.01, 0.01, 0.02, -0.01, 0.03, 0.01]
    dates = pd.date_range("2021-01-01", periods=15, freq="D")
    df = pd.DataFrame({
        "crypto_name": ["TgtCoin"] * 15,
        "date": dates,
        "log_return": returns,
    })

    result = compute_clean_forward_target(df, horizon=7)

    # At row 0: forward 7 returns are returns[1:8]
    expected_vol_0 = float(np.std(returns[1:8], ddof=1) * np.sqrt(365.0))
    assert np.isclose(result["target"].iloc[0], expected_vol_0), "Target mismatch at row 0"

    # Now inject a NaN at index 4 (day 5)
    returns_with_nan = list(returns)
    returns_with_nan[4] = np.nan
    df_nan = pd.DataFrame({
        "crypto_name": ["TgtCoin"] * 15,
        "date": dates,
        "log_return": returns_with_nan,
    })

    result_nan = compute_clean_forward_target(df_nan, horizon=7)

    # Any window covering index 4 must be NaN
    # For t=0: window is [1, 2, 3, 4, 5, 6, 7] -> contains index 4 -> MUST BE NaN
    assert pd.isna(result_nan["target"].iloc[0]), "Target at t=0 must be NaN when forward return has NaN"
    # For t=3: window is [4, 5, 6, 7, 8, 9, 10] -> contains index 4 -> MUST BE NaN
    assert pd.isna(result_nan["target"].iloc[3]), "Target at t=3 must be NaN when forward return has NaN"
    # For t=4: window is [5, 6, 7, 8, 9, 10, 11] -> does NOT contain index 4 -> MUST BE VALID
    expected_vol_4 = float(np.std(returns_with_nan[5:12], ddof=1) * np.sqrt(365.0))
    assert np.isclose(result_nan["target"].iloc[4], expected_vol_4), "Target at t=4 must be valid"

    # Last 7 rows (indices 8 through 14) cannot have 7 forward returns -> MUST BE NaN
    for i in range(8, 15):
        assert pd.isna(result["target"].iloc[i]), f"Target at row {i} must be NaN (insufficient forward days)"


def test_turnover_nan_where_volume_or_mcap_nan() -> None:
    """Verifies that turnover is strictly NaN wherever volume or market_cap is NaN."""
    df = pd.DataFrame({
        "volume": [100.0, np.nan, 200.0, np.nan],
        "market_cap": [1000.0, 1000.0, np.nan, np.nan],
    })

    result = compute_turnover(df)
    turnover = result["turnover"]

    # Row 0: valid
    assert np.isclose(turnover.iloc[0], 100.0 / (1000.0 + 1e-8)), "Turnover calculation mismatch"

    # Row 1: volume is NaN -> turnover NaN
    assert pd.isna(turnover.iloc[1]), "Turnover must be NaN when volume is NaN"

    # Row 2: market_cap is NaN -> turnover NaN
    assert pd.isna(turnover.iloc[2]), "Turnover must be NaN when market_cap is NaN"

    # Row 3: both NaN -> turnover NaN
    assert pd.isna(turnover.iloc[3]), "Turnover must be NaN when both are NaN"


# -------------------------------------------------------------------------
# STEP E1 TESTS: BOUNDARY PURGING & ZERO LABEL LEAKAGE
# -------------------------------------------------------------------------

def test_retained_targets_never_reach_subsequent_splits() -> None:
    """Verifies that 7-day boundary purge prevents label leakage into future splits.

    Fails if:
    - Any retained train target window (t+1 to t+7) reaches any validation or test date.
    - Any retained val target window (t+1 to t+7) reaches any test date.
    - Purge is omitted and label leakage goes undetected.
    """
    from src.config import RAW_DATA_PATH
    from src.data_preprocessing import load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned = clean_dataset(raw_df)

    # 1. Unpurged split exhibits label leakage
    train_unpurged, val_unpurged, test_unpurged = split_chronologically(cleaned, purge_window_days=0)
    val_dates_unpurged = set(val_unpurged["date"].unique())
    test_dates_unpurged = set(test_unpurged["date"].unique())

    leaking_train_rows = 0
    for _, row in train_unpurged.iterrows():
        t = row["date"]
        target_dates = {t + pd.Timedelta(days=k) for k in range(1, 8)}
        if target_dates.intersection(val_dates_unpurged) or target_dates.intersection(test_dates_unpurged):
            leaking_train_rows += 1

    assert leaking_train_rows > 0, "Expected unpurged train split to exhibit boundary leakage!"

    # 2. Purged split has ZERO label leakage across boundaries
    train_purged, val_purged, test_purged = split_chronologically(cleaned, purge_window_days=7)
    val_dates = set(val_purged["date"].unique())
    test_dates = set(test_purged["date"].unique())

    # Retained train target windows must NEVER reach val or test
    for _, row in train_purged.iterrows():
        t = row["date"]
        target_dates = {t + pd.Timedelta(days=k) for k in range(1, 8)}
        overlap_val = target_dates.intersection(val_dates)
        overlap_test = target_dates.intersection(test_dates)
        assert not overlap_val, f"Train row at {t} leaks into validation dates: {overlap_val}"
        assert not overlap_test, f"Train row at {t} leaks into test dates: {overlap_test}"

    # Retained val target windows must NEVER reach test
    for _, row in val_purged.iterrows():
        t = row["date"]
        target_dates = {t + pd.Timedelta(days=k) for k in range(1, 8)}
        overlap_test = target_dates.intersection(test_dates)
        assert not overlap_test, f"Val row at {t} leaks into test dates: {overlap_test}"


def test_purged_valid_targets_match_pre_purge_valid_count() -> None:
    """Verifies that valid targets removed by purge strictly equal purged rows that were valid."""
    from src.config import RAW_DATA_PATH
    from src.data_preprocessing import load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned = clean_dataset(raw_df)

    train_unpurged, val_unpurged, test_unpurged = split_chronologically(cleaned, purge_window_days=0)
    train_purged, val_purged, test_purged = split_chronologically(cleaned, purge_window_days=7)

    min_val = val_unpurged["date"].min()
    min_test = test_unpurged["date"].min()

    train_purge_mask = (train_unpurged["date"] + pd.Timedelta(days=7)) >= min_val
    val_purge_mask = (val_unpurged["date"] + pd.Timedelta(days=7)) >= min_test

    train_purged_rows = train_unpurged[train_purge_mask]
    val_purged_rows = val_unpurged[val_purge_mask]

    # Pre-purge valid target count on purged rows
    train_purged_valid = int(train_purged_rows["target"].notna().sum())
    val_purged_valid = int(val_purged_rows["target"].notna().sum())

    # Net difference in valid targets
    train_valid_diff = int(train_unpurged["target"].notna().sum() - train_purged["target"].notna().sum())
    val_valid_diff = int(val_unpurged["target"].notna().sum() - val_purged["target"].notna().sum())

    assert train_valid_diff == train_purged_valid == 259, (
        f"Train valid targets removed ({train_valid_diff}) does not match purged valid rows ({train_purged_valid})"
    )
    assert val_valid_diff == val_purged_valid == 343, (
        f"Val valid targets removed ({val_valid_diff}) does not match purged valid rows ({val_purged_valid})"
    )


def test_missing_grid_dates_match_raw_unobserved_dates() -> None:
    """Verifies that the set of missing grid dates strictly equals the set of dates with 0 raw rows."""
    from src.config import RAW_DATA_PATH, REGIME_CUTOFF_DATE
    from src.data_preprocessing import load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    raw_df["date_dt"] = pd.to_datetime(raw_df["date"])
    cutoff = pd.to_datetime(REGIME_CUTOFF_DATE)
    raw_trunc = raw_df[raw_df["date_dt"] <= cutoff]

    min_date = raw_trunc["date_dt"].min()
    grid_dates = set(pd.date_range(min_date, cutoff, freq="D"))
    observed_dates = set(raw_trunc["date_dt"].unique())

    missing_dates = grid_dates - observed_dates

    # Exactly 80 missing grid dates in the daily regime
    assert len(missing_dates) == 80, f"Expected 80 missing grid dates, got {len(missing_dates)}"

    # Confirm that under canonical UTC parsing, 0 raw rows fall on any missing date
    raw_missing_match = raw_trunc[raw_trunc["date_dt"].isin(missing_dates)]
    assert len(raw_missing_match) == 0, "Found raw rows matching missing grid dates!"


def test_missing_dates_80_table_matches_code_grouping() -> None:
    """Verifies that the 80 missing dates table sums to 80 and groups correctly by year-month from code."""
    from src.config import RAW_DATA_PATH, REGIME_CUTOFF_DATE
    from src.data_preprocessing import load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    raw_df["date_dt"] = pd.to_datetime(raw_df["date"])
    cutoff = pd.to_datetime(REGIME_CUTOFF_DATE)
    raw_trunc = raw_df[raw_df["date_dt"] <= cutoff]

    min_date = raw_trunc["date_dt"].min()
    grid_dates = pd.date_range(min_date, cutoff, freq="D")
    observed_dates = set(raw_trunc["date_dt"].unique())
    missing_dates = sorted([d for d in grid_dates if d not in observed_dates])

    df_missing = pd.DataFrame({"date": missing_dates})
    df_missing["year_month"] = df_missing["date"].dt.strftime("%Y-%m")
    df_missing["year"] = df_missing["date"].dt.year

    assert len(df_missing) == 80, f"Expected 80 missing dates, got {len(df_missing)}"

    ym_counts = df_missing.groupby(["year", "year_month"]).size()
    assert ym_counts.sum() == 80, f"Expected sum 80, got {ym_counts.sum()}"

    # Confirm correct year assignments for December dates
    assert len(df_missing[df_missing["year_month"] == "2020-12"]) == 1
    assert df_missing[df_missing["year_month"] == "2020-12"]["year"].iloc[0] == 2020
    assert len(df_missing[df_missing["year_month"] == "2021-12"]) == 9
    assert (df_missing[df_missing["year_month"] == "2021-12"]["year"] == 2021).all()


def test_target_sens_never_nan_when_strict_target_valid() -> None:
    """Verifies that target_sens is never NaN when strict target is valid (G7)."""
    from src.config import RAW_DATA_PATH
    from src.data_preprocessing import clean_dataset, load_raw_dataset

    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned = clean_dataset(raw_df)

    strict_valid = cleaned[cleaned["target"].notna()]
    assert len(strict_valid) > 0, "Expected valid strict targets in cleaned panel"
    assert strict_valid["target_sens"].notna().all(), (
        f"Found {strict_valid['target_sens'].isna().sum()} rows where strict target is valid but target_sens is NaN!"
    )
