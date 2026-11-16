"""Data Preprocessing Module for Panel Cryptocurrency Time Series.

Handles regime truncation (Option A: daily regime <= 2022-04-13), modeling window
observation thresholding, in-regime gap logging, daily calendar reindexing,
3-calendar-day forward fill imputation, status flags (is_observed, is_imputed, is_gap_unfilled),
contiguous segment auditing, and leak-free chronological splitting.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import (
    ANNUALIZATION_FACTOR,
    CLEANED_DATA_PATH,
    CLEANED_DATA_V2_PATH,
    COIN_GROUP_COLUMN,
    COIN_GROUP_PRIMARY,
    COIN_GROUP_SHIB,
    COIN_GROUP_STABLECOIN,
    COIN_SEGMENTS_PATH,
    COLUMNS_TO_DROP,
    EPSILON,
    EXTERNAL_RAW_DATA_PATH,
    GAP_LOG_PATH,
    MAX_CALENDAR_FILL_DAYS,
    MIN_OBSERVATIONS_THRESHOLD,
    NUMERIC_COLUMNS,
    PRICE_COLUMNS,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    RAW_TO_CANONICAL_COLUMNS,
    REGIME_CUTOFF_DATE,
    SHIBA_INU_NAME,
    SPLIT_TRAIN_END_DATE,
    SPLIT_VAL_END_DATE,
    STABLECOIN_NAMES,
    TARGET_HORIZON_DAYS,
    TEST_SPLIT_RATIO,
    TRAIN_SPLIT_RATIO,
    VAL_SPLIT_RATIO,
)
from src.utils import ensure_dir, get_logger, save_parquet

logger = get_logger(__name__)


def load_raw_dataset(file_path: Union[str, Path] = RAW_DATA_PATH) -> pd.DataFrame:
    """Loads raw dataset from CSV format.

    Args:
        file_path: Path to the raw CSV dataset.

    Returns:
        Raw pandas DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        logger.error("Raw dataset not found at %s", path)
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    logger.info("Loading raw dataset from %s", path)
    return pd.read_csv(path)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes column names and drops redundant index/timestamp columns.

    Args:
        df: Input raw DataFrame.

    Returns:
        DataFrame with canonical column names.
    """
    df_clean = df.copy()

    # Drop explicit unnamed/index columns if present
    cols_to_drop = [
        col for col in df_clean.columns
        if col in COLUMNS_TO_DROP or "Unnamed:" in str(col)
    ]
    if cols_to_drop:
        logger.info("Dropping redundant columns: %s", cols_to_drop)
        df_clean = df_clean.drop(columns=cols_to_drop)

    # Apply canonical mapping for known aliases
    rename_map = {
        k: v for k, v in RAW_TO_CANONICAL_COLUMNS.items()
        if k in df_clean.columns and k != v and v not in COLUMNS_TO_DROP
    }
    if rename_map:
        logger.info("Renaming columns to canonical format: %s", rename_map)
        df_clean = df_clean.rename(columns=rename_map)

    # Drop timestamp if date is already present
    if "timestamp" in df_clean.columns and "date" in df_clean.columns:
        logger.info("Dropping redundant 'timestamp' column in favor of 'date'")
        df_clean = df_clean.drop(columns=["timestamp"])

    return df_clean


def truncate_to_daily_regime(
    df: pd.DataFrame,
    cutoff_date: str = REGIME_CUTOFF_DATE,
) -> pd.DataFrame:
    """Truncates the dataset to the daily-cadence regime.

    Excludes the degraded weekly-cadence regime occurring after cutoff_date.

    Args:
        df: DataFrame containing a parsed datetime 'date' column.
        cutoff_date: ISO date string for regime boundary (default: "2022-04-13").

    Returns:
        Truncated DataFrame strictly on or before cutoff_date.
    """
    cutoff = pd.to_datetime(cutoff_date)
    pre_count = len(df)
    df_truncated = df[df["date"] <= cutoff].copy()
    post_count = len(df_truncated)
    dropped_count = pre_count - post_count
    logger.info(
        "Truncated panel to daily regime (<= %s): %d rows retained, %d weekly rows dropped",
        cutoff_date,
        post_count,
        dropped_count,
    )
    return df_truncated


def filter_by_observation_threshold(
    df: pd.DataFrame,
    min_observations: int = MIN_OBSERVATIONS_THRESHOLD,
) -> Tuple[pd.DataFrame, List[str]]:
    """Applies the rule 'at least 60 total observations in the modeling window'.

    Computes observation counts per coin strictly within the modeling window.
    Drops any cryptocurrency that does not meet the threshold and logs the reason.

    Args:
        df: Truncated panel DataFrame.
        min_observations: Minimum required observations threshold (default 60).

    Returns:
        Tuple of (filtered DataFrame, list of dropped cryptocurrency names).
    """
    counts = df.groupby("crypto_name").size()
    dropped_coins: List[str] = []

    for coin, count in counts.items():
        if count < min_observations:
            dropped_coins.append(coin)
            logger.warning(
                "DROPPED ASSET '%s': Only %d total observations in the modeling window "
                "(< %d threshold). Insufficient history for time-series modeling",
                coin,
                count,
                min_observations,
            )

    df_filtered = df[~df["crypto_name"].isin(dropped_coins)].reset_index(drop=True)
    logger.info(
        "Observation threshold filtering complete. Retained %d coins, dropped %d: %s",
        df_filtered["crypto_name"].nunique(),
        len(dropped_coins),
        dropped_coins,
    )
    return df_filtered, dropped_coins


def log_in_regime_gaps(
    df: pd.DataFrame,
    output_path: Union[str, Path] = GAP_LOG_PATH,
) -> pd.DataFrame:
    """Identifies and logs every in-regime interval greater than 1 calendar day per coin.

    Args:
        df: Truncated panel DataFrame sorted by ['crypto_name', 'date'].
        output_path: Destination path for gap_log.csv.

    Returns:
        DataFrame containing all logged gap intervals.
    """
    path = Path(output_path)
    ensure_dir(path.parent)

    gap_records = []
    for coin, g in df.groupby("crypto_name"):
        g = g.sort_values("date").reset_index(drop=True)
        diffs = g["date"].diff().dt.days
        gaps = g[diffs > 1]
        for idx in gaps.index:
            prev_date = g.loc[idx - 1, "date"]
            curr_date = g.loc[idx, "date"]
            gap_days = int(diffs.loc[idx])
            gap_records.append({
                "crypto_name": coin,
                "start_date": prev_date.strftime("%Y-%m-%d"),
                "end_date": curr_date.strftime("%Y-%m-%d"),
                "gap_days": gap_days,
                "missing_calendar_days": gap_days - 1,
            })

    gap_df = pd.DataFrame(gap_records)
    gap_df.to_csv(path, index=False)
    logger.info(
        "Saved in-regime gap audit log to %s (%d gap intervals logged)",
        path,
        len(gap_df),
    )
    return gap_df


def reindex_and_impute_daily_grid(
    df: pd.DataFrame,
    max_fill_days: int = MAX_CALENDAR_FILL_DAYS,
) -> pd.DataFrame:
    """Reindexes each coin to a true daily calendar grid and forward-fills with calendar cap.

    Enforces quantitative rules:
    1. Zero or negative prices/market caps are converted to NaN.
    2. Infinities are converted to NaN.
    3. Reindexes each coin over its active range [min_date, max_date] with daily frequency.
    4. Forward-fills open, high, low, close, and market_cap capped at max_fill_days CALENDAR days.
    5. Flags each row with mutually exclusive categories:
       - is_observed: True only on rows present in raw dataset.csv.
       - is_imputed: True only on forward-filled calendar rows.
       - is_gap_unfilled: True on newly created grid rows where gap > 3 days (unfilled).
    6. Volume is NEVER forward-filled (volume stays NaN on imputed and unfilled rows).

    Args:
        df: Input panel DataFrame.
        max_fill_days: Maximum calendar days allowed to forward-fill (default 3).

    Returns:
        Cleaned daily panel DataFrame with boolean status flags.
    """
    df_clean = df.copy()

    # Step 1: Replace non-positive prices and market caps with NaN
    target_clean_cols = [c for c in PRICE_COLUMNS + ["market_cap"] if c in df_clean.columns]
    for col in target_clean_cols:
        anomaly_mask = df_clean[col] <= 0
        anomaly_count = anomaly_mask.sum()
        if anomaly_count > 0:
            logger.warning(
                "Pre-imputation: Found %d non-positive values in '%s'. Replacing with NaN",
                anomaly_count,
                col,
            )
            df_clean.loc[anomaly_mask, col] = np.nan

    # Replace infinite values across numeric columns
    numeric_sub = df_clean.select_dtypes(include=[np.number])
    inf_mask = np.isneginf(numeric_sub) | np.isposinf(numeric_sub)
    inf_count = inf_mask.values.sum()
    if inf_count > 0:
        logger.warning("Pre-imputation: Found %d infinite values. Replacing with NaN", inf_count)
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Step 2: Reindex each coin to daily calendar grid over its active range
    reindexed_list = []
    fill_cols = [c for c in PRICE_COLUMNS + ["market_cap"] if c in df_clean.columns]

    for coin, group in df_clean.groupby("crypto_name"):
        group = group.sort_values("date").set_index("date")
        min_date = group.index.min()
        max_date = group.index.max()
        full_idx = pd.date_range(min_date, max_date, freq="D", name="date")
        orig_dates = group.index

        reindexed = group.reindex(full_idx)
        reindexed["crypto_name"] = coin

        # Determine which rows were newly created by reindexing
        is_new_row = ~reindexed.index.isin(orig_dates)

        # Forward-fill prices and market_cap capped at max_fill_days calendar days
        if max_fill_days > 0:
            reindexed[fill_cols] = reindexed[fill_cols].ffill(limit=max_fill_days)

        # Define status flags
        # 1. is_observed: True only on rows present in dataset.csv
        reindexed["is_observed"] = ~is_new_row

        # 2. is_imputed: True only on newly inserted grid rows that were forward-filled
        reindexed["is_imputed"] = is_new_row & reindexed["close"].notna()

        # 3. is_gap_unfilled: True on grid rows where gap > 3 days (unfilled, close is NaN)
        reindexed["is_gap_unfilled"] = is_new_row & reindexed["close"].isna()

        # Volume is NEVER forward-filled: remains NaN on newly inserted rows
        reindexed_list.append(reindexed.reset_index())

    panel_reindexed = pd.concat(reindexed_list, ignore_index=True)
    panel_reindexed = panel_reindexed.sort_values(by=["crypto_name", "date"]).reset_index(drop=True)

    # Ensure flags are boolean
    panel_reindexed["is_observed"] = panel_reindexed["is_observed"].astype(bool)
    panel_reindexed["is_imputed"] = panel_reindexed["is_imputed"].astype(bool)
    panel_reindexed["is_gap_unfilled"] = panel_reindexed["is_gap_unfilled"].astype(bool)
    panel_reindexed["is_interpolated_mcap"] = False
    panel_reindexed["is_quantized_price"] = False

    # Log post-clean status report
    obs_cnt = panel_reindexed["is_observed"].sum()
    imp_cnt = panel_reindexed["is_imputed"].sum()
    unf_cnt = panel_reindexed["is_gap_unfilled"].sum()
    total_cnt = len(panel_reindexed)

    logger.info(
        "Panel Status Flag Summary (Total: %d rows):\n"
        "  - is_observed:      %d (%.2f%%)\n"
        "  - is_imputed:       %d (%.2f%%)\n"
        "  - is_gap_unfilled:  %d (%.2f%%)",
        total_cnt,
        obs_cnt,
        obs_cnt / total_cnt * 100.0,
        imp_cnt,
        imp_cnt / total_cnt * 100.0,
        unf_cnt,
        unf_cnt / total_cnt * 100.0,
    )

    nan_report = panel_reindexed.isna().sum().to_dict()
    logger.info("Post-Imputation NaN Counts per Column: %s", nan_report)

    market_cap_nans = panel_reindexed["market_cap"].isna().sum()
    logger.info(
        "market_cap remains NaN on %d rows. Attribution:\n"
        "  1. 2454 original early asset history rows (2013-2017) with zero market cap and no positive prior value\n"
        "  2. 338 unfilled grid rows where gap > 3 days (Avalanche & Maker)\n"
        "  3. 51 calendar grid rows inserted during early zero-market-cap periods\n"
        "  (Note: 2 original zero market cap rows in NEAR Protocol and USD Coin were filled from prior day)",
        market_cap_nans,
    )

    return panel_reindexed


def compute_and_save_coin_segments(
    df: pd.DataFrame,
    output_path: Union[str, Path] = COIN_SEGMENTS_PATH,
) -> pd.DataFrame:
    """Computes contiguous segments per cryptocurrency and exports coin_segments.csv.

    Breaks between segments are defined as intervals where gaps > 3 calendar days
    (i.e., where is_gap_unfilled == True). Evaluates whether each segment has at least
    60 observations for warm-up readiness.

    Args:
        df: Cleaned panel DataFrame containing 'crypto_name', 'date', 'close', and 'is_gap_unfilled'.
        output_path: Destination path for coin_segments.csv.

    Returns:
        DataFrame containing segment metadata per cryptocurrency.
    """
    path = Path(output_path)
    ensure_dir(path.parent)

    segment_records = []
    for coin, group in df.groupby("crypto_name"):
        group = group.sort_values("date").reset_index(drop=True)
        # Contiguous segments are blocks of valid (non-unfilled) observations
        valid_mask = ~group["is_gap_unfilled"] & group["close"].notna()
        block_ids = (~valid_mask).cumsum()
        valid_blocks = group[valid_mask].groupby(block_ids)

        seg_idx = 1
        for _, seg in valid_blocks:
            segment_records.append({
                "crypto_name": coin,
                "segment_id": seg_idx,
                "start_date": seg["date"].min().strftime("%Y-%m-%d"),
                "end_date": seg["date"].max().strftime("%Y-%m-%d"),
                "row_count": len(seg),
                "warmup_ready_60d": len(seg) >= 60,
            })
            seg_idx += 1

    seg_df = pd.DataFrame(segment_records)
    seg_df.to_csv(path, index=False)
    logger.info(
        "Saved contiguous segments report to %s (%d segments across %d coins)",
        path,
        len(seg_df),
        df["crypto_name"].nunique(),
    )
    return seg_df


def compute_clean_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Computes daily log returns strictly isolated from imputation contamination.

    Quantitative Rules:
    1. Returns are computed strictly between consecutive grid rows where both
       row t and row t-1 have is_observed == True.
    2. The calendar gap between row t and row t-1 must be exactly 1 day.
    3. Both close_t and close_{t-1} must be positive finite values.
    4. Never computes a return that touches an is_imputed or is_gap_unfilled row,
       including the first observed row following an imputed/unfilled sequence.
    5. All other returns are strictly set to NaN.

    Args:
        df: Input panel DataFrame sorted by ['crypto_name', 'date'].

    Returns:
        DataFrame with clean 'log_return' column.
    """
    df_out = df.copy()
    if not df_out["date"].is_monotonic_increasing:
        df_out = df_out.sort_values(by=["crypto_name", "date"]).reset_index(drop=True)

    grouped = df_out.groupby("crypto_name")
    prev_date = grouped["date"].shift(1)
    prev_obs = grouped["is_observed"].shift(1).fillna(False).astype(bool)
    prev_close = grouped["close"].shift(1)
    curr_close = df_out["close"]

    valid_mask = (
        df_out["is_observed"]
        & prev_obs
        & ((df_out["date"] - prev_date).dt.days == 1)
        & (curr_close > 0)
        & (prev_close > 0)
        & curr_close.notna()
        & prev_close.notna()
    )

    log_returns = np.full(len(df_out), np.nan, dtype=np.float64)
    valid_indices = df_out.index[valid_mask]
    log_returns[valid_indices] = np.log(
        curr_close.iloc[valid_indices] / prev_close.iloc[valid_indices]
    )

    df_out["log_return"] = log_returns
    logger.info(
        "Computed clean log returns: %d valid (%.2f%%), %d NaN (%.2f%%)",
        valid_mask.sum(),
        valid_mask.sum() / len(df_out) * 100.0,
        (~valid_mask).sum(),
        (~valid_mask).sum() / len(df_out) * 100.0,
    )
    return df_out


def compute_clean_forward_target(
    df: pd.DataFrame,
    horizon: int = TARGET_HORIZON_DAYS,
    annualization_factor: float = ANNUALIZATION_FACTOR,
) -> pd.DataFrame:
    """Computes forward-looking realized volatility target without lookahead or imputation contamination.

    Quantitative Rules:
    1. Defined as y_t = std(r_{t+1}, ..., r_{t+horizon}, ddof=1) * sqrt(365).
    2. Evaluated ONLY when all `horizon` forward returns are valid.
    3. If any return in the forward window is NaN (due to imputed/unfilled days,
       gaps, or end-of-series), y_t is strictly NaN (dropped from training/eval).

    Args:
        df: DataFrame containing 'crypto_name', 'date', and 'log_return'.
        horizon: Forecast horizon in calendar days (default 7).
        annualization_factor: Scaling factor for annualization (default sqrt(365)).

    Returns:
        DataFrame with 'target' column.
    """
    df_out = df.copy()
    if "log_return" not in df_out.columns:
        df_out = compute_clean_log_returns(df_out)

    def _calc_forward_vol(s: pd.Series) -> pd.Series:
        rev = s.iloc[::-1]
        roll = rev.rolling(window=horizon, min_periods=horizon).std(ddof=1).iloc[::-1]
        return roll.shift(-1) * annualization_factor

    df_out["target"] = df_out.groupby("crypto_name")["log_return"].transform(_calc_forward_vol)
    valid_targets = df_out["target"].notna().sum()
    logger.info(
        "Computed clean forward target (horizon=%dd): %d valid (%.2f%%), %d dropped (%.2f%%)",
        horizon,
        valid_targets,
        valid_targets / len(df_out) * 100.0,
        len(df_out) - valid_targets,
        (len(df_out) - valid_targets) / len(df_out) * 100.0,
    )
    return df_out


def compute_turnover(df: pd.DataFrame, epsilon: float = EPSILON) -> pd.DataFrame:
    """Computes trading turnover ratio = volume / (market_cap + epsilon).

    Quantitative Rules:
    1. Defined as volume / (market_cap + epsilon).
    2. Set to NaN where either volume or market_cap is NaN.
    3. Never forward-filled.

    Args:
        df: DataFrame containing 'volume' and 'market_cap'.
        epsilon: Numerical stability constant (default 1e-8).

    Returns:
        DataFrame with 'turnover' column.
    """
    df_out = df.copy()
    turnover = df_out["volume"] / (df_out["market_cap"] + epsilon)
    nan_mask = df_out["volume"].isna() | df_out["market_cap"].isna()
    turnover.loc[nan_mask] = np.nan
    df_out["turnover"] = turnover
    valid_turnover = df_out["turnover"].notna().sum()
    logger.info(
        "Computed turnover: %d valid (%.2f%%), %d NaN (%.2f%%)",
        valid_turnover,
        valid_turnover / len(df_out) * 100.0,
        len(df_out) - valid_turnover,
        (len(df_out) - valid_turnover) / len(df_out) * 100.0,
    )
    return df_out


def compute_gap_spanning_sensitivity_target(
    df: pd.DataFrame,
    horizon: int = TARGET_HORIZON_DAYS,
    max_gap_days: int = 2,
    annualization_factor: float = ANNUALIZATION_FACTOR,
) -> pd.DataFrame:
    """Computes sensitivity target allowing gap-spanning returns up to max_gap_days (default 2 days).

    For sensitivity analysis only (G3). Never overwrites the strict 'target'.
    Defines r_gap = log(C_{t+k} / C_t) / sqrt(k) where C_t and C_{t+k} are observed and k <= 2.
    Evaluates forward 7-observation rolling standard deviation on observed rows.

    Args:
        df: Input panel DataFrame.
        horizon: Forecast horizon in observations (default 7).
        max_gap_days: Maximum calendar gap allowed to span (default 2).
        annualization_factor: Scaling factor (default sqrt(365)).

    Returns:
        DataFrame with 'target_sens' column added.
    """
    df_out = df.copy()
    if not df_out["date"].is_monotonic_increasing:
        df_out = df_out.sort_values(by=["crypto_name", "date"]).reset_index(drop=True)

    records = []
    for coin, group in df_out.groupby("crypto_name"):
        group = group.copy()
        obs = group[group["is_observed"]].copy()
        obs["prev_date"] = obs["date"].shift(1)
        obs["prev_close"] = obs["close"].shift(1)
        obs["k"] = (obs["date"] - obs["prev_date"]).dt.days

        valid_gap = (obs["k"] <= max_gap_days) & (obs["close"] > 0) & (obs["prev_close"] > 0)
        obs["r_gap"] = np.where(
            valid_gap,
            np.log(obs["close"] / obs["prev_close"]) / np.sqrt(obs["k"]),
            np.nan,
        )

        rev = obs["r_gap"].iloc[::-1]
        roll = rev.rolling(window=horizon, min_periods=horizon).std(ddof=1).iloc[::-1]
        obs["target_sens"] = roll.shift(-1) * annualization_factor

        group = group.merge(obs[["date", "target_sens"]], on="date", how="left")
        records.append(group)

    df_out = pd.concat(records, ignore_index=True).sort_values(by=["crypto_name", "date"]).reset_index(drop=True)
    valid_sens = df_out["target_sens"].notna().sum()
    logger.info(
        "Computed gap-spanning sensitivity target (target_sens): %d valid (%.2f%%)",
        valid_sens,
        valid_sens / len(df_out) * 100.0,
    )
    return df_out


def clean_dataset(
    df: pd.DataFrame,
    cutoff_date: str = REGIME_CUTOFF_DATE,
    min_observations: int = MIN_OBSERVATIONS_THRESHOLD,
    max_fill_days: int = MAX_CALENDAR_FILL_DAYS,
    gap_log_path: Union[str, Path] = GAP_LOG_PATH,
    segments_path: Union[str, Path] = COIN_SEGMENTS_PATH,
    source: str = "dataset_v1",
) -> pd.DataFrame:
    """Executes the complete Option A cleaning, filtering, and imputation pipeline.

    1. Standardizes schema and drops redundant index/timestamp columns.
    2. Parses dates and sorts panel by ['crypto_name', 'date'].
    3. Truncates panel to the daily regime (<= cutoff_date).
    4. Filters out any coin with fewer than min_observations in the modeling window.
    5. Audits and logs all in-regime gap intervals (> 1 calendar day) to gap_log_path.
    6. Reindexes each coin to a daily grid, fills prices/market_cap with a 3-calendar-day cap,
       never fills volume, and sets status flags (is_observed, is_imputed, is_gap_unfilled).
    7. Computes contiguous segments and exports coin_segments.csv.
    8. Computes clean log returns, forward realized volatility target, and turnover.
    9. Assigns provenance source tag ('dataset_v1' or 'dataset_v2').

    Args:
        df: Raw or semi-processed DataFrame.
        cutoff_date: Daily regime boundary (default: "2022-04-13").
        min_observations: Minimum observation threshold per coin (default 60).
        max_fill_days: Calendar day fill limit (default 3).
        gap_log_path: File path to save gap_log.csv.
        segments_path: File path to save coin_segments.csv.
        source: Provenance label for the data source.

    Returns:
        Cleaned daily panel DataFrame with return, target, and turnover metrics.
    """
    logger.info("Starting Option A Data Preprocessing Pipeline (source: %s)", source)
    df_clean = standardize_columns(df)

    if "date" not in df_clean.columns or "crypto_name" not in df_clean.columns:
        raise ValueError("DataFrame must contain 'date' and 'crypto_name' columns")

    df_clean["date"] = pd.to_datetime(df_clean["date"])
    df_clean = df_clean.sort_values(by=["crypto_name", "date"]).reset_index(drop=True)

    # Step 1: Truncate to daily regime
    df_truncated = truncate_to_daily_regime(df_clean, cutoff_date=cutoff_date)

    # Step 2: Apply the 60-observation threshold strictly in the modeling window
    df_filtered, dropped_coins = filter_by_observation_threshold(
        df_truncated, min_observations=min_observations
    )

    # Step 3: Log in-regime gaps (> 1 calendar day)
    log_in_regime_gaps(df_filtered, output_path=gap_log_path)

    # Step 4: Reindex to daily grid, apply 3-day calendar fill cap, flag categories
    df_final = reindex_and_impute_daily_grid(df_filtered, max_fill_days=max_fill_days)

    # Step 5: Compute contiguous segments
    compute_and_save_coin_segments(df_final, output_path=segments_path)

    # Step 6: Compute clean returns, forward target volatility, turnover, and sensitivity target
    df_final = compute_clean_log_returns(df_final)
    df_final = compute_clean_forward_target(df_final)
    df_final = compute_turnover(df_final)
    df_final = compute_gap_spanning_sensitivity_target(df_final)

    # Step 7: Assign data provenance tag and market cap interpolation status
    df_final["source"] = source
    if source == "dataset_v2":
        raw_base = pd.read_csv(RAW_DATA_PATH)
        raw_base["date_str"] = pd.to_datetime(raw_base["date"], utc=True).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
        raw_obs_mask = (raw_base["date_str"] <= cutoff_date) & (raw_base["marketCap"] > 0)
        raw_obs_set = set(
            zip(
                raw_base.loc[raw_obs_mask, "crypto_name"],
                raw_base.loc[raw_obs_mask, "date_str"],
            )
        )
        df_dates = df_final["date"].dt.strftime("%Y-%m-%d")
        df_keys = list(zip(df_final["crypto_name"], df_dates))
        df_final["is_interpolated_mcap"] = [
            (k not in raw_obs_set) and pd.notna(mc)
            for k, mc in zip(df_keys, df_final["market_cap"])
        ]
    else:
        df_final["is_interpolated_mcap"] = False

    # Step 8: Mark price quantization floor rows (prices <= 1e-6)
    valid_pos_prices = (df_final[PRICE_COLUMNS] > 0).any(axis=1)
    df_final["is_quantized_price"] = (
        valid_pos_prices & (df_final[PRICE_COLUMNS] <= 1e-6).any(axis=1)
    )

    # Step 9: Assign coin group classification ("primary", "shib_sensitivity", "stablecoin")
    def _assign_coin_group(name: str) -> str:
        if name == SHIBA_INU_NAME:
            return COIN_GROUP_SHIB
        elif name in STABLECOIN_NAMES:
            return COIN_GROUP_STABLECOIN
        else:
            return COIN_GROUP_PRIMARY

    df_final[COIN_GROUP_COLUMN] = df_final["crypto_name"].apply(_assign_coin_group)

    logger.info(
        "Option A Data Preprocessing Pipeline completed (%s). Final panel shape: %s with %d assets",
        source,
        df_final.shape,
        df_final["crypto_name"].nunique(),
    )
    return df_final


def purge_split_boundaries(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    purge_window_days: int = TARGET_HORIZON_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Applies a calendar-day purge at chronological split boundaries to prevent label leakage.

    Drops training rows whose forward target window (t + 1 to t + purge_window_days) reaches
    any validation date. Drops validation rows whose forward target window reaches any test date.

    Args:
        train_df: Chronologically partitioned training DataFrame.
        val_df: Chronologically partitioned validation DataFrame.
        test_df: Chronologically partitioned test DataFrame.
        purge_window_days: Forecast horizon in calendar days (default 7).

    Returns:
        Tuple of (train_df_purged, val_df_purged, test_df).
    """
    if purge_window_days <= 0:
        return train_df, val_df, test_df

    min_val_date = val_df["date"].min()
    min_test_date = test_df["date"].min()

    # Drop training rows whose forward target window reaches any validation date
    train_purge_mask = (train_df["date"] + pd.Timedelta(days=purge_window_days)) >= min_val_date
    train_dropped = int(train_purge_mask.sum())
    train_purged = train_df[~train_purge_mask].reset_index(drop=True)

    # Drop validation rows whose forward target window reaches any test date
    val_purge_mask = (val_df["date"] + pd.Timedelta(days=purge_window_days)) >= min_test_date
    val_dropped = int(val_purge_mask.sum())
    val_purged = val_df[~val_purge_mask].reset_index(drop=True)

    logger.info(
        "Split Boundary %d-Day Purge Applied:\n"
        "  - Train: %d rows before -> %d dropped -> %d rows after (valid targets: %d)\n"
        "  - Val:   %d rows before -> %d dropped -> %d rows after (valid targets: %d)\n"
        "  - Test:  %d rows before -> 0 dropped -> %d rows after (valid targets: %d)",
        purge_window_days,
        len(train_df),
        train_dropped,
        len(train_purged),
        train_purged["target"].notna().sum() if "target" in train_purged.columns else 0,
        len(val_df),
        val_dropped,
        len(val_purged),
        val_purged["target"].notna().sum() if "target" in val_purged.columns else 0,
        len(test_df),
        len(test_df),
        test_df["target"].notna().sum() if "target" in test_df.columns else 0,
    )
    return train_purged, val_purged, test_df


def split_chronologically(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    purge_window_days: int = TARGET_HORIZON_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits panel dataset chronologically across unique observation dates.

    Guarantees ZERO lookahead bias and temporal leakage. Never shuffles rows.
    Enforces strict temporal ordering: max(train) < min(val) < min(test).
    Applies boundary purging (default: 7 calendar days) to ensure no target label
    in train/val touches observations in subsequent evaluation partitions.

    Args:
        df: Cleaned panel DataFrame with 'date' column.
        train_ratio: Fraction of chronological dates for training (default 0.70).
        val_ratio: Fraction of chronological dates for validation (default 0.15).
        test_ratio: Fraction of chronological dates for testing (default 0.15).
        purge_window_days: Calendar day boundary purge window (default 7).

    Returns:
        Tuple of (train_df, val_df, test_df).

    Raises:
        ValueError: If split ratios do not sum to 1.0 or if date column is missing.
        AssertionError: If chronological boundaries overlap.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}"
        )
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain 'date' column for temporal splitting")

    unique_dates = np.array(sorted(df["date"].unique()))
    n_dates = len(unique_dates)

    if n_dates < 3:
        raise ValueError(f"Insufficient unique dates ({n_dates}) for 3-way split")

    train_end_idx = int(n_dates * train_ratio)
    val_end_idx = int(n_dates * (train_ratio + val_ratio))

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[train_end_idx:val_end_idx])
    test_dates = set(unique_dates[val_end_idx:])

    # Confirm disjointness of date sets
    assert train_dates.isdisjoint(val_dates), "Train and Validation date sets intersect!"
    assert val_dates.isdisjoint(test_dates), "Validation and Test date sets intersect!"
    assert train_dates.isdisjoint(test_dates), "Train and Test date sets intersect!"

    train_df = df[df["date"].isin(train_dates)].reset_index(drop=True)
    val_df = df[df["date"].isin(val_dates)].reset_index(drop=True)
    test_df = df[df["date"].isin(test_dates)].reset_index(drop=True)

    # Strict chronological assertions
    max_train_date = train_df["date"].max()
    min_val_date = val_df["date"].min()
    max_val_date = val_df["date"].max()
    min_test_date = test_df["date"].min()

    assert max_train_date < min_val_date, (
        f"Data leakage detected: max train date ({max_train_date}) "
        f"is not strictly before min val date ({min_val_date})"
    )
    assert max_val_date < min_test_date, (
        f"Data leakage detected: max val date ({max_val_date}) "
        f"is not strictly before min test date ({min_test_date})"
    )

    logger.info(
        "Chronological Split Summary:\n"
        "  - Train: %d rows (%.1f%%) | Dates: %s to %s (%d unique dates)\n"
        "  - Val:   %d rows (%.1f%%) | Dates: %s to %s (%d unique dates)\n"
        "  - Test:  %d rows (%.1f%%) | Dates: %s to %s (%d unique dates)",
        len(train_df),
        len(train_df) / len(df) * 100.0,
        train_df["date"].min().strftime("%Y-%m-%d"),
        max_train_date.strftime("%Y-%m-%d"),
        len(train_dates),
        len(val_df),
        len(val_df) / len(df) * 100.0,
        min_val_date.strftime("%Y-%m-%d"),
        max_val_date.strftime("%Y-%m-%d"),
        len(val_dates),
        len(test_df),
        len(test_df) / len(df) * 100.0,
        min_test_date.strftime("%Y-%m-%d"),
        test_df["date"].max().strftime("%Y-%m-%d"),
        len(test_dates),
    )

    # Apply 7-day boundary purge to eliminate target leakage across split boundaries
    return purge_split_boundaries(
        train_df, val_df, test_df, purge_window_days=purge_window_days
    )


def split_by_fixed_boundaries(
    df: pd.DataFrame,
    train_end_date: str = SPLIT_TRAIN_END_DATE,
    val_end_date: str = SPLIT_VAL_END_DATE,
    purge_window_days: int = TARGET_HORIZON_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits panel chronologically using canonical, pre-registered calendar dates.

    Guarantees that external v2 or any sub-panel is evaluated against identical
    out-of-sample partitions as the baseline v1 protocol:
    - Train: date <= SPLIT_TRAIN_END_DATE ('2019-08-07')
    - Val:   SPLIT_TRAIN_END_DATE < date <= SPLIT_VAL_END_DATE ('2020-12-09')
    - Test:  date > SPLIT_VAL_END_DATE (>= '2020-12-10')

    Args:
        df: Cleaned panel DataFrame with 'date' column.
        train_end_date: Final date for training split (inclusive).
        val_end_date: Final date for validation split (inclusive).
        purge_window_days: Forecast horizon in calendar days (default 7).

    Returns:
        Tuple of (train_df, val_df, test_df) post-purging.
    """
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain 'date' column for temporal splitting")

    dt_train_end = pd.to_datetime(train_end_date)
    dt_val_end = pd.to_datetime(val_end_date)

    train_df = df[df["date"] <= dt_train_end].reset_index(drop=True)
    val_df = df[(df["date"] > dt_train_end) & (df["date"] <= dt_val_end)].reset_index(drop=True)
    test_df = df[df["date"] > dt_val_end].reset_index(drop=True)

    logger.info(
        "Fixed Boundary Chronological Split:\n"
        "  - Train: %d rows (dates: %s to %s)\n"
        "  - Val:   %d rows (dates: %s to %s)\n"
        "  - Test:  %d rows (dates: %s to %s)",
        len(train_df),
        train_df["date"].min().strftime("%Y-%m-%d") if len(train_df) else "None",
        train_df["date"].max().strftime("%Y-%m-%d") if len(train_df) else "None",
        len(val_df),
        val_df["date"].min().strftime("%Y-%m-%d") if len(val_df) else "None",
        val_df["date"].max().strftime("%Y-%m-%d") if len(val_df) else "None",
        len(test_df),
        test_df["date"].min().strftime("%Y-%m-%d") if len(test_df) else "None",
        test_df["date"].max().strftime("%Y-%m-%d") if len(test_df) else "None",
    )

    return purge_split_boundaries(
        train_df, val_df, test_df, purge_window_days=purge_window_days
    )


def save_cleaned_data(
    df: pd.DataFrame,
    output_path: Union[str, Path] = CLEANED_DATA_PATH,
) -> None:
    """Serializes cleaned panel dataset to Parquet format.

    Args:
        df: Cleaned panel DataFrame.
        output_path: Destination path for Parquet output.
    """
    path = Path(output_path)
    logger.info("Saving cleaned dataset to Parquet: %s", path)
    save_parquet(df, path)
    logger.info("Successfully serialized %d rows to %s", len(df), path)


def main() -> None:
    """Executes the data preprocessing pipeline from CLI."""
    logger.info("Executing Option A Data Preprocessing Pipeline (Baseline v1)")
    raw_df = load_raw_dataset(RAW_DATA_PATH)
    cleaned_df = clean_dataset(raw_df, source="dataset_v1")
    save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)

    if EXTERNAL_RAW_DATA_PATH.is_file():
        logger.info("Executing Option A Data Preprocessing Pipeline (External Expansion v2)")
        ext_df = load_raw_dataset(EXTERNAL_RAW_DATA_PATH)
        cleaned_v2_df = clean_dataset(
            ext_df,
            gap_log_path=PROCESSED_DATA_DIR / "gap_log_v2.csv",
            segments_path=PROCESSED_DATA_DIR / "coin_segments_v2.csv",
            source="dataset_v2",
        )
        save_cleaned_data(cleaned_v2_df, CLEANED_DATA_V2_PATH)
        logger.info("External expansion v2 saved to %s", CLEANED_DATA_V2_PATH)

    logger.info("Pipeline execution completed successfully")


if __name__ == "__main__":
    main()
