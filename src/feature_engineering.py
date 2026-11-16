"""Feature Engineering Module — Leak-Free Primary Coin Group (Prompt P).

Design rules
============
* Primary group only  (coin_group == 'primary', 48 coins, 67 650 rows).
* All rolling / lag operations run within (crypto_name, segment_id).
  A new segment starts when is_gap_unfilled == True  OR  the calendar
  gap from the previous grid row exceeds 3 days.
* price_obs_{col} = col where is_observed else NaN.
  Range and volume features are therefore NaN on every imputed row.
* No future values cross into the past (pure look-back windows).
* target and target_sens are carried from the parquet; no forward-
  return columns are added.
* Rows are NEVER dropped.  Warm-up positions get NaN, not 0 or forward-fill.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ANNUALIZATION_FACTOR,
    BOLLINGER_STD_DEV,
    BOLLINGER_WINDOW,
    CLEANED_DATA_PATH,
    COIN_GROUP_PRIMARY,
    EPSILON,
    FEATURES_PRIMARY_PATH,
    MAX_CALENDAR_FILL_DAYS,
    PROCESSED_DATA_DIR,
    SPLIT_TRAIN_END_DATE,
    SPLIT_VAL_END_DATE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RV_WINDOWS: list[int] = [7, 14, 30]
RANGE_WINDOW: int = 14
ATR_WINDOW: int = 14
SEMI_VOL_WINDOW: int = 14
VOL_ZSCORE_WINDOW: int = 20
LAG_COLS: list[str] = ["log_return", "garman_klass_14", "turnover"]
LAG_STEPS: list[int] = [1, 3, 7, 14]

# Minimum fraction of non-NaN rows required in a rolling window
MIN_OBS_FRAC: float = 0.80


# ---------------------------------------------------------------------------
# R1 / P1 — Segment construction
# ---------------------------------------------------------------------------

def _build_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Add segment_id per coin.

    Redefined per R1: segment_id increments once per break episode. A run of
    consecutive gap or unfilled rows constitutes one break. When valid observation
    data resumes following an unfilled gap sequence (or calendar gap > 3 days),
    segment_id increments by 1.

    Segment IDs are coin-local (0-indexed for each coin).
    """
    df = df.sort_values(["crypto_name", "date"]).copy()
    grouped = df.groupby("crypto_name")
    df["_prev_unfilled"] = grouped["is_gap_unfilled"].shift(1).fillna(False)
    df["_prev_date"] = grouped["date"].shift(1)
    df["_cal_gap"] = (df["date"] - df["_prev_date"]).dt.days

    # New segment start: a valid observation row following an unfilled gap run or calendar jump > 3d
    df["_is_new_seg"] = (~df["is_gap_unfilled"]) & (
        df["_prev_unfilled"] | (df["_cal_gap"].fillna(0) > MAX_CALENDAR_FILL_DAYS)
    )

    df["segment_id"] = grouped["_is_new_seg"].cumsum().astype(int)

    df = df.drop(columns=["_prev_unfilled", "_prev_date", "_cal_gap", "_is_new_seg"])
    return df


# ---------------------------------------------------------------------------
# P2 / R2 — Observation masks and clean return recomputation
# ---------------------------------------------------------------------------

def _apply_obs_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Add price_obs_* and volume_obs columns (NaN on imputed rows)."""
    for col in ("open", "high", "low", "close"):
        df[f"price_obs_{col}"] = np.where(df["is_observed"], df[col], np.nan)
    df["volume_obs"] = np.where(df["is_observed"], df["volume"], np.nan)
    return df


def _recompute_clean_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Recomputes daily clean log returns from price_obs_close within (crypto_name, segment_id).

    Per R2: Computed directly from observation-masked prices so that price perturbations
    propagate directly to log returns and rolling volatility features.
    """
    grp_seg = df.groupby(["crypto_name", "segment_id"], sort=False)
    prev_date = grp_seg["date"].shift(1)
    prev_close = grp_seg["price_obs_close"].shift(1)
    curr_close = df["price_obs_close"]

    valid_mask = (
        df["is_observed"]
        & prev_close.notna()
        & ((df["date"] - prev_date).dt.days == 1)
        & (curr_close > 0)
        & (prev_close > 0)
    )

    log_returns = np.full(len(df), np.nan, dtype=np.float64)
    log_returns[valid_mask] = np.log(curr_close[valid_mask] / prev_close[valid_mask])
    df["log_return"] = log_returns
    return df


# ---------------------------------------------------------------------------
# P3 — Rolling helpers
# ---------------------------------------------------------------------------

def _seg_groupby(df: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    return df.groupby(["crypto_name", "segment_id"], sort=False, group_keys=False)


def _min_periods(window: int) -> int:
    """Minimum non-NaN observations required (80 % of window, at least 2)."""
    return max(2, int(np.ceil(window * MIN_OBS_FRAC)))


# --- Realized volatility (std of log returns, annualized) ------------------

def _rv(series: pd.Series, window: int) -> pd.Series:
    mp = _min_periods(window)
    return series.rolling(window, min_periods=mp).std() * ANNUALIZATION_FACTOR


def _add_rv_features(df: pd.DataFrame) -> pd.DataFrame:
    lr = df.groupby(["crypto_name", "segment_id"], sort=False, group_keys=False)[
        "log_return"
    ]
    for w in RV_WINDOWS:
        col = f"rv_{w}"
        df[col] = lr.apply(lambda s: _rv(s, w))
    return df


# --- Parkinson volatility ---------------------------------------------------

def _parkinson_seg(group: pd.DataFrame, window: int, mp: int) -> pd.Series:
    h = group["price_obs_high"]
    lo = group["price_obs_low"]
    sq = np.log(h / lo.replace(0, np.nan)) ** 2  # NaN if h or l is NaN

    def _roll(s: pd.Series) -> pd.Series:
        return s.rolling(window, min_periods=mp).mean()

    var = _roll(sq) / (4.0 * np.log(2))
    return np.sqrt(var.clip(lower=0)) * ANNUALIZATION_FACTOR


def _add_parkinson(df: pd.DataFrame) -> pd.DataFrame:
    mp = _min_periods(RANGE_WINDOW)
    df["parkinson_14"] = _seg_groupby(df).apply(
        lambda g: _parkinson_seg(g, RANGE_WINDOW, mp)
    )
    return df


# --- Garman-Klass volatility ------------------------------------------------

def _gk_seg(group: pd.DataFrame, window: int, mp: int) -> pd.Series:
    h  = group["price_obs_high"].replace(0, np.nan)
    lo = group["price_obs_low"].replace(0, np.nan)
    op = group["price_obs_open"].replace(0, np.nan)
    cl = group["price_obs_close"].replace(0, np.nan)

    term1 = 0.5 * np.log(h / lo) ** 2
    term2 = (2.0 * np.log(2) - 1.0) * np.log(cl / op) ** 2

    daily_var = term1 - term2  # NaN where any price is NaN

    def _roll(s: pd.Series) -> pd.Series:
        return s.rolling(window, min_periods=mp).mean()

    var = _roll(daily_var)
    return np.sqrt(var.clip(lower=0)) * ANNUALIZATION_FACTOR


def _add_garman_klass(df: pd.DataFrame) -> pd.DataFrame:
    mp = _min_periods(RANGE_WINDOW)
    df["garman_klass_14"] = _seg_groupby(df).apply(
        lambda g: _gk_seg(g, RANGE_WINDOW, mp)
    )
    return df


# --- ATR and NATR -----------------------------------------------------------

def _atr_seg(group: pd.DataFrame, window: int) -> pd.Series:
    h  = group["price_obs_high"]
    lo = group["price_obs_low"]
    cl = group["price_obs_close"]

    # Previous close: NaN unless the previous row is observed
    prev_obs = group["is_observed"].shift(1)
    prev_cl  = cl.shift(1)
    prev_cl  = prev_cl.where(prev_obs.fillna(False), other=np.nan)

    hl   = h - lo
    hpc  = (h - prev_cl).abs()
    lpc  = (lo - prev_cl).abs()
    tr   = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)

    # EMA with span=window (pandas ewm)
    return tr.ewm(span=window, min_periods=1, adjust=False).mean()


def _add_atr_natr(df: pd.DataFrame) -> pd.DataFrame:
    df["atr_14"] = _seg_groupby(df).apply(
        lambda g: _atr_seg(g, ATR_WINDOW)
    )
    # NATR: NaN when close is NaN or zero
    cl_safe = df["price_obs_close"].replace(0, np.nan)
    df["natr_14"] = df["atr_14"] / cl_safe * 100.0
    # On imputed rows, atr is derived from NaN prices → already NaN
    return df


# --- Bollinger Bands --------------------------------------------------------

def _bb_seg(group: pd.DataFrame, window: int, mp: int) -> pd.DataFrame:
    cl = group["price_obs_close"]
    mid   = cl.rolling(window, min_periods=mp).mean()
    sigma = cl.rolling(window, min_periods=mp).std()
    upper = mid + BOLLINGER_STD_DEV * sigma
    lower = mid - BOLLINGER_STD_DEV * sigma

    width = (upper - lower) / mid.replace(0, np.nan)
    denom = (upper - lower).replace(0, np.nan)
    pct   = (cl - lower) / denom

    return pd.DataFrame(
        {"bb_width_20": width, "bb_pct_20": pct},
        index=group.index,
    )


def _add_bollinger(df: pd.DataFrame) -> pd.DataFrame:
    mp = _min_periods(BOLLINGER_WINDOW)
    bb = _seg_groupby(df).apply(lambda g: _bb_seg(g, BOLLINGER_WINDOW, mp))
    df["bb_width_20"] = bb["bb_width_20"]
    df["bb_pct_20"]   = bb["bb_pct_20"]
    return df


# --- Semi-volatility (downside) --------------------------------------------

def _semivol_seg(series: pd.Series, window: int) -> pd.Series:
    """Downside semi-volatility.

    For each rolling window of `window` observed log_returns, compute the
    std of the negative returns.  The window requires:
      • ≥ 80 % non-NaN log_returns (same as other vol estimators), AND
      • ≥ 2 strictly negative returns (std is undefined with < 2 observations).

    If either condition fails, the result is NaN.
    """
    mp = _min_periods(window)   # min non-NaN log_returns in window

    def _roll(s: pd.Series) -> pd.Series:
        def _std_neg(arr: np.ndarray) -> float:
            neg = arr[~np.isnan(arr)]
            # Check 80 % observed coverage
            obs_count = len(neg)
            if obs_count < mp:
                return np.nan
            neg = neg[neg < 0]
            if len(neg) < 2:
                return np.nan
            return float(np.std(neg, ddof=1)) * ANNUALIZATION_FACTOR

        return s.rolling(window, min_periods=mp).apply(_std_neg, raw=True)

    return _roll(series)


def _add_semi_vol(df: pd.DataFrame) -> pd.DataFrame:
    df["semi_vol_14"] = _seg_groupby(df)["log_return"].apply(
        lambda s: _semivol_seg(s, SEMI_VOL_WINDOW)
    )
    return df


# --- Volume z-score ---------------------------------------------------------

def _vol_zscore_seg(series: pd.Series, window: int, mp: int) -> pd.Series:
    mu  = series.rolling(window, min_periods=mp).mean()
    sig = series.rolling(window, min_periods=mp).std()
    return (series - mu) / sig.replace(0, np.nan)


def _add_vol_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mp = _min_periods(VOL_ZSCORE_WINDOW)
    df["vol_zscore_20"] = _seg_groupby(df)["volume_obs"].apply(
        lambda s: _vol_zscore_seg(s, VOL_ZSCORE_WINDOW, mp)
    )
    return df


# --- Lags -------------------------------------------------------------------

def _add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Within-segment lags: NaN if the lag reaches before the segment start."""
    grp = _seg_groupby(df)
    for col in LAG_COLS:
        for lag in LAG_STEPS:
            new_col = f"{col}_lag{lag}"
            df[new_col] = grp[col].shift(lag)
    return df


# --- Calendar cyclical features (never NaN) --------------------------------

def _add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    dow = df["date"].dt.day_of_week  # 0=Mon … 6=Sun
    mon = df["date"].dt.month

    df["dow_sin"]   = np.sin(2 * np.pi * dow   / 7.0)
    df["dow_cos"]   = np.cos(2 * np.pi * dow   / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * (mon - 1) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * (mon - 1) / 12.0)
    return df


# ---------------------------------------------------------------------------
# P3 — Orchestration
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = (
    [f"rv_{w}" for w in RV_WINDOWS]
    + ["parkinson_14", "garman_klass_14", "atr_14", "natr_14"]
    + ["bb_width_20", "bb_pct_20"]
    + ["semi_vol_14"]
    + ["vol_zscore_20"]
    + [f"{c}_lag{l}" for c in LAG_COLS for l in LAG_STEPS]
    + ["dow_sin", "dow_cos", "month_sin", "month_cos"]
)

ID_COLUMNS: list[str] = ["crypto_name", "date", "split", "segment_id"]
OUTPUT_COLUMNS: list[str] = (
    ID_COLUMNS + FEATURE_COLUMNS + ["target", "target_sens"]
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature pipeline on primary coins.

    Parameters
    ----------
    df : cleaned_crypto_data.parquet (all coin groups).

    Returns
    -------
    DataFrame with all feature columns + target/target_sens.
    Rows are never dropped; warm-up / imputed positions carry NaN.
    """
    # --- filter primary group
    prim = df[df["coin_group"] == COIN_GROUP_PRIMARY].copy()
    logger.info("Primary rows: %d, coins: %d", len(prim), prim["crypto_name"].nunique())

    prim["date"] = pd.to_datetime(prim["date"])
    prim = prim.sort_values(["crypto_name", "date"]).reset_index(drop=True)

    # --- P1: segments
    prim = _build_segments(prim)
    n_seg = prim.groupby("crypto_name")["segment_id"].max() + 1
    logger.info("Segments per coin (max): %s", n_seg.to_dict())

    # --- split labels (before computing features; no data dependency)
    conditions = [
        prim["date"] <= SPLIT_TRAIN_END_DATE,
        prim["date"] <= SPLIT_VAL_END_DATE,
    ]
    choices = ["train", "val"]
    prim["split"] = np.select(conditions, choices, default="test")

    # --- P2: observation masks
    prim = _apply_obs_mask(prim)

    # --- R2: recompute clean log_returns from price_obs_close within segment
    prim = _recompute_clean_log_returns(prim)

    # --- P3: features
    logger.info("Computing rv features …")
    prim = _add_rv_features(prim)

    logger.info("Computing Parkinson …")
    prim = _add_parkinson(prim)

    logger.info("Computing Garman-Klass …")
    prim = _add_garman_klass(prim)

    logger.info("Computing ATR / NATR …")
    prim = _add_atr_natr(prim)

    logger.info("Computing Bollinger Bands …")
    prim = _add_bollinger(prim)

    logger.info("Computing semi-volatility …")
    prim = _add_semi_vol(prim)

    logger.info("Computing volume z-score …")
    prim = _add_vol_zscore(prim)

    logger.info("Computing lags …")
    prim = _add_lags(prim)

    logger.info("Computing calendar features …")
    prim = _add_calendar(prim)

    # --- P2 enforcement: null-out range/volume features on imputed rows.
    # Range estimators (Parkinson, GK, ATR, NATR) are defined only on
    # observed rows. Even though the rolling window may accumulate enough
    # observed rows to produce a value at the imputed row's position, the
    # design contract is: imputed row → NaN in range features.
    _RANGE_FEATURES = ("parkinson_14", "garman_klass_14", "atr_14", "natr_14")
    imp_mask = prim["is_imputed"]
    for col in _RANGE_FEATURES:
        prim.loc[imp_mask, col] = np.nan

    # --- drop obs-mask helper columns (not part of output schema)
    prim = prim.drop(
        columns=[
            "price_obs_open", "price_obs_high", "price_obs_low",
            "price_obs_close", "volume_obs",
        ],
    )

    logger.info("Feature build complete; total columns: %d", len(prim.columns))
    return prim


# ---------------------------------------------------------------------------
# P4 — NaN accounting
# ---------------------------------------------------------------------------

def nan_accounting(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-feature × per-split NaN count table."""
    rows = []
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        n   = len(sub)
        for col in FEATURE_COLUMNS:
            nan_n = int(sub[col].isna().sum())
            rows.append(
                {
                    "feature": col,
                    "split": split,
                    "total_rows": n,
                    "non_nan": n - nan_n,
                    "nan_count": nan_n,
                    "nan_pct": round(100 * nan_n / n, 2) if n else 0.0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    logger.info("Loading parquet from %s", CLEANED_DATA_PATH)
    raw = pd.read_parquet(CLEANED_DATA_PATH)

    feat = build_features(raw)

    logger.info("Writing features parquet to %s", FEATURES_PRIMARY_PATH)
    feat.to_parquet(FEATURES_PRIMARY_PATH, index=False)

    # NaN accounting
    accounting = nan_accounting(feat)
    accounting_path = PROCESSED_DATA_DIR / "nan_accounting.csv"
    accounting.to_csv(accounting_path, index=False)
    logger.info("NaN accounting written to %s", accounting_path)

    # Print summary
    print("\n=== features_primary.parquet ===")
    print(f"Rows: {len(feat)}  Cols: {len(feat.columns)}")
    print(f"Splits: {feat.groupby('split').size().to_dict()}")
    print(f"Columns: {list(feat.columns)}")

    print("\n=== NaN accounting (non-NaN counts) ===")
    pivot = accounting.pivot_table(
        index="feature", columns="split", values="nan_pct", aggfunc="first"
    )
    pivot.columns.name = None
    pivot = pivot[["train", "val", "test"]]
    print(pivot.to_string())


if __name__ == "__main__":
    main()
