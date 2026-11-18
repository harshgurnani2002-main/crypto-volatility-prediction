"""P6 — Leak-Free Feature Engineering Tests.

All tests must PASS on a correct implementation.
Tests are designed to FAIL if leakage is introduced:
  • Future perturbation test
  • Segment isolation test
  • Imputed-row isolation (range features must be NaN)
  • Volume isolation (volume features must be NaN on imputed rows)
  • Target leakage test (feature values must not change when future targets change)
  • No forbidden column names
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CLEANED_DATA_PATH,
    FEATURES_PRIMARY_PATH,
)
from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_features,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_parquet(CLEANED_DATA_PATH)


@pytest.fixture(scope="module")
def feat() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PRIMARY_PATH)


# ---------------------------------------------------------------------------
# Basic sanity
# ---------------------------------------------------------------------------

def test_row_count_preserved(raw: pd.DataFrame, feat: pd.DataFrame) -> None:
    """features_primary.parquet must have exactly as many rows as the
    primary group in the parquet, with no rows dropped."""
    n_primary = (raw["coin_group"] == "primary").sum()
    assert len(feat) == n_primary, (
        f"Expected {n_primary} rows, got {len(feat)}"
    )


def test_coin_count(feat: pd.DataFrame) -> None:
    assert feat["crypto_name"].nunique() == 48


def test_no_target_column_in_feature_list() -> None:
    """FEATURE_COLUMNS must not contain target, target_sens, or forward-return columns."""
    forbidden = {"target", "target_sens"}
    forward_like = [c for c in FEATURE_COLUMNS if "forward" in c.lower()]
    assert not (set(FEATURE_COLUMNS) & forbidden), (
        f"Forbidden columns in FEATURE_COLUMNS: {set(FEATURE_COLUMNS) & forbidden}"
    )
    assert not forward_like, f"Forward-return columns in FEATURE_COLUMNS: {forward_like}"


def test_calendar_features_never_nan(feat: pd.DataFrame) -> None:
    for col in ("dow_sin", "dow_cos", "month_sin", "month_cos"):
        assert feat[col].notna().all(), f"{col} has NaN values"


def test_split_labels_cover_all_rows(feat: pd.DataFrame) -> None:
    assert feat["split"].isin({"train", "val", "test"}).all()
    assert feat["split"].isna().sum() == 0


def test_splits_match_date_boundaries(feat: pd.DataFrame) -> None:
    df = feat.copy()
    df["date"] = pd.to_datetime(df["date"])
    train_max = df.loc[df["split"] == "train", "date"].max()
    val_min   = df.loc[df["split"] == "val",   "date"].min()
    val_max   = df.loc[df["split"] == "val",   "date"].max()
    test_min  = df.loc[df["split"] == "test",  "date"].min()

    assert str(train_max.date()) == "2019-08-07", (
        f"train max date {train_max.date()} != 2019-08-07"
    )
    # Val starts at 2019-08-08 for all coins (split is by date, not listing)
    assert str(val_min.date()) == "2019-08-08", (
        f"val min date {val_min.date()} != 2019-08-08"
    )
    assert str(val_max.date()) == "2020-12-09", (
        f"val max date {val_max.date()} != 2020-12-09"
    )
    assert str(test_min.date()) >= "2020-12-10", (
        f"test min date {test_min.date()} < 2020-12-10"
    )


def test_segment_counts_avalanche_and_maker(feat: pd.DataFrame) -> None:
    """R1: Avalanche must have exactly 2 segments and Maker exactly 3 segments."""
    av_segs = feat[feat["crypto_name"] == "Avalanche"]["segment_id"].nunique()
    mkr_segs = feat[feat["crypto_name"] == "Maker"]["segment_id"].nunique()
    assert av_segs == 2, f"Expected Avalanche to have 2 segments, got {av_segs}"
    assert mkr_segs == 3, f"Expected Maker to have 3 segments, got {mkr_segs}"


# ---------------------------------------------------------------------------
# R3 / P6-1 — Future perturbation test (Zero-Tolerance Leakage Guard)
# ---------------------------------------------------------------------------

def test_future_perturbation_does_not_alter_past_features(raw: pd.DataFrame) -> None:
    """R3 / S5: Perturb all raw numeric inputs across all primary coins after
    a clean cutoff date (2021-04-20) where rv_7 is non-NaN for 45 coins (100% of
    the 45 primary coins trading that day; remaining 3 panel coins—Casper, Internet
    Computer, Toncoin—had not yet listed).

    Assert every feature at or before the cutoff is completely unchanged, with
    strict zero tolerance ((o == p) | (both NaN)).
    """
    CUT = pd.Timestamp("2021-04-20")

    raw_mod = raw.copy()
    raw_mod["date"] = pd.to_datetime(raw_mod["date"])

    # Perturb all numeric inputs after CUT for all coins
    mask_future = raw_mod["date"] > CUT
    for col in ("open", "high", "low", "close", "volume", "market_cap", "turnover"):
        if col in raw_mod.columns:
            raw_mod.loc[mask_future, col] *= 999.0

    feat_orig = build_features(raw)
    feat_pert = build_features(raw_mod)

    orig_past = feat_orig[pd.to_datetime(feat_orig["date"]) <= CUT]
    pert_past = feat_pert[pd.to_datetime(feat_pert["date"]) <= CUT]

    for col in FEATURE_COLUMNS:
        o = orig_past[col].values
        p = pert_past[col].values
        both_nan = np.isnan(o) & np.isnan(p)
        exact_equal = (o == p) | both_nan
        assert exact_equal.all(), (
            f"Future perturbation changed {col} at or before {CUT} on {(~exact_equal).sum()} rows (zero tolerance violated)"
        )


def test_mutation_across_feature_families_caught_by_guard(raw: pd.DataFrame) -> None:
    """S4: Invariant check verifying that if any feature family is mutated
    with a forward lookahead (shift(-1)), the leakage guard catches it (fails).
    Covers rv, parkinson, garman_klass, atr/natr, bollinger, semi_vol, vol_zscore,
    and all lag families.
    """
    CUT = pd.Timestamp("2021-04-20")

    raw_mod = raw.copy()
    raw_mod["date"] = pd.to_datetime(raw_mod["date"])
    mask_future = raw_mod["date"] > CUT
    for col in ("open", "high", "low", "close", "volume", "market_cap", "turnover"):
        if col in raw_mod.columns:
            raw_mod.loc[mask_future, col] *= 999.0

    feat_orig = build_features(raw)
    feat_pert = build_features(raw_mod)

    # Volatility and range families
    vol_families = [
        "rv_7", "rv_14", "rv_30",
        "parkinson_14", "garman_klass_14", "atr_14", "natr_14",
        "bb_width_20", "bb_pct_20", "semi_vol_14", "vol_zscore_20",
    ]
    for fam in vol_families:
        f_orig = feat_orig.copy()
        f_pert = feat_pert.copy()
        f_orig[fam] = f_orig.groupby("crypto_name")[fam].shift(-1)
        f_pert[fam] = f_pert.groupby("crypto_name")[fam].shift(-1)
        orig_past = f_orig[pd.to_datetime(f_orig["date"]) <= CUT]
        pert_past = f_pert[pd.to_datetime(f_pert["date"]) <= CUT]
        o = orig_past[fam].values
        p = pert_past[fam].values
        both_nan = np.isnan(o) & np.isnan(p)
        exact_equal = (o == p) | both_nan
        assert not exact_equal.all(), f"Guard gap: mutation in {fam} went undetected!"

    # Lag families: forward mutation on the underlying source series
    for src_col in ["log_return", "garman_klass_14", "turnover"]:
        for lag_step in [1, 3, 7, 14]:
            fam = f"{src_col}_lag{lag_step}"
            f_orig = feat_orig.copy()
            f_pert = feat_pert.copy()
            f_orig[fam] = f_orig.groupby(["crypto_name", "segment_id"])[src_col].shift(-1)
            f_pert[fam] = f_pert.groupby(["crypto_name", "segment_id"])[src_col].shift(-1)
            orig_past = f_orig[pd.to_datetime(f_orig["date"]) <= CUT]
            pert_past = f_pert[pd.to_datetime(f_pert["date"]) <= CUT]
            o = orig_past[fam].values
            p = pert_past[fam].values
            both_nan = np.isnan(o) & np.isnan(p)
            exact_equal = (o == p) | both_nan
            assert not exact_equal.all(), f"Guard gap: mutation in {fam} went undetected!"


# ---------------------------------------------------------------------------
# P6-2 — Segment isolation test
# ---------------------------------------------------------------------------

def test_segment_isolation(raw: pd.DataFrame) -> None:
    """Modifying prices in segment 0 of Avalanche must not change features
    in segment 1 of Avalanche.

    Avalanche has 2 segments (segment 0 in val before gap, segment 1 in val/test after gap).
    """
    COIN = "Avalanche"

    feat_orig = build_features(raw)
    coin_orig = feat_orig[feat_orig["crypto_name"] == COIN].copy()
    seg0_dates = coin_orig.loc[coin_orig["segment_id"] == 0, "date"]

    raw_mod = raw.copy()
    raw_mod["date"] = pd.to_datetime(raw_mod["date"])
    mask = (raw_mod["crypto_name"] == COIN) & (
        raw_mod["date"].isin(pd.to_datetime(seg0_dates))
    )
    for col in ("open", "high", "low", "close"):
        raw_mod.loc[mask, col] *= 999.0

    feat_pert = build_features(raw_mod)
    coin_pert = feat_pert[feat_pert["crypto_name"] == COIN].copy()

    # Rows in segment ≥ 1 must be unchanged
    orig_s1 = coin_orig[coin_orig["segment_id"] >= 1]
    pert_s1 = coin_pert[coin_pert["segment_id"] >= 1]

    num_cols = [c for c in FEATURE_COLUMNS
                if c not in ("dow_sin", "dow_cos", "month_sin", "month_cos")]
    for col in num_cols:
        if col in orig_s1.columns:
            o = orig_s1[col].values
            p = pert_s1[col].values
            both_valid = (~np.isnan(o)) & (~np.isnan(p))
            if both_valid.any():
                assert np.allclose(o[both_valid], p[both_valid], rtol=1e-6), (
                    f"Segment 0 perturbation changed {col} in segment 1+ of {COIN}"
                )


# ---------------------------------------------------------------------------
# P6-3 — Imputed-row isolation (range features must be NaN)
# ---------------------------------------------------------------------------

def test_range_features_nan_on_imputed_rows(feat: pd.DataFrame) -> None:
    """Parkinson, Garman-Klass, and ATR must be NaN on every imputed row
    (open/high/low are NaN there, so the estimators cannot observe them).
    """
    imputed = feat[feat["is_imputed"]]
    for col in ("parkinson_14", "garman_klass_14", "atr_14", "natr_14"):
        bad = imputed[col].notna().sum()
        assert bad == 0, (
            f"{col} has {bad} non-NaN values on imputed rows"
        )


# ---------------------------------------------------------------------------
# P6-4 — Volume isolation (volume features must be NaN on imputed rows)
# ---------------------------------------------------------------------------

def test_volume_features_nan_on_imputed_rows(feat: pd.DataFrame) -> None:
    """vol_zscore_20 must be NaN on every imputed row (volume is masked there)."""
    imputed = feat[feat["is_imputed"]]
    bad = imputed["vol_zscore_20"].notna().sum()
    assert bad == 0, (
        f"vol_zscore_20 has {bad} non-NaN values on imputed rows"
    )

    # turnover_lag* lags should propagate NaN when the source turnover is NaN
    # (imputed rows have NaN turnover in the parquet)
    # At lag=1 specifically: if row t is imputed, turnover_lag1 at row t+1
    # must be NaN because the source was NaN.
    # We can't assert the whole column here (some lag-1 values come from
    # observed rows), but we can confirm that turnover itself is NaN on
    # imputed rows.
    bad_to = imputed["turnover"].notna().sum()
    assert bad_to == 0, (
        f"turnover has {bad_to} non-NaN values on imputed rows in features_primary.parquet"
    )


# ---------------------------------------------------------------------------
# P6-5 — Target leakage test
# ---------------------------------------------------------------------------

def test_target_perturbation_does_not_alter_features(raw: pd.DataFrame) -> None:
    """Modifying target values on future rows must not change feature values
    on past rows.  If any feature reads target, this test will fail.
    """
    CUT = pd.Timestamp("2021-01-01")
    COIN = "Ethereum"

    feat_orig = build_features(raw)

    raw_mod = raw.copy()
    raw_mod["date"] = pd.to_datetime(raw_mod["date"])
    mask_future = (raw_mod["crypto_name"] == COIN) & (raw_mod["date"] > CUT)
    # Perturb targets
    raw_mod.loc[mask_future, "target"] = 9999.0
    raw_mod.loc[mask_future, "target_sens"] = 9999.0

    feat_pert = build_features(raw_mod)

    orig_eth = feat_orig[
        (feat_orig["crypto_name"] == COIN)
        & (pd.to_datetime(feat_orig["date"]) <= CUT)
    ]
    pert_eth = feat_pert[
        (feat_pert["crypto_name"] == COIN)
        & (pd.to_datetime(feat_pert["date"]) <= CUT)
    ]

    num_cols = [c for c in FEATURE_COLUMNS
                if c not in ("dow_sin", "dow_cos", "month_sin", "month_cos")]
    for col in num_cols:
        if col in orig_eth.columns:
            o = orig_eth[col].values
            p = pert_eth[col].values
            both_valid = (~np.isnan(o)) & (~np.isnan(p))
            if both_valid.any():
                assert np.allclose(o[both_valid], p[both_valid], rtol=1e-6), (
                    f"Target perturbation changed {col} at/before {CUT} for {COIN}"
                )


# ---------------------------------------------------------------------------
# P6-6 — Warm-up rows are NaN (not filled, not 0)
# ---------------------------------------------------------------------------

def test_warmup_positions_are_nan_not_zero(feat: pd.DataFrame) -> None:
    """The very first row of a new segment (where the segment starts mid-timeline,
    i.e., segment_id > 0 for that coin) must have NaN rv_7, because there are
    0 prior rows in the new segment and the warm-up requirement (≥6 of 7) cannot
    be met.

    Segment 0 for long-history coins (Bitcoin, Ethereum) may have non-NaN rv_7
    on their first row in the DataFrame if they accumulated returns before 2020.
    Those are not tested here — only segment starts ≥1 are checked.
    """
    df = feat.copy().sort_values(["crypto_name", "date"])
    df["prev_seg"] = df.groupby("crypto_name")["segment_id"].shift(1)

    # Rows where the segment_id increased (new segment started at THIS row)
    new_seg_starts = df[
        (df["segment_id"] != df["prev_seg"])
        & df["prev_seg"].notna()   # skip the first row of each coin entirely
    ]

    # At the first row of a new segment there are 0 prior rows in the segment,
    # so rv_7 must be NaN (min_periods=6 not met).
    bad = new_seg_starts["rv_7"].notna().sum()
    assert bad == 0, (
        f"rv_7 is non-NaN on {bad} segment-transition rows (expected NaN: warm-up not met)"
    )


# ---------------------------------------------------------------------------
# P6-7 — Segment boundary: lags must not cross segments
# ---------------------------------------------------------------------------

def test_lags_do_not_cross_segments(feat: pd.DataFrame) -> None:
    """The first row of a new segment (segment_id > 0) must have NaN for
    all lag-1 columns, because the previous row belongs to a different segment.
    """
    df = feat.copy()
    # Find first rows of segment > 0 for each coin
    seg_starts = df[df["segment_id"] > 0].groupby("crypto_name").apply(
        lambda g: g[g["segment_id"] != g["segment_id"].shift(1)]
    ).reset_index(drop=True)

    # Subset to rows where segment_id changed from previous row in the coin
    df_sorted = df.sort_values(["crypto_name", "date"])
    df_sorted["prev_seg"] = df_sorted.groupby("crypto_name")["segment_id"].shift(1)
    new_seg_rows = df_sorted[
        df_sorted["segment_id"] != df_sorted["prev_seg"]
    ]
    # Drop the very first row per coin (prev_seg is NaN there)
    new_seg_rows = new_seg_rows.dropna(subset=["prev_seg"])

    lag1_cols = [c for c in feat.columns if c.endswith("_lag1")]
    for col in lag1_cols:
        bad = new_seg_rows[col].notna().sum()
        assert bad == 0, (
            f"{col} is non-NaN on {bad} segment-start rows (lag crossed segment boundary)"
        )
