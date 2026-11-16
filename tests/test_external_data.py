"""Property and Cryptographic Integrity Tests for External Data Expansion (v2).

Enforces non-negotiable quantitative invariants:
1. Immutability of baseline data/raw/dataset.csv via cryptographic SHA-256 hash.
2. Cryptographic provenance in data/raw/external/MANIFEST.csv matches on-disk files.
3. Uniqueness of (crypto_name, date) composite key in cleaned_crypto_data_v2.parquet.
4. Non-null validity of the 'source' provenance column in v2.
5. Invariant: split row sums strictly equal the panel (pre- and post-purging).
6. Invariant: split boundaries strictly match pre-registered dates.
7. Invariant: no return spans an unobserved gap or touches imputed/unfilled rows.
8. Invariant: market cap provenance strictly conforms to authorized source rules.
"""

import hashlib
from pathlib import Path
import pandas as pd
import pytest

from src.config import (
    CLEANED_DATA_PATH,
    CLEANED_DATA_V2_PATH,
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    RAW_DATA_PATH,
    SPLIT_TEST_END_DATE,
    SPLIT_TEST_START_DATE,
    SPLIT_TRAIN_END_DATE,
    SPLIT_VAL_END_DATE,
)
from src.data_preprocessing import split_by_fixed_boundaries

EXPECTED_RAW_DATASET_SHA256: str = (
    "9495893c031e1badd6cd680b31658fb4a1c7bd38a9e0617893d76b9c4147ed4f"
)


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hex digest for a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def test_raw_dataset_csv_sha256_unmodified() -> None:
    """Verifies that data/raw/dataset.csv has never been modified or overwritten."""
    assert RAW_DATA_PATH.is_file(), f"Baseline dataset not found at {RAW_DATA_PATH}"
    actual_sha256 = compute_sha256(RAW_DATA_PATH)
    assert actual_sha256 == EXPECTED_RAW_DATASET_SHA256, (
        f"CRITICAL VIOLATION: Baseline dataset.csv was modified!\n"
        f"Expected SHA-256: {EXPECTED_RAW_DATASET_SHA256}\n"
        f"Actual SHA-256:   {actual_sha256}"
    )


def test_manifest_csv_sha256_integrity() -> None:
    """Verifies that every raw file listed in MANIFEST.csv matches its cryptographic SHA-256."""
    assert EXTERNAL_MANIFEST_PATH.is_file(), (
        f"External manifest not found at {EXTERNAL_MANIFEST_PATH}"
    )
    manifest_df = pd.read_csv(EXTERNAL_MANIFEST_PATH)
    assert len(manifest_df) == 53, f"Expected 53 entries in MANIFEST.csv, got {len(manifest_df)}"

    required_cols = {"file_name", "crypto_name", "source", "symbol", "url", "sha256"}
    assert required_cols.issubset(manifest_df.columns), (
        f"MANIFEST.csv missing required columns: {required_cols - set(manifest_df.columns)}"
    )

    for _, row in manifest_df.iterrows():
        raw_file = EXTERNAL_DATA_DIR / row["file_name"]
        assert raw_file.is_file(), f"Raw file {raw_file} missing from disk"
        actual_hash = compute_sha256(raw_file)
        assert actual_hash == row["sha256"], (
            f"Hash mismatch for {row['file_name']}: recorded {row['sha256']} vs disk {actual_hash}"
        )


def test_no_duplicate_crypto_name_date_in_v2() -> None:
    """Verifies that cleaned_crypto_data_v2.parquet has zero duplicate (crypto_name, date) records."""
    assert CLEANED_DATA_V2_PATH.is_file(), (
        f"Cleaned v2 parquet not found at {CLEANED_DATA_V2_PATH}"
    )
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)
    duplicates = df_v2.duplicated(subset=["crypto_name", "date"]).sum()
    assert duplicates == 0, f"Found {duplicates} duplicate (crypto_name, date) pairs in v2 panel!"


def test_source_column_in_v2_has_no_nulls() -> None:
    """Verifies that the 'source' provenance column in v2 has zero nulls and correct tags."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)
    assert "source" in df_v2.columns, "Column 'source' missing from v2 parquet!"
    null_count = df_v2["source"].isna().sum()
    assert null_count == 0, f"Column 'source' contains {null_count} null values in v2!"
    assert (df_v2["source"] == "dataset_v2").all(), (
        f"Unexpected source values in v2: {df_v2['source'].unique()}"
    )


def test_split_row_sums_equal_panel() -> None:
    """Property test: partitioned split rows sum exactly to total panel rows (pre- and post-purge)."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)

    # Pre-purge split
    tr_0, va_0, te_0 = split_by_fixed_boundaries(df_v2, purge_window_days=0)
    assert len(tr_0) + len(va_0) + len(te_0) == len(df_v2), (
        f"Pre-purge split row sum ({len(tr_0) + len(va_0) + len(te_0)}) does not equal panel ({len(df_v2)})"
    )

    # 7-day post-purge split
    tr_p, va_p, te_p = split_by_fixed_boundaries(df_v2, purge_window_days=7)
    dropped_train = len(tr_0) - len(tr_p)
    dropped_val = len(va_0) - len(va_p)
    dropped_test = len(te_0) - len(te_p)
    assert dropped_test == 0, "Test partition should have 0 rows dropped by forward boundary purge"
    assert len(tr_p) + len(va_p) + len(te_p) == len(df_v2) - (dropped_train + dropped_val), (
        "Post-purge split row sum does not match panel minus purged rows!"
    )


def test_split_boundaries_equal_preregistered() -> None:
    """Property test: partitioned dates strictly obey pre-registered chronological boundaries."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)
    tr, va, te = split_by_fixed_boundaries(df_v2, purge_window_days=7)

    dt_train_end = pd.to_datetime(SPLIT_TRAIN_END_DATE)
    dt_val_end = pd.to_datetime(SPLIT_VAL_END_DATE)
    dt_test_start = pd.to_datetime(SPLIT_TEST_START_DATE)
    dt_test_end = pd.to_datetime(SPLIT_TEST_END_DATE)

    if len(tr) > 0:
        assert tr["date"].max() <= dt_train_end, (
            f"Train date {tr['date'].max()} exceeds pre-registered boundary {dt_train_end}"
        )
    if len(va) > 0:
        assert va["date"].min() > dt_train_end, (
            f"Val min date {va['date'].min()} violates pre-registered boundary {dt_train_end}"
        )
        assert va["date"].max() <= dt_val_end, (
            f"Val max date {va['date'].max()} exceeds pre-registered boundary {dt_val_end}"
        )
    if len(te) > 0:
        assert te["date"].min() >= dt_test_start, (
            f"Test min date {te['date'].min()} is before pre-registered start {dt_test_start}"
        )
        assert te["date"].max() <= dt_test_end, (
            f"Test max date {te['date'].max()} exceeds pre-registered cutoff {dt_test_end}"
        )


def test_no_return_spans_a_gap() -> None:
    """Property test: no return calculation spans an unobserved gap or touched imputed rows."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)
    df_v2 = df_v2.sort_values(by=["crypto_name", "date"]).reset_index(drop=True)

    # For every valid return, check that row t and row t-1 are observed and separated by exactly 1 day
    grouped = df_v2.groupby("crypto_name")
    prev_date = grouped["date"].shift(1)
    prev_obs = grouped["is_observed"].shift(1).fillna(False).astype(bool)

    valid_ret_mask = df_v2["log_return"].notna()
    assert (df_v2.loc[valid_ret_mask, "is_observed"] == True).all(), (
        "Found valid return where current row is_observed == False!"
    )
    assert prev_obs.loc[valid_ret_mask].all(), (
        "Found valid return where previous row is_observed == False!"
    )
    date_gaps = (df_v2.loc[valid_ret_mask, "date"] - prev_date.loc[valid_ret_mask]).dt.days
    assert (date_gaps == 1).all(), (
        f"Found valid return spanning a calendar gap > 1 day: {date_gaps[date_gaps != 1].unique()}"
    )


def test_no_row_has_market_cap_from_unauthorized_source() -> None:
    """Property test: market cap provenance strictly conforms to authorized source rules."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)

    raw_base = pd.read_csv(RAW_DATA_PATH)
    raw_base["date_str"] = pd.to_datetime(raw_base["date"], utc=True).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    raw_obs_map = raw_base.set_index(["crypto_name", "date_str"])["marketCap"].to_dict()

    df_v2_sub = df_v2.copy()
    df_v2_sub["date_str"] = df_v2_sub["date"].dt.strftime("%Y-%m-%d")

    # Vectorized checks
    is_interp = df_v2_sub["is_interpolated_mcap"]
    keys = list(zip(df_v2_sub["crypto_name"], df_v2_sub["date_str"]))
    raw_vals = [raw_obs_map.get(k, 0.0) for k in keys]
    df_v2_sub["raw_mc"] = raw_vals

    # Interp rows must NOT have observed positive market cap in dataset.csv
    interp_violations = df_v2_sub[is_interp & (df_v2_sub["raw_mc"] > 0)]
    assert len(interp_violations) == 0, (
        f"Found {len(interp_violations)} rows flagged as interpolated that had positive raw market cap in dataset.csv!"
    )

    # Non-interp, non-null rows must match dataset.csv market cap
    non_interp_valid = df_v2_sub[(~is_interp) & df_v2_sub["market_cap"].notna()]
    diffs = (non_interp_valid["market_cap"] - non_interp_valid["raw_mc"]).abs()
    assert (diffs < 1e-4).all(), (
        f"Found {sum(diffs >= 1e-4)} non-interpolated rows differing from dataset.csv market cap!"
    )
