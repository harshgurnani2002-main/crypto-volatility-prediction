"""Unit and Cryptographic Integrity Tests for External Data Expansion (v2).

Validates:
1. Immutability of baseline data/raw/dataset.csv via cryptographic SHA-256 hash.
2. Cryptographic provenance in data/raw/external/MANIFEST.csv matches on-disk files.
3. Uniqueness of (crypto_name, date) composite key in cleaned_crypto_data_v2.parquet.
4. Non-null validity of the 'source' provenance column in v2.
5. Restoration of test partition targets, 2022 coverage, and May 2021 crash window.
"""

import hashlib
from pathlib import Path
import pandas as pd
import pytest

from src.config import (
    CLEANED_DATA_V2_PATH,
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    RAW_DATA_PATH,
)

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


def test_v2_recovers_test_target_coverage() -> None:
    """Verifies that v2 eliminates the test-period target blackout and recovers 2022 coverage."""
    assert CLEANED_DATA_V2_PATH.is_file()
    df_v2 = pd.read_parquet(CLEANED_DATA_V2_PATH)

    # Test period: 2020-12-10 to 2022-04-13
    test_mask = (df_v2["date"] >= "2020-12-10") & (df_v2["date"] <= "2022-04-13")
    test_df = df_v2[test_mask]

    # In v1, there were only 7,141 valid targets in test
    valid_targets = test_df["target"].notna().sum()
    assert valid_targets > 20000, (
        f"Expected > 20,000 valid targets in v2 test set, but got {valid_targets}"
    )

    # In v1, there were 0 valid targets in 2022. Verify v2 has > 4,000 in 2022
    test_2022 = test_df[test_df["date"] >= "2022-01-01"]
    targets_2022 = test_2022["target"].notna().sum()
    assert targets_2022 > 4000, (
        f"Expected > 4,000 valid targets in 2022 for v2, but got {targets_2022}"
    )

    # May 2021 crash window (2021-05-18 to 2021-06-08): In v1 only 52 targets existed
    crash_mask = (df_v2["date"] >= "2021-05-18") & (df_v2["date"] <= "2021-06-08")
    crash_targets = df_v2.loc[crash_mask, "target"].notna().sum()
    assert crash_targets > 1000, (
        f"Expected > 1,000 valid targets in May 2021 crash window, but got {crash_targets}"
    )
