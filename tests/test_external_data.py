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
    DOCS_DIR,
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    MANIFEST_V1_PATH,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    SPLIT_TEST_END_DATE,
    SPLIT_TEST_START_DATE,
    SPLIT_TRAIN_END_DATE,
    SPLIT_VAL_END_DATE,
    USE_V2_IN_MODELING,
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


def test_external_timestamp_unit_and_midnight_format() -> None:
    """Verifies all external timestamps parse strictly to 00:00:00 UTC with no unit shift."""
    import json
    assert EXTERNAL_DATA_DIR.is_dir(), f"External data directory not found at {EXTERNAL_DATA_DIR}"
    
    total_checked = 0
    for json_file in EXTERNAL_DATA_DIR.glob("*.json"):
        with open(json_file, "r") as fp:
            data = json.load(fp)
        
        if isinstance(data, dict) and "chart" in data:
            timestamps = data["chart"]["result"][0].get("timestamp", [])
            for ts in timestamps:
                # Yahoo Finance format: Unix timestamp in seconds
                assert 1_500_000_000 <= ts <= 2_000_000_000, f"Unexpected timestamp magnitude: {ts}"
                assert ts % 86400 == 0, f"Timestamp {ts} in {json_file.name} is not UTC midnight!"
                dt = pd.to_datetime(ts, unit="s", utc=True)
                assert (dt.hour, dt.minute, dt.second, dt.microsecond) == (0, 0, 0, 0)
                total_checked += 1
        elif isinstance(data, list):
            # Binance format: Unix timestamp in milliseconds
            for item in data:
                ts = item[0]
                assert 1_500_000_000_000 <= ts <= 2_000_000_000_000, f"Unexpected ms timestamp: {ts}"
                assert ts % 86_400_000 == 0, f"Timestamp {ts} in {json_file.name} is not UTC midnight!"
                dt = pd.to_datetime(ts, unit="ms", utc=True)
                assert (dt.hour, dt.minute, dt.second, dt.microsecond) == (0, 0, 0, 0)
                total_checked += 1

    assert total_checked == 39386, f"Expected 39,386 verified external timestamps, got {total_checked}"


def test_v1_parquet_hash_matches_manifest_v1() -> None:
    """Verifies that cleaned_crypto_data.parquet cryptographically matches MANIFEST_v1.csv."""
    assert MANIFEST_V1_PATH.is_file(), f"Manifest not found at {MANIFEST_V1_PATH}"
    assert CLEANED_DATA_PATH.is_file(), f"Cleaned v1 parquet not found at {CLEANED_DATA_PATH}"

    manifest_df = pd.read_csv(MANIFEST_V1_PATH)
    expected_hash = manifest_df["sha256"].iloc[0]
    actual_hash = compute_sha256(CLEANED_DATA_PATH)
    assert actual_hash == expected_hash, (
        f"Cryptographic hash mismatch for v1 baseline parquet!\n"
        f"Expected: {expected_hash}\n"
        f"Actual:   {actual_hash}"
    )


def test_no_model_input_imports_v2() -> None:
    """Asserts that no model training or feature engineering module imports or consumes v2 data."""
    assert USE_V2_IN_MODELING is False, "CRITICAL: USE_V2_IN_MODELING must be False!"

    src_dir = PROJECT_ROOT / "src"
    modeling_files = [
        src_dir / "feature_engineering.py",
        src_dir / "model_trainer.py",
        src_dir / "evaluator.py",
    ]

    forbidden_patterns = [
        "cleaned_crypto_data_v2",
        "CLEANED_DATA_V2_PATH",
        "external_dataset_raw",
        "dataset_v2",
    ]

    for py_file in modeling_files:
        if py_file.is_file():
            content = py_file.read_text(encoding="utf-8")
            for pattern in forbidden_patterns:
                assert pattern not in content, (
                    f"CRITICAL VIOLATION: Modeling file {py_file.name} references forbidden v2 artifact: '{pattern}'"
                )


def test_k3_l1_missing_dates_table_matches_code() -> None:
    """Verifies that the L1 missing dates table in Decision_Memo.md matches the code output (80 total, 72 test).
    
    Reads the table rows directly from docs/Decision_Memo.md, recounts them per year and partition,
    and compares against the code-computed missing dates.
    """
    import re
    from src.config import REGIME_CUTOFF_DATE, SPLIT_TRAIN_END_DATE, SPLIT_VAL_END_DATE

    memo_path = DOCS_DIR / "Decision_Memo.md"
    assert memo_path.is_file(), f"Decision memo not found at {memo_path}"
    content = memo_path.read_text(encoding="utf-8")

    # Parse table rows: | # | ISO Date | Year | Month | Partition |
    table_rows = re.findall(
        r"^\|\s*(\d+)\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(\d{4})\s*\|\s*(\d{2})\s*\|\s*(\w+)\s*\|",
        content,
        re.M,
    )
    assert len(table_rows) > 0, "No missing date table rows found in Decision_Memo.md"

    table_dates = [r[1] for r in table_rows]
    table_years = [r[2] for r in table_rows]
    table_parts = [r[4] for r in table_rows]

    # Recount from the table
    total_recounted = len(table_rows)
    val_recounted = sum(1 for p in table_parts if p == "Val")
    test_recounted = sum(1 for p in table_parts if p == "Test")
    train_recounted = sum(1 for p in table_parts if p == "Train")

    count_2019 = sum(1 for y in table_years if y == "2019")
    count_2020 = sum(1 for y in table_years if y == "2020")
    count_2021 = sum(1 for y in table_years if y == "2021")
    count_2022 = sum(1 for y in table_years if y == "2022")

    # Assert recounted counts match claimed totals: 80 total, 0 Train, 8 Val, 72 Test; 2019:1, 2020:8, 2021:42, 2022:29
    assert total_recounted == 80, f"Table has {total_recounted} rows, expected 80"
    assert train_recounted == 0, f"Table has {train_recounted} Train rows, expected 0"
    assert val_recounted == 8, f"Table has {val_recounted} Val rows, expected 8"
    assert test_recounted == 72, f"Table has {test_recounted} Test rows, expected 72"

    assert count_2019 == 1, f"Table has {count_2019} 2019 rows, expected 1"
    assert count_2020 == 8, f"Table has {count_2020} 2020 rows, expected 8"
    assert count_2021 == 42, f"Table has {count_2021} 2021 rows, expected 42"
    assert count_2022 == 29, f"Table has {count_2022} 2022 rows, expected 29"

    # Compute ground truth from dataset.csv
    raw_df = pd.read_csv(RAW_DATA_PATH)
    raw_df["date_utc"] = (
        pd.to_datetime(raw_df["date"], utc=True)
        .dt.tz_localize(None)
        .dt.strftime("%Y-%m-%d")
    )
    obs_dates = set(raw_df["date_utc"])

    grid = pd.date_range("2013-05-05", REGIME_CUTOFF_DATE, freq="D")
    grid_dates = [d.strftime("%Y-%m-%d") for d in grid]
    code_missing_dates = sorted([d for d in grid_dates if d not in obs_dates])

    # Assert exact date list match
    assert table_dates == code_missing_dates, (
        f"Table dates do not match code-computed missing dates. "
        f"Mismatch count: {len(set(table_dates) ^ set(code_missing_dates))}"
    )


def test_g2_may_june_2021_valid_target_counts() -> None:
    """Reproduces May 18 to June 8, 2021 valid-target counts from parquet and fails if they change.

    Expects exactly 0 valid strict targets for every date from 2021-05-18 to 2021-06-07 (21 dates)
    and exactly 52 valid strict targets for 2021-06-08.
    """
    from src.config import CLEANED_DATA_PATH

    df_clean = pd.read_parquet(CLEANED_DATA_PATH)
    df_clean["date_str"] = df_clean["date"].astype(str)

    # Window 2021-05-18 to 2021-06-08
    window_df = df_clean[
        (df_clean["date_str"] >= "2021-05-18") & (df_clean["date_str"] <= "2021-06-08")
    ]
    daily_valid_counts = (
        window_df[window_df["target"].notna()]
        .groupby("date_str")["crypto_name"]
        .count()
        .to_dict()
    )

    # Assert 0 valid targets for every date between 2021-05-18 and 2021-06-07
    blackout_dates = pd.date_range("2021-05-18", "2021-06-07", freq="D").strftime("%Y-%m-%d")
    for d in blackout_dates:
        count = daily_valid_counts.get(d, 0)
        assert count == 0, f"Expected 0 valid targets on crash blackout date {d}, got {count}"

    # Assert exactly 52 valid targets on 2021-06-08
    june_8_count = daily_valid_counts.get("2021-06-08", 0)
    assert june_8_count == 52, (
        f"Expected exactly 52 valid targets on 2021-06-08, got {june_8_count}"
    )


def test_coin_group_classification_in_v1_panel() -> None:
    """Verifies that coin_group column correctly partitions the panel into primary, shib_sensitivity, and stablecoin."""
    from src.config import (
        CLEANED_DATA_PATH,
        COIN_GROUP_COLUMN,
        COIN_GROUP_PRIMARY,
        COIN_GROUP_SHIB,
        COIN_GROUP_STABLECOIN,
        SHIBA_INU_NAME,
        STABLECOIN_NAMES,
    )

    df_clean = pd.read_parquet(CLEANED_DATA_PATH)
    assert COIN_GROUP_COLUMN in df_clean.columns, f"Column '{COIN_GROUP_COLUMN}' missing from parquet!"
    assert df_clean[COIN_GROUP_COLUMN].isna().sum() == 0, "Null values found in coin_group!"

    expected_groups = {COIN_GROUP_PRIMARY, COIN_GROUP_SHIB, COIN_GROUP_STABLECOIN}
    actual_groups = set(df_clean[COIN_GROUP_COLUMN].unique())
    assert actual_groups == expected_groups, f"Unexpected coin groups: {actual_groups}"

    # Shib sensitivity
    shib_mask = df_clean[COIN_GROUP_COLUMN] == COIN_GROUP_SHIB
    shib_coins = df_clean.loc[shib_mask, "crypto_name"].unique()
    assert list(shib_coins) == [SHIBA_INU_NAME], f"Expected only Shiba Inu in shib_sensitivity, got {shib_coins}"
    assert len(df_clean[shib_mask]) == 621, f"Expected 621 rows for Shiba Inu, got {len(df_clean[shib_mask])}"

    # Stablecoins
    stable_mask = df_clean[COIN_GROUP_COLUMN] == COIN_GROUP_STABLECOIN
    stable_coins = set(df_clean.loc[stable_mask, "crypto_name"].unique())
    assert stable_coins == set(STABLECOIN_NAMES), f"Expected stablecoins {STABLECOIN_NAMES}, got {stable_coins}"
    assert len(df_clean[stable_mask]) == 5700, f"Expected 5,700 stablecoin rows, got {len(df_clean[stable_mask])}"

    # Primary
    primary_mask = df_clean[COIN_GROUP_COLUMN] == COIN_GROUP_PRIMARY
    primary_coins = set(df_clean.loc[primary_mask, "crypto_name"].unique())
    assert len(primary_coins) == 48, f"Expected 48 primary coins, got {len(primary_coins)}"
    assert len(df_clean[primary_mask]) == 67650, f"Expected 67,650 primary rows, got {len(df_clean[primary_mask])}"

    # Explicit exclusions from primary group
    assert SHIBA_INU_NAME not in primary_coins, "Shiba Inu must be excluded from primary group!"
    assert primary_coins.isdisjoint(stable_coins), f"Stablecoins found in primary group: {primary_coins & stable_coins}"

    # Strict partition verification (no overlap, no missing coins, no missing rows)
    assert primary_coins.isdisjoint(set(shib_coins)), "Primary and shib groups overlap!"
    assert stable_coins.isdisjoint(set(shib_coins)), "Stablecoin and shib groups overlap!"

    all_coins = set(df_clean["crypto_name"].unique())
    partition_union = primary_coins | stable_coins | set(shib_coins)
    assert partition_union == all_coins, f"Partition missing coins: {all_coins - partition_union}"
    assert len(all_coins) == 53, f"Expected 53 total retained coins, got {len(all_coins)}"

    total_partition_rows = len(df_clean[primary_mask]) + len(df_clean[stable_mask]) + len(df_clean[shib_mask])
    assert total_partition_rows == len(df_clean) == 73971, "Coin groups do not exactly partition all panel rows!"
    assert len(primary_coins) + len(shib_coins) == 49, "Non-stablecoin coins count must be 49"


def test_v1_parquet_source_column_strictly_dataset_v1() -> None:
    """Verifies that the 'source' column in cleaned_crypto_data.parquet is strictly 'dataset_v1'."""
    from src.config import CLEANED_DATA_PATH

    df_clean = pd.read_parquet(CLEANED_DATA_PATH)
    assert "source" in df_clean.columns, "Column 'source' missing from v1 parquet!"
    unique_sources = df_clean["source"].unique().tolist()
    assert unique_sources == ["dataset_v1"], f"Expected source to be strictly ['dataset_v1'], got {unique_sources}"


def test_manifest_v1_schema_matches_parquet() -> None:
    """Verifies that MANIFEST_v1.csv accurately records the 19-column schema and dtypes."""
    from src.config import CLEANED_DATA_PATH, MANIFEST_V1_PATH

    assert MANIFEST_V1_PATH.is_file(), f"Manifest file missing at {MANIFEST_V1_PATH}"
    manifest_df = pd.read_csv(MANIFEST_V1_PATH)
    assert "schema" in manifest_df.columns, "Schema column missing from MANIFEST_v1.csv"
    assert manifest_df["column_count"].iloc[0] == 19

    df_clean = pd.read_parquet(CLEANED_DATA_PATH)
    assert df_clean.shape[1] == 19, f"Expected 19 columns in cleaned parquet, got {df_clean.shape[1]}"

    recorded_schema = manifest_df["schema"].iloc[0]
    schema_pairs = [pair.split(":") for pair in recorded_schema.split(";")]
    recorded_cols = [p[0] for p in schema_pairs]
    assert set(recorded_cols) == set(df_clean.columns), "Schema column names mismatch!"


def test_docs_free_of_unsupported_claims() -> None:
    """Verifies that no file in docs/ contains unsupported phrases outside a retraction context."""
    import re
    assert DOCS_DIR.is_dir(), f"Docs directory not found at {DOCS_DIR}"

    pattern = re.compile(
        r"\b(heal|healed|healing|backfill|backfilled|backfilling|validates|independent source)\b",
        re.IGNORECASE,
    )

    retraction_keywords = [
        "retract",
        "invalid",
        "null and void",
        "unsupported",
        "not independent",
        "never validates",
        "not an independent",
    ]

    for md_file in DOCS_DIR.glob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        for line_idx, line in enumerate(content.splitlines(), 1):
            match = pattern.search(line)
            if match:
                matched_word = match.group(0).lower()
                line_lower = line.lower()
                is_retraction = any(kw in line_lower for kw in retraction_keywords)
                assert is_retraction, (
                    f"Unsupported claim found in {md_file.name}:{line_idx} matching '{matched_word}':\n"
                    f"  Line: {line.strip()}"
                )



