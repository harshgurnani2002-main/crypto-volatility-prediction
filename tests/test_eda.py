"""Tests for Exploratory Data Analysis (EDA) figures, summary consistency, and metrics."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.config import CLEANED_DATA_PATH

FIGURES_DIR = Path("docs/figures")
SUMMARY_JSON_PATH = FIGURES_DIR / "eda_summary.json"


@pytest.fixture(scope="module")
def eda_summary() -> dict:
    if not SUMMARY_JSON_PATH.exists():
        from src.eda import generate_eda
        return generate_eda()
    with open(SUMMARY_JSON_PATH, "r") as f:
        return json.load(f)


def test_eda_figures_exist():
    expected_figures = [
        "01_trends_normalized_close.png",
        "02_distribution_log_return.png",
        "03_volatility_clustering_btc.png",
        "04_correlation_heatmap.png",
        "05_coverage_calendar_heatmap.png",
        "06_liquidity_vs_volatility.png",
        "07_target_coverage_monthly.png",
    ]
    for fig_name in expected_figures:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.is_file(), f"Expected figure {fig_name} missing from docs/figures/"
        assert fig_path.stat().st_size > 0, f"Figure {fig_name} is empty"


def test_eda_dropout_date_count_equals_72(eda_summary: dict):
    """E4: Verify dropout date count in test partition equals 72."""
    assert eda_summary["coverage"]["test_dropout_dates_count"] == 72


def test_eda_monthly_target_counts_match_model_results(eda_summary: dict):
    """E4: Verify Figure 7 monthly target counts equal Model_Results.md values."""
    expected_valid = {
        "2020-12": 572,
        "2021-01": 485,
        "2021-02": 1080,
        "2021-03": 585,
        "2021-04": 1305,
        "2021-05": 188,
        "2021-06": 1081,
        "2021-07": 188,
        "2021-08": 616,
        "2021-10": 96,
        "2021-11": 192,
        "2021-12": 48,
    }
    expected_evaluable = {
        "2020-12": 484,
        "2021-01": 44,
        "2021-02": 652,
        "2021-03": 0,
        "2021-04": 1161,
        "2021-05": 0,
        "2021-06": 610,
        "2021-07": 94,
        "2021-08": 0,
        "2021-10": 0,
        "2021-11": 0,
        "2021-12": 0,
    }

    actual_valid = eda_summary["monthly_target_counts"]["all_target_valid"]
    actual_evaluable = eda_summary["monthly_target_counts"]["evaluable"]

    for m, val in expected_valid.items():
        assert actual_valid.get(m) == val, f"Mismatch in valid targets for {m}: {actual_valid.get(m)} vs {val}"
    for m, val in expected_evaluable.items():
        assert actual_evaluable.get(m) == val, f"Mismatch in evaluable rows for {m}: {actual_evaluable.get(m)} vs {val}"

    assert eda_summary["monthly_target_counts"]["total_all_target_valid"] == 6436
    assert eda_summary["monthly_target_counts"]["total_evaluable"] == 3045


def test_eda_median_correlation_matches_recomputation(eda_summary: dict):
    """E4: Verify median correlation in summary matches an independent recomputation."""
    df = pd.read_parquet(CLEANED_DATA_PATH)
    prim_obs = df[(df["coin_group"] == "primary") & df["is_observed"]]
    pivot = prim_obs.pivot(index="date", columns="crypto_name", values="log_return")
    corr = pivot.corr(method="pearson")
    triu_idx = np.triu_indices_from(corr.values, k=1)
    vals = corr.values[triu_idx]
    vals = vals[~np.isnan(vals)]
    recomputed_median = float(round(float(np.median(vals)), 4))

    summary_median = eda_summary["correlation"]["median_pairwise_correlation"]
    assert np.isclose(summary_median, recomputed_median, atol=1e-4)


def test_spearman_pvalue_not_reported_as_valid_statistic(eda_summary: dict):
    """F8: Verify independent-sample Spearman p-value is not reported as a valid statistic."""
    liq = eda_summary["liquidity_vs_volatility"]
    assert liq.get("spearman_pvalue") is None
    assert liq.get("pvalue_valid") is False
    assert "spearman_bootstrap_ci_95" in liq
    ci = liq["spearman_bootstrap_ci_95"]
    assert len(ci) == 2
    assert ci[0] < ci[1]


def test_kurtosis_audit_metrics_present(eda_summary: dict):
    """F1: Verify kurtosis exclusions and robust scale metrics are present."""
    dist = eda_summary["distribution"]
    assert "excess_kurtosis_full" in dist
    assert "excess_kurtosis_no_quantized" in dist
    assert "excess_kurtosis_no_top10" in dist
    assert "iqr" in dist
    assert "mad_scale" in dist
    assert len(dist["top_10_absolute_returns"]) == 10


def test_aave_redenomination_exclusion_and_kurtosis_samples(eda_summary: dict):
    """G7: Verify Aave redenomination is listed in exclusion config and kurtosis sample labels match recomputation."""
    from src.config import KNOWN_SPLIT_ARTIFACTS
    from scipy import stats

    # 1. Verify Aave redenomination is listed in config
    aave_entries = [
        item for item in KNOWN_SPLIT_ARTIFACTS
        if item.get("crypto_name") == "Aave" and item.get("date") == "2020-10-03"
    ]
    assert len(aave_entries) == 1, "Aave redenomination artifact missing from KNOWN_SPLIT_ARTIFACTS"
    assert aave_entries[0]["ratio"] == 100.0

    # 2. Recompute kurtoses from cleaned parquet
    df = pd.read_parquet(CLEANED_DATA_PATH)
    prim_obs = df[(df["coin_group"] == "primary") & df["is_observed"] & df["log_return"].notna()].copy()
    lr = prim_obs["log_return"].values

    # Sample 1: Raw
    expected_kurt_raw = round(float(stats.kurtosis(lr)), 2)
    # Sample 2: Ex-Aave
    mask_aave = (prim_obs["crypto_name"] == "Aave") & (prim_obs["date"] == "2020-10-03")
    lr_no_aave = prim_obs[~mask_aave]["log_return"].values
    expected_kurt_no_aave = round(float(stats.kurtosis(lr_no_aave)), 2)
    # Sample 3: Ex-Top10
    top10_idx = np.argsort(np.abs(lr))[-10:]
    lr_no_top10 = np.delete(lr, top10_idx)
    expected_kurt_no_top10 = round(float(stats.kurtosis(lr_no_top10)), 2)

    dist = eda_summary["distribution"]
    assert "kurtosis_samples" in dist
    samples = dist["kurtosis_samples"]
    assert "sample_1_raw" in samples
    assert "sample_2_no_aave" in samples
    assert "sample_3_no_top10" in samples

    assert samples["sample_1_raw"]["excess_kurtosis"] == expected_kurt_raw
    assert samples["sample_2_no_aave"]["excess_kurtosis"] == expected_kurt_no_aave
    assert samples["sample_3_no_top10"]["excess_kurtosis"] == expected_kurt_no_top10

    assert dist["excess_kurtosis_raw"] == expected_kurt_raw
    assert dist["excess_kurtosis_no_aave"] == expected_kurt_no_aave
    assert dist["excess_kurtosis_no_top10"] == expected_kurt_no_top10


def test_known_split_artifacts_exclusion_path_is_active(monkeypatch, tmp_path):
    """H2: Confirm by code that KNOWN_SPLIT_ARTIFACTS is read and actively applied by generate_eda."""
    import src.eda as eda_module
    from src.config import KNOWN_SPLIT_ARTIFACTS

    # When KNOWN_SPLIT_ARTIFACTS is empty, sample_2 does not exclude anything (n=60,084, kurt=254.62)
    monkeypatch.setattr(eda_module, "KNOWN_SPLIT_ARTIFACTS", [])
    summary_empty = eda_module.generate_eda(out_dir=tmp_path / "fig_empty")
    s2_empty = summary_empty["distribution"]["kurtosis_samples"]["sample_2_no_aave"]
    assert s2_empty["n"] == 60084
    assert s2_empty["excess_kurtosis"] == 254.62

    # When KNOWN_SPLIT_ARTIFACTS contains the Aave entry, sample_2 actively excludes it (n=60,083, kurt=22.11)
    monkeypatch.setattr(eda_module, "KNOWN_SPLIT_ARTIFACTS", KNOWN_SPLIT_ARTIFACTS)
    summary_active = eda_module.generate_eda(out_dir=tmp_path / "fig_active")
    s2_active = summary_active["distribution"]["kurtosis_samples"]["sample_2_no_aave"]
    assert s2_active["n"] == 60083
    assert s2_active["excess_kurtosis"] == 22.11


def test_figure1_trends_pioneer_multiples_and_geometric_mean(eda_summary: dict):
    """H1: Verify individual multiples (BTC 355.2x, LTC 30.8x) and two-coin geometric mean (104.5x)."""
    trends = eda_summary["trends"]
    assert "two_coin_geometric_mean_final" in trends
    assert "individual_pioneer_multiples" in trends
    multiples = trends["individual_pioneer_multiples"]
    assert np.isclose(multiples["Bitcoin"], 355.1612, atol=1e-2)
    assert np.isclose(multiples["Litecoin"], 30.7674, atol=1e-2)
    expected_gm = float(np.sqrt(multiples["Bitcoin"] * multiples["Litecoin"]))
    assert np.isclose(multiples["two_coin_geometric_mean"], expected_gm, atol=1e-2)


def test_aave_artifact_split_labels_match_model_fit():
    """I6: Verify that the split label for each Aave artifact row is 'val', matching the model fit."""
    from src.config import FEATURES_PRIMARY_PATH, KNOWN_SPLIT_ARTIFACTS
    df = pd.read_parquet(FEATURES_PRIMARY_PATH)
    for art in KNOWN_SPLIT_ARTIFACTS:
        c_name = art.get("crypto_name")
        d_val = pd.to_datetime(art.get("date"))
        rows = df[(df["crypto_name"] == c_name) & (df["date"] == d_val)]
        assert len(rows) == 1, f"Expected 1 row for artifact {c_name} on {d_val}"
        assert rows["split"].iloc[0] == "val", (
            f"Artifact row for {c_name} on {d_val} has split '{rows['split'].iloc[0]}', expected 'val'"
        )

    # Also verify 2020-10-02
    row_oct2 = df[(df["crypto_name"] == "Aave") & (df["date"] == "2020-10-02")]
    assert len(row_oct2) == 1
    assert row_oct2["split"].iloc[0] == "val"


def test_toncoin_overlap_measures(eda_summary: dict):
    """I3: Verify overlap counts for Aave vs Toncoin: 179 close days and 132 return days."""
    corr = eda_summary["correlation"]
    assert "overlap_measures" in corr
    measures = corr["overlap_measures"]
    aave_ton = measures["aave_toncoin"]
    assert aave_ton["observed_close_overlap_days"] == 179
    assert aave_ton["observed_return_overlap_days"] == 132
    assert aave_ton["difference_days"] == 47
    assert aave_ton["difference_breakdown"]["genesis_row"] == 1
    assert aave_ton["difference_breakdown"]["preceding_day_imputed_boundary"] == 46
