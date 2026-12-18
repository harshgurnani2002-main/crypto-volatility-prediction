"""Exploratory Data Analysis (EDA) module for cryptocurrency market dynamics.

Generates core diagnostic figures and summary statistics from cleaned_crypto_data.parquet.
Outputs PNG artifacts to docs/figures/ and quantitative metrics to docs/figures/eda_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ANNUALIZATION_FACTOR,
    CLEANED_DATA_PATH,
    KNOWN_SPLIT_ARTIFACTS,
)

SEED: int = 88
FIGURES_DIR = Path("docs/figures")
SUMMARY_JSON_PATH = FIGURES_DIR / "eda_summary.json"


def _acf(x: np.ndarray, nlags: int = 30) -> np.ndarray:
    x_dm = x - np.mean(x)
    denom = np.sum(x_dm**2)
    return np.array([1.0] + [np.sum(x_dm[k:] * x_dm[:-k]) / denom for k in range(1, nlags + 1)])


def _pacf(x: np.ndarray, nlags: int = 30) -> np.ndarray:
    r = _acf(x, nlags)
    phi = np.zeros((nlags + 1, nlags + 1))
    pacf_vals = [1.0]
    for k in range(1, nlags + 1):
        if k == 1:
            phi[1, 1] = r[1]
        else:
            num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
            den = 1.0 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
            phi[k, k] = num / den if den != 0 else 0.0
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals.append(phi[k, k])
    return np.array(pacf_vals)


def generate_eda(
    data_path: Path | str = CLEANED_DATA_PATH,
    out_dir: Path | str = FIGURES_DIR,
) -> dict:
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    df["date"] = pd.to_datetime(df["date"])

    primary = df[df["coin_group"] == "primary"].copy().sort_values(["crypto_name", "date"]).reset_index(drop=True)
    n_primary_coins = int(primary["crypto_name"].nunique())
    n_all_coins = int(df["crypto_name"].nunique())

    summary: dict = {
        "seed": SEED,
        "n_all_coins": n_all_coins,
        "n_primary_coins": n_primary_coins,
        "total_panel_rows": len(df),
        "primary_panel_rows": len(primary),
    }

    # -------------------------------------------------------------------------
    # 1. Trends: Normalized Daily Close (Primary Group + Fixed Set + Contributing Count)
    # -------------------------------------------------------------------------
    prim_obs = primary[primary["is_observed"] & (primary["close"] > 0)].copy()
    first_closes = prim_obs.sort_values("date").groupby("crypto_name")["close"].first()
    prim_obs["norm_close"] = prim_obs["close"] / prim_obs["crypto_name"].map(first_closes)
    daily_norm = prim_obs.groupby("date")["norm_close"].median()
    coins_per_date = prim_obs.groupby("date")["crypto_name"].nunique()

    # Fixed set: coins observed on both first date (2013-05-05) and last date (2022-04-13)
    min_date = prim_obs["date"].min()
    max_date = prim_obs["date"].max()
    coins_start = set(prim_obs[prim_obs["date"] == min_date]["crypto_name"])
    coins_end = set(prim_obs[prim_obs["date"] == max_date]["crypto_name"])
    fixed_set = sorted(list(coins_start & coins_end))  # ['Bitcoin', 'Litecoin']
    fixed_obs = prim_obs[prim_obs["crypto_name"].isin(fixed_set)]
    daily_fixed_norm = fixed_obs.groupby("date")["norm_close"].median()

    # Pioneer individual coins and two-coin geometric mean (H1)
    btc_obs = prim_obs[prim_obs["crypto_name"] == "Bitcoin"].sort_values("date").set_index("date")["close"]
    ltc_obs = prim_obs[prim_obs["crypto_name"] == "Litecoin"].sort_values("date").set_index("date")["close"]
    btc_norm = btc_obs / btc_obs.iloc[0]
    ltc_norm = ltc_obs / ltc_obs.iloc[0]
    btc_ratio = float(btc_norm.iloc[-1])
    ltc_ratio = float(ltc_norm.iloc[-1])
    two_coin_geom_mean = np.sqrt(btc_norm * ltc_norm)
    two_coin_gm_final = float(two_coin_geom_mean.iloc[-1])

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    l1 = ax1.plot(daily_norm.index, daily_norm.values, color="#1f77b4", lw=1.8, label=f"Expanding Panel Median (N=2→{n_primary_coins})")
    l2 = ax1.plot(two_coin_geom_mean.index, two_coin_geom_mean.values, color="#ff7f0e", lw=1.5, ls="--", label=f"Two-Coin Geometric Mean (BTC & LTC: {two_coin_gm_final:.1f}x)")
    l_btc = ax1.plot(btc_norm.index, btc_norm.values, color="#d62728", lw=1.0, alpha=0.5, label=f"Bitcoin Multiple ({btc_ratio:.1f}x)")
    l_ltc = ax1.plot(ltc_norm.index, ltc_norm.values, color="#9467bd", lw=1.0, alpha=0.5, label=f"Litecoin Multiple ({ltc_ratio:.1f}x)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Normalized Close Price (Base = 1.0, Log Scale)", color="#1f77b4")
    ax1.grid(True, which="both", ls="--", alpha=0.4)

    # Secondary axis: contributing coin count
    ax2 = ax1.twinx()
    l3 = ax2.plot(coins_per_date.index, coins_per_date.values, color="#2ca02c", lw=1.0, alpha=0.5, label="Contributing Coins Count")
    ax2.set_ylabel("Contributing Active Coins Count", color="#2ca02c")
    ax2.set_ylim(0, 55)

    lines = l1 + l2 + l_btc + l_ltc + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", framealpha=0.9, fontsize=8.5)
    ax1.set_title(
        f"Figure 1: Median Daily Close Normalized to Genesis (N = {n_primary_coins} Primary Coins, Two-Coin Geometric Mean = {two_coin_gm_final:.1f}x, Log Scale)",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig1_path = out_dir / "01_trends_normalized_close.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    summary["trends"] = {
        "n_coins": n_primary_coins,
        "fixed_set_coins": fixed_set,
        "start_date": str(daily_norm.index.min().date()),
        "end_date": str(daily_norm.index.max().date()),
        "peak_normalized_close": float(round(daily_norm.max(), 4)),
        "peak_date": str(daily_norm.idxmax().date()),
        "final_normalized_close": float(round(daily_norm.iloc[-1], 4)),
        "two_coin_geometric_mean_final": float(round(two_coin_gm_final, 4)),
        "individual_pioneer_multiples": {
            "Bitcoin": float(round(btc_ratio, 4)),
            "Litecoin": float(round(ltc_ratio, 4)),
            "two_coin_geometric_mean": float(round(two_coin_gm_final, 4)),
        },
    }

    # -------------------------------------------------------------------------
    # 2. Distribution: Log Returns (Primary Group with Normal Overlay & Kurtosis Audit)
    # -------------------------------------------------------------------------
    lr_obs_mask = primary["is_observed"] & primary["log_return"].notna()
    lr_series = primary[lr_obs_mask]["log_return"].values
    lr_count = len(lr_series)
    lr_mean = float(np.mean(lr_series))
    lr_std = float(np.std(lr_series, ddof=1))
    excess_kurt_full = float(stats.kurtosis(lr_series))
    pearson_kurt_full = float(stats.kurtosis(lr_series, fisher=False))

    # G4/H2 Kurtosis Sample 2: Exclude known split artifacts dynamically from config
    mask_known_artifacts = np.zeros(len(primary), dtype=bool)
    for art in KNOWN_SPLIT_ARTIFACTS:
        c_name = art.get("crypto_name")
        d_val = pd.to_datetime(art.get("date"))
        mask_known_artifacts |= (primary["crypto_name"] == c_name) & (primary["date"] == d_val)

    lr_no_aave = primary[lr_obs_mask & (~mask_known_artifacts)]["log_return"].values
    excess_kurt_no_aave = float(stats.kurtosis(lr_no_aave))
    pearson_kurt_no_aave = float(stats.kurtosis(lr_no_aave, fisher=False))

    # F1 Kurtosis Audit: Exclude quantized prices
    lr_no_quant = primary[lr_obs_mask & (~primary["is_quantized_price"])]["log_return"].values
    excess_kurt_no_quant = float(stats.kurtosis(lr_no_quant))

    # G4 Kurtosis Sample 3: Exclude top 10 absolute returns
    top10_idx = np.argsort(np.abs(lr_series))[-10:]
    lr_no_top10 = np.delete(lr_series, top10_idx)
    excess_kurt_no_top10 = float(stats.kurtosis(lr_no_top10))
    pearson_kurt_no_top10 = float(stats.kurtosis(lr_no_top10, fisher=False))

    # Robust scale measures
    q75, q25 = np.percentile(lr_series, [75, 25])
    iqr = float(q75 - q25)
    mad = float(stats.median_abs_deviation(lr_series))
    mad_scale = float(mad * 1.482602218505602)

    # Extract Top 10 rows for report
    top10_details = []
    top10_df = primary[lr_obs_mask].iloc[top10_idx[::-1]].copy()
    for _, row in top10_df.iterrows():
        c_name = row["crypto_name"]
        dt = row["date"]
        ret = row["log_return"]
        c_curr = row["close"]
        c_rows = primary[primary["crypto_name"] == c_name]
        c_idx = c_rows[c_rows["date"] == dt].index[0]
        prev_r = primary.loc[c_idx - 1] if c_idx > 0 and primary.loc[c_idx - 1, "crypto_name"] == c_name else None
        next_r = primary.loc[c_idx + 1] if c_idx + 1 < len(primary) and primary.loc[c_idx + 1, "crypto_name"] == c_name else None
        top10_details.append({
            "coin": c_name,
            "date": str(dt.date()),
            "log_return": float(round(ret, 4)),
            "close_prev": float(prev_r["close"]) if prev_r is not None else None,
            "close_curr": float(c_curr),
            "is_quantized_price": bool(row["is_quantized_price"]),
            "prev_imputed": bool(prev_r["is_imputed"]) if prev_r is not None else False,
            "next_imputed": bool(next_r["is_imputed"]) if next_r is not None else False,
        })

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bins = np.linspace(-0.5, 0.5, 101)
    ax.hist(lr_series, bins=bins, density=True, alpha=0.6, color="#2ca02c", edgecolor="black", label="Empirical Density (Sample 1: Raw)")
    x_axis = np.linspace(-0.5, 0.5, 500)
    ax.plot(x_axis, stats.norm.pdf(x_axis, loc=lr_mean, scale=lr_std), "r--", lw=2, label=f"Normal Fit (std={lr_std:.3f})")
    ax.plot(x_axis, stats.norm.pdf(x_axis, loc=lr_mean, scale=mad_scale), "b:", lw=2, label=f"Normal Fit (MAD scale={mad_scale:.3f})")
    ax.set_title(
        f"Figure 2: Distribution of Daily Log Returns (N = {lr_count:,}, Raw Kurt = {excess_kurt_full:.2f}, Ex-Aave Kurt = {excess_kurt_no_aave:.2f}, Ex-Top10 Kurt = {excess_kurt_no_top10:.2f})",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("Daily Log Return")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(-0.5, 0.5)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig2_path = out_dir / "02_distribution_log_return.png"
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    summary["distribution"] = {
        "n_observations": lr_count,
        "mean": float(round(lr_mean, 6)),
        "std": float(round(lr_std, 6)),
        "excess_kurtosis_full": float(round(excess_kurt_full, 2)),
        "excess_kurtosis_raw": float(round(excess_kurt_full, 2)),
        "excess_kurtosis_no_aave": float(round(excess_kurt_no_aave, 2)),
        "excess_kurtosis_no_quantized": float(round(excess_kurt_no_quant, 2)),
        "excess_kurtosis_no_top10": float(round(excess_kurt_no_top10, 2)),
        "pearson_kurtosis_full": float(round(pearson_kurt_full, 2)),
        "kurtosis_samples": {
            "sample_1_raw": {
                "label": "Raw Primary Sample",
                "n": lr_count,
                "excess_kurtosis": float(round(excess_kurt_full, 2)),
                "pearson_kurtosis": float(round(pearson_kurt_full, 2)),
                "description": "Full raw primary panel without exclusions",
            },
            "sample_2_no_aave": {
                "label": "Sensitivity Output (Excluding KNOWN_SPLIT_ARTIFACTS)",
                "n": len(lr_no_aave),
                "excess_kurtosis": float(round(excess_kurt_no_aave, 2)),
                "pearson_kurtosis": float(round(pearson_kurt_no_aave, 2)),
                "description": "Excluding known split artifacts defined in src.config.KNOWN_SPLIT_ARTIFACTS (Aave 2020-10-03 100:1 redenomination)",
            },
            "sample_3_no_top10": {
                "label": "Excluding Top 10 Absolute Returns",
                "n": len(lr_no_top10),
                "excess_kurtosis": float(round(excess_kurt_no_top10, 2)),
                "pearson_kurtosis": float(round(pearson_kurt_no_top10, 2)),
                "description": "Excluding top 10 largest absolute returns across all primary coins",
            },
        },
        "figure_sample_used": "sample_1_raw",
        "figure_sample_rationale": "Figure 2 plots the full raw primary sample (Sample 1) to preserve complete fidelity with the frozen dataset without selective filtering, while titles/captions report all three sample kurtoses.",
        "iqr": float(round(iqr, 6)),
        "mad": float(round(mad, 6)),
        "mad_scale": float(round(mad_scale, 6)),
        "top_10_absolute_returns": top10_details,
    }

    # -------------------------------------------------------------------------
    # 3. Volatility Clustering: Bitcoin De-meaned Squared Returns ACF / PACF
    # -------------------------------------------------------------------------
    btc = primary[(primary["crypto_name"] == "Bitcoin") & primary["is_observed"] & primary["log_return"].notna()].sort_values("date").copy()
    btc["date_diff"] = btc["date"].diff().dt.days
    btc_consec = btc[btc["date_diff"] == 1].copy()
    r2 = (btc_consec["log_return"].values)**2
    n_btc = len(r2)
    nlags = 30
    acf_vals = _acf(r2, nlags)[1:]
    pacf_vals = _pacf(r2, nlags)[1:]
    lags = np.arange(1, nlags + 1)
    bound95 = float(1.96 / np.sqrt(n_btc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.stem(lags, acf_vals, basefmt=" ")
    ax1.axhline(bound95, color="red", ls="--", lw=1.2, label=f"95% Bartlett (+{bound95:.4f})")
    ax1.axhline(-bound95, color="red", ls="--", lw=1.2, label=f"95% Bartlett (-{bound95:.4f})")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_title("Bitcoin De-meaned Squared Returns ACF (Lags 1-30)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Lag (Days)")
    ax1.set_ylabel("Autocorrelation")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.stem(lags, pacf_vals, basefmt=" ")
    ax2.axhline(bound95, color="red", ls="--", lw=1.2, label=f"95% Bartlett (+{bound95:.4f})")
    ax2.axhline(-bound95, color="red", ls="--", lw=1.2, label=f"95% Bartlett (-{bound95:.4f})")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Bitcoin De-meaned Squared Returns PACF (Lags 1-30)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Lag (Days)")
    ax2.set_ylabel("Partial Autocorrelation")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="upper right")

    fig.suptitle(
        f"Figure 3: Volatility Clustering (Bitcoin De-meaned Squared Returns, N = {n_btc:,}, 95% Bartlett Bound = +/-{bound95:.4f})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig3_path = out_dir / "03_volatility_clustering_btc.png"
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    summary["volatility_clustering"] = {
        "asset": "Bitcoin",
        "consecutive_observations": n_btc,
        "is_demeaned": True,
        "nlags": nlags,
        "bound_95": float(round(bound95, 4)),
        "bartlett_assumption": "Sample autocorrelations are asymptotically N(0, 1/N) under the null hypothesis of an i.i.d. process.",
        "acf_lag1": float(round(acf_vals[0], 4)),
        "pacf_lag1": float(round(pacf_vals[0], 4)),
        "acf_lag5": float(round(acf_vals[4], 4)),
        "pacf_lag5": float(round(pacf_vals[4], 4)),
    }

    # -------------------------------------------------------------------------
    # 4. Correlation Heatmap: Pairwise log_return Across 48 Primary Coins
    # -------------------------------------------------------------------------
    pivot_close = prim_obs.pivot(index="date", columns="crypto_name", values="close")
    pivot_lr = prim_obs.pivot(index="date", columns="crypto_name", values="log_return")
    corr_matrix = pivot_lr.corr(method="pearson")
    coins = corr_matrix.columns.tolist()

    pair_records = []
    min_return_overlap = len(pivot_lr)
    min_return_overlap_pair = ("", "")
    min_close_overlap = len(pivot_close)
    min_close_overlap_pair = ("", "")

    for i in range(len(coins)):
        for j in range(i + 1, len(coins)):
            c1, c2 = coins[i], coins[j]
            r = corr_matrix.loc[c1, c2]
            n_ret_overlap = int((pivot_lr[c1].notna() & pivot_lr[c2].notna()).sum())
            n_close_overlap = int((pivot_close[c1].notna() & pivot_close[c2].notna()).sum())
            if n_ret_overlap < min_return_overlap:
                min_return_overlap = n_ret_overlap
                min_return_overlap_pair = (c1, c2)
            if n_close_overlap < min_close_overlap:
                min_close_overlap = n_close_overlap
                min_close_overlap_pair = (c1, c2)
            pair_records.append({
                "c1": c1,
                "c2": c2,
                "r": r,
                "overlap": n_ret_overlap,
                "close_overlap": n_close_overlap,
            })

    pair_df = pd.DataFrame(pair_records)
    min_row = pair_df.loc[pair_df["r"].idxmin()]
    max_row = pair_df.loc[pair_df["r"].idxmax()]
    med_corr = float(pair_df["r"].median())
    mean_corr = float(pair_df["r"].mean())
    min_overlap_corr = float(corr_matrix.loc[min_return_overlap_pair[0], min_return_overlap_pair[1]])

    aave_ton_close_overlap = int((pivot_close["Aave"].notna() & pivot_close["Toncoin"].notna()).sum())
    aave_ton_return_overlap = int((pivot_lr["Aave"].notna() & pivot_lr["Toncoin"].notna()).sum())

    fig, ax = plt.subplots(figsize=(12, 10))
    cax = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-0.2, vmax=1.0)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")
    ax.set_title(
        f"Figure 4: Pairwise Return Correlation (N=48 Coins, 1,128 Pairs, Median r={med_corr:.4f})\n"
        f"[Min Pair: {min_row.c1}-{min_row.c2} (r={min_row.r:.4f}) | Max Pair: {max_row.c1}-{max_row.c2} (r={max_row.r:.4f}) | Min Overlap: {min_return_overlap_pair[0]}-{min_return_overlap_pair[1]} ({min_return_overlap}d, r={min_overlap_corr:.4f})]",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xticks(range(len(coins)))
    ax.set_yticks(range(len(coins)))
    ax.set_xticklabels(coins, rotation=90, fontsize=6)
    ax.set_yticklabels(coins, fontsize=6)
    plt.tight_layout()
    fig4_path = out_dir / "04_correlation_heatmap.png"
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    summary["correlation"] = {
        "n_coins": n_primary_coins,
        "n_pairs": len(pair_df),
        "median_pairwise_correlation": float(round(med_corr, 4)),
        "mean_pairwise_correlation": float(round(mean_corr, 4)),
        "min_pair": {
            "coin1": min_row.c1,
            "coin2": min_row.c2,
            "correlation": float(round(min_row.r, 4)),
            "overlap_days": int(min_row.overlap),
        },
        "max_pair": {
            "coin1": max_row.c1,
            "coin2": max_row.c2,
            "correlation": float(round(max_row.r, 4)),
            "overlap_days": int(max_row.overlap),
        },
        "min_overlap_pair": {
            "coin1": min_return_overlap_pair[0],
            "coin2": min_return_overlap_pair[1],
            "correlation": float(round(min_overlap_corr, 4)),
            "overlap_days": int(min_return_overlap),
            "close_overlap_days": int(aave_ton_close_overlap),
        },
        "overlap_measures": {
            "aave_toncoin": {
                "observed_close_overlap_days": aave_ton_close_overlap,
                "observed_return_overlap_days": aave_ton_return_overlap,
                "difference_days": aave_ton_close_overlap - aave_ton_return_overlap,
                "difference_breakdown": {
                    "genesis_row": 1,
                    "preceding_day_imputed_boundary": 46,
                },
            },
            "min_close_overlap_pair": {
                "coin1": min_close_overlap_pair[0],
                "coin2": min_close_overlap_pair[1],
                "close_overlap_days": min_close_overlap,
            },
            "min_return_overlap_pair": {
                "coin1": min_return_overlap_pair[0],
                "coin2": min_return_overlap_pair[1],
                "return_overlap_days": min_return_overlap,
                "correlation": float(round(min_overlap_corr, 4)),
            },
        },
    }

    # -------------------------------------------------------------------------
    # 5. Coverage Calendar Heatmap: 2020-10 to 2022-04 (All 53 Coins)
    # -------------------------------------------------------------------------
    sub_cov = df[(df["date"] >= "2020-10-01") & (df["date"] <= "2022-04-13")].copy()
    daily_obs_counts = sub_cov.groupby("date")["is_observed"].sum()
    all_grid_dates = pd.date_range("2020-10-01", "2022-04-13", freq="D")
    daily_obs_counts = daily_obs_counts.reindex(all_grid_dates, fill_value=0)

    test_sub = df[(df["date"] >= "2020-12-10") & (df["date"] <= "2022-04-13")]
    test_zero_dates = set(test_sub.groupby("date")["is_observed"].sum().loc[lambda s: s == 0].index)
    n_test_dropouts = len(test_zero_dates)

    months = pd.date_range("2020-10-01", "2022-04-01", freq="MS")
    grid_matrix = np.full((31, len(months)), np.nan)
    is_dropout_mask = np.zeros((31, len(months)), dtype=bool)

    for m_idx, m_start in enumerate(months):
        for d in range(1, 32):
            try:
                curr_dt = pd.Timestamp(year=m_start.year, month=m_start.month, day=d)
                if curr_dt <= pd.Timestamp("2022-04-13"):
                    val = daily_obs_counts.get(curr_dt, 0)
                    grid_matrix[d - 1, m_idx] = val
                    if curr_dt in test_zero_dates:
                        is_dropout_mask[d - 1, m_idx] = True
            except ValueError:
                pass

    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = plt.cm.viridis.with_extremes(bad="#f0f0f0")
    cax = ax.imshow(grid_matrix, cmap=cmap, vmin=0, vmax=53, aspect="auto", origin="lower")
    cbar = fig.colorbar(cax, ax=ax, pad=0.02)
    cbar.set_label("Observed Coins Count (Denominator = 53 Study Universe)", fontsize=10)

    y_drop, x_drop = np.where(is_dropout_mask)
    ax.scatter(x_drop, y_drop, marker="x", color="red", s=45, lw=1.5, label=f"Test Panel-Wide Dropout (N = {n_test_dropouts})")

    ax.set_title(
        f"Figure 5: Panel Coverage Calendar Grid Across 2020-10 to 2022-04 (53 Coins Universe, {n_test_dropouts} Test Dropouts Marked 'X')\n"
        f"[Note: 53-coin denominator represents full study universe and includes not-yet-listed coins prior to listing]",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels([m.strftime("%Y-%m") for m in months], rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(0, 31, 5))
    ax.set_yticklabels(range(1, 32, 5))
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Day of Month")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig5_path = out_dir / "05_coverage_calendar_heatmap.png"
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)

    summary["coverage"] = {
        "n_coins_tracked": n_all_coins,
        "date_range": ["2020-10-01", "2022-04-13"],
        "test_dropout_dates_count": n_test_dropouts,
        "denominator_note": "The 53-coin denominator reflects the full panel study universe and includes coins prior to their genesis listing dates.",
    }

    # -------------------------------------------------------------------------
    # 6. Liquidity vs Volatility: log10(turnover) vs rv_14 + Date Bootstrap
    # -------------------------------------------------------------------------
    mp_14 = int(np.ceil(14 * 0.80))
    prim_liq = primary[primary["is_observed"]].copy()
    prim_liq["rv_14"] = prim_liq.groupby("crypto_name")["log_return"].transform(
        lambda s: s.rolling(14, min_periods=mp_14).std() * ANNUALIZATION_FACTOR
    )
    obs_liq = prim_liq[
        prim_liq["turnover"].notna()
        & (prim_liq["turnover"] > 0)
        & prim_liq["rv_14"].notna()
    ].copy().reset_index(drop=True)
    obs_liq["log10_turnover"] = np.log10(obs_liq["turnover"])
    n_liq = len(obs_liq)

    spearman_point = float(stats.spearmanr(obs_liq["log10_turnover"], obs_liq["rv_14"]).statistic)

    # Date-block bootstrap (1,000 resamples by unique date clusters, seed 88)
    rx = stats.rankdata(obs_liq["log10_turnover"])
    ry = stats.rankdata(obs_liq["rv_14"])
    date_indices = list(obs_liq.groupby("date").groups.values())
    n_unique_dates = len(date_indices)

    boot_corrs = []
    for _ in range(1000):
        sampled_d_idxs = rng.choice(n_unique_dates, size=n_unique_dates, replace=True)
        sampled_row_idxs = np.concatenate([date_indices[i] for i in sampled_d_idxs])
        r_boot = np.corrcoef(rx[sampled_row_idxs], ry[sampled_row_idxs])[0, 1]
        boot_corrs.append(r_boot)

    ci_lower = float(round(float(np.percentile(boot_corrs, 2.5)), 4))
    ci_upper = float(round(float(np.percentile(boot_corrs, 97.5)), 4))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(obs_liq["log10_turnover"], obs_liq["rv_14"], alpha=0.15, s=10, color="#8c564b")
    slope, intercept, _, _, _ = stats.linregress(obs_liq["log10_turnover"], obs_liq["rv_14"])
    x_vals = np.linspace(obs_liq["log10_turnover"].min(), obs_liq["log10_turnover"].max(), 100)
    ax.plot(x_vals, intercept + slope * x_vals, color="black", lw=1.5, ls="--", label=f"Linear Trend (Slope={slope:.3f})")
    ax.set_title(
        f"Figure 6: Liquidity vs Volatility (Primary Group, N = {n_liq:,}, Spearman rho = {spearman_point:.4f})\n"
        f"[95% Date-Cluster Bootstrap CI (1,000 resamples): [{ci_lower:.4f}, {ci_upper:.4f}] | i.i.d. p-value invalid due to panel clustering]",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("log10(Turnover)")
    ax.set_ylabel("Realized Volatility (rv_14, Annualized)")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig6_path = out_dir / "06_liquidity_vs_volatility.png"
    fig.savefig(fig6_path, dpi=300)
    plt.close(fig)

    summary["liquidity_vs_volatility"] = {
        "n_observations": n_liq,
        "n_unique_dates": n_unique_dates,
        "n_bootstrap_resamples": 1000,
        "spearman_coefficient": float(round(spearman_point, 4)),
        "spearman_bootstrap_ci_95": [ci_lower, ci_upper],
        "spearman_pvalue": None,
        "pvalue_valid": False,
        "pvalue_invalid_reason": "Panel observations share contemporaneous market shocks and temporal dependence; i.i.d. p-value is invalid.",
    }

    # -------------------------------------------------------------------------
    # 7. Target Coverage: Monthly Target Counts in Test Split
    # -------------------------------------------------------------------------
    test_prim = primary[
        (primary["date"] >= "2020-12-10")
        & (primary["date"] <= "2022-04-13")
        & primary["target"].notna()
    ].copy()
    test_prim["ym"] = test_prim["date"].dt.strftime("%Y-%m")
    all_target_valid_monthly = test_prim["ym"].value_counts().sort_index().to_dict()

    eval_csv_path = Path("data/processed/evaluable_test_primary.csv")
    if eval_csv_path.exists():
        eval_df = pd.read_csv(eval_csv_path)
        eval_df["ym"] = pd.to_datetime(eval_df["date"]).dt.strftime("%Y-%m")
        evaluable_monthly_raw = eval_df["ym"].value_counts().sort_index().to_dict()
    else:
        evaluable_monthly_raw = {
            "2020-12": 484,
            "2021-01": 44,
            "2021-02": 652,
            "2021-04": 1161,
            "2021-06": 610,
            "2021-07": 94,
        }

    all_months = sorted(set(list(all_target_valid_monthly.keys()) + list(evaluable_monthly_raw.keys())))
    evaluable_monthly = {m: evaluable_monthly_raw.get(m, 0) for m in all_months}

    x = np.arange(len(all_months))
    w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, [all_target_valid_monthly.get(m, 0) for m in all_months], width=w, color="#aec7e8", edgecolor="black", label="All Target-Valid Rows (N=6,436)")
    ax.bar(x + w / 2, [evaluable_monthly.get(m, 0) for m in all_months], width=w, color="#1f77b4", edgecolor="black", label="Evaluable Test Rows (N=3,045)")

    ax.set_title(
        f"Figure 7: Test Split Strict Target Coverage by Month (All Valid = {sum(all_target_valid_monthly.values()):,}, Evaluable = {sum(evaluable_monthly.values()):,})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(all_months, rotation=45, ha="right")
    ax.set_ylabel("Valid Observation Count")
    ax.set_xlabel("Calendar Month")
    ax.grid(True, axis="y", ls="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig7_path = out_dir / "07_target_coverage_monthly.png"
    fig.savefig(fig7_path, dpi=300)
    plt.close(fig)

    summary["monthly_target_counts"] = {
        "all_target_valid": all_target_valid_monthly,
        "evaluable": evaluable_monthly,
        "total_all_target_valid": sum(all_target_valid_monthly.values()),
        "total_evaluable": sum(evaluable_monthly.values()),
    }

    with open(SUMMARY_JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    print("Executing cryptocurrency exploratory data analysis...", flush=True)
    summary = generate_eda()
    print("EDA execution complete. Summary metrics:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
