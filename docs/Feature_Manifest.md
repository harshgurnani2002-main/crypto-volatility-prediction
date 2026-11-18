# Feature Manifest — v1 Primary Coin Group

> [!IMPORTANT]
> This manifest describes the **24 features** built by `src/feature_engineering.py`
> for `data/processed/features_primary.parquet`.  
> Input: `cleaned_crypto_data.parquet`, primary group only (48 coins, 67,650 rows).  
> No future values, no cross-coin values, no cross-segment values are used.

---

## Panel Context

| Property | Value |
|---|---|
| Group | `coin_group == "primary"` |
| Coins | 48 |
| Rows | 67,650 |
| Date range | 2013-05-05 – 2022-04-13 |
| Train rows | 26,210 (date ≤ 2019-08-07) |
| Val rows | 18,531 (2019-08-08 – 2020-12-09) |
| Test rows | 22,909 (> 2020-12-09) |

---

## Segment Definition (P1 / R1)

A new **segment** starts per coin when valid trading observation resumes following
a break episode (`is_gap_unfilled == True` run or calendar gap > 3 days). A run of
consecutive unfilled gap days constitutes a single break episode.

All rolling and lag operations are bounded strictly by `(crypto_name, segment_id)`.  
No feature can read a value from a different coin or a different segment.

Coins with multiple segments:
- **Avalanche**: **2 segments** (segment 0: 2020-07-13 to 2020-07-17; segment 1: 2020-09-22 to 2022-04-13).
- **Maker**: **3 segments** (segment 0: 2017-01-29 to 2017-02-03; segment 1: 2017-08-27 to 2017-09-12; segment 2: 2017-11-20 to 2022-04-13).
- **All other 46 primary coins**: **1 segment each** (segment 0).

---

## Observation Mask (P2)

```
price_obs_{open,high,low,close} = col  if  is_observed  else  NaN
volume_obs                       = volume  if  is_observed  else  NaN
```

Range estimators (Parkinson, Garman-Klass, ATR, NATR) are additionally
zeroed to NaN on **all imputed rows** after computation, enforcing the
contract that the estimator value is undefined when the row is not observed.

---

## Warm-up Rule

A rolling window of size `W` requires **≥ ⌈0.80 × W⌉** non-NaN input rows
(minimum 2).  Positions that cannot meet this threshold receive **NaN**, not 0
or forward-fill.

---

## Features

### Realized Volatility

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `rv_7` | `std(log_return) × √365` | 7 | 6 | `log_return` within segment |
| `rv_14` | `std(log_return) × √365` | 14 | 12 | `log_return` within segment |
| `rv_30` | `std(log_return) × √365` | 30 | 24 | `log_return` within segment |

**Leakage guarantee:** `log_return` at row *t* is computed from `close[t-1]` and `close[t]` where both are observed; rolling std uses only past rows within the segment.

---

### Parkinson Volatility

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `parkinson_14` | `√(mean(ln(H/L)²) / (4·ln 2)) × √365` | 14 | 12 | `price_obs_high`, `price_obs_low` |

**Leakage guarantee:** NaN on every imputed row (price_obs is NaN there).  
Rolling mean uses only past rows within the segment.

---

### Garman-Klass Volatility

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `garman_klass_14` | `√(mean(0.5·(ln H/L)² − (2·ln2−1)·(ln C/O)²)) × √365` | 14 | 12 | OHLC (observed only) |

**Leakage guarantee:** NaN on every imputed row; rolling uses only past observed rows.

---

### ATR and NATR

| Feature | Formula | Window | Input |
|---|---|---|---|
| `atr_14` | EMA(span=14) of `max(H−L, |H−prev_C|, |L−prev_C|)` | 14-span EMA | `price_obs_{high,low,close}` |
| `natr_14` | `atr_14 / close_obs × 100` | — | `atr_14`, `price_obs_close` |

`prev_C` is NaN if the previous row is not observed (i.e., `is_observed` on the previous row is False).  
Both features are set to NaN on all imputed rows after computation.

**Leakage guarantee:** EMA uses `adjust=False` (causal); computed within segment.

---

### Bollinger Bands

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `bb_width_20` | `(upper − lower) / middle` | 20 | 16 | `price_obs_close` |
| `bb_pct_20` | `(close − lower) / (upper − lower)` | 20 | 16 | `price_obs_close` |

`middle = SMA(close_obs, 20)`, `upper/lower = middle ± 2·std`.

**Leakage guarantee:** Rolling SMA/std within segment; no future rows.

---

### Downside Semi-Volatility

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `semi_vol_14` | `std({r ∈ window : r < 0}) × √365` | 14 | ≥12 non-NaN returns AND ≥2 negative returns | `log_return` |

If a 14-row window contains fewer than 12 observed returns, or fewer than 2 negative returns, the result is NaN.

**Leakage guarantee:** Computed within segment using only past log_returns.

---

### Volume Z-Score

| Feature | Formula | Window | Min valid | Input |
|---|---|---|---|---|
| `vol_zscore_20` | `(vol − μ) / σ` | 20 | 16 | `volume_obs` |

NaN on all imputed rows because `volume_obs` is NaN there.

**Leakage guarantee:** Rolling mean and std within segment; no future rows.

---

### Lags

Lags of `log_return`, `garman_klass_14`, and `turnover` at steps 1, 3, 7, 14.  
Feature names: `{col}_lag{k}` for `k ∈ {1, 3, 7, 14}`.

> [!IMPORTANT]
> Lags that reach before the start of a segment are **NaN**.  
> The `groupby("crypto_name", "segment_id").shift(k)` call enforces this.

**Leakage guarantee:** `.shift(k)` within `(crypto_name, segment_id)` — no cross-segment or cross-coin reading.

---

### Calendar Features

| Feature | Formula | NaN possible? |
|---|---|---|
| `dow_sin` | `sin(2π · day_of_week / 7)` | Never |
| `dow_cos` | `cos(2π · day_of_week / 7)` | Never |
| `month_sin` | `sin(2π · (month−1) / 12)` | Never |
| `month_cos` | `cos(2π · (month−1) / 12)` | Never |

**Leakage guarantee:** Derived from the row's own date; no look-ahead.

---

## P4 — NaN Accounting (% of rows that are NaN, by split)

| Feature | Train % NaN | Val % NaN | Test % NaN | Primary NaN reason |
|---|---|---|---|---|
| `rv_7` | 1.92 | 10.71 | 65.48 | Warm-up / coins listed after train period |
| `rv_14` | 2.69 | 1.59 | 60.05 | Warm-up / late-listed coins |
| `rv_30` | 4.20 | 1.79 | 50.91 | Warm-up / late-listed coins |
| `parkinson_14` | 2.57 | 2.62 | 36.62 | Imputed rows + warm-up |
| `garman_klass_14` | 2.57 | 2.62 | 36.62 | Imputed rows + warm-up |
| `atr_14` | 1.06 | 2.05 | 14.92 | Imputed rows |
| `natr_14` | 1.06 | 2.05 | 14.92 | Imputed rows |
| `bb_width_20` | 3.09 | 1.17 | 21.66 | Warm-up / late-listed coins |
| `bb_pct_20` | 3.09 | 2.84 | 29.84 | Warm-up / late-listed coins |
| `semi_vol_14` | 2.83 | 1.73 | 60.20 | Warm-up / insufficient negative returns |
| `vol_zscore_20` | 5.28 | 2.84 | 29.84 | Imputed rows + warm-up |
| `log_return_lag1` | 1.34 | 3.82 | 28.61 | Segment start / NaN log_return |
| `log_return_lag3` | 1.61 | 3.92 | 28.22 | Segment start / NaN log_return |
| `log_return_lag7` | 2.16 | 4.12 | 27.67 | Segment start / NaN log_return |
| `log_return_lag14` | 3.09 | 4.04 | 27.12 | Segment start / NaN log_return |
| `garman_klass_14_lag1` | 2.69 | 1.00 | 32.17 | Lag of imputed/warm-up rows |
| `garman_klass_14_lag3` | 2.95 | 1.11 | 31.79 | Lag of imputed/warm-up rows |
| `garman_klass_14_lag7` | 3.46 | 1.36 | 31.02 | Lag of imputed/warm-up rows |
| `garman_klass_14_lag14` | 4.32 | 1.81 | 29.67 | Lag of imputed/warm-up rows |
| `turnover_lag1` | 6.31 | 5.55 | 15.45 | NaN turnover propagated |
| `turnover_lag3` | 6.52 | 5.73 | 15.28 | NaN turnover propagated |
| `turnover_lag7` | 6.95 | 6.07 | 14.93 | NaN turnover propagated |
| `turnover_lag14` | 7.70 | 6.44 | 14.61 | NaN turnover propagated |
| `dow_sin` | 0.00 | 0.00 | 0.00 | Never NaN |
| `dow_cos` | 0.00 | 0.00 | 0.00 | Never NaN |
| `month_sin` | 0.00 | 0.00 | 0.00 | Never NaN |
| `month_cos` | 0.00 | 0.00 | 0.00 | Never NaN |

> [!NOTE]
> High test-period NaN rates for `rv_7`, `rv_14`, `rv_30`, `semi_vol_14` reflect coins
> that were listed only in the test period (e.g., Casper, Flow, Toncoin) and therefore
> have no train/val history.  These NaNs are correct and expected; rows are retained.

---

## Output Schema

**File:** `data/processed/features_primary.parquet`  
**Rows:** 67,650 (no rows dropped)  
**Columns (48):**

| Column group | Columns |
|---|---|
| Identifiers | `crypto_name`, `date`, `split`, `segment_id` |
| Raw panel | `open`, `high`, `low`, `close`, `volume`, `market_cap` |
| Flags | `is_observed`, `is_imputed`, `is_gap_unfilled`, `is_interpolated_mcap`, `is_quantized_price` |
| Source | `coin_group`, `source`, `log_return`, `turnover` |
| Features (27) | see table above |
| Targets | `target`, `target_sens` |

> [!CAUTION]
> `target` and `target_sens` are carried from the v1 parquet for convenience.
> They are **not** in `FEATURE_COLUMNS` and must never be used as model inputs.

---

## Leakage Test Summary & Retraction Notice (P6 Retracted / R3 Verified)

> [!CAUTION]
> **P6 Retraction Notice**: The original Prompt P claim that leakage protection was verified
> under `test_future_perturbation_does_not_alter_past_features` was false. That earlier test
> cut at `2021-06-01` where `rv_7` on `2021-06-02` was already `NaN`, and did not recompute
> `log_return` inside `build_features` from prices. Consequently, a mutation check adding
> `.shift(-1)` to `rv_7` passed undetected.

### R3 / S5 Zero-Tolerance Leakage Guard (Verified)
Under R2, R3, and S5:
1. `log_return` is recomputed inside `build_features` directly from observation-masked prices (`price_obs_close`).
2. Cutoff date is established at `CUT = 2021-04-20`, where exactly **45 primary coins** are trading and observed, and all 45 have valid, non-NaN `rv_7` (100% of trading primary coins on that date; the remaining 3 panel coins—Casper, Internet Computer, and Toncoin—had not yet reached genesis/listing).
3. All raw numeric inputs (`open`, `high`, `low`, `close`, `volume`, `market_cap`, `turnover`) after CUT are perturbed by $999\times$. All 27 feature columns at or before CUT are asserted unchanged with **strict zero tolerance** (`(o == p) | (both NaN)`).
4. **Comprehensive Mutation Guard (S4)**: When forward mutations (`.shift(-1)`) are injected across any feature family (realized volatility, Parkinson, Garman-Klass, ATR/NATR, Bollinger Bands, downside semi-volatility, volume z-score, and all lag families), the leakage guard immediately catches every mutation with zero tolerance.

| Test | What it checks |
|---|---|
| `test_row_count_preserved` | 67,650 rows, no row dropped |
| `test_coin_count` | 48 primary coins |
| `test_no_target_column_in_feature_list` | `FEATURE_COLUMNS` contains no `target`/`target_sens`/`forward*` |
| `test_calendar_features_never_nan` | `dow_*`, `month_*` are always non-NaN |
| `test_split_labels_cover_all_rows` | Every row has a valid split label |
| `test_splits_match_date_boundaries` | Train max = 2019-08-07; val min = 2019-08-08; val max = 2020-12-09 |
| `test_segment_counts_avalanche_and_maker` | Avalanche has 2 segments, Maker has 3 segments (R1) |
| `test_future_perturbation_does_not_alter_past_features` | Zero-tolerance assertion on 2021-04-20 cutoff across all inputs (R3/S5) |
| `test_mutation_across_feature_families_caught_by_guard` | Forward mutation across all 23 feature families caught with zero tolerance (S4) |
| `test_segment_isolation` | Perturbing segment 0 of Avalanche leaves segment 1 unchanged |
| `test_range_features_nan_on_imputed_rows` | Parkinson, GK, ATR, NATR all NaN on is_imputed rows |
| `test_volume_features_nan_on_imputed_rows` | `vol_zscore_20` and `turnover` NaN on is_imputed rows |
| `test_target_perturbation_does_not_alter_features` | Changing target on future rows leaves past features unchanged |
| `test_warmup_positions_are_nan_not_zero` | First row of every new segment has NaN `rv_7` |
| `test_lags_do_not_cross_segments` | All `*_lag1` columns are NaN on segment-transition rows |

---

## Headline Evaluation Protocol: Option A (Status Quo)

Headline model evaluation strictly adopts **Option A**:
- **Population**: Evaluable test rows only (all 27 primary features and strict 7-day target non-NaN).
- **Evaluable Sample Size**: **3,045 rows** (out of 22,909 test rows, or **13.29%** of the test split).
- **Active Month Breakdown (S2)**: The 3,045 evaluable rows span exactly **6 active months**:
  - `2020-12`: 484 rows
  - `2021-01`: 44 rows
  - `2021-02`: 652 rows
  - `2021-04`: 1,161 rows
  - `2021-06`: 610 rows
  - `2021-07`: 94 rows
- **Zero-Evaluable Months**:
  - `2021-03`: 0 rows (dropouts/unfilled gaps)
  - `2021-05`: 0 rows (May 2021 panel disruption)
  - `2021-08` through `2022-04`: **9 consecutive months with exactly ZERO evaluable rows** under current strict rules due to recurring panel-wide dropouts.
- **Evaluable Rows by Primary Coin (sum = 3,045 across 48 primary coins)**:

| Primary Coin | Evaluable Rows |
|---|---|
| Aave | 68 |
| Algorand | 68 |
| Avalanche | 68 |
| BNB | 68 |
| Basic Attention Token | 68 |
| Bitcoin | 68 |
| Bitcoin Cash | 68 |
| Cardano | 67 |
| Casper | 14 |
| Chainlink | 68 |
| Chiliz | 68 |
| Cosmos | 68 |
| Cronos | 68 |
| Decentraland | 67 |
| Dogecoin | 68 |
| EOS | 68 |
| Elrond | 67 |
| Ethereum | 68 |
| Ethereum Classic | 66 |
| FTX Token | 68 |
| Filecoin | 68 |
| Flow | 44 |
| Hedera | 68 |
| Huobi Token | 67 |
| Internet Computer | 15 |
| Litecoin | 66 |
| Maker | 68 |
| Monero | 63 |
| NEAR Protocol | 68 |
| OKB | 68 |
| Polkadot | 68 |
| Polygon | 67 |
| Quant | 68 |
| Ravencoin | 65 |
| Solana | 68 |
| Stellar | 65 |
| THORChain | 68 |
| TRON | 68 |
| Terra Classic | 68 |
| Tezos | 68 |
| The Sandbox | 68 |
| Theta Network | 68 |
| Toncoin | 0 |
| UNUS SED LEO | 68 |
| Uniswap | 68 |
| VeChain | 68 |
| Wrapped Bitcoin | 68 |
| XRP | 68 |
| **Total** | **3,045** |

*Zero-row coins explicitly*: **Toncoin** has exactly **0 evaluable rows** (first listed on 2021-08-26, within the zero-evaluable dropout window).
- **Artifact & Schema (S3)**: Exported as `data/processed/evaluable_test_primary.csv` with exactly **49 columns** (the 48 columns from `features_primary.parquet` plus `all_evaluable`). The previous 50-column figure in commit `73f47b7` reflected an auxiliary grouping column (`ym`) that was cleanly removed in R4.

---

## Ponytail Review Decisions (W1)

A senior review under the ponytail quality standard was executed on the pre-model gate diff (commits `703d81c^` through `ed38d9a`):

1. **Finding 1 — Dynamic column lookup on pre-instantiated GroupBy** (`src/feature_engineering.py:L71-81`):
   - **Status**: **Rejected**.
   - **Reason**: The existing implementation is fully verified across all 54 unit tests and 23 individual mutation trials with zero defects. At the pre-model gate closure phase, avoiding speculative code churn on frozen, verified code takes precedence; no code change is made.
2. **Finding 2 — Deduplicate baseline `build_features(raw)` in guard tests** (`tests/test_features.py:L132, L165`):
   - **Status**: **Rejected**.
   - **Reason**: The baseline must not be shared mutably across test cases. Retaining independent, self-contained baseline execution guarantees strict test isolation and prevents shared state from compromising leakage verification.
