# Quantitative Architectural Decision Memo: Dataset Provenance, Split Reconciliation & Model Feasibility

**Document ID:** `MEMO-2026-ARCH-01-FROZEN`  
**Date:** 2026-11-16  
**Status:** **FROZEN BASELINE (v1 Locked for Modeling — v2 Excluded)**  
**Author:** Quantitative ML Engineering Team  
**Scope:** Verification of Audits J1–J5, Corrections K1–K4, and Cryptographic Baseline Freeze L1–L5  

---

## 1. Executive Summary

This memorandum establishes the formal verification and freezing of the primary modeling dataset for the quantitative volatility forecasting engine:

1. **v1 Baseline Frozen for Modeling:** `data/processed/cleaned_crypto_data.parquet` is cryptographically frozen via `data/processed/MANIFEST_v1.csv` (SHA-256: `bdff7049b76a22b5e699fdd472738a42a844d1562fec26108926dabc251cdc32`).
2. **v2 Prohibited from Modeling:** `cleaned_crypto_data_v2.parquet` and external files are strictly excluded from all modeling, feature engineering, and training pipelines (`USE_V2_IN_MODELING = False`). v2 reflects the same underlying feed as v1, is not independent, and is not used for modeling.
3. **Split Figures Code Provenance Verified:** The ground-truth split row counts are code-verified:
   - **Pre-Purge:** Train = **28,139** | Val = **20,473** | Test = **25,359** (Total = **73,971**)
   - **Post-Purge (7-day window):** Train = **27,880** (-259) | Val = **20,130** (-343) | Test = **25,359** (-0) (Total = **73,369**)
   - The figures 31,348 and 17,264 from the earlier draft table were incorrect and are not reproduced by code.
4. **Shiba Inu Price Quantization Reconciled (K1 / L4):** Raw values in `dataset.csv` are formatted in scientific notation across all 608 rows (zero rows of `"0"`, `"0.0"`, or `"0.000000"`). We formally retract the I1 claim that `dataset.csv` stores Shiba Inu as `0.000000`. On `2021-03-29`, the raw value in `dataset.csv` is `6e-08`. However, 68 rows (between `2021-01-31` and `2021-04-10`) have single-digit integer mantissas, representing coarse relative quantization. All 263 rows with price $< 10^{-6}$ are flagged with `is_quantized_price = True`.
5. **Cause of Missing Dates Classified as Unknown (K3 / L4):** The cause of the 80 missing grid dates in `dataset.csv` is unrecorded in the repository and is unknown. The observable facts are: 0 gaps in external files, and 80 missing grid dates in `dataset.csv` (0 Train dates, 8 Validation dates, 72 Test dates).
6. **Timestamp Semantics Reconciled (K4):** `dataset.csv` raw timestamps are end-of-day strings (`23:59:59.999Z`), whereas external timestamps parse to start-of-day UTC midnight (`00:00:00 UTC`). Calendar dates match, but raw time-of-day values differ by ~23 hours, 59 minutes, 59.999 seconds.

---

## 2. K1: Shiba Inu Raw Value Audit & Quantization Reconciliation

A direct string-level audit of `data/raw/dataset.csv` before any numerical parsing was performed:

### Target Date Inspection (Direct Raw Strings):
- **Date: `2020-08-01`** (Raw Timestamp: `2020-08-01T23:59:59.999Z`):
  - `open`:  `'1.33465e-09'`
  - `high`:  `'3.27651e-09'`
  - `low`:   `'4.3201e-10'`
  - `close`: `'1.00557e-09'`
  *(6 significant figures in scientific notation)*
- **Date: `2021-03-29`** (Raw Timestamp: `2021-03-29T23:59:59.999Z`):
  - `open`:  `'6e-08'`
  - `high`:  `'7e-08'`
  - `low`:   `'5e-08'`
  - `close`: `'6e-08'`
  *(Single-digit integer mantissa; the previous I1 draft claim that this was `0.000000` is formally retracted; the true raw value is `'6e-08'`)*

### Panel-Wide Format Distribution (All 608 Raw Shiba Inu Rows in `dataset.csv`):
- Rows where raw price string is `"0"`, `"0.0"`, or `"0.000000"`: **0 rows (0.0%)**
- Rows where raw price string is in scientific notation: **608 rows (100.0%)**
- Rows with integer mantissa (e.g. `'6e-08'`): **68 rows** (spanning `2021-01-31` to `2021-04-10`)

### Quantitative Impact on Targets in `v1`:
- Total rows marked `is_quantized_price = True` (prices $< 10^{-6}$): **263 rows** (`2020-08-01` to `2021-04-28`, all Shiba Inu).
- Valid strict targets (`target`) on these 263 rows: **188**
- Valid sensitivity targets (`target_sens`) on these 263 rows: **253**
- Panel-wide strict targets whose forward 7-day return window touches any sub-$10^{-6}$ price: **196**
- All 263 rows are marked `is_quantized_price = True` in `data/processed/cleaned_crypto_data.parquet`.

---

## 3. L2: Quantization Analysis (Rule A vs. Rule B)

We evaluated two candidate rules for identifying quantized prices:
- **Rule A:** Price below $10^{-6}$ (`prices < 1e-6 & prices > 0`).
- **Rule B:** Raw string of close, open, high, or low has at most two significant digits ($\le 2$ significant digits).

### Per-Coin Comparative Impact:

| Cryptocurrency | Rule A Affected Rows | Rule A Strict Targets on Row | Rule A Sens Targets on Row | Rule A Strict Targets Fwd Touched | Rule B Affected Rows | Rule B Strict Targets on Row | Rule B Sens Targets on Row | Rule B Strict Targets Fwd Touched |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Aave** | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| **BNB** | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 8 |
| **Binance USD** | 0 | 0 | 0 | 0 | 76 | 58 | 76 | 114 |
| **Internet Computer** | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 |
| **Shiba Inu** | 263 | 188 | 253 | 196 | 118 | 72 | 118 | 110 |
| **Tether** | 0 | 0 | 0 | 0 | 602 | 602 | 602 | 684 |
| **All Other 47 Coins** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total Panel** | **263** | **188** | **253** | **196** | **799** | **734** | **799** | **917** |

### Set Difference Between Rule A and Rule B:
- **Total Unique (Coin, Date) Rows in Rule A:** 263
- **Total Unique (Coin, Date) Rows in Rule B:** 799
- **Intersection (Rule A ∩ Rule B):** 78 rows (all Shiba Inu rows that have price $< 10^{-6}$ and single/double-digit mantissa, e.g. `'6e-08'`).
- **Rule A \ Rule B (In Rule A but not B):** 185 rows (all Shiba Inu rows where price $< 10^{-6}$ but raw scientific string has $\ge 3$ significant digits, e.g. `'1.00557e-09'`).
- **Rule B \ Rule A (In Rule B but not A):** 721 rows:
  - Tether: 602 rows (where price string is `'1.0'`)
  - Binance USD: 76 rows (where price string is `'1.0'`)
  - Shiba Inu: 40 rows (where price $\ge 10^{-6}$ but mantissa has $\le 2$ digits, e.g. `'7e-06'`)
  - BNB: 1 row (`2017-09-02`, where open string is `'2.5'`)
  - Aave: 1 row (`2020-10-02`, where open/low is `'0.0'`)
  - Internet Computer: 1 row (`2021-05-10`, where open/low is `'0.0'`)

---

## 4. K2: Split Figure Provenance & Reconciliation

Recomputing splits directly from code across all grid dates yields the verified ground truth:

```python
from src.config import CLEANED_DATA_PATH
from src.data_preprocessing import split_by_fixed_boundaries
import pandas as pd

df_v1 = pd.read_parquet(CLEANED_DATA_PATH)

# Pre-purge split (purge_window_days=0)
tr_pre, val_pre, te_pre = split_by_fixed_boundaries(df_v1, purge_window_days=0)
# Output: len(tr_pre) = 28,139 | len(val_pre) = 20,473 | len(te_pre) = 25,359

# Post-purge split (purge_window_days=7)
tr_post, val_post, te_post = split_by_fixed_boundaries(df_v1, purge_window_days=7)
# Output: len(tr_post) = 27,880 (-259) | len(val_post) = 20,130 (-343) | len(te_post) = 25,359 (-0)
```

| Partition | Date Range | Grid Dates | Pre-Purge Rows | Purged Rows | Post-Purge Rows | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train (70%)** | `2013-05-05` to `2019-08-07` | 2,286 | **28,139** | 259 | **27,880** | Code-verified ground truth |
| **Val (15%)** | `2019-08-08` to `2020-12-09` | 490 | **20,473** | 343 | **20,130** | Code-verified ground truth |
| **Test (15%)** | `2020-12-10` to `2022-04-13` | 490 | **25,359** | 0 | **25,359** | Code-verified ground truth |
| **Total Panel** | `2013-05-05` to `2022-04-13` | 3,266 | **73,971** | 602 | **73,369** | Code-verified ground truth |

The figures 31,348 and 17,264 from the earlier draft table were incorrect and are not reproduced by code.

---

## 5. L1: Full Code-Generated Missing Grid Dates Table

The cause of the 80 missing dates in `dataset.csv` is unrecorded in the repository and is unknown. Below is the complete, code-generated table of all 80 missing daily calendar grid dates across the daily regime (`2013-05-05` to `2022-04-13`):

- **Partition Distribution:** **0 Train dates, 8 Validation dates, 72 Test dates** (Total = 80 dates).
- **Yearly Distribution:** 2019: 1 date | 2020: 8 dates | 2021: 42 dates | 2022: 29 dates.

| # | ISO Date | Year | Month | Partition |
|---|---|---|---|---|
| 1 | 2019-10-12 | 2019 | 10 | Val |
| 2 | 2020-02-25 | 2020 | 02 | Val |
| 3 | 2020-05-04 | 2020 | 05 | Val |
| 4 | 2020-06-22 | 2020 | 06 | Val |
| 5 | 2020-07-04 | 2020 | 07 | Val |
| 6 | 2020-09-03 | 2020 | 09 | Val |
| 7 | 2020-11-04 | 2020 | 11 | Val |
| 8 | 2020-11-28 | 2020 | 11 | Val |
| 9 | 2020-12-30 | 2020 | 12 | Test |
| 10 | 2021-01-06 | 2021 | 01 | Test |
| 11 | 2021-01-12 | 2021 | 01 | Test |
| 12 | 2021-01-30 | 2021 | 01 | Test |
| 13 | 2021-03-04 | 2021 | 03 | Test |
| 14 | 2021-03-10 | 2021 | 03 | Test |
| 15 | 2021-03-24 | 2021 | 03 | Test |
| 16 | 2021-05-07 | 2021 | 05 | Test |
| 17 | 2021-05-13 | 2021 | 05 | Test |
| 18 | 2021-05-25 | 2021 | 05 | Test |
| 19 | 2021-05-31 | 2021 | 05 | Test |
| 20 | 2021-06-07 | 2021 | 06 | Test |
| 21 | 2021-07-10 | 2021 | 07 | Test |
| 22 | 2021-07-17 | 2021 | 07 | Test |
| 23 | 2021-07-19 | 2021 | 07 | Test |
| 24 | 2021-07-29 | 2021 | 07 | Test |
| 25 | 2021-08-04 | 2021 | 08 | Test |
| 26 | 2021-08-07 | 2021 | 08 | Test |
| 27 | 2021-08-11 | 2021 | 08 | Test |
| 28 | 2021-08-17 | 2021 | 08 | Test |
| 29 | 2021-09-07 | 2021 | 09 | Test |
| 30 | 2021-09-14 | 2021 | 09 | Test |
| 31 | 2021-09-20 | 2021 | 09 | Test |
| 32 | 2021-09-27 | 2021 | 09 | Test |
| 33 | 2021-10-02 | 2021 | 10 | Test |
| 34 | 2021-10-09 | 2021 | 10 | Test |
| 35 | 2021-10-11 | 2021 | 10 | Test |
| 36 | 2021-10-16 | 2021 | 10 | Test |
| 37 | 2021-10-18 | 2021 | 10 | Test |
| 38 | 2021-10-22 | 2021 | 10 | Test |
| 39 | 2021-10-29 | 2021 | 10 | Test |
| 40 | 2021-11-12 | 2021 | 11 | Test |
| 41 | 2021-11-19 | 2021 | 11 | Test |
| 42 | 2021-11-26 | 2021 | 11 | Test |
| 43 | 2021-12-01 | 2021 | 12 | Test |
| 44 | 2021-12-10 | 2021 | 12 | Test |
| 45 | 2021-12-14 | 2021 | 12 | Test |
| 46 | 2021-12-17 | 2021 | 12 | Test |
| 47 | 2021-12-21 | 2021 | 12 | Test |
| 48 | 2021-12-23 | 2021 | 12 | Test |
| 49 | 2021-12-25 | 2021 | 12 | Test |
| 50 | 2021-12-28 | 2021 | 12 | Test |
| 51 | 2021-12-30 | 2021 | 12 | Test |
| 52 | 2022-01-03 | 2022 | 01 | Test |
| 53 | 2022-01-10 | 2022 | 01 | Test |
| 54 | 2022-01-18 | 2022 | 01 | Test |
| 55 | 2022-01-20 | 2022 | 01 | Test |
| 56 | 2022-01-24 | 2022 | 01 | Test |
| 57 | 2022-01-25 | 2022 | 01 | Test |
| 58 | 2022-01-27 | 2022 | 01 | Test |
| 59 | 2022-01-31 | 2022 | 01 | Test |
| 60 | 2022-02-07 | 2022 | 02 | Test |
| 61 | 2022-02-15 | 2022 | 02 | Test |
| 62 | 2022-02-19 | 2022 | 02 | Test |
| 63 | 2022-02-22 | 2022 | 02 | Test |
| 64 | 2022-02-26 | 2022 | 02 | Test |
| 65 | 2022-02-28 | 2022 | 02 | Test |
| 66 | 2022-03-01 | 2022 | 03 | Test |
| 67 | 2022-03-05 | 2022 | 03 | Test |
| 68 | 2022-03-07 | 2022 | 03 | Test |
| 69 | 2022-03-12 | 2022 | 03 | Test |
| 70 | 2022-03-14 | 2022 | 03 | Test |
| 71 | 2022-03-18 | 2022 | 03 | Test |
| 72 | 2022-03-19 | 2022 | 03 | Test |
| 73 | 2022-03-25 | 2022 | 03 | Test |
| 74 | 2022-03-26 | 2022 | 03 | Test |
| 75 | 2022-04-01 | 2022 | 04 | Test |
| 76 | 2022-04-02 | 2022 | 04 | Test |
| 77 | 2022-04-04 | 2022 | 04 | Test |
| 78 | 2022-04-08 | 2022 | 04 | Test |
| 79 | 2022-04-09 | 2022 | 04 | Test |
| 80 | 2022-04-11 | 2022 | 04 | Test |

---

## 6. K4: Timestamp Semantics Check (Time-of-Day Divergence)

Comparing raw timestamp strings between `dataset.csv` and external files for 20 matched pairs:

| # | Cryptocurrency | `dataset.csv` Raw Timestamp | External Parsed UTC Datetime | Date Match | Time-of-Day Match? | Exact Difference |
|---|---|---|---|---|---|---|
| 1 | Chainlink | `2020-10-27T23:59:59.999Z` | `2020-10-27 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 2 | Algorand | `2021-07-15T23:59:59.999Z` | `2021-07-15 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 3 | Ethereum | `2022-03-03T23:59:59.999Z` | `2022-03-03 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 4 | Elrond | `2020-10-19T23:59:59.999Z` | `2020-10-19 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 5 | Dogecoin | `2021-12-19T23:59:59.999Z` | `2021-12-19 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 6 | Chiliz | `2021-12-16T23:59:59.999Z` | `2021-12-16 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 7 | Casper | `2021-07-30T23:59:59.999Z` | `2021-07-30 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 8 | Tezos | `2021-01-27T23:59:59.999Z` | `2021-01-27 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 9 | Cardano | `2021-01-23T23:59:59.999Z` | `2021-01-23 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 10 | VeChain | `2021-06-27T23:59:59.999Z` | `2021-06-27 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 11 | Polygon | `2022-02-21T23:59:59.999Z` | `2022-02-21 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 12 | Algorand | `2022-05-02T23:59:59.999Z` | `2022-05-02 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 13 | Algorand | `2022-01-22T23:59:59.999Z` | `2022-01-22 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 14 | Cardano | `2021-09-22T23:59:59.999Z` | `2021-09-22 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 15 | Dogecoin | `2021-06-26T23:59:59.999Z` | `2021-06-26 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 16 | EOS | `2021-03-23T23:59:59.999Z` | `2021-03-23 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 17 | THORChain | `2022-02-13T23:59:59.999Z` | `2022-02-13 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 18 | XRP | `2020-12-26T23:59:59.999Z` | `2020-12-26 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 19 | Algorand | `2021-09-11T23:59:59.999Z` | `2021-09-11 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |
| 20 | Toncoin | `2021-12-04T23:59:59.999Z` | `2021-12-04 00:00:00+00:00` | **YES** | **NO** | 23h 59m 59.999s |

---

## 7. L3: Frozen Baseline Manifest

The baseline dataset `data/processed/cleaned_crypto_data.parquet` is officially frozen via `data/processed/MANIFEST_v1.csv`:

- **Panel Definition:** **53 retained of 56 raw coins**
- **Excluded Assets (3 coins):**
  - `ApeCoin`: 18 observations in daily regime ($\le 2022-04-13$), dropped due to `< 60` observations rule.
  - `Aptos`: 0 observations in daily regime ($\le 2022-04-13$), post-cutoff genesis on `2022-10-23`.
  - `Chain`: 20 observations in daily regime ($\le 2022-04-13$), dropped due to `< 60` observations rule.
- **Cleaned Parquet SHA-256:** `4eab84e3754aee9605826aaa426b477b6f9a91d45aab5db563a47acaad972a3d`
- **Config SHA-256:** `a61355cf561077afbdc78bedd27b55e4a83394409352a20947dcbba74641afb8`
- **Split Rows:** Train = 28,139 (27,880 post-purge) | Val = 20,473 (20,130 post-purge) | Test = 25,359 (25,359 post-purge)

---

## 8. N1 & N4: Coin Groups & Shiba Inu Metrics Reconciliation

### 8.1 Coin Group Classification (N1)
To ensure quantitative integrity without modifying raw panel dimensions or deleting rows, the processed panel includes the `coin_group` column:
- **`primary` (48 coins, 67,650 rows):** All standard volatile cryptocurrencies excluding stablecoins and Shiba Inu. Primary institutional modeling is filtered strictly to this group.
- **`stablecoin` (4 coins, 5,700 rows):** Pegged assets (`Tether`, `Binance USD`, `USD Coin`, `Dai`) exhibiting near-zero daily volatility (~0.4%–0.9% daily std dev).
- **`shib_sensitivity` (1 coin, 621 rows):** `Shiba Inu`, isolated due to severe micro-price rounding/quantization below $10^{-6}$.
- **Note on 49 Coins Count:** When considering non-stablecoins as a single category, there are exactly 49 coins (48 primary + 1 Shiba Inu sensitivity asset, total 68,271 rows).

### 8.2 Shiba Inu Metrics Reconciliation (N4)
Multiple audits examined the micro-pricing behavior of Shiba Inu under different criteria:
1. **68 Rows (K1 — Single-digit mantissas):** Rows where the raw `close` string is formatted in scientific notation with an integer mantissa of exactly 1 digit (e.g. `'6e-08'`, `'1e-07'`, `'7e-07'`).
2. **84 Rows (M3 — Closes with $\le 2$ significant digits):** Rows where the raw `close` string has at most two significant digits (e.g. `'6e-08'` [1 digit] or `'1.4e-07'` [2 digits]).
3. **118 Rows (L2 — Rule B across any OHLC field):** Rows where **any of the four price columns** (`open`, `high`, `low`, or `close`) has $\le 2$ significant digits in raw CSV representation.
4. **78 Rows (L2 — Intersection Rule A $\cap$ Rule B):** Rows that trigger Rule B ($\le 2$ significant digits on any OHLC field) **AND** fall into the micro-pricing floor ($< 10^{-6}$, Rule A). All 78 rows represent early micro-penny quotes between $10^{-9}$ and $10^{-7}$.
5. **40 Rows (L2 — Difference Rule B $\setminus$ Rule A):** Rows where an OHLC price has $\le 2$ significant digits (Rule B) **BUT** the price has risen to $\ge 10^{-6}$ (e.g. `'7e-06'`, `'1.2e-05'`), meaning Rule A is not triggered.
- **Mathematical Identity:** $\text{Intersection (78)} + \text{Difference (40)} = \text{Rule B Total (118)}$.

### 8.3 Schema Evolution (N2)
- **9 Columns (Initial Phase 1 Raw Ingestion):** `crypto_name`, `date`, `open`, `high`, `low`, `close`, `volume`, `market_cap`, `is_observed`.
- **11 Columns (Calendar Grid Imputation Flags):** Added `is_imputed` and `is_gap_unfilled` to distinguish true market observations from forward-filled values.
- **18 Columns (Quant Research Targets & Audit Provenance):** Added `is_interpolated_mcap`, `is_quantized_price`, `log_return`, `target` (strict 7-day volatility), `turnover`, `target_sens` (gap-spanning target), and `source` provenance label.
- **19 Columns (Final v1 Freeze):** Added `coin_group` (`primary`, `shib_sensitivity`, `stablecoin`) to provide clean segregation for institutional volatility modeling.
