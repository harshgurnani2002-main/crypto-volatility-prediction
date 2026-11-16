# Cadence Audit Report: Sampling Frequency, Panel Regularity & Regime Decision

**Project:** Institutional-Grade Cryptocurrency Volatility Forecasting  
**Author:** Quantitative ML Engineering Team  
**Audit Target:** `data/raw/dataset.csv` temporal sampling cadence  
**Modeling Window:** `2013-05-05` to `2022-04-13` (Option A: Daily Regime)  
**Date:** 2026-11-16  

---

## 1. Executive Summary

A critical temporal cadence shift was identified in `dataset.csv`: from **May 5, 2013 through April 13, 2022**, the panel is recorded on a **daily** frequency (modal gap of 1 calendar day across all assets). However, on **April 17, 2022**, the entire market panel abruptly transitions from daily reporting to **weekly/sparse reporting** (gaps expanding from 4 days to 7 days).

Following the cadence audit, the engineering decision was finalized:
**Adopt Option A (Truncate at `2022-04-13` and enforce daily calendar grid reindexing with a 3-calendar-day fill cap).**

This document details:
1. The per-asset cadence statistics across all 56 cryptocurrencies.
2. The panel-wide cadence regimes and transition boundaries.
3. The empirical evaluation of Option A vs. Option B.
4. Date counts (observed vs. calendar grid) and synchronized chronological split statistics.
5. Methodological limitations, exact market cap coverage calculations, and real gap distributions.

---

## 2. Panel Cadence Regimes

| Cadence Regime | Start Date | End Date | Unique Observed Dates | Calendar Grid Dates | Total Panel Rows | Typical Consecutive Gap | Regime Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Daily Regime** | 2013-05-05 | 2022-04-13 | 3,186 | 3,266 | 69,535 (raw) $\rightarrow$ 73,971 (grid) | 1 day (98.7% $\le 2$ days) | Standard continuous financial market daily data. Clean OHLCV records. |
| **Weekly / Sparse Transition** | 2022-04-17 | 2022-10-23 | 62 | 190 | 3,410 (raw) | 4 to 7 days | Upstream sampling artifact: semi-weekly in April/May (4d gap), 5d gaps in June, 6d in July/August, and strictly weekly (7d gap) in Sept/Oct 2022. Excluded from modeling. |

*Note: Aptos has only 1 observation on 2022-10-23 and is excluded from multi-row panel statistics.*

---

## 3. In-Regime Gap Distribution (Daily Regime: 2013-05-05 to 2022-04-13)

Cryptocurrency markets operate continuously 24 hours a day, 7 days a week, 365 days a year without market closures or weekends. Therefore, intra-regime observation gaps do **not** represent equity weekend closures. Rather, they represent occasional upstream API scraping or data aggregator ingestion dropouts.

Within the daily regime across the 53 retained assets, there are **3,809 intervals greater than 1 calendar day** (logged to `data/processed/gap_log.csv`):

| Gap Duration | Missing Calendar Days | Count | Percentage of Total Gaps | Nature of Gap | Imputation Treatment |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **2 Days** | 1 day | 3,486 | 91.52% | Single-day upstream ingestion dropout | Fully forward-filled (`is_imputed = True`) |
| **3 Days** | 2 days | 319 | 8.37% | Two-day upstream ingestion dropout | Fully forward-filled (`is_imputed = True`) |
| **4 Days** | 3 days | 1 | 0.03% | Three-day dropout (Tether 2015-02-26 to 2015-03-02) | Fully forward-filled (`is_imputed = True`) |
| **70 Days** | 69 missing days | 1 | 0.03% | **Avalanche** (Last observed: `2020-07-14`, next observed: `2020-09-22`). Hypothesized as token sale listing before mainnet launch **(unverified)**. | Days 1–3 filled (`2020-07-15` to `07-17`); days 4–69 (**66 unfilled calendar rows**, `2020-07-18` to `09-21`) remain `is_gap_unfilled = True` (all prices NaN). |
| **72 Days** | 71 missing days | 1 | 0.03% | **Maker Gap 2** (Last observed: `2017-09-09`, next observed: `2017-11-20`). Hypothesized as early exchange liquidity pause **(unverified)**. | Days 1–3 filled (`2017-09-10` to `09-12`); days 4–71 (**68 unfilled calendar rows**, `2017-09-13` to `11-19`) remain `is_gap_unfilled = True`. |
| **208 Days** | 207 missing days | 1 | 0.03% | **Maker Gap 1** (Last observed: `2017-01-31`, next observed: `2017-08-27`). Hypothesized as genesis trade to secondary exchange launch **(unverified)**. | Days 1–3 filled (`2017-02-01` to `02-03`); days 4–207 (**204 unfilled calendar rows**, `2017-02-04` to `08-26`) remain `is_gap_unfilled = True`. |

*Code-Verified Gap Sum Confirmation:* $66 + 68 + 204 = \mathbf{338}$ total unfilled rows across the panel.

### Empirical Reality: Option A is Not Zero-Imputed
Option A truncates the panel at `2022-04-13` to drop the weekly regime, but intra-regime data dropouts still exist across the daily panel. To maintain continuous daily alignment, rows are reindexed and forward-filled capped at 3 calendar days:
- **Train Set:** 12 imputed rows (0.04%), 272 unfilled gap rows (0.97%)
- **Validation Set:** 347 imputed rows (1.70%), 66 unfilled gap rows (0.32%)
- **Test Set:** 3,777 imputed rows (14.90%), 0 unfilled gap rows (0.00%)
- **Total Panel:** 4,136 imputed rows (5.59%), 338 unfilled gap rows (0.46%)

To prevent artificial volatility dampening and lookahead contamination, **all imputed rows are strictly quarantined**: returns are never computed across them, range estimators exclude them, and forward volatility targets touching them are dropped.

### Day-of-Week Distribution of Gap Occurrences
The gaps are distributed across all days of the week, demonstrating that they are API ingestion artifacts rather than calendar weekend effects:
- **Sunday:** 980 gaps (25.7%)
- **Friday:** 759 gaps (19.9%)
- **Thursday:** 634 gaps (16.6%)
- **Monday:** 617 gaps (16.2%)
- **Wednesday:** 411 gaps (10.8%)
- **Tuesday:** 407 gaps (10.7%)
- **Saturday:** 1 gap (0.03%)

---

## 4. Date Counts & Chronological Split Verification

### Observed Dates vs. Calendar Grid Dates
- **Distinct Observed Dates in Daily Regime:** `3,186` unique dates (present in raw `dataset.csv` for $\ge 1$ asset).
- **Total Calendar Grid Dates:** `3,266` days (`2013-05-05` to `2022-04-13`).
- **Confirmation:** The chronological split uses the **3,266 calendar grid dates**, ensuring continuous daily time increments without gaps.

### Synchronized Split Figures (Matching `Data_Audit.md` & Code Output)
| Partition | Grid Dates Count | Date Proportion | Date Range | Reindexed Rows | Row Proportion | Status Flags Distribution |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train Set** | **2,286 dates** | **70.0%** | `2013-05-05` to `2019-08-07` | **28,139** | **38.0%** | `is_observed`: 27,855 (99.0%), `is_imputed`: 12 (0.04%), `is_gap_unfilled`: 272 (0.97%) |
| **Validation Set** | **490 dates** | **15.0%** | `2019-08-08` to `2020-12-09` | **20,473** | **27.7%** | `is_observed`: 20,060 (98.0%), `is_imputed`: 347 (1.70%), `is_gap_unfilled`: 66 (0.32%) |
| **Test Set** | **490 dates** | **15.0%** | `2020-12-10` to `2022-04-13` | **25,359** | **34.3%** | `is_observed`: 21,582 (85.1%), `is_imputed`: 3,777 (14.9%), `is_gap_unfilled`: 0 (0.00%) |
| **Total Panel** | **3,266 dates** | **100.0%** | `2013-05-05` to `2022-04-13` | **73,971** | **100.0%** | `is_observed`: 69,497 (93.95%), `is_imputed`: 4,136 (5.59%), `is_gap_unfilled`: 338 (0.46%) |

*Validation Assertions Passed:*
$$\max(\text{Train: } 2019-08-07) < \min(\text{Val: } 2019-08-08) < \max(\text{Val: } 2020-12-09) < \min(\text{Test: } 2020-12-10)$$
$$\text{Train Dates} \cap \text{Val Dates} = \emptyset, \quad \text{Val Dates} \cap \text{Test Dates} = \emptyset$$

---

## 5. Market Capitalization Representation

To verify panel representativeness without speculative claims, the exact market capitalization shares were computed:
- **Terminal Cutoff Date (`2022-04-13`):** Total panel market cap was **$1,768,778,642,647.70** across 55 active assets.
  - The 53 retained cryptocurrencies accounted for **$1,763,367,395,294.04** or **99.6941%** of total market capitalization.
  - The dropped assets accounted for 0.3059%: ApeCoin represented **0.2079%** ($3.68B) and Chain represented **0.0981%** ($1.73B).
- **Cumulative Panel Share:** Over all daily observation dates (`2013-05-05` to `2022-04-13`), the 53 retained assets represent **99.9936%** of cumulative panel market capitalization.

---

## 6. Methodological Limitations

1. **Exclusion of the May–October 2022 Period:** By truncating at `2022-04-13` to preserve genuine daily time-series sampling, the model training and evaluation panel excludes the market regime from May through October 2022.
2. **Omission of the May 2022 Terra/LUNA Collapse:** The historic de-pegging of UST and the insolvency collapse of Terra (LUNA) occurred between May 7 and May 13, 2022. Because this critical market stress event falls within the excluded weekly regime, models trained on this truncated panel will not observe this specific algorithmic stablecoin death-spiral dynamic.
3. **Weekly Regime as a Source Sampling Artifact:** The post-April 13 sparse reporting is an artifact of upstream data collection cadence in `dataset.csv` rather than a suspension of real-world trading. Retaining it via multi-day forward fills would induce severe return flattening ($r_t = 0$) and missing volume indicators across 13.8% of the panel, undermining the out-of-time test set.
4. **Truncated Usable Window in Test Set (`2020-12-10` to `2021-12-02`):** Although the test split dates formally extend to `2022-04-13` (490 calendar days), upstream daily scraping dropouts proliferate in late 2021 and early 2022, preventing any continuous 7-day observed return windows in September 2021 or between January and April 2022. Consequently, the test set does **not** cover 2021 through early 2022 as a full period; the actual usable test window is strictly **`2020-12-10` to `2021-12-02`**. Grouping the 141 valid dates into their 11 actual contiguous runs yields 14 non-overlapping 7-day blocks and an **estimated effective sample size of approximately 33 to 36 independent observations** (based on cross-asset return correlation sensitivity $\bar{\rho} \in [0.38, 0.41]$).
