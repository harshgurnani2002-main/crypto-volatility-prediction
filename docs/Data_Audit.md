# Data Audit Report: Cryptocurrency Historical Dataset

**Project:** Institutional-Grade Cryptocurrency Volatility Forecasting  
**Author:** Quantitative ML Engineering Team  
**Dataset Path:** `data/raw/dataset.csv`  
**Modeling Window:** `2013-05-05` to `2022-04-13` (Option A: Daily Regime)  
**Audit Date:** 2026-11-16  

---

## 1. Executive Summary

This data audit establishes baseline data integrity, structural validation, schema reconciliation, zero-market-cap reconciliation, post-imputation NaN attribution, contiguous segment mapping, and asset retention rules for `dataset.csv`. The raw dataset contains panel time-series records for 56 cryptocurrencies spanning May 2013 to October 2022.

Following the cadence audit, the modeling window was truncated to the daily regime (`<= 2022-04-13`), discarding the degraded weekly sampling period (62 dates, 3,410 rows). Within this modeling window, all assets were evaluated against the strict coin retention rule: **at least 60 total observations in the modeling window**.

---

## 2. Coin Retention Rule & Threshold Evolution

### Definition of Rule
A cryptocurrency is retained for quantitative time-series modeling if and only if:
$$\text{Total Observations}_{\text{Modeling Window}} \ge 60$$

### Documentation of Threshold Change & Earlier Rule Difference
In the preliminary scaffold (Prompt 1), an initial filter checked for "fewer than 60 contiguous days" across the raw un-truncated dataset (spanning through October 2022). Under that pre-truncation view, `ApeCoin` had 80 rows and `Chain` had 82 rows, while `Aptos` had 1 row. However, 75% of `ApeCoin` and `Chain` rows were located in the weekly-cadence regime (April–October 2022). 

When Option A was adopted (truncating the modeling window at `2022-04-13` to preserve genuine daily sampling), observation counts were recalculated **strictly within the modeling window**. Applying the rule objectively:
- **`Aptos`:** 0 observations in modeling window (launched 2022-10-23) $\rightarrow$ **DROPPED** ($0 < 60$).
- **`ApeCoin`:** 18 observations in modeling window (launched 2022-03-17) $\rightarrow$ **DROPPED** ($18 < 60$).
- **`Chain`:** 20 observations in modeling window (launched 2022-03-15) $\rightarrow$ **DROPPED** ($20 < 60$).

The earlier mention of 53 retained coins was based on anticipating this exact modeling window truncation. By enforcing the rule without altering thresholds to fit individual assets, **exactly 53 cryptocurrencies qualify**, while `Aptos`, `ApeCoin`, and `Chain` are dropped.

---

## 3. Zero-Market-Cap Reconciliation (2,474 vs. 2,456)

In raw `dataset.csv`, there are **2,474 rows** with non-positive market cap (`marketCap <= 0`). All 2,474 non-positive values fall on or before `2022-04-13`. 

The difference between **2,474** (total raw non-positives) and **2,456** (modeling panel non-positives) is entirely accounted for by the dropped cryptocurrency **`Chain`**, which contains **18 zero-market-cap observations**:
$$\text{Total Raw Zeros (55 Coins)}: 2,474 - \text{Chain Zeros}: 18 = \text{Retained Panel Zeros (53 Coins)}: 2,456$$

### Zero Market Cap Distribution Across All Assets (Including Dropped Coins)
| Cryptocurrency | Zero Market Cap Count | Retention Status in Modeling Window |
| :--- | :---: | :--- |
| **Filecoin** | 1,031 | Retained |
| **Shiba Inu** | 269 | Retained |
| **Wrapped Bitcoin** | 197 | Retained |
| **OKB** | 106 | Retained |
| **Toncoin** | 100 | Retained |
| **Huobi Token** | 82 | Retained |
| **Terra Classic** | 80 | Retained |
| **Maker** | 75 | Retained |
| **Dai** | 60 | Retained |
| **Algorand** | 55 | Retained |
| **Solana** | 52 | Retained |
| **Quant** | 51 | Retained |
| **Cosmos** | 47 | Retained |
| **THORChain** | 44 | Retained |
| **UNUS SED LEO** | 29 | Retained |
| **Hedera** | 20 | Retained |
| **Casper** | 19 | Retained |
| **Chain** | **18** | **DROPPED ($20 < 60$ observations)** |
| **Chiliz** | 17 | Retained |
| **Binance USD** | 17 | Retained |
| **TRON** | 15 | Retained |
| **Polkadot** | 13 | Retained |
| **Decentraland** | 11 | Retained |
| **Polygon** | 10 | Retained |
| **USD Coin** | 9 | Retained |
| **Ravencoin** | 9 | Retained |
| **Bitcoin Cash** | 9 | Retained |
| **FTX Token** | 8 | Retained |
| **Theta Network** | 6 | Retained |
| **Tezos** | 3 | Retained |
| **Cronos** | 3 | Retained |
| **Aave** | 3 | Retained |
| **EOS** | 2 | Retained |
| **Avalanche** | 2 | Retained |
| **NEAR Protocol** | 1 | Retained |
| **Cardano** | 1 | Retained |
| **ApeCoin** | **0** | **DROPPED ($18 < 60$ observations)** |
| **Aptos** | **0** | **DROPPED ($0 < 60$ observations)** |
| Remaining 18 Coins | 0 | Retained |
| **Total** | **2,474** | **2,456 Retained + 18 Dropped (`Chain`)** |

---

## 4. Full Attribution of the 2,843 Post-Clean Market Cap NaNs

Following calendar reindexing and forward-filling with a 3-calendar-day cap, `market_cap` has **2,843 NaN values**. Every single NaN is accounted for:

1. **`2,454` Original Early-History Zero Rows (Unfilled):**
   Of the 2,456 raw zeros in the 53 retained assets, **2 rows** (`NEAR Protocol` on 2021-01-20 and `USD Coin` on 2018-10-23) were single-day anomalies immediately preceded by a valid market cap and were successfully forward-filled. The remaining **2,454 rows** occurred at asset inception where raw `marketCap` is literally recorded as `0.0` in `dataset.csv` with no positive prior value within 3 days. Any external interpretations (e.g. circulating supply tracking or genesis token distribution) are **unverified**; the data shows literal `0.0` records.
2. **`338` Unfilled Grid Gap Rows (Gaps > 3 Calendar Days):**
   - **`Avalanche`:** 66 unfilled rows from `2020-07-18` to `2020-09-21` (Last observed date: `2020-07-14`, 3-day fill: `2020-07-15` to `07-17`, next observed: `2020-09-22`).
   - **`Maker` (Gap 1):** 204 unfilled rows from `2017-02-04` to `2017-08-26` (Last observed date: `2017-01-31`, 3-day fill: `2017-02-01` to `02-03`, next observed: `2017-08-27`).
   - **`Maker` (Gap 2):** 68 unfilled rows from `2017-09-13` to `2017-11-19` (Last observed date: `2017-09-09`, 3-day fill: `2017-09-10` to `09-12`, next observed: `2017-11-20`).
   *(Code-verified day counts: $66 + 204 + 68 = 338$ unfilled rows).*
3. **`51` Newly Inserted Calendar Grid Rows During Early Zero-Market-Cap Periods:**
   When calendar reindexing inserted missing dates during an asset's early history (when its market cap was zero/NaN), the forward-fill had no valid value to copy from, leaving `market_cap` as `NaN`:
   - `Toncoin`: **20 rows** (between 2021-09-07 and 2021-12-23)
   - `Shiba Inu`: **11 rows** (between 2020-09-03 and 2021-05-07)
   - `Filecoin`: **6 rows** (between 2019-10-12 and 2020-09-03)
   - `Maker`: **6 rows** (3 rows during early 2017 gap: 2017-02-01 to 02-03, and 3 rows during Sept 2017 gap: 2017-09-10 to 09-12)
   - `Avalanche`: **3 rows** (2020-07-15 to 2020-07-17 during early gap)
   - `Casper`: **3 rows** (2021-05-13, 05-25, 05-31)
   - `Solana`: **1 row** (2020-05-04)
   - `Terra Classic`: **1 row** (2019-10-12)

### Empirical Inception Records for Zero-Market-Cap Assets in the Test Split
In the out-of-time test split (`2020-12-10` to `2022-04-13`), exactly 291 market cap NaNs occur, concentrated entirely in three assets:
- **`Casper`:** First observed date in raw data is `2021-05-12` (recorded `marketCap = 0.0`). First positive market cap appears on `2021-06-03` ($858,903,124). Generates **22 test rows** with NaN market cap (`2021-05`: 20 rows, `2021-06`: 2 rows).
- **`Shiba Inu`:** First observed date in raw data is `2020-08-01` (recorded `marketCap = 0.0`). First positive market cap appears on `2021-05-08` ($6,944,924,675). Generates **149 test rows** with NaN market cap (`2020-12`: 22, `2021-01`: 31, `2021-02`: 28, `2021-03`: 31, `2021-04`: 30, `2021-05`: 7).
- **`Toncoin`:** First observed date in raw data is `2021-08-26` (recorded `marketCap = 0.0`). First positive market cap appears on `2021-12-24` ($4,411,353,153). Generates **120 test rows** with NaN market cap (`2021-08`: 6, `2021-09`: 30, `2021-10`: 31, `2021-11`: 30, `2021-12`: 23).

*Verification Note:* Any narrative claims regarding pre-supply exchange listing or off-chain liquidity are strictly **unverified**; what the dataset shows is literal `0.0` values in raw `dataset.csv`.

$$\text{Total Post-Clean Market Cap NaNs}: 2,454 + 338 + 51 = 2,843$$
*(Note: The apparent discrepancy of $2,843 - (2,456 + 338) = 49$ equals the 51 newly inserted rows minus the 2 filled original zero rows: $51 - 2 = 49$).*

---

## 5. Panel Status Flags & Category Counts (`73,971` Rows)

Every row in `cleaned_crypto_data.parquet` is categorized by mutually exclusive and exhaustive boolean flags:
$$\text{is\_observed} + \text{is\_imputed} + \text{is\_gap\_unfilled} = 1$$

| Status Category Flag | Description | Row Count | Percentage of Panel | Price/MCap State |
| :--- | :--- | :---: | :---: | :--- |
| **`is_observed`** | Row was present in raw `dataset.csv` | **69,497** | **93.95%** | Real historical market observation |
| **`is_imputed`** | Reindexed calendar grid row filled within 3-day cap | **4,136** | **5.59%** | Prices & market cap filled; volume is `NaN` |
| **`is_gap_unfilled`** | Reindexed grid row in an interval $> 3$ calendar days | **338** | **0.46%** | Open, high, low, close, volume, market cap are ALL `NaN` |
| **Total Panel** | **Complete daily calendar grid (53 assets)** | **73,971** | **100.00%** | **11 Columns** |

---

## 6. Contiguous Segments Analysis (`data/processed/coin_segments.csv`)

Across the 53 retained cryptocurrencies, breaks between contiguous segments are defined as intervals where gaps exceed 3 calendar days (i.e. where `is_gap_unfilled == True`). There are **56 contiguous segments** in total:
- **51 Cryptocurrencies:** Exactly **1 contiguous segment** covering their entire active history. All 51 have $\ge 60$ observations (`warmup_ready_60d = True`).
- **Avalanche:** Exactly **2 contiguous segments**:
  - Segment 1: `2020-07-13` to `2020-07-17` | **5 rows** | `warmup_ready_60d = False` (Too short for 60-day warm-up)
  - Segment 2: `2020-09-22` to `2022-04-13` | **569 rows** | `warmup_ready_60d = True` (Main active trading history)
- **Maker:** Exactly **3 contiguous segments**:
  - Segment 1: `2017-01-29` to `2017-02-03` | **6 rows** | `warmup_ready_60d = False`
  - Segment 2: `2017-08-27` to `2017-09-12` | **17 rows** | `warmup_ready_60d = False`
  - Segment 3: `2017-11-20` to `2022-04-13` | **1,606 rows** | `warmup_ready_60d = True` (Main active trading history)

---

## 7. Split-by-Split NaN & Status Report

| Column / Flag | Train Set (`2013-05-05` to `2019-08-07`) | Validation Set (`2019-08-08` to `2020-12-09`) | Test Set (`2020-12-10` to `2022-04-13`) | Total Panel (`2013-05-05` to `2022-04-13`) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Rows** | **28,139 (38.0%)** | **20,473 (27.7%)** | **25,359 (34.3%)** | **73,971 (100.0%)** |
| **Unique Grid Dates** | **2,286 (70.0%)** | **490 (15.0%)** | **490 (15.0%)** | **3,266 (100.0%)** |
| `date` NaNs | 0 | 0 | 0 | 0 |
| `open` NaNs | 272 | 67 | 1 | 340 |
| `high` NaNs | 272 | 66 | 0 | 338 |
| `low` NaNs | 272 | 67 | 1 | 340 |
| `close` NaNs | 272 | 66 | **0 (100% Valid)** | 338 |
| `volume` NaNs | 284 | 413 | 3,777 | 4,474 |
| `market_cap` NaNs | 1,633 | 919 | 291 | 2,843 |
| `is_observed` (True) | 27,855 (99.0%) | 20,060 (98.0%) | 21,582 (85.1%) | 69,497 (93.95%) |
| `is_imputed` (True) | 12 (0.04%) | 347 (1.70%) | 3,777 (14.9%) | 4,136 (5.59%) |
| **`is_gap_unfilled` (True)** | **272 (0.97%)** | **66 (0.32%)** | **0 (0.00%)** | **338 (0.46%)** |

*Note on Imputation:* In the out-of-time **Test split**, `is_imputed` is **3,777 rows (14.9%)**, while `is_gap_unfilled` is **0**. As detailed in Section 8 below, imputed rows are **never** used as return observations, and range estimators exclude them to prevent volatility underestimation.

---

## 8. Quantitative Imputation Isolation & Contamination Guardrails

To prevent synthetic lookahead bias and artificial volatility dampening, strict isolation boundaries are enforced:

### A. Clean Log Return Formulation (Zero Imputation Contamination)
Daily log returns are computed strictly between consecutive grid rows where both row $t$ and row $t-1$ have `is_observed == True` and $(date_t - date_{t-1}) == 1\text{ day}$:
$$r_t = \begin{cases} \ln(C_t / C_{t-1}) & \text{if } \text{is\_observed}_t \land \text{is\_observed}_{t-1} \land (date_t - date_{t-1} = 1\text{d}) \land C_t, C_{t-1} > 0 \\ \text{NaN} & \text{otherwise} \end{cases}$$

- **Never Touches Imputed or Unfilled Rows:** Any return where row $t$ or row $t-1$ is imputed or unfilled is strictly `NaN`.
- **First Observed Row After Gap/Imputation:** Evaluates to `NaN` because $t-1$ is not observed, preventing artificial multi-day price changes from entering as single-day returns.
- **Genesis Rows:** Row 0 for each asset evaluates to `NaN`.

#### Return Status Breakdown per Split
| Metric / Reason | Train Split | Validation Split | Test Split | Total Panel |
| :--- | :---: | :---: | :---: | :---: |
| **Total Rows** | 28,139 | 20,473 | 25,359 | 73,971 |
| **Valid Log Returns** | **27,813 (98.84%)** | **19,703 (96.24%)** | **18,119 (71.45%)** | **65,635 (88.73%)** |
| **Total NaN Returns** | **326 (1.16%)** | **770 (3.76%)** | **7,240 (28.55%)** | **8,336 (11.27%)** |
| - *Current Row Imputed* | 12 | 347 | 3,777 | 4,136 |
| - *Observed Touching Imputed ($t-1$)* | 3 | 344 | 3,459 | 3,806 |
| - *Current Row Unfilled Gap* | 272 | 66 | 0 | 338 |
| - *Genesis Row (Asset Inception)* | 37 | 12 | 4 | 53 |
| - *Observed Touching Unfilled ($t-1$)* | 2 | 1 | 0 | 3 |

---

### B. Range Estimator Guardrails (Parkinson, Garman-Klass, ATR)
Forward-filled rows have zero price variation ($\text{high} = \text{low} = \text{open} = \text{close}$), which yields $\ln(H/L) = 0$. If ingested by range-based volatility estimators, this would artificially compress volatility estimates toward zero.
- **Rule:** Range estimators (Parkinson, Garman-Klass, ATR) treat `open`, `high`, and `low` as **`NaN` on all `is_imputed == True` rows**.
- Forward-filled rows are strictly excluded from intra-day range windows.

---

### C. Forward Target Coverage ($y_t$)
The predictive target is 7-day forward annualized realized volatility:
$$y_t = \sqrt{\frac{1}{6} \sum_{i=1}^7 (r_{t+i} - \bar{r})^2} \times \sqrt{365}$$
- **Strict Rule:** $y_t$ is computed **only when all 7 forward daily returns ($r_{t+1} \dots r_{t+7}$) are valid**.
- If any forward return touches an imputed or unfilled day, or if $t$ falls within 7 days of the asset series end, $y_t$ is strictly `NaN` (dropped from training and evaluation).

#### Target Coverage Summary per Split
| Split | Total Rows | Valid Targets ($y_t \ne \text{NaN}$) | Dropped Targets ($y_t = \text{NaN}$) | Dropped Targets Falling on Imputed Rows |
| :--- | :---: | :---: | :---: | :---: |
| **Train Set** | 28,139 | **27,834 (98.92%)** | 305 (1.08%) | 12 |
| **Validation Set** | 20,473 | **17,650 (86.21%)** | 2,823 (13.79%) | 347 |
| **Test Set** | 25,359 | **7,141 (28.16%)** | 18,218 (71.84%) | 3,777 |
| **Total Panel** | 73,971 | **52,625 (71.14%)** | 21,346 (28.86%) | 4,136 |

*Usable Test Window & Estimated Effective Sample Size:*
- **Actual Usable Window & Month Fragmentation:** The test partition calendar dates span `2020-12-10` to `2022-04-13` (490 days). However, because upstream daily dropouts intensify in late 2021 and early 2022, **the test set does not cover 2021 through early 2022 as a full continuous period**. Rather than "12 usable months", valid dates are fragmented across brief runs:
  - **December 2020:** 13 valid dates (1 run)
  - **January 2021:** 11 valid dates (2 runs)
  - **February 2021:** 24 valid dates (1 run)
  - **March 2021:** 13 valid dates (2 runs)
  - **April 2021:** 29 valid dates (1 run)
  - **May 2021:** 4 valid dates (1 run) — *Crash window excluded*
  - **June 2021:** 23 valid dates (1 run)
  - **July 2021:** 4 valid dates (2 runs)
  - **August 2021:** 13 valid dates (1 run)
  - **September 2021:** **0 valid dates (0 runs)**
  - **October 2021:** 2 valid dates (1 run)
  - **November 2021:** 4 valid dates (1 run)
  - **December 2021:** 1 valid date (1 run)
  - **January to April 2022:** **0 valid dates (0 runs)**
  *Under strict 7-return target rules, most usable months are isolated fragments. The usable test window terminates on **December 2, 2021** (spanning 141 distinct dates).*
- **Root Cause of 2022 Target Drought:** Upstream scraping dropouts occur panel-wide roughly every 4 to 5 days from late 2021 onward (7 dropouts in Oct 2021, 9 in Dec 2021, 8 in Jan 2022, 6 in Feb 2022, 9 in Mar 2022, 6 in Apr 2022). Because every dropout breaks any 7-consecutive-day forward window that touches it, no 7-day contiguous observation window survives in 2022.
- **Historic May 2021 Crash Window Exclusion:** Between `2021-05-18` and `2021-06-07` (spanning the historic May 19, 2021 crypto crash where Bitcoin fell from $43k to $30k), **zero valid targets exist** under strict rules. Three single-day panel dropouts spaced 6 and 7 days apart (`2021-05-25`, `2021-05-31`, `2021-06-07`) block all forward windows $[t+1, t+7]$. Valid targets in the May 18 to June 8 window total only 52 targets (all concentrated strictly on June 8).
- **Estimated Effective Sample Size (Sensitivity Range):** Grouping the 141 valid dates into their 11 actual contiguous runs yields **14 non-overlapping 7-day blocks** ($\sum \lfloor L_i / 7 \rfloor = 14$). Applying the **design-effect adjustment (equicorrelation approximation)** $N_{\text{eff}} = \frac{\bar{N}}{1 + (\bar{N}-1)\bar{\rho}}$ with $\bar{N} = 50.65$ and cross-asset return correlation sensitivity $\bar{\rho} \in [0.38, 0.41]$ ($N_{\text{eff}} \in [2.37, 2.55]$ independent assets), the **estimated effective sample size is approximately 33 to 36 independent observations** ($\text{Estimated ESS} = 14 \times [2.37, 2.55] \approx 33.2 \text{ to } 35.7$). This provides an empirical estimate of the actual statistical degrees of freedom.

---

### D. Volume and Turnover Treatment
- **Volume:** Forward-filling volume is strictly prohibited. `volume` is `NaN` on all 4,136 imputed rows and 338 unfilled rows (4,474 total NaNs).
- **Turnover:** Defined as $\text{turnover}_t = \frac{\text{volume}_t}{\text{market\_cap}_t + 10^{-8}}$.
  - If either `volume` or `market_cap` is `NaN`, `turnover` is strictly set to `NaN` (never filled).
  - Test set turnover has 3,777 NaNs matching imputed dates + 291 NaNs from early zero-market-cap periods (Casper, Shiba Inu, Toncoin).

---

## 9. Split Boundary Purging (Label Leakage Elimination)

In chronological time-series cross-validation where targets are forward-looking ($y_t = \sigma_{t+1 \dots t+7}$), rows near partition boundaries suffer from **label leakage**:
- The last 7 days of the training set (`2019-08-01` to `2019-08-07`) have forward windows $[t+1, t+7]$ extending into validation dates (`2019-08-08` onwards).
- The last 7 days of the validation set (`2020-12-03` to `2020-12-09`) have forward windows extending into test dates (`2020-12-10` onwards).

### Purge Mechanism & Accounting
To ensure zero future return leakage, a **7-calendar-day purge** is enforced:
1. Training rows where $date + 7\text{ days} \ge \min(ValDates)$ are dropped.
2. Validation rows where $date + 7\text{ days} \ge \min(TestDates)$ are dropped.

| Partition | Pre-Purge Rows | Purged Rows (Leakage Prevention) | Post-Purge Rows | Pre-Purge Valid Targets | Post-Purge Valid Targets |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train Set** | 28,139 | **259 (0.92%)** | **27,880** | 27,834 | **27,575** |
| **Validation Set** | 20,473 | **343 (1.68%)** | **20,130** | 17,650 | **17,307** |
| **Test Set** | 25,359 | **0 (0.00%)** | **25,359** | 7,141 | **7,141** |
| **Total Panel** | 73,971 | **602 (0.81%)** | **73,369** | 52,625 | **52,023** |

---

## 10. Data Quality & Imputation Rate Over Time (2013–2022)

To understand panel quality degradation leading up to the April 2022 cutoff, imputation rates were computed across annual and monthly intervals:

### Annual Data Quality Overview
| Year | Total Panel Rows | Observed Rows | Imputed Rows | Unfilled Rows | Imputed Rate (%) | Observed Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2013** | 649 | 649 | 0 | 0 | **0.00%** | 100.00% |
| **2014** | 1,834 | 1,833 | 1 | 0 | **0.05%** | 99.95% |
| **2015** | 2,647 | 2,642 | 5 | 0 | **0.19%** | 99.81% |
| **2016** | 3,089 | 3,089 | 0 | 0 | **0.00%** | 100.00% |
| **2017** | 4,772 | 4,494 | 6 | 272 | **0.13%** | 94.17% |
| **2018** | 8,495 | 8,495 | 0 | 0 | **0.00%** | 100.00% |
| **2019** | 12,304 | 12,265 | 39 | 0 | **0.32%** | 99.68% |
| **2020** | 15,900 | 15,477 | 357 | 66 | **2.25%** | 97.34% |
| **2021** | 18,822 | 16,631 | 2,191 | 0 | **11.64%** | 88.36% |
| **2022 (Q1)** | 5,459 | 3,922 | 1,537 | 0 | **28.16%** | 71.84% |

### Monthly Imputation Rate in the Out-of-Time Test Horizon (`2020-12` to `2022-04`)
| Year-Month | Total Rows | Observed Rows | Imputed Rows | Imputation Rate (%) | Nature of Dropouts |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **2020-12** | 1,078 | 1,029 | 49 | **4.55%** | 1 panel-wide dropout date (49 coins) |
| **2021-01** | 1,524 | 1,376 | 148 | **9.71%** | 3 panel-wide dropout dates (49, 49, 50 coins) |
| **2021-02** | 1,400 | 1,400 | 0 | **0.00%** | 0 dropouts (100% complete) |
| **2021-03** | 1,550 | 1,400 | 150 | **9.68%** | 3 panel-wide dropout dates (3 $\times$ 50 coins) |
| **2021-04** | 1,500 | 1,500 | 0 | **0.00%** | 0 dropouts (100% complete) |
| **2021-05** | 1,592 | 1,386 | 206 | **12.94%** | 4 panel-wide dropout dates (50, 52, 52, 52 coins) |
| **2021-06** | 1,560 | 1,508 | 52 | **3.33%** | 1 panel-wide dropout date (52 coins) |
| **2021-07** | 1,612 | 1,404 | 208 | **12.90%** | 4 panel-wide dropout dates (4 $\times$ 52 coins) |
| **2021-08** | 1,618 | 1,410 | 208 | **12.86%** | 4 panel-wide dropout dates (4 $\times$ 52 coins) |
| **2021-09** | 1,590 | 1,378 | 212 | **13.33%** | 4 panel-wide dropout dates (4 $\times$ 53 coins) |
| **2021-10** | 1,643 | 1,272 | 371 | **22.58%** | 7 panel-wide dropout dates (7 $\times$ 53 coins) |
| **2021-11** | 1,590 | 1,431 | 159 | **10.00%** | 3 panel-wide dropout dates (3 $\times$ 53 coins) |
| **2021-12** | 1,643 | 1,166 | 477 | **29.03%** | 9 panel-wide dropout dates (9 $\times$ 53 coins) |
| **2022-01** | 1,643 | 1,219 | 424 | **25.81%** | 8 panel-wide dropout dates (8 $\times$ 53 coins) |
| **2022-02** | 1,484 | 1,166 | 318 | **21.43%** | 6 panel-wide dropout dates (6 $\times$ 53 coins) |
| **2022-03** | 1,643 | 1,166 | 477 | **29.03%** | 9 panel-wide dropout dates (9 $\times$ 53 coins) |
| **2022-04** | 689 | 371 | 318 | **46.15%** | 6 panel-wide dropout dates (6 $\times$ 53 coins) |

*Key Finding on Dropout Structure:* Exactly **72 calendar dates** in the test set account for all 3,777 imputed rows (**100.0% panel-wide dropouts**). There are **0 single-coin gaps** in the test partition.

---

## 11. Selection Bias & Target Dropping Analysis

To measure whether the strict rule requiring 7 consecutive valid returns induces selection bias toward tranquil market regimes, realized volatility (RV) was evaluated from observed returns across all test set rows:

### Realized Volatility Comparison: Kept vs. Dropped Targets
| Metric | Backward 7-Day Realized Volatility | Forward 7-Day Realized Volatility |
| :--- | :---: | :---: |
| **Overall Test Median** | 0.9354 | 0.9390 |
| **Overall Test 90th Percentile (Top Decile)** | 2.0746 | 2.0794 |
| **Kept Targets Median** | **1.0995** | **1.1319** |
| **Kept Targets 90th Percentile** | **2.1619** | **2.3936** |
| **Dropped Targets Median** | **0.8787** | **0.8748** |
| **Dropped Targets 90th Percentile** | **2.0228** | **1.9368** |
| **Total Rows in Top Decile ($\ge P_{90}$)** | 2,499 | 2,467 |
| **Dropped Rows in Top Decile** | 1,668 (**66.75%**) | 1,447 (**58.65%**) |
| **Baseline Overall Dropped Share** | **71.84%** | **71.84%** |

*Numerical Summary:* The share of dropped targets in the top decile of realized volatility is **58.65%** (forward) and **66.75%** (backward), compared to an overall baseline dropped share of **71.84%**. Kept targets exhibit higher median realized volatility (1.1319 vs 0.8748 forward; 1.0995 vs 0.8787 backward) and higher 90th percentile volatility (2.3936 vs 1.9368 forward; 2.1619 vs 2.0228 backward) than dropped targets.

### Block Bootstrap Uncertainty on Selection Bias Sign (1,000 Replications)
To evaluate whether the over-representation of kept targets in the top decile is statistically significant given the temporal clustering of valid dates into 11 contiguous runs, a **block bootstrap resampling date runs** was conducted:
- **Backward 7-Day Realized Volatility:**
  - $\Delta_{\text{kept}}$ (Top Decile Kept Share minus Baseline): **Median = $+3.77\%$**, **95% CI = $[-19.02\%, +17.95\%]$**.
  - $\Delta_{\text{dropped}}$ (Top Decile Dropped Share minus Baseline): **Median = $-3.77\%$**, **95% CI = $[-17.95\%, +19.02\%]$**.
- **Forward 7-Day Realized Volatility:**
  - $\Delta_{\text{kept}}$ (Top Decile Kept Share minus Baseline): **Median = $+11.99\%$**, **95% CI = $[-5.08\%, +22.89\%]$**.
  - $\Delta_{\text{dropped}}$ (Top Decile Dropped Share minus Baseline): **Median = $-11.99\%$**, **95% CI = $[-22.89\%, +5.08\%]$**.

*Statistical Finding:* In both formulations, the 95% block-bootstrap interval crosses zero. While point estimates show kept targets over-represented in high-volatility deciles, the sign of the selection-bias difference is not statistically distinguishable from zero at the 95% level due to cluster-sample variance.

---

## 12. Gap-Spanning Sensitivity Target ($y_{\text{sens}}$, G3)

To isolate the impact of strict single-day calendar continuity versus true economic volatility, a sensitivity target was formulated:
$$r_{\text{gap}} = \frac{\ln(C_{t+k} / C_t)}{\sqrt{k}} \quad \text{for observed } C_t, C_{t+k} \text{ where } k \le 2 \text{ calendar days}$$
Where $y_{\text{sens}}$ computes 7-observation rolling standard deviation across observed returns scaled by $\sqrt{365}$.

### Headline vs. Sensitivity Comparison
- **Difference on the Same Rows:** On all 52,625 panel rows where the strict target is valid, $y_{\text{sens}}$ and $y_{\text{strict}}$ are **numerically identical** (mean absolute difference = $4.88 \times 10^{-15}$, max difference = $2.78 \times 10^{-13}$).
- **Recovery in the May 18 to June 8 Crash Window:** Whereas the strict target retains only 52 targets (all on June 8), the sensitivity target recovers **988 valid targets** (936 additional targets) across the May 19, 2021 market crash.
- **Overall Test Set Coverage:** Sensitivity target yields **19,568 valid targets** in the test split (recovering observations through March 2022) compared to **7,141 strict targets**.

*(Note: Per quantitative rules, $y_{\text{sens}}$ is computed strictly as a separate diagnostic column and is never used for headline model training or evaluation).*
