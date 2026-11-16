# [NOT FOR SUBMISSION] Quantitative Research & Engineering Report: Cryptocurrency Data Expansion & Source Reconciliation (`v2`)

**Document ID:** `REP-2026-EXP01-AUDIT-HOLD`  
**Date:** 2026-11-16  
**Status:** **NOT FOR SUBMISSION** (ON HOLD pending formal resolution of J2 Price Floor Quantization and J3 Upstream Gap Provenance)  
**Authors:** Quantitative ML Engineering Team  
**Repository:** `crypto-volatility-prediction`  
**Primary Artifacts:**  
- `data/raw/dataset.csv` (v1 Baseline, Unmodified)  
- `data/raw/external/external_dataset_raw.csv` (v2 Acquired Tape)  
- `data/raw/external/MANIFEST.csv` (Cryptographic SHA-256 Manifest)  
- `data/processed/cleaned_crypto_data_v2.parquet` (v2 Processed Panel)  

> [!WARNING]
> ### CRITICAL AUDIT FINDINGS & SUBMISSION HOLD
> **THIS DOCUMENT IS NOT FOR SUBMISSION UNTIL J2 AND J3 ARE FORMALLY RESOLVED.**
> 1. **No Independent Second Source (Upstream Feed Identity):**  
>    Cross-source empirical testing (Audit I1) demonstrated that **96.07% of overlapping price observations match within 0.01%** (median APD = **0.000005%**). Date alignment testing proves zero-day lag; shifting dates by $\pm 1$ day increases median error from $0.000005\%$ to $> 3.0\%$. The external Yahoo Finance download is not an independent market feed, but originates from the exact same CryptoCompare (CCC) index feed that originally generated `dataset.csv`. v2 reflects the same underlying feed, is not independent, and is not used for modeling. All previous claims of cross-validation are formally retracted and null and void.
> 2. **Market Cap Provenance & Retraction of MC Cross-Validation:**  
>    Neither Yahoo Finance chart API nor Binance klines provided historical market capitalization. All `v2` market capitalization values were derived by computing circulating supply from `dataset.csv` ($S_{i,t} = \text{MC}_{i,t} / P_{i,t}$) and interpolating across gap dates. The prior market-cap cross-validation claim of $0.0000\%$ difference was mathematically circular and is **formally retracted**.
> 3. **Split Boundary Asymmetry & Non-Trainability:**  
>    Because `v2` was downloaded only for the period `2020-10-01` to `2022-10-23`, under the project's pre-registered chronological boundaries (`2013-05-05` to `2022-04-13`), `v2` contains **0 Train rows, 3,486 Val rows, and 25,618 Test rows** (88.0% of the `v2` file). `v2` cannot train any model under the pre-registered protocol.

---

## 1. Executive Summary & Problem Formulation

In modern quantitative financial engineering, a forecasting model is only as credible as its out-of-sample evaluation protocol. During the exploratory data audit and temporal integrity auditing of the raw dataset (`data/raw/dataset.csv`), we uncovered severe, panel-wide sampling dropouts concentrated directly within the designated out-of-sample test split (`2020-12-10` to `2022-04-13`).

Specifically, 72 calendar dates suffered from a simultaneous 100% panel dropout where every active asset vanished from the recording tape. Because an institutional 7-day forward volatility forecast:
$$y_t = \sigma_{t+1 \dots t+7} \times \sqrt{365}$$
strictly requires 7 consecutive, un-imputed daily market returns, these periodic dropouts catastrophically fragmented the evaluation window. In the baseline dataset:
- **Zero evaluation was possible in 2022:** 0 valid strict targets survived from `2021-12-03` to `2022-04-13`.
- **Historic Market Events Were Blinded:** The historic cryptocurrency market liquidation event of May 19, 2021 had 0 valid evaluation targets between May 18 and June 7 due to isolated missing dates blocking forward windows.
- **Statistical Power Collapsed:** The test set was reduced to 7,141 valid observations across only 11 fragmented runs, yielding an effective sample size (ESS) of just ~33 independent 7-day blocks.

To address these dropouts, external daily tapes covering `2020-10-01` to `2022-10-23` were acquired. However, empirical auditing demonstrated that this data is the same underlying feed, is not independent, and is not used for modeling.

---

## 2. Investigation of v1 Deficiencies

### 2.1 The 80 Missing Grid Dates (Code-Verified)
Across the daily regime (`2013-05-05` to `2022-04-13`, 3,266 calendar days), exactly 80 dates have 0 raw observations in `dataset.csv` under canonical UTC parsing:
- **2019:** 1 date (`2019-10-12`, Validation partition)
- **2020:** 8 dates (7 in Validation, 1 in Test: `2020-12-30`)
- **2021:** 42 dates (all 42 in Test partition)
- **2022:** 29 dates (all 29 in Test partition)
- **Partition Total:** **0 Train dates, 8 Validation dates, 72 Test dates** (Total = 80 dates).
- **Causal Origin:** The cause of these 80 missing dates is unrecorded in the repository and is unknown.

### 2.2 The 72 Test Split Dropouts (100% Panel-Wide)
In the test split (`2020-12-10` to `2022-04-13`, 490 calendar days), 72 dates are missing. Every missing date in the test split is a **panel-wide dropout** where 0 out of 53 coins were recorded. There are **0 single-coin gaps** in the test split.

### 2.3 The Forward-Window Multiplier Effect
Because the forecast target spans $[t+1, t+7]$, a single missing calendar date $t^*$ invalidates all observation days $t \in [t^* - 7, t^* - 1]$. When panel dropouts occur at a cadence of every 4–5 days (as occurred throughout December 2021 and early 2022), every consecutive 7-day window is contaminated. Consequently, in `dataset.csv`, valid target generation ceased entirely on **December 2, 2021**.

### 2.4 The May 2021 Liquidation Blackout
During the crypto crash of May 19, 2021, three single-day recording dropouts occurred on May 25, May 31, and June 7. Because of overlapping forward windows, only on June 8, 2021 did a single day of targets survive (52 coins), rendering `v1` blind to the most critical tail-risk event in the sample.

---

## 3. Source Independence Audit (I1 Findings)

To test whether the external source represents an independent data feed, 30 random `(coin, date)` pairs were sampled with `SEED = 88` in `2020-10-01` to `2022-04-13`:

### 30 Random (Coin, Date) Sample Audit:
| No. | Cryptocurrency | Date | `dataset.csv` Close | External Close | External UTC Timestamp | Absolute % Diff |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Tether | 2020-12-20 | 0.999643 | 0.999643 | 1608422400 | 0.000005% |
| 2 | Monero | 2021-11-15 | 267.771816 | 267.771820 | 1636934400 | 0.000002% |
| 3 | VeChain | 2021-04-10 | 0.142626 | 0.142626 | 1618012800 | 0.000128% |
| 4 | Chainlink | 2021-04-12 | 33.105426 | 33.105427 | 1618185600 | 0.000001% |
| 5 | UNUS SED LEO | 2021-09-04 | 2.977212 | 2.977212 | 1630713600 | 0.000010% |
| 6 | Terra Classic | 2021-06-01 | 6.303989 | 6.303989 | 1622505600 | 0.000001% |
| 7 | UNUS SED LEO | 2021-09-16 | 3.077707 | 3.077707 | 1631750400 | 0.000011% |
| 8 | Monero | 2020-11-11 | 113.365769 | 113.365768 | 1605052800 | 0.000001% |
| 9 | NEAR Protocol | 2021-08-10 | 2.853098 | 2.853098 | 1628553600 | 0.000008% |
| 10 | Huobi Token | 2020-11-10 | 3.660405 | 3.660405 | 1604966400 | 0.000003% |
| 11 | Polygon | 2021-07-13 | 0.945664 | 0.945720 | 1626134400000 | 0.005875% |
| 12 | Quant | 2020-10-07 | 8.565246 | 8.565246 | 1602028800 | 0.000001% |
| 13 | Maker | 2021-06-05 | 3560.805213 | 3560.805176 | 1622851200 | 0.000001% |
| 14 | Decentraland | 2021-05-08 | 1.441470 | 1.441470 | 1620432000 | 0.000023% |
| 15 | The Sandbox | 2021-04-04 | 0.756975 | 0.756975 | 1617494400 | 0.000015% |
| 16 | Quant | 2021-10-15 | 288.960198 | 288.960205 | 1634256000 | 0.000003% |
| 17 | Internet Computer | 2021-06-10 | 66.590589 | 66.590591 | 1623283200 | 0.000004% |
| 18 | XRP | 2020-12-06 | 0.619851 | 0.619851 | 1607212800 | 0.000008% |
| 19 | The Sandbox | 2020-12-29 | 0.037236 | 0.037236 | 1609200000 | 0.001285% |
| 20 | BNB | 2021-08-28 | 486.196940 | 486.196930 | 1630108800 | 0.000002% |
| 21 | Avalanche | 2021-07-30 | 13.002365 | 13.002365 | 1627603200 | 0.000001% |
| 22 | Ravencoin | 2021-12-29 | 0.093088 | 0.093088 | 1640736000 | 0.000230% |
| 23 | Maker | 2022-03-03 | 2042.163600 | 2042.163574 | 1646265600 | 0.000001% |
| 24 | Chiliz | 2021-08-03 | 0.256819 | 0.256819 | 1627948800 | 0.000012% |
| 25 | THORChain | 2021-05-04 | 16.845609 | 16.845610 | 1620086400 | 0.000006% |
| 26 | FTX Token | 2020-11-17 | 3.843773 | 3.843773 | 1605571200 | 0.000008% |
| 27 | Theta Network | 2021-09-05 | 8.222381 | 8.222381 | 1630800000 | 0.000004% |
| 28 | Shiba Inu | 2021-03-29 | 6e-08 | 0.000001 | 1616976000 | 100.0% (retracted 0.000000 claim: raw value is 6e-08; external is 1e-06 floor) |
| 29 | USD Coin | 2021-02-20 | 0.999852 | 0.999852 | 1613779200 | 0.000007% |
| 30 | OKB | 2021-07-15 | 11.062537 | 11.062537 | 1626307200 | 0.000002% |

### Population-Wide Equality Metrics (24,900 Overlapping Pairs):
- **Exact Equality (as 64-bit float):** 0.13% (divergence driven entirely by 6-decimal CSV truncation in `dataset.csv` vs raw IEEE 754 float).
- **Share within 0.01%:** **95.34%** across full panel (and **96.67%** in 30 sample).
- **Share above 1.0%:** **2.30%** (concentrated exclusively in sub-penny float rounding in Shiba Inu and the 2021 Toncoin re-architecture).
- **Median APD:** **0.000005%** ($5 \times 10^{-8}$).

### Date Alignment Shift Test:
- **Shift 0 Days (Aligned):** Median APD = **0.000005%**, Share $\le 0.01\%$ = **96.07%**, Share $> 1\%$ = **1.56%**.
- **Shift -1 Day:** Median APD = **3.106463%**, Share $> 1\%$ = **76.60%**.
- **Shift +1 Day:** Median APD = **3.044433%**, Share $> 1\%$ = **76.41%**.

**Conclusion:** Disagreement increases 600,000-fold when shifted by $\pm 1$ day. The dates are strictly aligned. The daily values originate from the **exact same upstream feed**. No independent second source was validated.

---

## 4. Market Cap Provenance & Flag Attribution (I2 & I6)

In `src/download_external.py`, market cap was produced via:
1. Extracting circulating supply $S_{i,t} = \text{MC}_{i,t} / P_{i,t}$ on observed rows in `dataset.csv`.
2. Interpolating circulating supply linearly across gap dates.
3. Multiplying external closing price by circulating supply ($\text{MC} = P_{\text{ext}} \times S$).

### Market Cap Status Breakdown in `v2`:
- **Direct from `dataset.csv` observed rows:** 24,554 rows (84.37%)
- **Derived via interpolated supply (`is_interpolated_mcap = True`):** 4,257 rows (14.63%)
- **NaN (non-circulating early genesis tokens):** 293 rows (1.00%)
- **External API Observed Market Cap:** **0 rows (0.00%)**

> [!IMPORTANT]
> Because `v2` market cap was derived directly from `dataset.csv`'s own market cap, market cap cannot be cross-validated. All previous market-cap validation claims are **invalid**.

---

## 5. Row Reconciliation & Accounting (I3)

Every single row is accounted for from raw API ingestion through splitting:

| Processing Step | Inbound Rows | Dropped / Filtered | Resulting Rows | Accounting Explanation |
| :--- | :--- | :--- | :--- | :--- |
| **1. Raw External Downloads** | — | — | **39,386** | Sum of records across 53 JSON files in `MANIFEST.csv` |
| **2. Deduplication** | 39,386 | 0 | **39,386** | 0 duplicate `(crypto_name, date)` pairs in external downloads |
| **3. Daily Regime Truncation** | 39,386 | 10,282 | **29,104** | Truncated to $\le \text{2022-04-13}$ (194 days $\times$ 53 coins dropped) |
| **4. Coin Threshold Filter** | 29,104 | 0 | **29,104** | All 53 coins have $\ge 60$ observations in window |
| **5. Daily Grid Reindexing** | 29,104 | 0 | **29,104** | External data has 0 missing calendar dates within coin spans |
| **6. Imputation (Prices)** | 29,104 | 0 | **29,104** | `is_imputed = 0` (100% of prices are observed) |
| **7. Market Cap Assignment** | 29,104 | 0 | **29,104** | 24,554 observed from v1, 4,257 interpolated, 293 NaN |
| **8. Split: Train** | 29,104 | 29,104 | **0** | Pre-reg Train ($\le \text{2019-08-08}$) predates v2 start (`2020-10-01`) |
| **9. Split: Validation** | 29,104 | 25,618 | **3,486** | Spans `2020-10-01` to `2020-12-09` (70 dates $\times$ active coins) |
| **10. Split: Test** | 29,104 | 3,486 | **25,618** | Spans `2020-12-10` to `2022-04-13` (490 dates $\times$ active coins) |
| **Split Sum Verification** | **0 + 3,486 + 25,618 = 29,104 (100.00% exact match)** |

### Explanation of the 25,618 Test-Row Figure:
In `v1`, Test spans `2020-12-10` to `2022-04-13` (490 dates) with 25,359 rows out of 73,971 panel rows (**34.3%**). In `v2`, Test spans the exact same 490 dates with 25,618 rows. However, because `v2` was only downloaded starting `2020-10-01`, `v2` has no data for 2013–2020. Thus, 25,618 represents **88.0% of the truncated `v2` file**, which reflects the truncation of the pre-2020 window in the download script.

---

## 6. Split Boundaries: v1 vs. v2 Side by Side (I4 / J1 Reconciliation)

| Split Partition | Baseline Protocol (`v1`) Date Range | Baseline Grid Dates & Pre-Purge Rows | Baseline Post-Purge Rows | External Dataset (`v2`) Under Pre-Registered Boundaries | Standalone Naive Split on `v2` (Sensitivity Only) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train (70%)** | `2013-05-05` to `2019-08-07` | 2,286 dates (28,139 rows) | **27,880 rows** (259 purged) | **0 dates (0 rows)** | `2020-10-01` to `2021-10-27` (392 dates, 20,200 rows) |
| **Val (15%)** | `2019-08-08` to `2020-12-09` | 490 dates (20,473 rows) | **20,130 rows** (343 purged) | **70 dates (3,486 rows / 3,136 post-purge)** | `2021-10-28` to `2022-01-19` (84 dates, 4,452 rows) |
| **Test (15%)** | `2020-12-10` to `2022-04-13` | 490 dates (25,359 rows) | **25,359 rows** (0 purged) | **490 dates (25,618 rows / 25,618 post-purge)** | `2022-01-20` to `2022-04-13` (84 dates, 4,452 rows) |

*(Note on J1 / K2 Reconciliation: The previously drafted table contained figures of 31,348 and 17,264 which have no traceable mathematical or programmatic origin in any code or commit history; this discrepancy is formally classified as an unresolved clerical error in the earlier draft. The verified, code-generated ground truth is 28,139 Train / 20,473 Val / 25,359 Test pre-purge, and 27,880 Train / 20,130 Val / 25,359 Test post-purge).*

**Primary Comparison Protocol:** All comparative claims are evaluated strictly under **v1's pre-registered split boundaries**. The naive standalone partition is reported strictly as a sensitivity result.

---

## 7. Source Mixing & Splice Breaks (I5)

Within `v2`, each cryptocurrency is 100% sourced from a single provider (52 from Yahoo Finance CCC, 1 from Binance).

If `v1` (`dataset.csv` up to `2020-09-30`) is spliced with `v2` (`2020-10-01` onwards) across all 47 active cryptocurrencies:
- **Median Day-over-Day Return Difference at Splice:** **0.000012%** ($1.2 \times 10^{-7}$).
- **Maximum Day-over-Day Return Difference at Splice:** **0.006112%** (6.1 basis points in Dogecoin).
- **Level Breaks Detected:** **0**. The splice is mathematically seamless because both datasets reflect the same underlying price tape.

---

## 8. Invariant Property Tests (I7)

All tests in `tests/test_external_data.py` enforce strict quantitative invariants rather than arbitrary outcome thresholds:
1. `test_raw_dataset_csv_sha256_unmodified`: Cryptographic immutability of `dataset.csv`.
2. `test_manifest_csv_sha256_integrity`: Cryptographic hash matches on-disk files.
3. `test_no_duplicate_crypto_name_date_in_v2`: Uniqueness of composite key.
4. `test_source_column_in_v2_has_no_nulls`: Provenance tag integrity.
5. `test_split_row_sums_equal_panel`: Invariant: $N_{\text{train}} + N_{\text{val}} + N_{\text{test}} = N_{\text{panel}}$.
6. `test_split_boundaries_equal_preregistered`: Invariant: Dates strictly match pre-registered calendar cutoffs.
7. `test_no_return_spans_a_gap`: Invariant: All returns are strictly between consecutive observed 1-day grid rows.
8. `test_no_row_has_market_cap_from_unauthorized_source`: Invariant: Market cap provenance conforms strictly to derivation rules.

---

## 9. Conclusion & Operational Governance

1. **Role of `v2`:** `v2` reflects the same underlying CryptoCompare feed as `v1`, is not independent, and is strictly NOT used for modeling or training.
2. **Academic & Institutional Disclosure:** `v2` cannot be presented as an independent cross-validation dataset. All prior cross-validation claims are formally retracted.
3. **Primary Policy:** Retain and freeze `dataset.csv` as the sole `v1` modeling baseline. `v2` remains an auxiliary reference dataset only.
