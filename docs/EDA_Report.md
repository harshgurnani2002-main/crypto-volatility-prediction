# Exploratory Data Analysis (EDA) Report

This report presents exploratory data analysis generated directly from `data/processed/cleaned_crypto_data.parquet` (Phase 2), with every statistic tied to the machine-readable summary in `docs/figures/eda_summary.json`.

---

## 1. Trends in Asset Valuations (F4)
- **File Path**: `docs/figures/01_trends_normalized_close.png`
- **Question Answered**: How has aggregate market purchasing power evolved across the primary coin universe from 2013 to 2022 when normalized to each asset's inception, and how does universe expansion affect this trend?
- **Summary Metrics (`eda_summary.json`)**:
  - Primary coins tracked: **48 coins** (`trends.n_coins = 48`, `primary_panel_rows = 67,650`)
  - Date span: **2013-05-05** to **2022-04-13**
  - Expanding panel peak normalized close: **54.5008** on **2018-01-07**
  - Expanding panel final normalized close: **16.8119** on **2022-04-13**
  - Fixed-set pioneer coins (observed on first and last date): **Bitcoin, Litecoin** (`trends.fixed_set_coins`)
  - Raw first/last closes and individual growth multiples (H1):
    - **Bitcoin**: First close = **$115.91** (2013-05-05), Last close = **$41,166.73** (2022-04-13) $\rightarrow$ **355.16×** (355.2×)
    - **Litecoin**: First close = **$3.59** (2013-05-05), Last close = **$110.48** (2022-04-13) $\rightarrow$ **30.77×** (30.8×)
    - **Two-Coin Geometric Mean**: **104.5342×** (~**104.5×** two-coin statistic on 2022-04-13)
  - Contributing coin count range: **2 coins** in May 2013 expanding to **48 coins** by April 2022 (shown on secondary y-axis)
- **Interpretation**: The expanding panel median settled near 16.8× initial levels by April 2022, while the surviving pioneer assets achieved 355.2× (Bitcoin) and 30.8× (Litecoin), yielding a two-coin geometric mean of 104.5×, demonstrating how new listings continuously dilute the median multiple of the expanding panel.
- **What the Figure Does Not Show**: It does not show volume-weighted or market-cap-weighted market dynamics, as every active coin receives equal weight in the median calculation.

---

## 2. Return Fat-Tails & Kurtosis Audit (F1, G2, G3, G4)
- **File Path**: `docs/figures/02_distribution_log_return.png`
- **Question Answered**: Are daily cryptocurrency log returns normally distributed, and how much do extreme tail outliers or price quantization distort kurtosis?
- **Summary Metrics Across Three Samples (G4)**:
  - Sample size: **60,084 observed daily log returns** (`distribution.n_observations`)
  - Mean daily return: **0.002163** (0.22% daily drift) | Standard deviation: **0.075511** (7.55% daily)
  - **Sample 1 (Raw Primary)**: Excess kurtosis = **254.62** | Pearson kurtosis = **257.62** (N = 60,084)
  - **Sample 2 (Excluding Aave 2020-10-03 Redenomination)**: Excess kurtosis = **22.11** | Pearson kurtosis = **25.11** (N = 60,083, 91.3% reduction from 1 observation)
  - **Sample 3 (Excluding Top 10 Absolute Returns)**: Excess kurtosis = **12.62** | Pearson kurtosis = **15.62** (N = 60,074, 95.0% reduction)
  - **Sample Plotted in Figure 2**: Figure 2 plots **Sample 1 (Raw Primary, N = 60,084)** to preserve complete fidelity with the frozen dataset without selective filtering, while reporting all three sample kurtoses (254.62 raw, 22.11 ex-Aave, 12.62 ex-top10) directly in the title and caption.
  - **Quantization Reconciliation Note (G2)**:
    - Pipeline flag `is_quantized_price`: Flags 0 rows in the primary group (applies strictly to Shiba Inu micro-prices $\le 10^{-6}$ in `shib_sensitivity`).
    - Rule B string test ($\le 2$ significant digits): Flags 3 rows in primary (Aave 2020-10-02, BNB 2017-09-02, Internet Computer 2021-05-10). Excluding Rule B rows shifts primary excess kurtosis from 254.62 to 254.67 (+0.04), confirming that price quantization does not drive the fat-tail statistics.
  - Robust scale measures:
    - Interquartile Range (IQR): **0.057654** (5.77% daily return spread between 25th and 75th percentiles)
    - Median Absolute Deviation (MAD): **0.028833**
    - Normalized MAD Scale ($1.4826 \times \text{MAD}$): **0.042748** (compared to sample $\sigma = 0.075511$)

### Audit of Top 10 Largest Absolute Log Returns in Primary Group

| Rank | Coin | Date | Log Return | Previous Close | Current Close | Quantized? | Prev Row Imputed? | Next Row Imputed? | Unverified Market Context (No Causal Claim) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Aave | 2020-10-03 | **+4.6337** | 0.516571 | 53.151488 | False | False | False | LEND to AAVE 100:1 token migration / redenomination |
| **2** | Dogecoin | 2021-01-28 | **+1.5164** | 0.007482 | 0.034084 | False | False | False | Retail speculative surge (WallStreetBets momentum) |
| **3** | Ethereum Classic | 2016-07-26 | **+1.4443** | 0.602402 | 2.553480 | False | False | False | Early trading days following Ethereum DAO hard fork |
| **4** | Ethereum | 2015-08-08 | **-1.3029** | 2.772120 | 0.753325 | False | False | False | Genesis trading price discovery (day 2 of listing) |
| **5** | Dogecoin | 2013-12-19 | **+1.1677** | 0.000362 | 0.001162 | False | False | False | Early genesis liquidity discovery |
| **6** | XRP | 2017-04-02 | **+1.0274** | 0.021892 | 0.061159 | False | False | False | Broad altcoin breakout rally |
| **7** | EOS | 2017-07-02 | **+0.9903** | 1.006690 | 2.710050 | False | False | False | ICO launch price discovery rally |
| **8** | Decentraland | 2017-12-06 | **+0.9226** | 0.023365 | 0.058784 | False | False | False | Metaverse speculative rally |
| **9** | Cronos | 2019-03-12 | **+0.8692** | 0.022464 | 0.053575 | False | False | False | Mainnet token launch surge |
| **10** | Cardano | 2017-11-28 | **+0.8615** | 0.050593 | 0.119744 | False | False | False | Bull market speculative momentum |

- **Interpretation**: Over 91% of the raw excess kurtosis is driven by a single token migration artifact (Aave's 100:1 redenomination, dropping kurtosis from 254.62 to 22.11), and nearly 95% is accounted for by the top 10 market jumps (dropping to 12.62). The robust MAD-based daily scale is 4.27% compared to the sample standard deviation of 7.55%.
- **What the Figure Does Not Show**: It does not show time-varying clustering of these fat tails across successive market regimes.

---

## 3. Volatility Clustering in Bitcoin (F3)
- **File Path**: `docs/figures/03_volatility_clustering_btc.png`
- **Question Answered**: Does squared return autocorrelation confirm volatility clustering in Bitcoin, and how are the returns centered?
- **Summary Metrics (`eda_summary.json`)**:
  - Consecutive Bitcoin returns: **3,049 daily observations** (`volatility_clustering.consecutive_observations`)
  - De-meaning confirmation: **Yes** (squared returns are explicitly sample de-meaned prior to computing autocovariances: $\tilde{r}_t^2 = r_t^2 - \overline{r^2}$)
  - 95% Bartlett confidence bound: **±0.0355** ($1.96 / \sqrt{3049}$)
  - Lag 1 Autocorrelation (ACF): **0.1992** | Lag 1 Partial Autocorrelation (PACF): **0.1992**
  - Lag 5 Autocorrelation (ACF): **0.0846** | Lag 5 Partial Autocorrelation (PACF): **0.0564**
- **Interpretation**: De-meaned squared returns demonstrate persistent autocorrelation above Bartlett bounds across all 30 lags, verifying that volatility shocks cluster across multiple trading weeks.
- **What the Figure Does Not Show**: The standard Bartlett bounds assume i.i.d. Gaussian noise under the null; under heavy-tailed GARCH-type dependencies, the true confidence bands are wider than standard Bartlett thresholds.

---

## 4. Pairwise Asset Cross-Correlation & Extremes (F2)
- **File Path**: `docs/figures/04_correlation_heatmap.png`
- **Question Answered**: What are the extreme pairwise correlation relationships and the minimum pairwise sample overlap across the 48 primary cryptocurrencies?
- **Summary Metrics (`eda_summary.json`)**:
  - Total primary coins: **48 coins** | Unique pairs: **1,128 pairs**
  - Median pairwise correlation: **0.4683** | Mean pairwise correlation: **0.4404**
  - **Minimum Correlation Pair**: **Aave vs. UNUS SED LEO** ($r = 0.0135$, overlapping on 416 days)
  - **Maximum Correlation Pair**: **Bitcoin vs. Wrapped Bitcoin** ($r = 0.9424$, overlapping on 1,015 days)
  - **Pairwise Sample Overlap Measures (I3)**:
    - **Measure (a) Observed Close Overlap**: **179 days** for Aave vs. Toncoin (all 47 primary pairs involving Toncoin share this minimum close overlap of 179 days).
    - **Measure (b) Observed Return Overlap**: **132 days** for Aave vs. Toncoin ($r = 0.1879$; all 47 pairs with Toncoin share this minimum return overlap of 132 days, with correlations ranging from $r = 0.0513$ for The Sandbox to $r = 0.3328$ for Solana).
    - **Code-Verified 47-Day Difference Breakdown**: Exactly 1 day is Toncoin's listing genesis (`2021-08-26`, no prior close exists), and exactly 46 days have an immediately preceding imputed date where return is set to NaN under Pipeline Rule 4 ("no return computed touching imputed rows"). Total: $1 + 46 = 47$ days.
- **Interpretation**: Systemic market-wide beta dominates cryptocurrency returns (median $r = 0.4683$), with near-perfect coupling between synthetic twins (BTC and WBTC at 0.9424) and near-zero correlation only observed in exchange utility tokens like UNUS SED LEO.
- **What the Figure Does Not Show**: It does not show asymmetric downside correlation spikes during market liquidation cascades.

---

## 5. Panel Coverage & Dropout Grid (F6)
- **File Path**: `docs/figures/05_coverage_calendar_heatmap.png`
- **Question Answered**: What was the daily asset coverage across the test period (2020-10 to 2022-04), and how should the panel denominator be understood?
- **Summary Metrics (`eda_summary.json`)**:
  - Total study universe: **53 coins** (`coverage.n_coins_tracked`)
  - Date window: **2020-10-01** to **2022-04-13**
  - Test partition panel-wide dropouts: Exactly **72 calendar dates** marked with red 'X' (`coverage.test_dropout_dates_count = 72`)
  - **Denominator Clarification**: The 53-coin denominator represents the complete study panel and includes coins prior to their genesis listing dates; thus, pre-listing dates display fewer than 53 active assets even when data capture is 100% complete for listed assets.
- **Interpretation**: The 72 panel-wide dropouts in the test partition represent synchronized multi-day recording halts where 0 out of 53 assets were captured, causing complete blackout windows in test targets.
- **What the Figure Does Not Show**: It does not indicate whether missing values on non-dropout days stemmed from exchange holidays or upstream scraping bugs.

---

## 6. Liquidity vs. Volatility & Bootstrap Inference (F5)
- **File Path**: `docs/figures/06_liquidity_vs_volatility.png`
- **Question Answered**: What is the rank relationship between liquidity (turnover) and realized volatility when accounting for panel dependence?
- **Summary Metrics (`eda_summary.json`)**:
  - Observed rows evaluated: **53,578 observations** across **2,802 unique dates**
  - Spearman rank correlation ($\rho$): **0.1586**
  - **95% Date-Cluster Bootstrap Confidence Interval**: **[0.1397, 0.1769]** (1,000 cluster resamples by date, seed 88)
  - **Statistical Significance Notice**: The naive independent-sample p-value ($p \approx 10^{-298}$) is **invalid** because panel observations share contemporaneous cross-sectional shocks and serial dependence. The block-bootstrap interval confirms a strictly positive relationship ($\rho \in [0.1397, 0.1769]$) without relying on invalid i.i.d. assumptions.
- **Interpretation**: Elevated trading turnover exhibits a robust, strictly positive monotonic relationship with 14-day realized volatility ([0.1397, 0.1769]), confirming that volatile regimes are characterized by higher turnover velocity.
- **What the Figure Does Not Show**: It does not identify the causal direction between volume surges and price volatility.

---

## 7. Target Coverage & Evaluable Subset Representation
- **File Path**: `docs/figures/07_target_coverage_monthly.png`
- **Question Answered**: How does the headline evaluable test subset represent the complete population of valid test targets across calendar months?
- **Summary Metrics (`eda_summary.json`)**:
  - Total target-valid rows in test split: **6,436 rows** (`monthly_target_counts.total_all_target_valid`) across 12 months
  - Total evaluable subset rows: **3,045 rows** (`monthly_target_counts.total_evaluable`) across 6 months
  - Excluded months from evaluable subset: **May 2021** (0 of 188 evaluable) and **August 2021 through December 2021** (0 of 952 evaluable)
  - Monthly distribution matches `docs/Model_Results.md` Section 2:
    - 2020-12: 572 valid, 484 evaluable
    - 2021-01: 485 valid, 44 evaluable
    - 2021-02: 1,080 valid, 652 evaluable
    - 2021-03: 585 valid, 0 evaluable
    - 2021-04: 1,305 valid, 1,161 evaluable
    - 2021-05: 188 valid, 0 evaluable
    - 2021-06: 1,081 valid, 610 evaluable
    - 2021-07: 188 valid, 94 evaluable
    - 2021-08 to 2021-12: 952 valid, 0 evaluable
- **Interpretation**: While 6,436 test observations have valid forward returns, feature warmup requirements and dropout gaps restrict complete evaluability to 3,045 observations across only 6 calendar months, completely blinding headline evaluation during the May 2021 crash and post-July 2021.
- **What the Figure Does Not Show**: It does not show prediction accuracy or residual errors of specific machine learning models on those months.
