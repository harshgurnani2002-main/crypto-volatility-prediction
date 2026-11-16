# Pre-Registration Plan: Cryptocurrency Data Expansion & Cross-Source Validation

**Protocol Document ID:** `PRE-REG-2026-EXP01`  
**Date of Pre-Registration:** 2026-11-16  
**Status:** COMMITTED (PRIOR TO DATA ACQUISITION)  
**Author:** Quantitative ML Engineering Team  
**Project:** Cryptocurrency Volatility Prediction (PW Skills Institutional Track)  

---

## 1. Executive Rationale & Motivation

During the cadence audit, panel inspection, and crash-window investigation of `data/raw/dataset.csv` (Steps 0 through G), significant structural sampling deficiencies were discovered in the evaluation partition:
1. **80 Total Missing Calendar Dates:** Across the daily regime (`2013-05-05` to `2022-04-13`), 80 calendar dates have 0 raw observations across all active coins under UTC parsing.
2. **72 Panel-Wide Dropouts in the Test Split:** Out of the 80 missing dates, 72 occur in the test partition (`2020-12-10` to `2022-04-13`). In every single one of these 72 instances, 100% of the active panel dropped out simultaneously.
3. **Severe Forward-Horizon Truncation:** Because the strict 7-day volatility target $y_t = \sigma_{t+1 \dots t+7} \times \sqrt{365}$ requires 7 consecutive valid daily returns, panel dropouts spaced every 4–5 days throughout early 2022 destroy all target continuity. The usable test window terminates abruptly on **December 2, 2021**, leaving 0 usable evaluation months in 2022.
4. **Crash-Window Blindness:** Single-day dropouts on May 25, May 31, and June 7, 2021 completely invalidate the May 18 to June 7 crash window, dropping the market-wide May 19, 2021 liquidation event from strict evaluation.

To resolve these observational dropouts without violating financial data integrity (i.e., without unprincipled synthetic filling or relaxing the institutional 7-day target contract), we pre-register the acquisition and validation of a high-fidelity external daily data source.

---

## 2. Pre-Registered Target Universe

The external data source must provide daily coverage matching the 53 retained cryptocurrencies established by the $\ge 60$ observation modeling threshold (dropping Aptos, ApeCoin, and Chain):

1. **Aave** (`AAVE`)
2. **Algorand** (`ALGO`)
3. **Avalanche** (`AVAX`)
4. **BNB** (`BNB`)
5. **Basic Attention Token** (`BAT`)
6. **Binance USD** (`BUSD`)
7. **Bitcoin** (`BTC`)
8. **Bitcoin Cash** (`BCH`)
9. **Cardano** (`ADA`)
10. **Casper** (`CSPR`)
11. **Chainlink** (`LINK`)
12. **Chiliz** (`CHZ`)
13. **Cosmos** (`ATOM`)
14. **Cronos** (`CRO`)
15. **Dai** (`DAI`)
16. **Decentraland** (`MANA`)
17. **Dogecoin** (`DOGE`)
18. **EOS** (`EOS`)
19. **Elrond** (`EGLD`)
20. **Ethereum** (`ETH`)
21. **Ethereum Classic** (`ETC`)
22. **FTX Token** (`FTT`)
23. **Filecoin** (`FIL`)
24. **Flow** (`FLOW`)
25. **Hedera** (`HBAR`)
26. **Huobi Token** (`HT`)
27. **Internet Computer** (`ICP`)
28. **Litecoin** (`LTC`)
29. **Maker** (`MKR`)
30. **Monero** (`XMR`)
31. **NEAR Protocol** (`NEAR`)
32. **OKB** (`OKB`)
33. **Polkadot** (`DOT`)
34. **Polygon** (`MATIC`)
35. **Quant** (`QNT`)
36. **Ravencoin** (`RVN`)
37. **Shiba Inu** (`SHIB`)
38. **Solana** (`SOL`)
39. **Stellar** (`XLM`)
40. **THORChain** (`RUNE`)
41. **TRON** (`TRX`)
42. **Terra Classic** (`LUNC` / `LUNA`)
43. **Tether** (`USDT`)
44. **Tezos** (`XTZ`)
45. **The Sandbox** (`SAND`)
46. **Theta Network** (`THETA`)
47. **Toncoin** (`TON`)
48. **UNUS SED LEO** (`LEO`)
49. **USD Coin** (`USDC`)
50. **Uniswap** (`UNI`)
51. **VeChain** (`VET`)
52. **Wrapped Bitcoin** (`WBTC`)
53. **XRP** (`XRP`)

---

## 3. Required Time Period & Frequency

- **Cadence:** True daily observations, stamped uniformly at 00:00:00 UTC or 23:59:59 UTC daily close.
- **Required Minimum Range:** `2020-10-01` to `2022-10-23`.
  - Overlap Period with `dataset.csv`: `2020-10-01` to `2022-04-13` (spanning the full test split from `2020-12-10` to `2022-04-13`).
  - Extended Post-Regime Period: `2022-04-14` to `2022-10-23` (matching the full raw dataset extent to assess post-cutoff continuity).

---

## 4. Required Canonical Schema & Fields

Every observation in the acquired dataset must provide:
1. `crypto_name`: Standardized identifier matching `config.py`.
2. `date`: Calendar date in ISO-8601 (`YYYY-MM-DD`).
3. `open`: Session opening price (USD).
4. `high`: Session high price (USD).
5. `low`: Session low price (USD).
6. `close`: Session closing price (USD).
7. `volume`: 24-hour trading volume in USD or base units.
8. `market_cap`: Circulating market capitalization in USD.

---

## 5. Quantitative Validation Thresholds

Before any external data can be utilized in downstream modeling or promoted to primary status, it must undergo strict cross-source reconciliation against the baseline `dataset.csv` over all overlapping `(crypto_name, date)` records:

$$\text{APD}_{i,t} = \frac{|P_{i,t}^{\text{external}} - P_{i,t}^{\text{dataset.csv}}|}{P_{i,t}^{\text{dataset.csv}}} \times 100\%$$

### Pre-Registered Acceptance Criteria:
1. **Median Absolute Percent Difference:**
   $$\text{Median}(\text{APD}_{\text{close}}) < 1.0\%$$
   The median deviation between closing prices across all overlapping coin-days must strictly remain below 1.0%.
2. **Tail Discrepancy Bound:**
   $$\mathbb{P}(\text{APD}_{\text{close}} > 5.0\%) \le 2.0\%$$
   No more than 2.0% of overlapping coin-days may diverge by more than 5.0%.
3. **Price Monotonicity & Plausibility:**
   For all observations, the standard arbitrage-free no-arbitrage bounds must hold:
   $$\text{low} \le \min(\text{open}, \text{close}) \le \max(\text{open}, \text{close}) \le \text{high}$$
   All prices and market caps must be strictly positive ($> 0$).

---

## 6. Pre-Registered Decision Rule

Following data extraction and reconciliation:

1. **Promotion to Primary Pipeline (`v2`):**
   If and only if:
   - The validation criteria in Section 5 are **PASSED**, AND
   - The acquired external dataset eliminates panel-wide dropouts in the test period (`2020-12-10` to `2022-04-13`), recovering full test target continuity,
   **THEN:**
   - The external data will be processed via the canonical pipeline into `data/processed/cleaned_crypto_data_v2.parquet`.
   - `cleaned_crypto_data_v2.parquet` will become the primary data source for subsequent modeling and out-of-sample evaluation.
   - `data/raw/dataset.csv` remains strictly untouched as `v1` baseline.

2. **Demotion to Sensitivity Benchmark Only:**
   If:
   - The validation criteria fail (e.g., median discrepancy $\ge 1.0\%$ or $> 2.0\%$ of rows differ by $> 5\%$), OR
   - The external dataset suffers from the same or equivalent panel-wide dropouts,
   **THEN:**
   - The external source will **NOT** replace `dataset.csv`.
   - It will be documented and evaluated strictly as a sensitivity/robustness check in `docs/Data_Expansion_Writeup.md`.

---

## 7. Integrity & Immutability Guarantees

- **No Overwriting:** `data/raw/dataset.csv` will never be modified, rewritten, or appended to.
- **Audit Provenance:** All external downloads will be saved in raw format to `data/raw/external/` alongside a cryptographic `MANIFEST.csv` recording SHA-256 hashes, byte sizes, HTTP headers, download timestamps, and source URLs.
- **Fixed Pipeline Rules:** No split dates, coin retention filters, 3-day fill limits, 7-day boundary purges, or 7-day forward return definitions will be modified to fit the external data.
