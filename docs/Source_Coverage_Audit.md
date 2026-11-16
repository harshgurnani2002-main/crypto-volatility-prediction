# Source Coverage Audit: External Cryptocurrency Dataset (`v2`)

**Document ID:** `SCA-2026-EXP01`  
**Date:** 2026-11-16  
**Status:** CODE-VERIFIED  
**Author:** Quantitative ML Engineering Team  
**Dataset Path:** `data/raw/external/external_dataset_raw.csv`  
**Manifest Path:** `data/raw/external/MANIFEST.csv`  

---

## 1. Executive Summary

An exhaustive coverage audit was executed on the acquired external cryptocurrency dataset across the 53 retained assets in our universe.
- **Total Rows:** 39,386 daily observations.
- **Panel Span:** `2020-10-01` to `2022-10-24` (754 total calendar days).
- **In-Regime Test Span:** `2020-12-10` to `2022-04-13` (490 calendar days).
- **Missing Dates across All 53 Coins:** **0** (100% daily calendar continuity).
- **Panel-Wide Dropouts in Test Split:** **0** (compared to 72 panel dropouts in `dataset.csv`).
- **Duplicate Timestamps:** **0**.

---

## 2. Test Split Panel-Wide Dropouts: v1 vs. v2

The core motivation for data expansion was the elimination of the 72 panel-wide dropouts in the test partition that caused severe target truncation and complete blackout in 2022.

| Year-Month | Calendar Days in Test | `dataset.csv` (v1) Missing Dates | `external_dataset_raw.csv` (v2) Missing Dates | Dates Recovered |
| :--- | :--- | :--- | :--- | :--- |
| **2020-12** (from Dec 10) | 22 | 3 | **0** | +3 |
| **2021-01** | 31 | 3 | **0** | +3 |
| **2021-02** | 28 | 1 | **0** | +1 |
| **2021-03** | 31 | 2 | **0** | +2 |
| **2021-04** | 30 | 2 | **0** | +2 |
| **2021-05** | 31 | 4 | **0** | +4 |
| **2021-06** | 30 | 3 | **0** | +3 |
| **2021-07** | 31 | 4 | **0** | +4 |
| **2021-08** | 31 | 3 | **0** | +3 |
| **2021-09** | 30 | 3 | **0** | +3 |
| **2021-10** | 31 | 4 | **0** | +4 |
| **2021-11** | 30 | 5 | **0** | +5 |
| **2021-12** | 31 | 6 | **0** | +6 |
| **2022-01** | 31 | 7 | **0** | +7 |
| **2022-02** | 28 | 7 | **0** | +7 |
| **2022-03** | 31 | 7 | **0** | +7 |
| **2022-04** (to Apr 13) | 13 | 8 | **0** | +8 |
| **Total Test Period** | **490** | **72** | **0** | **+72 (100% Recovery)** |

---

## 3. Per-Coin Coverage & Integrity Audit

Every coin was audited from its first observed listing date in the panel through `2022-10-24`.

| Coin | Start Date | End Date | Total Rows | Expected Grid Days | Missing Days | Non-Positive Prices | Zero/Negative Market Cap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Aave** | 2020-10-02 | 2022-10-24 | 753 | 753 | 0 | 1 | 3 |
| **Algorand** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Avalanche** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **BNB** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Basic Attention Token** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Binance USD** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Bitcoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Bitcoin Cash** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Cardano** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Casper** | 2021-05-12 | 2022-10-24 | 531 | 531 | 0 | 0 | 19 |
| **Chainlink** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Chiliz** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Cosmos** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Cronos** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Dai** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Decentraland** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Dogecoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **EOS** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Elrond** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Ethereum** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Ethereum Classic** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **FTX Token** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Filecoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 14 |
| **Flow** | 2021-01-27 | 2022-10-24 | 636 | 636 | 0 | 0 | 0 |
| **Hedera** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Huobi Token** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Internet Computer** | 2021-05-10 | 2022-10-24 | 533 | 533 | 0 | 1 | 0 |
| **Litecoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Maker** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Monero** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **NEAR Protocol** | 2020-10-14 | 2022-10-24 | 741 | 741 | 0 | 0 | 1 |
| **OKB** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Polkadot** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Polygon** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Quant** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Ravencoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Shiba Inu** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 198 | 218 |
| **Solana** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Stellar** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **THORChain** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **TRON** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Terra Classic** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Tether** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Tezos** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **The Sandbox** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Theta Network** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Toncoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 100 |
| **UNUS SED LEO** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **USD Coin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Uniswap** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **VeChain** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **Wrapped Bitcoin** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |
| **XRP** | 2020-10-01 | 2022-10-24 | 754 | 754 | 0 | 0 | 0 |

---

## 4. Anomalies & Quality Notes

1. **Non-Positive Prices:**
   - 198 of the 200 non-positive price rows belong to **Shiba Inu** between October 2020 and April 2021, when the token traded below $10^{-9}$ USD and was recorded as 0.0 in early float representations.
   - 1 row in **Aave** (`2020-10-02`) and 1 row in **Internet Computer** (`2021-05-10`) correspond to pre-trading genesis listing hours.
   - Consistent with Pipeline Rule B2, all non-positive prices are automatically converted to NaN and handled under the 3-calendar-day fill cap.
2. **Zero Market Capitalization:**
   - Pre-market / uncirculated genesis tokens (e.g. Casper initial 19 days, Filecoin early 14 days, Shiba Inu early days) lacked circulating supply consensus.
   - Consistent with Pipeline Rule B2 and C2, zero market caps are treated as NaN before fill.
3. **Panel Continuity:**
   - Every single asset demonstrates uninterrupted calendar day continuity without a single missed date over its trading lifetime.
