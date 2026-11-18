# Model Evaluation Results — Primary Coin Group Baseline

> [!IMPORTANT]
> **Evaluation Scope & Constraints**:
> - **Option A Protocol**: Headline evaluation is strictly performed on the **3,045 evaluable test rows** (where all 27 primary features and strict 7-day target are non-NaN).
> - **Coverage Boundary & Exclusions**: **Results apply strictly to 68 evaluable dates, 48 primary coins, and 6 calendar months** (December 2020 through July 2021). The headline evaluable test subset **excludes May 2021** and **excludes August 2021 to April 2022** (9 consecutive calendar months with zero evaluable rows). No rows in 2022 are evaluable.
> - **Provenance Baseline Commit**: `6f2f587e0775efa1910aeb429acc8516a04bea5d` (recorded in `data/processed/MANIFEST_features.csv`).

---

## 1. Population & Sample Counts (M1)

All models are trained and evaluated strictly on the **primary coin group** (48 assets; Shiba Inu and 4 stablecoins excluded from primary modeling).

| Split Partition | Initial Rows | 7-Day Purge Dropped | Post-Purge Rows | NaN Dropped Rows | Clean Modeled Rows |
|---|---|---|---|---|---|
| **Train** (`date ≤ 2019-08-07`) | 26,210 | 245 | 25,965 | 2,716 | **23,249** |
| **Validation** (`2019-08-08` to `2020-12-09`) | 18,531 | 308 | 18,223 | 5,909 | **12,314** |
| **Test** (Option A Evaluable) | 22,909 | 0 | 22,909 | 19,864 | **3,045** |

- **Training Purge**: 245 rows with `date >= 2019-08-01` were dropped because their 7-day target horizon reaches into the validation split (`min_val_date = 2019-08-08`).
- **Validation Purge**: 308 rows with `date >= 2020-12-03` were dropped because their 7-day target horizon reaches into the test split (`min_test_date = 2020-12-10`).
- **Feature Scaler**: `RobustScaler` fitted strictly on training features (`23,249` rows), serialized to `models/feature_scaler.joblib`. Never fit on validation or test.

---

## 2. Evaluable Subset Bias (Y1, Z1)

To evaluate differences between the complete test target population and the evaluable subset, we compare the **3,045 evaluable rows** against the **6,436 primary test rows with a valid strict target** across 141 dates:

### Volatility Distribution Comparison

| Population | Sample Rows | Unique Dates | Target Median | Target 90th Pct | `rv_7` Mean |
|---|---|---|---|---|---|
| **All Target-Valid Rows** | 6,436 | 141 | 1.1949 | 2.3864 | 1.3202 |
| **Evaluable Rows (Option A)** | 3,045 | 68 | 1.2721 | 2.2394 | 1.3451 |
| **Difference (Evaluable − Full)** | -3,391 | -73 | **+0.0772** (+6.5%) | **-0.1470** (-6.2%) | **+0.0248** (+1.9%) |

- **Direction of Differences:** Across the evaluable rows compared to all target-valid test rows, the **median and mean are higher**, while the **90th percentile is lower**:
  - Target median is higher by +0.0772 (+6.5%).
  - `rv_7` mean is higher by +0.0248 (+1.9%).
  - Target 90th percentile is lower by -0.1470 (-6.2%).
- **Hypothesis on Tail Compression:** The lower 90th percentile in the evaluable rows may reflect the absence of high-volatility crash periods (such as May 2021) from the evaluable set, but this remains an unverified hypothesis regarding upstream scraping patterns.

### Monthly Representation & Headline Population Status

| Calendar Month | All Target-Valid Rows | All Target-Valid Share | Evaluable Rows | Evaluable Share | Share Difference | In Headline Evaluable Population? |
|---|---|---|---|---|---|---|
| **2020-12** | 572 | 8.89% | 484 | 15.89% | +7.01% | **Yes** |
| **2021-01** | 485 | 7.54% | 44 | 1.44% | -6.09% | **Yes** |
| **2021-02** | 1,080 | 16.78% | 652 | 21.41% | +4.63% | **Yes** |
| **2021-03** | 585 | 9.09% | 0 | 0.00% | -9.09% | **No** |
| **2021-04** | 1,305 | 20.28% | 1,161 | 38.13% | +17.85% | **Yes** |
| **2021-05** | 188 | 2.92% | 0 | 0.00% | -2.92% | **No** |
| **2021-06** | 1,081 | 16.80% | 610 | 20.03% | +3.24% | **Yes** |
| **2021-07** | 188 | 2.92% | 94 | 3.09% | +0.17% | **Yes** |
| **2021-08** | 616 | 9.57% | 0 | 0.00% | -9.57% | **No** |
| **2021-10** | 96 | 1.49% | 0 | 0.00% | -1.49% | **No** |
| **2021-11** | 192 | 2.98% | 0 | 0.00% | -2.98% | **No** |
| **2021-12** | 48 | 0.75% | 0 | 0.00% | -0.75% | **No** |
| **Total** | **6,436** | **100.0%** | **3,045** | **100.0%** | — | — |

---

## 3. Run Count History & Definitions (X4, Y3, Z3, AA3)

The run counts reported in prior documents use different definitions and populations:

| Run Count | Population | Definition | Introduction Commit | Code Producing Count |
|---|---|---|---|---|
| **9 runs** | Option A Evaluable Test Rows (`evaluable_test_primary.csv`, 3,045 rows, 68 dates) | Maximal sequences of consecutive calendar dates ($d_{t+1} - d_t = 1\text{ d}$) where all 27 primary features and strict 7-day target are non-NaN simultaneously. | `73f47b7` (eval CSV) / `fda54d8` (models) | `(pd.Series(sorted(eval_df['date'].unique())).diff() != pd.Timedelta(days=1)).cumsum().nunique()` |
| **11 runs** | Raw Test Split with Valid Strict Target (`target.notna()`, 7,141 rows, 141 dates across 53 coins) | Maximal sequences of consecutive calendar dates where at least one coin had a valid strict 7-day forward return window, without requiring non-NaN features. | `0d87265` (Data Audit) | `(pd.Series(sorted(test_df[test_df['target'].notna()]['date'].unique())).diff() != pd.Timedelta(days=1)).cumsum().nunique()` |
| **22 runs** | Full 490-Calendar-Day Test Partition (`2020-12-10` to `2022-04-13`) | Alternating contiguous calendar blocks of valid strict target dates (11 runs) interleaved with invalid/dropout periods (11 runs). | `0d87265` / `be87018` | `s = pd.Series([d in valid_dates for d in test_dates]); (s != s.shift()).cumsum().nunique()` |
| **13 runs** | Non-Evaluable Target-Valid Test Rows (`all_target_valid[~is_eval]`, 3,391 rows, 91 dates across 48 coins) | Maximal sequences of consecutive calendar dates with at least one target-valid row containing missing feature values. | `422d0a9` (Generalization Check) | `(pd.Series(sorted(non_eval['date'].unique())).diff() != pd.Timedelta(days=1)).cumsum().nunique()` |

*These counts reflect distinct subsets and grouping criteria rather than discrepancies in a single metric.*

### Breakdown of the 9 Evaluable Test Runs

| Run ID | Start Date | End Date | Calendar Days | Evaluable Rows |
|---|---|---|---|---|
| **Run 1** | 2020-12-10 | 2020-12-11 | 2 | 88 |
| **Run 2** | 2020-12-14 | 2020-12-22 | 9 | 396 |
| **Run 3** | 2021-01-22 | 2021-01-22 | 1 | 44 |
| **Run 4** | 2021-02-08 | 2021-02-12 | 5 | 211 |
| **Run 5** | 2021-02-15 | 2021-02-24 | 10 | 441 |
| **Run 6** | 2021-04-02 | 2021-04-06 | 5 | 219 |
| **Run 7** | 2021-04-09 | 2021-04-29 | 21 | 942 |
| **Run 8** | 2021-06-16 | 2021-06-20 | 5 | 234 |
| **Run 9** | 2021-06-23 | 2021-07-02 | 10 | 470 |
| **Total** | **9 contiguous runs** | — | **68 days** | **3,045 rows** |

---

## 4. Model Specifications & Selection (M3, X3)

1. **Constant Baseline**:
   - Predicts fixed training median of target: $\hat{y} = \text{median}(y_{\text{train}}) = 0.905335$.
   - Zero parameter fitting; serves as naive uninformative baseline.
2. **Linear Regression on `rv_7` alone**:
   - Univariate OLS model: $\hat{y} = 0.429597 \cdot \text{rv\_7} + 0.609394$, fitted strictly on training rows.
3. **Persistence Baseline**:
   - Predicts forward 7-day volatility using backward 7-day realized volatility (`rv_7`).
   - Zero parameter fitting; causal backward anchor.
4. **Ridge Regression**:
   - L2 regularized linear model on RobustScaled features.
   - Selected $\alpha = 100.0$ on validation RMSE (`models/ridge_model.joblib`).
5. **HistGradientBoostingRegressor**:
   - Gradient boosted trees on unscaled features (`random_state=88`).
   - Selected hyperparameters on validation: `{'learning_rate': 0.03, 'max_iter': 100, 'max_leaf_nodes': 15, 'min_samples_leaf': 50}` (`models/hgb_model.joblib`).

---

## 5. Performance Metrics & Level Decomposition (M4, X3, X5, Y4, Z4)

### Validation Split (12,314 rows)

| Model | RMSE | MAE | Standard R² |
|---|---|---|---|
| **Constant Baseline** | 0.6564 | 0.4265 | -0.0051 |
| **LR(`rv_7`)** | 0.6233 | 0.4152 | 0.0937 |
| **Persistence Baseline** | 0.7651 | 0.4605 | -0.3656 |
| **Ridge Regression** ($\alpha=100$) | 0.5995 | 0.3751 | 0.1614 |
| **HistGradientBoostingRegressor** | **0.5880** | **0.3770** | **0.1934** |

### Test Split (Option A Evaluable: 3,045 rows)

| Model | RMSE | MAE | Standard R² | Test MSE | Test Variance Explained (X5) |
|---|---|---|---|---|---|
| **Constant Baseline** | 0.9250 | 0.6267 | -0.4447 | 0.8556 | explains 0.00% of test variance relative to the training constant |
| **Persistence Baseline** | 0.9879 | 0.7065 | -0.6478 | 0.9759 | explains -14.06% of test variance relative to the training constant |
| **LR(`rv_7`)** | 0.8159 | 0.5560 | -0.1238 | 0.6656 | explains 22.21% of test variance relative to the training constant |
| **Ridge Regression** | 0.7662 | **0.5067** | 0.0088 | 0.5871 | explains 31.39% of test variance relative to the training constant |
| **HistGradientBoostingRegressor** | **0.7566** | **0.5067** | **0.0335** | **0.5724** | explains 33.10% of test variance relative to the training constant |

> [!NOTE]
> **Identical Test MAE Resolution (X2)**:
> Although both Ridge and HistGradientBoosting round to MAE = 0.5067 at 4 decimal places, their predictions are not identical. Unrounded values are Ridge MAE = 0.50665205 and HGB MAE = 0.50666349. Across all 3,045 test rows, 100% of prediction pairs differ by $> 10^{-9}$ (Pearson correlation $r = 0.8069$, maximum absolute difference = 1.5537). The identical 4-decimal MAE is purely a rounding coincidence.

### Level & Bias Decomposition (Y4, Z4)

Decomposing Mean Squared Error into squared mean error and error variance ($\text{MSE} = \text{Bias}^2 + \text{Var}(e)$):

| Model | Raw RMSE | Mean Error (Bias) | Bias-Corrected RMSE | Error Variance | Total MSE Gap vs Constant | Gap Explained by Bias | Gap Explained by Variance |
|---|---|---|---|---|---|---|---|
| **Constant Baseline** | 0.9250 | -0.5132 | 0.7696 | 0.5923 | — | — | — |
| **Ridge Regression** | 0.7662 | -0.1985 | 0.7400 | 0.5477 | 0.2686 | **83.39%** (0.2240) | **16.61%** (0.0446) |
| **HistGradientBoosting** | 0.7566 | -0.1891 | 0.7326 | 0.5367 | 0.2832 | **80.36%** (0.2276) | **19.64%** (0.0556) |

- **Decomposition Finding:** The test-period mean error accounts for most of the MSE gap versus constant (80.4% to 83.4% of total MSE reduction), while variance reduction accounts for the remaining 16.6% to 19.6%.

---

## 6. Uncertainty & Block Bootstrap Analysis (M5, X6)

### 95% Confidence Intervals for Estimators

| Estimator | Metric | Point Estimate | Run-Based 95% CI (9 runs) | Month-Based 95% CI (6 months) |
|---|---|---|---|---|
| **Constant Baseline** | RMSE | 0.9250 | [0.7311, 1.0992] | [0.8137, 1.0825] |
| | MAE | 0.6267 | [0.4705, 0.8068] | [0.5410, 0.7367] |
| **LR(`rv_7`)** | RMSE | 0.8159 | [0.6831, 0.9616] | [0.7216, 0.9502] |
| | MAE | 0.5560 | [0.4722, 0.6926] | [0.4559, 0.6787] |
| **Persistence Baseline** | RMSE | 0.9879 | [0.8790, 1.1301] | [0.8254, 1.1708] |
| | MAE | 0.7065 | [0.6093, 0.8435] | [0.5574, 0.8951] |
| **Ridge Regression** | RMSE | 0.7662 | [0.6235, 0.9013] | [0.6856, 0.8935] |
| | MAE | 0.5067 | [0.4179, 0.6387] | [0.4404, 0.5840] |
| **HistGradientBoosting** | RMSE | 0.7566 | [0.6287, 0.8929] | [0.6838, 0.8741] |
| | MAE | 0.5067 | [0.4301, 0.6305] | [0.4382, 0.5955] |

### 95% Confidence Intervals for Model Differences

| Contrast | Metric | Point Estimate | Run-Based 95% CI | Month-Based 95% CI | Detection Verdict |
|---|---|---|---|---|---|
| **Ridge − Persistence** | $\Delta$ RMSE | -0.2217 | **[-0.3580, -0.1380]** | **[-0.3283, -0.1271]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.1998 | **[-0.3246, -0.1186]** | **[-0.3243, -0.1142]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **Ridge − Constant** | $\Delta$ RMSE | -0.1588 | **[-0.2134, -0.0986]** | **[-0.2106, -0.1102]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.1201 | **[-0.1849, -0.0408]** | **[-0.1660, -0.0659]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **HGB − Persistence** | $\Delta$ RMSE | -0.2313 | **[-0.3502, -0.1468]** | **[-0.3249, -0.1260]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.1998 | **[-0.2999, -0.1221]** | **[-0.3029, -0.1080]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **HGB − Constant** | $\Delta$ RMSE | -0.1684 | **[-0.2280, -0.0856]** | **[-0.2321, -0.0896]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.1201 | **[-0.1983, -0.0133]** | **[-0.1835, -0.0291]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **Ridge − LR(`rv_7`)** | $\Delta$ RMSE | -0.0496 | **[-0.0918, -0.0213]** | **[-0.0995, -0.0179]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.0494 | **[-0.0985, -0.0158]** | **[-0.1103, -0.0144]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **HGB − LR(`rv_7`)** | $\Delta$ RMSE | -0.0593 | **[-0.0843, -0.0375]** | **[-0.0878, -0.0275]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| | $\Delta$ MAE | -0.0494 | **[-0.0786, -0.0272]** | **[-0.0841, -0.0172]** | detected at 9 clusters; block-length sensitivity: outperformance holds at L = 7 (9.7 effective blocks; L = 14 and L = 30 uninformative at < 5 effective blocks) |
| **HGB − Ridge** | $\Delta$ RMSE | -0.0096 | [-0.0281, +0.0178] | [-0.0275, +0.0142] | Not detected (interval includes zero) |
| | $\Delta$ MAE | +0.0000 | [-0.0194, +0.0300] | [-0.0182, +0.0255] | Not detected (interval includes zero) |

---

## 7. Block-Length Sensitivity Analysis (Y2, Z2, AA1)

Moving-block bootstrap (1,000 resamples, `random_state=88`) was conducted across block lengths $L \in \{7, 14, 30\}$ calendar days drawn from the evaluable dates.

> [!NOTE]
> **Approximation & Effective Blocks Warning**:
> Moving blocks overlap, making the resulting intervals approximate. Applying the rule that **any bootstrap interval with fewer than 5 effective independent blocks is uninformative**, only $L = 7$ is informative (resting on 9.7 effective blocks). Block lengths $L = 14$ (4.9 effective blocks) and $L = 30$ (2.3 effective blocks) are **uninformative**.

### Moving Block Bootstrap CIs vs Constant Baseline

| Block Length ($L$) | Effective Blocks ($N / L$) | Overlapping Candidate Blocks | Ridge − Constant 95% CI (RMSE) | Ridge − Constant 95% CI (MAE) | HGB − Constant 95% CI (RMSE) | HGB − Constant 95% CI (MAE) | Interpretation Verdict |
|---|---|---|---|---|---|---|---|
| **$L = 7$ days** | **9.7** ($k=10$ drawn) | 62 date blocks | **[-0.2083, -0.1248]** | **[-0.1816, -0.0786]** | **[-0.2244, -0.1260]** | **[-0.1923, -0.0705]** | **Informative ($\ge 5$ blocks):** Outperformance detected against constant (rests on 9.7 effective blocks). |
| **$L = 14$ days** | **4.9** ($k=5$ drawn) | 55 date blocks | [-0.2075, -0.1455] | [-0.1812, -0.1055] | [-0.2317, -0.1500] | [-0.1994, -0.0990] | **Uninformative ($< 5$ blocks):** At 4.9 effective blocks, fails $\ge 5$ threshold. |
| **$L = 30$ days** | **2.3** ($k=3$ drawn) | 39 date blocks | [-0.1905, -0.1609] | [-0.1655, -0.1238] | [-0.2208, -0.1711] | [-0.1852, -0.1221] | **Uninformative / Not interpretable ($< 5$ blocks):** At 2.3 effective blocks, fails $\ge 5$ threshold. |

---

## 8. Generalization Check on Non-Evaluable Rows (Z5, AA2)

To evaluate model robustness beyond the headline evaluable subset without retraining or modifying frozen pipelines, the **3,391 non-evaluable target-valid test rows** (which contain missing values in one or more feature columns) were scored:
- **HistGradientBoostingRegressor**: Utilizes its native missing-value splitting logic to score all 3,391 rows without imputation. *Note: HistGradientBoosting's native NaN handling uses default branches learned during training, so this check measures missing-input behavior, not forecasting skill on those dates.*
- **Ridge Regression**: **Not applicable** (linear models cannot process NaN feature values without imputation).
- **Constant Baseline**: Predicts the training target median ($\hat{y} = 0.905335$).

### Performance & Bias-Corrected Decomposition (3,391 rows across 91 dates)

| Model | Raw RMSE | MAE | Mean Error (Bias) | Bias-Corrected RMSE | Contrast vs Constant (Raw) | Contrast vs Constant (Bias-Corrected) |
|---|---|---|---|---|---|---|
| **Constant Baseline** | 1.0447 | 0.6490 | -0.4631 | 0.9365 | — | — |
| **HistGradientBoosting** | **0.8801** | **0.5523** | **-0.1499** | **0.8672** | $\Delta$ RMSE = **-0.1646**<br>$\Delta$ MAE = **-0.0967** | $\Delta \text{RMSE}_{\text{bc}} = \mathbf{-0.0692}$ |
| **Ridge Regression** | *N/A* | *N/A* | *N/A* | *N/A* | *Not applicable* | *Not applicable* |

### Run-Based Bootstrap Uncertainty on Non-Evaluable Rows (13 contiguous runs)
- **Raw Metric Differences (HGB − Constant):**
  - $\Delta$ RMSE: **[-0.2290, -0.0698]** (excludes 0)
  - $\Delta$ MAE: **[-0.1734, -0.0267]** (excludes 0)
- **Bias-Corrected RMSE Contrast ($\Delta \text{RMSE}_{\text{bc}}$):**
  - Point estimate: **-0.0692**
  - 95% Bootstrap Interval: **[-0.0921, -0.0352]** (excludes 0)

*This evaluation serves solely as a post-hoc robustness check. It was not used to select models or tune hyperparameters.*

---

## 9. Artifacts

- **Model Scaler**: `models/feature_scaler.joblib`
- **Trained Ridge Model**: `models/ridge_model.joblib`
- **Trained Tree Model**: `models/hgb_model.joblib`
- **Predictions File**: `data/processed/predictions_test_primary.csv` (3,045 rows)
- **Input Freeze Manifest**: `data/processed/MANIFEST_features.csv`
