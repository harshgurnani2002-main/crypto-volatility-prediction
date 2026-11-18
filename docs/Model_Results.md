# Model Evaluation Results — Primary Coin Group Baseline

> [!IMPORTANT]
> **Evaluation Scope & Constraints**:
> - **Option A Protocol**: Evaluation is strictly performed on the **3,045 evaluable test rows** (where all 27 primary features and strict 7-day target are non-NaN).
> - **Coverage Boundary & Exclusions**: Evaluable test rows span December 2020 through July 2021 (across 6 active months). Specifically, the evaluable test subset **excludes May 2021** (due to panel dropouts around the May 19 crash) and **excludes August 2021 to April 2022** (9 consecutive calendar months with zero evaluable rows due to recurring panel-wide dropouts). No rows in 2022 are evaluable.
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

## 2. Contiguous Date Run Reconciliation (X4)

A run is defined as a maximal sequence of consecutive calendar dates ($d_{t+1} - d_t = 1\text{ day}$) with at least one evaluable row.

### Reconciliation of Earlier Run Counts
1. **9 contiguous runs (Evaluable Test Population)**:
   - Evaluated strictly on the **3,045 evaluable test rows** (`evaluable_test_primary.csv`, 68 active dates across 48 primary coins).
   - This is the exact population used for Option A model evaluation and block bootstrap resampling.
2. **11 runs (Valid Target Population)**:
   - Evaluated on the **raw test split with valid target only** (`target.notna()`, 7,141 rows, 141 unique dates across all 53 truncated coins, prior to feature completeness filtering).
   - Spans between `2020-12-10` and `2021-12-02`.
3. **22 runs / Alternating Blocks (Full Test Calendar Timeline)**:
   - Evaluated across the entire **490-calendar-day test partition** (`2020-12-10` to `2022-04-13`).
   - The test timeline partitions into **22 alternating calendar blocks**: exactly **11 valid target runs** interleaved with **11 dropout/gap periods**, terminating in the 132-day target drought of early 2022 (`2021-12-03` to `2022-04-13`).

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

## 3. Model Specifications & Selection (M3, X3)

1. **Constant Baseline**:
   - Predicts fixed training median of target: $\hat{y} = \text{median}(y_{\text{train}}) = 0.905335$.
   - Zero parameter fitting; serves as the naive uninformative baseline.
2. **Linear Regression on `rv_7` alone**:
   - Univariate OLS model: $\hat{y} = 0.429597 \cdot \text{rv\_7} + 0.609394$, fitted strictly on training rows.
3. **Persistence Baseline**:
   - Predicts forward 7-day volatility using backward 7-day realized volatility (`rv_7`).
   - Zero parameter fitting; causal backward anchor.
4. **Ridge Regression**:
   - L2 regularized linear model on RobustScaled features.
   - Selected $\alpha = 100.0$ from fixed validation grid `[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]` on validation RMSE.
   - Fitted on training set only (`models/ridge_model.joblib`).
5. **HistGradientBoostingRegressor**:
   - Gradient boosted trees on unscaled features (`random_state=88`).
   - Hyperparameter grid searched on validation RMSE: `learning_rate ∈ [0.03, 0.05, 0.1]`, `max_iter ∈ [50, 100]`, `max_leaf_nodes ∈ [15, 31]`, `min_samples_leaf ∈ [20, 50]`.
   - Selected optimal hyperparameters on validation: `{'learning_rate': 0.03, 'max_iter': 100, 'max_leaf_nodes': 15, 'min_samples_leaf': 50}`.
   - Fitted on training set only (`models/hgb_model.joblib`).

---

## 4. Performance Metrics & Variance Explained (M4, X3, X5)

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
> Although both Ridge and HistGradientBoosting round to MAE = 0.5067 at 4 decimal places, their predictions are not identical. The unrounded values are Ridge MAE = 0.50665205 and HGB MAE = 0.50666349. Across all 3,045 test rows, 100% of prediction pairs differ by more than 1e-9 (Pearson correlation $r = 0.8069$, maximum absolute difference = 1.5537). The matching 4-decimal MAE is purely a rounding coincidence.

---

## 5. Uncertainty & Block Bootstrap Analysis (M5, X6)

Block bootstrap resampling (1,000 resamples, `random_state=88`) was conducted using two independent blocking schemes:
1. **Run-based blocks**: Resampling over the **9 contiguous date runs**.
2. **Month-based blocks**: Resampling over the **6 active calendar months** (`2020-12`, `2021-01`, `2021-02`, `2021-04`, `2021-06`, `2021-07`).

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

The term **detected** is reserved strictly for differences whose bootstrap confidence intervals exclude zero against both persistence and the constant baseline.

| Contrast | Metric | Point Estimate | Run-Based 95% CI | Month-Based 95% CI | Statistically Detected Difference? |
|---|---|---|---|---|---|
| **Ridge − Persistence** | $\Delta$ RMSE | -0.2217 | **[-0.3580, -0.1380]** | **[-0.3283, -0.1271]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1998 | **[-0.3246, -0.1186]** | **[-0.3243, -0.1142]** | **Yes** (excludes 0) |
| **Ridge − Constant** | $\Delta$ RMSE | -0.1588 | **[-0.2134, -0.0986]** | **[-0.2106, -0.1102]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1201 | **[-0.1849, -0.0408]** | **[-0.1660, -0.0659]** | **Yes** (excludes 0) |
| **HGB − Persistence** | $\Delta$ RMSE | -0.2313 | **[-0.3502, -0.1468]** | **[-0.3249, -0.1260]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1998 | **[-0.2999, -0.1221]** | **[-0.3029, -0.1080]** | **Yes** (excludes 0) |
| **HGB − Constant** | $\Delta$ RMSE | -0.1684 | **[-0.2280, -0.0856]** | **[-0.2321, -0.0896]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1201 | **[-0.1983, -0.0133]** | **[-0.1835, -0.0291]** | **Yes** (excludes 0) |
| **Ridge − LR(`rv_7`)** | $\Delta$ RMSE | -0.0496 | **[-0.0918, -0.0213]** | **[-0.0995, -0.0179]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.0494 | **[-0.0985, -0.0158]** | **[-0.1103, -0.0144]** | **Yes** (excludes 0) |
| **HGB − LR(`rv_7`)** | $\Delta$ RMSE | -0.0593 | **[-0.0843, -0.0375]** | **[-0.0878, -0.0275]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.0494 | **[-0.0786, -0.0272]** | **[-0.0841, -0.0172]** | **Yes** (excludes 0) |
| **HGB − Ridge** | $\Delta$ RMSE | -0.0096 | [-0.0281, +0.0178] | [-0.0275, +0.0142] | **No** (includes 0) |
| | $\Delta$ MAE | +0.0000 | [-0.0194, +0.0300] | [-0.0182, +0.0255] | **No** (includes 0) |

### Detection Findings
1. **Ridge Regression**: Statistically **detected** outperformance in both RMSE and MAE against both Persistence and Constant baselines under both run-based and month-based clustering.
2. **HistGradientBoosting**: Statistically **detected** outperformance in both RMSE and MAE against both Persistence and Constant baselines under both run-based and month-based clustering.
3. **Model Tiering**: Both Ridge and HistGradientBoosting also demonstrate statistically detected reductions in RMSE and MAE compared to univariate linear regression on `rv_7` alone, confirming that multi-feature conditioning adds genuine signal beyond recent volatility.
4. **Ridge vs HGB Contrast**: No statistically detected difference exists between Ridge and HistGradientBoosting (intervals span zero).

---

## 6. Artifacts

- **Model Scaler**: `models/feature_scaler.joblib`
- **Trained Ridge Model**: `models/ridge_model.joblib`
- **Trained Tree Model**: `models/hgb_model.joblib`
- **Predictions File**: `data/processed/predictions_test_primary.csv` (3,045 rows)
- **Input Freeze Manifest**: `data/processed/MANIFEST_features.csv`
