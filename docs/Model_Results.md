# Model Evaluation Results — Primary Coin Group Baseline

> [!IMPORTANT]
> **Evaluation Scope & Constraints**:
> - **Option A Protocol**: Evaluation is strictly performed on the **3,045 evaluable test rows** (where all 27 primary features and strict 7-day target are non-NaN).
> - **Coverage Boundary**: Evaluable test rows span December 2020 through July 2021 (across 6 active months). **No rows in 2022 are evaluable** (August 2021 to April 2022 has 0 evaluable rows due to recurring panel-wide dropouts).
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

## 2. Model Specifications & Selection (M3)

1. **Persistence Baseline**:
   - Predicts forward 7-day volatility using backward 7-day realized volatility (`rv_7`).
   - Zero parameter fitting; causal backward anchor.
2. **Ridge Regression**:
   - L2 regularized linear model on scaled features.
   - Selected $\alpha = 100.0$ from fixed validation grid `[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]` on validation RMSE.
   - Fitted on training set only (`models/ridge_model.joblib`).
3. **HistGradientBoostingRegressor**:
   - Gradient boosted trees on unscaled features (`random_state=88`).
   - Hyperparameter grid searched on validation RMSE: `learning_rate ∈ [0.03, 0.05, 0.1]`, `max_iter ∈ [50, 100]`, `max_leaf_nodes ∈ [15, 31]`, `min_samples_leaf ∈ [20, 50]`.
   - Selected optimal hyperparameters on validation: `{'learning_rate': 0.03, 'max_iter': 100, 'max_leaf_nodes': 15, 'min_samples_leaf': 50}`.
   - Fitted on training set only (`models/hgb_model.joblib`).

---

## 3. Performance Metrics (M4)

### Validation Split (12,314 rows)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Persistence Baseline** | 0.7651 | 0.4605 | -0.3656 |
| **Ridge Regression** ($\alpha=100$) | 0.5995 | 0.3751 | 0.1614 |
| **HistGradientBoostingRegressor** | **0.5880** | **0.3770** | **0.1934** |

### Test Split (Option A Evaluable: 3,045 rows)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Persistence Baseline** | 0.9879 | 0.7065 | -0.6478 |
| **Ridge Regression** | 0.7662 | **0.5067** | 0.0088 |
| **HistGradientBoostingRegressor** | **0.7566** | **0.5067** | **0.0335** |

---

## 4. Uncertainty & Block Bootstrap Analysis (M5)

Resampling is performed over **contiguous calendar date runs** in the test set (9 contiguous blocks, 1,000 resamples, `random_state=88`).

### 95% Confidence Intervals

| Estimator / Difference | Metric | Point Estimate | 95% Bootstrap Interval | Statistically Detected Difference? |
|---|---|---|---|---|
| **Persistence** | RMSE | 0.9879 | [0.8790, 1.1301] | — |
| | MAE | 0.7065 | [0.6093, 0.8435] | — |
| **Ridge Regression** | RMSE | 0.7662 | [0.6235, 0.9013] | — |
| | MAE | 0.5067 | [0.4179, 0.6387] | — |
| **HistGradientBoosting** | RMSE | 0.7566 | [0.6287, 0.8929] | — |
| | MAE | 0.5067 | [0.4301, 0.6305] | — |
| **Ridge − Persistence** | $\Delta$ RMSE | -0.2217 | **[-0.3580, -0.1380]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1998 | **[-0.3246, -0.1186]** | **Yes** (excludes 0) |
| **HGB − Persistence** | $\Delta$ RMSE | -0.2313 | **[-0.3502, -0.1468]** | **Yes** (excludes 0) |
| | $\Delta$ MAE | -0.1998 | **[-0.2999, -0.1221]** | **Yes** (excludes 0) |

Both Ridge and HistGradientBoosting demonstrate statistically detectable reductions in both RMSE and MAE relative to the Persistence baseline at the 95% confidence level.

---

## 5. Artifacts

- **Model Scaler**: `models/feature_scaler.joblib`
- **Trained Ridge Model**: `models/ridge_model.joblib`
- **Trained Tree Model**: `models/hgb_model.joblib`
- **Predictions File**: `data/processed/predictions_test_primary.csv` (3,045 rows)
- **Input Freeze Manifest**: `data/processed/MANIFEST_features.csv`
