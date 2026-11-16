# Pipeline Architecture & Data Leakage Prevention

## 1. Principles of Financial Panel Integrity
Predictive modeling on multi-asset financial panels (e.g., 50+ cryptocurrencies stacked longitudinally) presents acute risks of data leakage that invalidate real-world performance:
1. **Cross-Asset Contamination:** Shifting or rolling across index boundaries blends Asset A's historical return into Asset B's lagged feature.
2. **Lookahead Bias:** Computing features or target labels using future information ($t+k$) without explicit causal temporal partitioning.
3. **Distributional Snooping via Scalers:** Fitting feature transformers (e.g., standardizers, normalizers) on combined training and test records.
4. **Temporal Shuffling:** Using random `train_test_split(shuffle=True)` creates train-test leakage between adjacent days.

## 2. Pipeline Flow Diagram

```mermaid
flowchart LR
    A["Raw Panel Data<br>(dataset.csv)"] --> B["Group-Wise Cleaning<br>& Validation"]
    B --> C["Cleaned Parquet<br>(cleaned_crypto_data.parquet)"]
    C --> D["Quantitative Feature Extraction<br>(Parkinson, Garman-Klass, Lags)"]
    D --> E["Forward Target Construction<br>(y_t = sigma_{t+7,7})"]
    E --> F["Chronological Date Split<br>(70% Train | 15% Val | 15% Test)"]
    F --> G["Fit RobustScaler on Train ONLY<br>(Save feature_scaler.joblib)"]
    G --> H["Train & Tune Models<br>(Optuna Validation RMSE)"]
    H --> I["Evaluate Unseen Test Horizon<br>(RMSE, MAE, R2, SHAP)"]
```

## 3. Strict Safeguards Enforced in Code
- **Explicit Panel Grouping:** Every lag, rolling window, exponential moving average, and shift operation is preceded by `df.groupby('crypto_name')` after sorting by `['crypto_name', 'date']`.
- **Chronological Date Splitting:** The partition boundaries are derived from the sorted array of unique calendar dates:
  $$\max(TrainDates) < \min(ValDates) < \max(ValDates) < \min(TestDates)$$
  Enforced via hard assertions.
- **Out-of-Sample Scaling:** `RobustScaler` is fitted exclusively on the 70% training split. Validation and test partitions are transformed without updating scaler statistics.
- **Backward-Shifted Target Construction:** Realized volatility over $[t+1, t+7]$ is shifted back by 7 steps to associate with predictor state at day $t$. Trailing rows containing unobservable targets are purged prior to modeling.

---

## 4. Split Boundary Purging & Label Leakage Prevention

In time-series forecasting where the target variable is forward-looking ($y_t$ defined over $t+1 \dots t+H$ where $H = 7$ calendar days), standard date-based partitioning exhibits insidious **boundary label leakage**:
- If training partition ends on date $T_{\text{train}}$, any row in training at date $t > T_{\text{train}} - 7$ has a target window $[t+1, \dots, t+7]$ that extends into validation dates ($t+k \ge T_{\text{val, min}}$).
- Similarly, validation rows within 7 days of $T_{\text{val, max}}$ construct labels using returns that fall inside the test partition.

### The 7-Day Boundary Purge Mechanism
To enforce zero label leakage:
1. **Training Purge:** All training rows where $date + 7\text{ days} \ge \min(ValDates)$ are purged. This removes 259 rows across 37 coins (7 calendar dates: `2019-08-01` to `2019-08-07`).
2. **Validation Purge:** All validation rows where $date + 7\text{ days} \ge \min(TestDates)$ are purged. This removes 343 rows across 49 coins (7 calendar dates: `2020-12-03` to `2020-12-09`).
3. **Guaranteed Partition Disjointness:**
   $$\forall t \in Train, \quad [t+1, t+7] \cap ValDates = \emptyset \quad \text{and} \quad [t+1, t+7] \cap TestDates = \emptyset$$
   $$\forall t \in Val, \quad [t+1, t+7] \cap TestDates = \emptyset$$

### Purge Accounting Summary
| Split | Pre-Purge Rows | Purged Rows (Leakage Prevention) | Retained Rows | Pre-Purge Valid Targets | Post-Purge Valid Targets |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train Set** | 28,139 | **259 (0.92%)** | **27,880** | 27,834 | **27,575** |
| **Validation Set** | 20,473 | **343 (1.68%)** | **20,130** | 17,650 | **17,307** |
| **Test Set** | 25,359 | **0 (0.00%)** | **25,359** | 7,141 | **7,141** |
| **Total Panel** | 73,971 | **602 (0.81%)** | **73,369** | 52,625 | **52,023** |

Enforced programmatically via `purge_split_boundaries()` and verified in unit tests (`test_retained_targets_never_reach_subsequent_splits`).
