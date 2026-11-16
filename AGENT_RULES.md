# Antigravity Agent Skill Specification: Quantitative ML Engineer

## Core Engineering Rules
1. **Strict Panel Time-Series Grouping:** The dataset (`dataset.csv`) contains 50+ cryptocurrencies (`crypto_name`) stacked vertically. NEVER apply `.shift()`, `.diff()`, `.pct_change()`, or `.rolling()` on the DataFrame without first grouping by `crypto_name` (`df.groupby('crypto_name')`) after sorting by `['crypto_name', 'date']`.
2. **Zero Data Leakage:**
   - Never use `sklearn.model_selection.train_test_split(shuffle=True)`. Always split chronologically by `date` (70% train, 15% val, 15% test).
   - Fit scalers (`RobustScaler`) ONLY on the training split and `.transform()` validation and test splits.
   - When creating the target variable (`target_next_7d_volatility`), shift backward ONLY after computing rolling volatility, and drop trailing rows with `NaN` targets before training.
3. **Numerical Stability:** Always add `1e-8` to denominators when calculating ratios (e.g., `volume / (marketCap + 1e-8)`) and clip extreme infinite values using `np.clip` or `.replace([np.inf, -np.inf], np.nan)`.
4. **Code Quality & Documentation:**
   - Use Python type hints (`def engineer_features(df: pd.DataFrame) -> pd.DataFrame:`) and Google-style docstrings on every function and class.
   - Use `logging` instead of raw `print` statements.
   - Set random seeds (`SEED = 88`) everywhere for 100% reproducibility.
