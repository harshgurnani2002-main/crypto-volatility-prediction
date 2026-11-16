# High-Level Design (HLD): Cryptocurrency Volatility Forecasting

## 1. System Overview
The Cryptocurrency Volatility Forecasting system is an institutional-grade quantitative machine learning platform designed to ingest raw multi-asset cryptocurrency market data, enforce strict panel time-series integrity, engineer microstructural volatility estimators, train regularized ensemble models, and serve actionable risk metrics through an interactive terminal.

## 2. High-Level Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Data Ingestion & Hygiene"]
        Raw["Raw Data (dataset.csv)"] --> Clean["Preprocessing & Cleaning (src/data_preprocessing.py)"]
        Clean --> Parquet["Cleaned Panel (cleaned_crypto_data.parquet)"]
    end

    subgraph FeatureEngineering["Quantitative Feature Engineering"]
        Parquet --> Feats["Feature Pipeline (src/feature_engineering.py)"]
        Feats --> Estimators["Parkinson, Garman-Klass, NATR, Bollinger Bands"]
        Estimators --> Target["Forward 7-Day Realized Volatility Target (y_t)"]
    end

    subgraph ValidationAndModeling["Temporal Validation & Modeling"]
        Target --> TempSplit["Chronological Date Split (70% Train / 15% Val / 15% Test)"]
        TempSplit --> Scaler["RobustScaler (Fitted on Train Split ONLY)"]
        Scaler --> Models["Model Suite: Baselines, Ridge, RF, LightGBM, XGBoost"]
        Models --> Tuning["Optuna Bayesian Hyperparameter Optimization"]
        Tuning --> Champion["Champion Serialized Model (.joblib)"]
    end

    subgraph InferenceAndUX["Explainability & Risk Terminal"]
        Champion --> SHAP["SHAP TreeExplainer (Feature Importance)"]
        Champion --> Streamlit["Streamlit Interactive Risk Terminal (app/app.py)"]
        SHAP --> Streamlit
    end
```

## 3. Core Functional Components
1. **Data Preprocessing Engine:** Ingests 50+ cryptocurrency time-series, standardizes schemas, handles anomalies, filters illiquid micro-histories (<60 days), and applies group-isolated forward fills.
2. **Feature Engineering Engine:** Extracts intraday price dispersion estimators (Parkinson, Garman-Klass), rolling volatility cones, and liquidity ratios without cross-asset leakage.
3. **Model & Validation Engine:** Enforces temporal walk-forward splits with zero lookahead bias, fits scalers exclusively on in-sample data, and tunes gradient boosted trees.
4. **Evaluation & Explainability Engine:** Assesses out-of-time predictive accuracy across regimes and extracts SHAP game-theoretic attributions.
5. **Interactive Risk Terminal:** Multi-tab quantitative terminal with real-time risk regime classifications, technical overlays, and stress-testing simulations.
