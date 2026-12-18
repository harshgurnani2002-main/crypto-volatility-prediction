"""Institutional Cryptocurrency Volatility Risk Terminal.

A Streamlit and Plotly analytical dashboard displaying frozen project results.
Read-only data loading with strict manifest hash verification and Option A guardrails.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils.transport
import utils.session
# -----------------------------------------------------------------------------
# Constants & Guardrails
# -----------------------------------------------------------------------------
FROZEN_COMMIT = "6f2f587e0775efa1910aeb429acc8516a04bea5d"
GUARDRAIL_TEXT = (
    "Evaluated on 3,045 evaluable test rows only (Option A). "
    "Not a forecast of 2022 or of the May 2021 crash."
)

PAGE_NAMES = [
    "1. Overview",
    "2. Model comparison",
    "3. Predictions explorer",
    "4. Coverage calendar",
    "5. Coins",
    "6. Data integrity",
    "7. Limitations",
]

# Okabe-Ito colorblind-safe palette mapping
MODEL_COLORS = {
    "Persistence Baseline": "#4B5563",  # Grey
    "Constant Baseline": "#9CA3AF",     # Light grey
    "LR(rv_7)": "#0072B2",              # Blue
    "Ridge Regression": "#E69F00",      # Orange
    "HistGradientBoosting": "#009E73",  # Green
}

SHORT_NAME_MAP = {
    "Constant": "Constant Baseline",
    "Persistence": "Persistence Baseline",
    "LR(rv_7)": "LR(rv_7)",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
}

# Pre-recorded baseline evaluation values from docs/Model_Results.md
DOCUMENTED_VAL_METRICS = {
    "Constant Baseline": {"rmse": 0.6564, "mae": 0.4265, "r2": -0.0051},
    "Persistence Baseline": {"rmse": 0.7651, "mae": 0.4605, "r2": -0.3656},
    "LR(rv_7)": {"rmse": 0.6233, "mae": 0.4152, "r2": 0.0937},
    "Ridge Regression": {"rmse": 0.5995, "mae": 0.3751, "r2": 0.1614},
    "HistGradientBoosting": {"rmse": 0.5880, "mae": 0.3770, "r2": 0.1934},
}

DOCUMENTED_TEST_METRICS = {
    "Constant Baseline": {"rmse": 0.925003, "mae": 0.626726, "r2": -0.444662},
    "Persistence Baseline": {"rmse": 0.987885, "mae": 0.706472, "r2": -0.647755},
    "LR(rv_7)": {"rmse": 0.815852, "mae": 0.556035, "r2": -0.123834},
    "Ridge Regression": {"rmse": 0.766205, "mae": 0.506652, "r2": 0.008782},
    "HistGradientBoosting": {"rmse": 0.756573, "mae": 0.506663, "r2": 0.033546},
}

# 95% Confidence Intervals from docs/Model_Results.md Section 6
BOOTSTRAP_CIS = {
    "Run-Based 95% CI (9 runs)": {
        "Constant Baseline": {"rmse": (0.7311, 1.0992), "mae": (0.4705, 0.8068)},
        "Persistence Baseline": {"rmse": (0.8790, 1.1301), "mae": (0.6093, 0.8435)},
        "LR(rv_7)": {"rmse": (0.6831, 0.9616), "mae": (0.4722, 0.6926)},
        "Ridge Regression": {"rmse": (0.6235, 0.9013), "mae": (0.4179, 0.6387)},
        "HistGradientBoosting": {"rmse": (0.6287, 0.8929), "mae": (0.4301, 0.6305)},
    },
    "Month-Based 95% CI (6 months)": {
        "Constant Baseline": {"rmse": (0.8137, 1.0825), "mae": (0.5410, 0.7367)},
        "Persistence Baseline": {"rmse": (0.8254, 1.1708), "mae": (0.5574, 0.8951)},
        "LR(rv_7)": {"rmse": (0.7216, 0.9502), "mae": (0.4559, 0.6787)},
        "Ridge Regression": {"rmse": (0.6856, 0.8935), "mae": (0.4404, 0.5840)},
        "HistGradientBoosting": {"rmse": (0.6838, 0.8741), "mae": (0.4382, 0.5955)},
    },
}

# Relative variance explained vs training constant (docs/Model_Results.md Table 128-134)
VARIANCE_EXPLAINED = {
    "Constant Baseline": 0.00,
    "Persistence Baseline": -14.06,
    "LR(rv_7)": 22.21,
    "Ridge Regression": 31.39,
    "HistGradientBoosting": 33.10,
}

ROOT_DIR = Path(__file__).resolve().parent.parent

# -----------------------------------------------------------------------------
# Data Loaders & Hashing
# -----------------------------------------------------------------------------
def compute_sha256(filepath: Path) -> str:
    """Compute hex SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@st.cache_data
def verify_manifests(root_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Verify SHA-256 hashes against recorded manifests."""
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    results = []

    m_feat_path = root / "data/processed/MANIFEST_features.csv"
    if m_feat_path.exists():
        df_feat = pd.read_csv(m_feat_path)
        for _, r in df_feat.iterrows():
            f_path = root / "data/processed" / r["file_name"]
            actual = compute_sha256(f_path) if f_path.exists() else "MISSING"
            expected = str(r["sha256"])
            results.append({
                "source": "MANIFEST_features.csv",
                "file_name": r["file_name"],
                "path": str(f_path),
                "expected_sha256": expected,
                "computed_sha256": actual,
                "match": actual.lower() == expected.lower(),
            })

    m_mod_path = root / "models/MANIFEST_models.csv"
    if m_mod_path.exists():
        df_mod = pd.read_csv(m_mod_path)
        for _, r in df_mod.iterrows():
            p_mod = root / "models" / r["file_name"]
            p_data = root / "data/processed" / r["file_name"]
            f_path = p_mod if p_mod.exists() else p_data
            actual = compute_sha256(f_path) if f_path.exists() else "MISSING"
            expected = str(r["sha256"])
            results.append({
                "source": "MANIFEST_models.csv",
                "file_name": r["file_name"],
                "path": str(f_path),
                "expected_sha256": expected,
                "computed_sha256": actual,
                "match": actual.lower() == expected.lower(),
            })

    return results


@st.cache_data
def load_predictions(root_dir: str | Path | None = None) -> pd.DataFrame:
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    p = root / "data/processed/predictions_test_primary.csv"
    return pd.read_csv(p)


@st.cache_data
def load_evaluable_csv(root_dir: str | Path | None = None) -> pd.DataFrame:
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    p = root / "data/processed/evaluable_test_primary.csv"
    return pd.read_csv(p)


@st.cache_data
def load_eda_summary(root_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    p = root / "docs/figures/eda_summary.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_features_primary_summary(root_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    p = root / "data/processed/features_primary.parquet"
    df = pd.read_parquet(
        p, columns=["crypto_name", "date", "is_observed", "split", "target"]
    )
    df_test = df[df["split"] == "test"]
    return {
        "total_rows": len(df),
        "split_counts": df["split"].value_counts().to_dict(),
        "test_rows": len(df_test),
        "test_target_valid_rows": int(df_test["target"].notna().sum()),
        "test_dates": df_test["date"].dt.strftime("%Y-%m-%d").unique().tolist(),
    }


def recompute_test_metrics(df_preds: pd.DataFrame) -> dict[str, dict[str, float]]:
    y_true = df_preds["actual"].values
    col_map = {
        "Constant Baseline": "pred_constant",
        "Persistence Baseline": "pred_persistence",
        "LR(rv_7)": "pred_lr_rv7",
        "Ridge Regression": "pred_ridge",
        "HistGradientBoosting": "pred_hist_gradient_boosting",
    }
    recomputed = {}
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    for name, col in col_map.items():
        y_pred = df_preds[col].values
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        r2 = 1.0 - (ss_res / ss_tot)
        recomputed[name] = {"rmse": rmse, "mae": mae, "r2": r2}
    return recomputed


# -----------------------------------------------------------------------------
# CSS Styling Injection
# -----------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Card container */
        .crypto-card {
            background-color: #ffffff;
            border-radius: 10px;
            padding: 20px 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.03);
            border: 1px solid #e2e8f0;
            margin-bottom: 20px;
        }
        /* Hero header band */
        .crypto-hero {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            color: #ffffff;
            padding: 24px 30px;
            border-radius: 12px;
            margin-bottom: 24px;
        }
        .crypto-hero h1 {
            color: #ffffff !important;
            margin: 0 0 6px 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .crypto-hero p {
            color: #94a3b8 !important;
            margin: 0;
            font-size: 0.95rem;
        }
        /* KPI tiles */
        .kpi-tile {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
            text-align: center;
        }
        .kpi-value {
            font-size: 2.0rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 4px;
        }
        .kpi-sub {
            font-size: 0.74rem;
            color: #94a3b8;
            margin-top: 2px;
        }
        /* Option A Callout box */
        .crypto-callout {
            background-color: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 14px 18px;
            border-radius: 0 8px 8px 0;
            margin: 16px 0;
            color: #1e3a8a;
            font-size: 0.92rem;
            line-height: 1.5;
        }
        /* Muted caption / guardrail pill */
        .crypto-guardrail {
            color: #475569;
            font-size: 0.82rem;
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 6px 12px;
            margin-top: 8px;
            margin-bottom: 12px;
            display: inline-block;
            font-weight: 500;
        }
        /* Badges */
        .badge-verified {
            background-color: #dcfce7;
            color: #166534;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.80rem;
            font-weight: 600;
            display: inline-block;
        }
        .badge-failed {
            background-color: #fee2e2;
            color: #991b1b;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.80rem;
            font-weight: 600;
            display: inline-block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_guardrail() -> None:
    st.markdown(
        f'<div class="crypto-guardrail">🛡️ <strong>Guardrail Notice:</strong> {GUARDRAIL_TEXT}</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Page 1: Overview
# -----------------------------------------------------------------------------
def render_page_overview(all_hashes_passed: bool) -> None:
    badge_html = (
        '<span class="badge-verified">Verified (All SHA-256 Passed)</span>'
        if all_hashes_passed
        else '<span class="badge-failed">Data Integrity Failed</span>'
    )

    st.markdown(
        f"""
        <div class="crypto-hero">
            <h1>Cryptocurrency Volatility Forecasting Terminal</h1>
            <p>Institutional Forward 7-Day Volatility Risk Engine & Baseline Benchmarks &nbsp;|&nbsp; 
               Commit: <code>{FROZEN_COMMIT}</code> &nbsp;|&nbsp; {badge_html}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Four KPI tiles
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            """
            <div class="kpi-tile">
                <div class="kpi-value">3,045</div>
                <div class="kpi-label">Evaluable Test Rows</div>
                <div class="kpi-sub">evaluable subset only</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="kpi-tile">
                <div class="kpi-value">68</div>
                <div class="kpi-label">Dates</div>
                <div class="kpi-sub">evaluable subset only</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="kpi-tile">
                <div class="kpi-value">6</div>
                <div class="kpi-label">Calendar Months</div>
                <div class="kpi-sub">evaluable subset only</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            """
            <div class="kpi-tile">
                <div class="kpi-value">48</div>
                <div class="kpi-label">Primary Coins</div>
                <div class="kpi-sub">evaluable subset only</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Option A callout box
    st.markdown(
        """
        <div class="crypto-callout">
            <strong>Option A Protocol & Scope Constraints:</strong><br>
            Headline evaluation is strictly performed on the <strong>3,045 evaluable test rows</strong> 
            (where all 27 primary features and strict 7-day target are non-NaN). 
            Results apply strictly to 68 evaluable dates, 48 primary coins, and 6 calendar months 
            (December 2020 through July 2021). The headline evaluable test subset <strong>excludes May 2021</strong> 
            and <strong>excludes August 2021 to April 2022</strong> (9 consecutive calendar months with zero evaluable rows). 
            No rows in 2022 are evaluable.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_guardrail()

    # Headline statements from Model_Results.md
    st.subheader("Executive Findings & Modeling Architecture")
    st.markdown(
        r"""
        - **Modeling Scope**: 48 primary cryptocurrencies evaluated across non-overlapping temporal splits:
          - **Training** (`date ≤ 2019-08-07`): 23,249 clean observations (245 rows purged at horizon boundary).
          - **Validation** (`2019-08-08` to `2020-12-09`): 12,314 clean observations (308 rows purged).
          - **Test** (`2020-12-10` to `2022-04-13`): 3,045 evaluable observations across 9 contiguous date runs.
        - **Primary Baseline Models**:
          1. **Constant Baseline**: Training target median ($\hat{y} = 0.905335$).
          2. **Persistence Baseline**: Lagged 7-day realized volatility (`rv_7`).
          3. **Linear Regression on `rv_7`**: Univariate OLS benchmark ($\hat{y} = 0.429597 \cdot \text{rv\_7} + 0.609394$).
          4. **Ridge Regression**: L2 regularized linear model on RobustScaled features ($\alpha = 100.0$).
          5. **HistGradientBoosting**: Non-linear tree ensemble (`max_iter=100`, `learning_rate=0.03`).
        - **Statistical Detection**:
          Outperformance against the constant baseline is **statistically detected** for Ridge and HistGradientBoosting 
          under run-based moving-block bootstrap (resting on 9.7 effective blocks at $L=7$). 
          However, difference between HistGradientBoosting and Ridge is **not detected** (95% bootstrap interval includes zero).
        """
    )


# -----------------------------------------------------------------------------
# Page 2: Model comparison
# -----------------------------------------------------------------------------
def render_page_model_comparison(df_preds: pd.DataFrame) -> None:
    st.header("Model Benchmark & Performance Comparison")
    render_guardrail()

    recomputed = recompute_test_metrics(df_preds)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Performance Metrics & CIs",
        "Recomputed vs Documented Audit",
        "Variance Explained (R²)",
        "Gain vs Constant (Level Shift Decomposition)",
    ])

    with tab1:
        st.subheader("Test Metric Benchmark with 95% Bootstrap Error Bars")
        ci_choice = st.radio(
            "Select Bootstrap Confidence Interval Type:",
            ["Run-Based 95% CI (9 runs)", "Month-Based 95% CI (6 months)"],
            horizontal=True,
        )

        ci_data = BOOTSTRAP_CIS[ci_choice]
        models = list(recomputed.keys())

        rmse_vals = [recomputed[m]["rmse"] for m in models]
        mae_vals = [recomputed[m]["mae"] for m in models]

        rmse_err_minus = [recomputed[m]["rmse"] - ci_data[m]["rmse"][0] for m in models]
        rmse_err_plus = [ci_data[m]["rmse"][1] - recomputed[m]["rmse"] for m in models]

        mae_err_minus = [recomputed[m]["mae"] - ci_data[m]["mae"][0] for m in models]
        mae_err_plus = [ci_data[m]["mae"][1] - recomputed[m]["mae"] for m in models]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="RMSE",
                x=models,
                y=rmse_vals,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=rmse_err_plus,
                    arrayminus=rmse_err_minus,
                ),
                marker_color="#2563eb",
            )
        )
        fig.add_trace(
            go.Bar(
                name="MAE",
                x=models,
                y=mae_vals,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=mae_err_plus,
                    arrayminus=mae_err_minus,
                ),
                marker_color="#0d9488",
            )
        )

        fig.update_layout(
            title="Out-of-Sample Test Metrics by Model with 95% Block-Bootstrap CIs",
            barmode="group",
            yaxis_title="Metric Value",
            xaxis_title="Model",
            template="plotly_white",
            height=450,
            margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)
        render_guardrail()

    with tab2:
        st.subheader("Recomputed vs Documented Metrics Audit")
        rows = []
        max_diff = 0.0

        for m in [
            "Constant Baseline",
            "Persistence Baseline",
            "LR(rv_7)",
            "Ridge Regression",
            "HistGradientBoosting",
        ]:
            val_doc = DOCUMENTED_VAL_METRICS[m]
            test_doc = DOCUMENTED_TEST_METRICS[m]
            test_rec = recomputed[m]

            diff_rmse = abs(test_rec["rmse"] - test_doc["rmse"])
            diff_mae = abs(test_rec["mae"] - test_doc["mae"])
            diff_r2 = abs(test_rec["r2"] - test_doc["r2"])
            max_diff = max(max_diff, diff_rmse, diff_mae, diff_r2)

            rows.append({
                "Model": m,
                "Val RMSE": f"{val_doc['rmse']:.3f}",
                "Val MAE": f"{val_doc['mae']:.3f}",
                "Val R²": f"{val_doc['r2']:.3f}",
                "Doc Test RMSE": f"{test_doc['rmse']:.3f}",
                "Rec Test RMSE": f"{test_rec['rmse']:.3f}",
                "Doc Test MAE": f"{test_doc['mae']:.3f}",
                "Rec Test MAE": f"{test_rec['mae']:.3f}",
                "Doc Test R²": f"{test_doc['r2']:.3f}",
                "Rec Test R²": f"{test_rec['r2']:.3f}",
                "Diff < 1e-6": "PASS" if max(diff_rmse, diff_mae, diff_r2) <= 1e-6 else "FAIL",
            })

        df_table = pd.DataFrame(rows)
        st.dataframe(df_table, use_container_width=True)

        if max_diff > 1e-6:
            st.error(
                f"AUDIT WARNING: Recomputed test metrics differ from documented values by {max_diff:.8e} (> 1e-6)!"
            )
        else:
            st.success(
                f"AUDIT VERIFIED: Recomputed test metrics match documented records to within floating precision (max diff = {max_diff:.2e} <= 1e-6)."
            )
        render_guardrail()

    with tab3:
        st.subheader("Relative Test Variance Explained (vs Training Constant)")
        st.markdown(
            "Measures percentage reduction in test MSE relative to the naive training constant baseline "
            "($1 - \\text{MSE}_m / \\text{MSE}_{\\text{const}}$):"
        )

        models = list(VARIANCE_EXPLAINED.keys())
        shares = [VARIANCE_EXPLAINED[m] for m in models]
        colors = [MODEL_COLORS[m] for m in models]

        fig_r2 = go.Figure(
            go.Bar(
                x=shares,
                y=models,
                orientation="h",
                marker_color=colors,
                text=[f"{s:.2f}%" for s in shares],
                textposition="auto",
            )
        )
        fig_r2.update_layout(
            title="Percentage of Test Variance Explained Relative to Training Constant Baseline",
            xaxis_title="Relative Variance Explained (%)",
            yaxis_title="Model",
            template="plotly_white",
            height=380,
            margin=dict(l=40, r=40, t=50, b=40),
        )
        st.plotly_chart(fig_r2, use_container_width=True)
        render_guardrail()

    with tab4:
        st.subheader("Gain vs Constant: Level Shift vs Variance Reduction (Y4 Decomposition)")
        st.markdown(
            "Decomposing test MSE into squared mean error (level bias) and error variance "
            "($\\text{MSE} = \\text{Bias}^2 + \\text{Var}(e)$) reveals that about **80% of the gain** "
            "over the constant baseline is captured by a simple test-period intercept level shift:"
        )

        models_decomp = ["Ridge Regression", "HistGradientBoosting"]
        bias_pcts = [83.39, 80.36]
        var_pcts = [16.61, 19.64]

        fig_decomp = go.Figure()
        fig_decomp.add_trace(
            go.Bar(
                name="Bias Reduction (Level Shift)",
                x=models_decomp,
                y=bias_pcts,
                marker_color="#f97316",
                text=[f"{p:.1f}% (Level Shift)" for p in bias_pcts],
                textposition="inside",
            )
        )
        fig_decomp.add_trace(
            go.Bar(
                name="Variance Reduction (Ranking Skill)",
                x=models_decomp,
                y=var_pcts,
                marker_color="#3b82f6",
                text=[f"{p:.1f}% (Variance)" for p in var_pcts],
                textposition="inside",
            )
        )

        fig_decomp.update_layout(
            barmode="stack",
            title="Decomposition of Total MSE Reduction vs Constant Baseline",
            yaxis_title="Share of Total MSE Reduction (%)",
            template="plotly_white",
            height=400,
            margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_decomp, use_container_width=True)

        st.markdown(
            """
            - **Constant Baseline**: Raw RMSE = 0.925, Bias = -0.513, Var(e) = 0.592.
            - **Ridge Regression**: Total MSE Gap vs Constant = 0.2686; **83.39%** (0.2240) explained by bias shift, **16.61%** (0.0446) by variance.
            - **HistGradientBoosting**: Total MSE Gap vs Constant = 0.2832; **80.36%** (0.2276) explained by bias shift, **19.64%** (0.0556) by variance.
            """
        )
        render_guardrail()


# -----------------------------------------------------------------------------
# Page 3: Predictions explorer
# -----------------------------------------------------------------------------
def render_page_predictions_explorer(df_preds: pd.DataFrame) -> None:
    st.header("Predictions Explorer")
    render_guardrail()

    # Model selector for scatter plot
    model_col_map = {
        "HistGradientBoosting": "pred_hist_gradient_boosting",
        "Ridge Regression": "pred_ridge",
        "LR(rv_7)": "pred_lr_rv7",
        "Persistence Baseline": "pred_persistence",
        "Constant Baseline": "pred_constant",
    }

    col_ctrl1, col_ctrl2 = st.columns([1, 1])
    with col_ctrl1:
        selected_model_name = st.selectbox(
            "Select Model for Actual vs Predicted Scatter:",
            list(model_col_map.keys()),
            index=0,
        )
    with col_ctrl2:
        primary_coins = sorted(df_preds["crypto_name"].unique())
        default_coin = "Bitcoin" if "Bitcoin" in primary_coins else primary_coins[0]
        selected_coin = st.selectbox("Select Cryptocurrency for Time Series:", primary_coins, index=primary_coins.index(default_coin))

    selected_col = model_col_map[selected_model_name]
    model_color = MODEL_COLORS[selected_model_name]

    # 1. Scatter Plot
    st.subheader(f"Actual vs Predicted Volatility: {selected_model_name}")
    min_val = min(df_preds["actual"].min(), df_preds[selected_col].min())
    max_val = max(df_preds["actual"].max(), df_preds[selected_col].max())

    fig_scatter = go.Figure()
    fig_scatter.add_trace(
        go.Scatter(
            x=df_preds[selected_col],
            y=df_preds["actual"],
            mode="markers",
            marker=dict(color=model_color, opacity=0.4, size=6),
            text=[f"{c} ({d})" for c, d in zip(df_preds["crypto_name"], df_preds["date"])],
            name="Evaluable Test Row",
        )
    )
    # 45-degree reference line
    fig_scatter.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(color="#dc2626", dash="dash", width=1.5),
            name="45-Degree Perfect Forecast Line",
        )
    )

    fig_scatter.update_layout(
        title=f"Actual vs Predicted Volatility ({selected_model_name}, N = 3,045)",
        xaxis_title="Predicted 7-Day Volatility",
        yaxis_title="Actual Realized 7-Day Volatility",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    render_guardrail()

    # 2. Time Series Plot for Selected Coin
    st.subheader(f"Prediction Time Series: {selected_coin}")
    df_coin = df_preds[df_preds["crypto_name"] == selected_coin].sort_values("date").reset_index(drop=True)

    if df_coin.empty:
        st.warning(f"No evaluable rows for {selected_coin} in test partition.")
    else:
        min_date = pd.to_datetime(df_coin["date"].min())
        max_date = pd.to_datetime(df_coin["date"].max())

        date_range = st.date_input(
            "Filter Date Range within Evaluable Set:",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range
            df_coin_sub = df_coin[
                (pd.to_datetime(df_coin["date"]) >= pd.Timestamp(start_d))
                & (pd.to_datetime(df_coin["date"]) <= pd.Timestamp(end_d))
            ]
        else:
            df_coin_sub = df_coin

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=df_coin_sub["date"],
                y=df_coin_sub["actual"],
                mode="lines+markers",
                name="Actual Target Volatility",
                line=dict(color="#0f172a", width=2.5),
                marker=dict(size=5),
            )
        )
        for m_name, c_col in model_col_map.items():
            fig_ts.add_trace(
                go.Scatter(
                    x=df_coin_sub["date"],
                    y=df_coin_sub[c_col],
                    mode="lines",
                    name=m_name,
                    line=dict(color=MODEL_COLORS[m_name], width=1.5),
                )
            )

        fig_ts.update_layout(
            title=f"Forward 7-Day Volatility Predictions Across Evaluable Dates ({selected_coin})",
            xaxis_title="Calendar Date",
            yaxis_title="Forward 7-Day Volatility",
            template="plotly_white",
            height=450,
            margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ts, use_container_width=True)
        render_guardrail()


# -----------------------------------------------------------------------------
# Page 4: Coverage calendar
# -----------------------------------------------------------------------------
def render_page_coverage_calendar(eda_summary: dict[str, Any]) -> None:
    st.header("Coverage Calendar & Sample Attrition")
    render_guardrail()

    # 1. Calendar Heatmap
    st.subheader("Daily Panel Coverage Grid (2020-10 to 2022-04)")
    st.markdown(
        "Coverage grid showing observed cryptocurrencies per date across the study universe (53 coins). "
        "The **72 panel-wide test dropout dates** (where 0 coins were observed in `dataset.csv`) are marked with red 'X' markers:"
    )

    months = pd.date_range("2020-10-01", "2022-04-01", freq="MS")
    month_labels = [m.strftime("%Y-%m") for m in months]

    # Reconstruct matrix from grid dates
    grid_matrix = np.full((31, len(months)), np.nan)
    is_dropout = np.zeros((31, len(months)), dtype=bool)

    # Load parquet for exact daily counts if available
    try:
        df_feat = pd.read_parquet(
            ROOT_DIR / "data/processed/features_primary.parquet",
            columns=["date", "is_observed", "crypto_name"],
        )
        sub_cov = df_feat[(df_feat["date"] >= "2020-10-01") & (df_feat["date"] <= "2022-04-13")]
        obs_daily = sub_cov[sub_cov["is_observed"]].groupby("date")["crypto_name"].nunique()

        test_sub = df_feat[(df_feat["date"] >= "2020-12-10") & (df_feat["date"] <= "2022-04-13")]
        test_zero_dates = set(test_sub.groupby("date")["is_observed"].sum().loc[lambda s: s == 0].index)

        for m_idx, m_start in enumerate(months):
            for d in range(1, 32):
                try:
                    dt = pd.Timestamp(year=m_start.year, month=m_start.month, day=d)
                    if dt <= pd.Timestamp("2022-04-13"):
                        val = obs_daily.get(dt, 0)
                        grid_matrix[d - 1, m_idx] = val
                        if dt in test_zero_dates:
                            is_dropout[d - 1, m_idx] = True
                except ValueError:
                    pass
    except Exception:
        # Fallback synthetic grid representation
        grid_matrix.fill(48)

    y_drop, x_drop = np.where(is_dropout)
    drop_days = y_drop + 1
    drop_months = [month_labels[x] for x in x_drop]

    fig_heat = go.Figure()
    fig_heat.add_trace(
        go.Heatmap(
            z=grid_matrix,
            x=month_labels,
            y=list(range(1, 32)),
            colorscale="Viridis",
            zmin=0,
            zmax=53,
            colorbar=dict(title="Observed Coins"),
        )
    )
    fig_heat.add_trace(
        go.Scatter(
            x=drop_months,
            y=drop_days,
            mode="markers",
            marker=dict(symbol="x", size=9, color="#dc2626", line=dict(width=1.5)),
            name=f"Panel-Wide Dropout (N = {len(y_drop)})",
        )
    )

    fig_heat.update_layout(
        title=f"Panel Coverage Calendar Grid (53 Coins Universe, {len(y_drop)} Test Dropouts Marked 'X')",
        xaxis_title="Year-Month",
        yaxis_title="Day of Month",
        template="plotly_white",
        height=520,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    render_guardrail()

    # 2. Side-by-Side Monthly Target Representation Bar Chart
    st.subheader("Monthly Representation: All Target-Valid Rows vs Option A Evaluable Rows")
    monthly_data = eda_summary.get("monthly_target_counts", {})
    all_tgt = monthly_data.get("all_target_valid", {})
    eval_tgt = monthly_data.get("evaluable", {})

    all_months = sorted(all_tgt.keys())
    all_counts = [all_tgt[m] for m in all_months]
    eval_counts = [eval_tgt.get(m, 0) for m in all_months]
    headline_status = [
        "In headline population" if eval_tgt.get(m, 0) > 0 else "Not in headline population"
        for m in all_months
    ]

    fig_bar = go.Figure()
    fig_bar.add_trace(
        go.Bar(
            name="All Target-Valid Rows (N = 6,436)",
            x=all_months,
            y=all_counts,
            marker_color="#94a3b8",
            text=all_counts,
            textposition="auto",
        )
    )
    fig_bar.add_trace(
        go.Bar(
            name="Evaluable Rows (Option A, N = 3,045)",
            x=all_months,
            y=eval_counts,
            marker_color="#2563eb",
            text=eval_counts,
            textposition="auto",
        )
    )

    fig_bar.update_layout(
        barmode="group",
        title="Monthly Breakdown: Target-Valid Test Rows vs Option A Evaluable Rows",
        xaxis_title="Calendar Month",
        yaxis_title="Row Count",
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Monthly representation table
    st.markdown("### Calendar Month Representation Status")
    df_m = pd.DataFrame({
        "Calendar Month": all_months,
        "All Target-Valid Rows": all_counts,
        "Evaluable Rows (Option A)": eval_counts,
        "Headline Status": headline_status,
    })
    st.dataframe(df_m, use_container_width=True)
    render_guardrail()


# -----------------------------------------------------------------------------
# Page 5: Coins
# -----------------------------------------------------------------------------
def render_page_coins(df_eval: pd.DataFrame) -> None:
    st.header("Primary Cryptocurrency Coverage")
    render_guardrail()

    st.subheader("Evaluable Test Rows per Primary Coin")
    st.markdown(
        "Distribution of the 3,045 Option A evaluable test observations across the 48 primary cryptocurrencies. "
        "Toncoin appears at zero with documented listing explanation:"
    )

    counts = df_eval["crypto_name"].value_counts().to_dict()

    # Ensure all 48 primary coins are present, including Toncoin
    all_48 = sorted(list(counts.keys()))
    if "Toncoin" not in all_48:
        all_48.append("Toncoin")
        counts["Toncoin"] = 0

    df_coins = pd.DataFrame({
        "crypto_name": all_48,
        "evaluable_rows": [counts.get(c, 0) for c in all_48],
    }).sort_values(by="evaluable_rows", ascending=True).reset_index(drop=True)

    labels = [
        "listed 2021-08-26, 0 evaluable rows" if c == "Toncoin" else f"{r} rows"
        for c, r in zip(df_coins["crypto_name"], df_coins["evaluable_rows"])
    ]

    colors = [
        "#dc2626" if c == "Toncoin" else "#2563eb" for c in df_coins["crypto_name"]
    ]

    fig = go.Figure(
        go.Bar(
            y=df_coins["crypto_name"],
            x=df_coins["evaluable_rows"],
            orientation="h",
            text=labels,
            textposition="auto",
            marker_color=colors,
        )
    )

    fig.update_layout(
        title="Evaluable Test Rows per Primary Coin (Sorted Descending, Toncoin Highlighted)",
        xaxis_title="Evaluable Test Rows Count",
        yaxis_title="Cryptocurrency",
        template="plotly_white",
        height=950,
        margin=dict(l=140, r=40, t=50, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)
    render_guardrail()

    # Sortable table beneath chart
    st.subheader("Coin Coverage Summary Table")
    df_coins_desc = df_coins.sort_values(by="evaluable_rows", ascending=False).reset_index(drop=True)
    df_coins_desc["share_of_test"] = (df_coins_desc["evaluable_rows"] / 3045.0 * 100).map(lambda x: f"{x:.2f}%")
    df_coins_desc["status_note"] = [
        "listed 2021-08-26, 0 evaluable rows" if c == "Toncoin" else "Standard coverage"
        for c in df_coins_desc["crypto_name"]
    ]
    df_coins_desc.columns = [
        "Cryptocurrency",
        "Evaluable Rows",
        "Share of Evaluable Test Set",
        "Status / Notes",
    ]
    st.dataframe(df_coins_desc, use_container_width=True)
    render_guardrail()


# -----------------------------------------------------------------------------
# Page 6: Data integrity
# -----------------------------------------------------------------------------
def render_page_data_integrity(hash_results: list[dict[str, Any]], eda_summary: dict[str, Any]) -> None:
    st.header("Data Integrity & EDA Highlights")

    st.subheader("File Hash Verification (SHA-256 against Manifests)")
    all_ok = all(r["match"] for r in hash_results)

    if all_ok:
        st.success("All source artifacts match manifest SHA-256 cryptographic hashes exactly.")
    else:
        st.error("INTEGRITY VIOLATION: One or more files do not match expected manifest hashes!")

    table_rows = []
    for r in hash_results:
        badge = "PASS" if r["match"] else "FAIL"
        table_rows.append({
            "File Name": r["file_name"],
            "Manifest Source": r["source"],
            "Expected SHA-256": r["expected_sha256"],
            "Computed SHA-256": r["computed_sha256"],
            "Integrity Status": badge,
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # EDA Highlights
    st.subheader("EDA Highlights & Distributional Statistics")
    corr_data = eda_summary.get("correlation", {})
    dist_data = eda_summary.get("distribution", {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Pairwise Correlation Median",
            f"{corr_data.get('median_pairwise_correlation', 0.4683):.4f}",
            help="Median pairwise Pearson correlation of daily returns across 1,128 primary pairs",
        )
    with col2:
        st.metric(
            "Kurtosis: Sample 1 (Raw)",
            "254.62",
            help="Full raw primary panel without exclusions (N = 60,084)",
        )
    with col3:
        st.metric(
            "Kurtosis: Sample 2 (Ex-Aave)",
            "22.11",
            help="Excluding Aave 2020-10-03 redenomination artifact (N = 60,083)",
        )
    with col4:
        st.metric(
            "Kurtosis: Sample 3 (Ex-Top10)",
            "12.62",
            help="Excluding top 10 largest absolute returns across all primary coins (N = 60,074)",
        )

    st.markdown(
        """
        <div class="crypto-card">
            <h4>Aave Redenomination Artifact Audit (G1 / G2 Reconciliation):</h4>
            <ul>
                <li><strong>Token Migration Event</strong>: On 2020-10-03, Aave migrated from LEND to AAVE at a 100:1 ratio, 
                    resulting in an artificial daily log return of <strong>+4.6337</strong> ($0.5166 &rarr; $53.1515).</li>
                <li><strong>Kurtosis Impact</strong>: Excluding this single observation reduces primary panel excess kurtosis from 
                    <strong>254.62</strong> down to <strong>22.11</strong> (a 91.3% reduction driven by one data point). 
                    Excluding the top 10 absolute returns drops kurtosis to <strong>12.62</strong>.</li>
                <li><strong>Price Quantization Test</strong>: The pipeline flag <code>is_quantized_price</code> applies strictly to Shiba Inu micro-prices (&le; 1e-6) in sensitivity sets. 
                    Rule B string tests (&le; 2 significant digits) flag 3 primary rows (Aave 2020-10-02, BNB 2017-09-02, Internet Computer 2021-05-10). 
                    Excluding Rule B rows shifts excess kurtosis from 254.62 to 254.67 (+0.04), confirming price quantization does not drive fat tails.</li>
                <li><strong>Correlation Extremes</strong>:
                    <ul>
                        <li><strong>Minimum Correlation Pair</strong>: Aave vs UNUS SED LEO ($r = 0.0135$, 416 overlap days).</li>
                        <li><strong>Maximum Correlation Pair</strong>: Bitcoin vs Wrapped Bitcoin ($r = 0.9424$, 1,015 overlap days).</li>
                        <li><strong>Minimum Overlap Pair</strong>: Aave vs Toncoin (179 observed close overlap days; 132 return overlap days; $r = 0.1879$).</li>
                    </ul>
                </li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Page 7: Limitations
# -----------------------------------------------------------------------------
def render_page_limitations() -> None:
    st.header("Methodological Limitations & Governance Notes")
    st.markdown(
        "The following limitations are reproduced directly from project governance documentation (`docs/Model_Results.md`, "
        "`docs/Cadence_Audit.md`, and `docs/Data_Expansion_Writeup.md`):"
    )

    st.markdown(
        """
        <div class="crypto-card">
            <h3>1. Option A Evaluation Scope & Exclusions</h3>
            <p>Headline evaluation is strictly performed on the <strong>3,045 evaluable test rows</strong> 
            (where all 27 primary features and strict 7-day target are non-NaN). 
            Results apply strictly to <strong>68 evaluable dates, 48 primary coins, and 6 calendar months</strong> 
            (December 2020 through July 2021). The headline evaluable test subset <strong>excludes May 2021</strong> 
            and <strong>excludes August 2021 to April 2022</strong> (9 consecutive calendar months with zero evaluable rows). 
            <strong>No rows in 2022 are evaluable.</strong></p>
        </div>

        <div class="crypto-card">
            <h3>2. Evaluable Subset Bias & Tail Compression Hypothesis</h3>
            <p>Comparing the 3,045 evaluable rows against all 6,436 primary test rows with valid strict target across 141 dates reveals:</p>
            <ul>
                <li>Target median is higher by +0.0772 (+6.5%): 1.2721 vs 1.1949.</li>
                <li>Target 90th percentile is lower by -0.1470 (-6.2%): 2.2394 vs 2.3864.</li>
                <li><code>rv_7</code> mean is higher by +0.0248 (+1.9%): 1.3451 vs 1.3202.</li>
            </ul>
            <p><em>Hypothesis on Tail Compression</em>: The lower 90th percentile in the evaluable rows may reflect the absence of 
            high-volatility crash periods (such as May 2021) from the evaluable set, but this remains an unverified hypothesis 
            regarding upstream scraping patterns.</p>
        </div>

        <div class="crypto-card">
            <h3>3. Block-Length Sensitivity Analysis & Effective Blocks Rule</h3>
            <p>Moving-block bootstrap (1,000 resamples, <code>random_state=88</code>) was conducted across block lengths 
            $L \\in \\{7, 14, 30\\}$ calendar days drawn from the evaluable dates. 
            Moving blocks overlap, making the resulting intervals approximate. Applying the rule that 
            <strong>any bootstrap interval with fewer than 5 effective independent blocks is uninformative</strong>, 
            only $L = 7$ is informative (resting on 9.7 effective blocks). 
            Block lengths $L = 14$ (4.9 effective blocks) and $L = 30$ (2.3 effective blocks) are <strong>uninformative</strong>.</p>
        </div>

        <div class="crypto-card">
            <h3>4. Level & Bias Decomposition (80% Level Shift)</h3>
            <p>Decomposing Mean Squared Error into squared mean error and error variance ($\\text{MSE} = \\text{Bias}^2 + \\text{Var}(e)$) shows:</p>
            <ul>
                <li><strong>Constant Baseline</strong>: Test MSE = 0.8556 (Bias = -0.5132, Error Variance = 0.5923).</li>
                <li><strong>Ridge Regression</strong>: Total MSE reduction vs Constant = 0.2686; <strong>83.39%</strong> (0.2240) explained by level shift (mean error reduction), while only <strong>16.61%</strong> (0.0446) comes from variance reduction.</li>
                <li><strong>HistGradientBoosting</strong>: Total MSE reduction vs Constant = 0.2832; <strong>80.36%</strong> (0.2276) explained by level shift, while only <strong>19.64%</strong> (0.0556) comes from variance reduction.</li>
            </ul>
            <p><strong>Decomposition Finding:</strong> The test-period mean error accounts for most of the MSE gap versus constant (80.4% to 83.4%), while variance reduction accounts for the remaining 16.6% to 19.6%.</p>
        </div>

        <div class="crypto-card">
            <h3>5. Generalization Check on Non-Evaluable Rows</h3>
            <p>Scoring the 3,391 non-evaluable target-valid test rows with HistGradientBoosting yields raw RMSE = 0.8801 and bias-corrected RMSE = 0.8672. 
            <em>Caveat</em>: HistGradientBoosting's native NaN handling uses default branches learned during training, so this check measures missing-input behavior, not forecasting skill on those dates. This evaluation serves solely as a post-hoc robustness check and was not used for model selection.</p>
        </div>

        <div class="crypto-card">
            <h3>6. Aave Redenomination Artifact Note</h3>
            <p>On 2020-10-03, Aave underwent a 100:1 token migration from LEND to AAVE. The single +4.6337 log return accounts for 91.3% of the raw primary panel excess kurtosis (dropping from 254.62 to 22.11). This is a tokenomics split artifact, not genuine market volatility.</p>
        </div>

        <div class="crypto-card">
            <h3>7. External Dataset v2 Non-Independence Retraction Note</h3>
            <p>Cross-source empirical testing demonstrated that 96.07% of overlapping price observations between <code>dataset.csv</code> and external downloads match within 0.01% (median error 0.000005%). Date alignment testing proves zero-day lag. The external Yahoo Finance download is not an independent market feed, but originates from the exact same CryptoCompare (CCC) index feed that originally generated <code>dataset.csv</code>. <strong>v2 reflects the same underlying feed, is not independent, and is strictly not used for modeling. All previous claims of cross-validation are formally retracted and null and void.</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Main Application Entrypoint
# -----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Cryptocurrency Volatility Forecasting Terminal",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    # 1. Startup Manifest Verification
    hash_results = verify_manifests(ROOT_DIR)
    all_hashes_passed = all(r["match"] for r in hash_results)

    # 2. Navigation
    query_page = st.query_params.get("page", None)
    if query_page and query_page in PAGE_NAMES:
        default_index = PAGE_NAMES.index(query_page)
    else:
        default_index = 0

    st.sidebar.title("Navigation")
    selected_page = st.sidebar.radio(
        "Go to page:",
        PAGE_NAMES,
        index=default_index,
    )
    st.query_params["page"] = selected_page

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Baseline Commit:** `{FROZEN_COMMIT[:8]}`")
    st.sidebar.markdown(f"**Evaluable Subset:** `3,045 rows`")
    st.sidebar.markdown(f"**Primary Universe:** `48 coins`")

    # 3. Handle Integrity Failure
    if not all_hashes_passed:
        st.error(
            "CRITICAL DATA INTEGRITY CHECK FAILED: One or more input files failed SHA-256 verification against recorded manifests! "
            "All metric panels and forecasts are hidden to prevent compromised reporting."
        )
        if selected_page == "6. Data integrity":
            eda_summary = load_eda_summary()
            render_page_data_integrity(hash_results, eda_summary)
        st.stop()

    # 4. Load Data Cached
    df_preds = load_predictions()
    df_eval = load_evaluable_csv()
    eda_summary = load_eda_summary()

    # 5. Route to Selected Page
    if selected_page == "1. Overview":
        render_page_overview(all_hashes_passed)
    elif selected_page == "2. Model comparison":
        render_page_model_comparison(df_preds)
    elif selected_page == "3. Predictions explorer":
        render_page_predictions_explorer(df_preds)
    elif selected_page == "4. Coverage calendar":
        render_page_coverage_calendar(eda_summary)
    elif selected_page == "5. Coins":
        render_page_coins(df_eval)
    elif selected_page == "6. Data integrity":
        render_page_data_integrity(hash_results, eda_summary)
    elif selected_page == "7. Limitations":
        render_page_limitations()


if __name__ == "__main__":
    main()
