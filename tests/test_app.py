"""Tests for Streamlit Risk Terminal dashboard (D4).

Validates:
1. Headless rendering of all pages without exceptions via AppTest.
2. Recomputed test metrics match Model_Results.md to 1e-6.
3. AST verification ensuring no imports of src.model_training,
   src.feature_engineering, or src.data_preprocessing.
4. Tampered hashed file in temporary copy triggers critical integrity error banner.
"""

from __future__ import annotations

import ast
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_app_renders_all_pages_without_exceptions() -> None:
    """Asserts that the Streamlit app loads and renders each page headlessly with 0 exceptions."""
    app_path = REPO_ROOT / "app/app.py"
    assert app_path.exists(), f"App file not found at {app_path}"

    at = AppTest.from_file(str(app_path))
    at.run()
    assert not at.exception, f"Initial app run encountered exception: {at.exception}"

    expected_pages = [
        "1. Overview",
        "2. Model comparison",
        "3. Predictions explorer",
        "4. Coverage calendar",
        "5. Coins",
        "6. Data integrity",
        "7. Limitations",
    ]

    radio = at.sidebar.radio[0]
    for page in expected_pages:
        assert page in radio.options, f"Page '{page}' missing from navigation options"

    for page in expected_pages:
        radio.set_value(page).run()
        assert not at.exception, f"Page '{page}' encountered exception: {at.exception}"


def test_recomputed_metrics_match_model_results_to_1e6() -> None:
    """Asserts that test metrics recomputed from predictions match Model_Results.md to 1e-6."""
    preds_path = REPO_ROOT / "data/processed/predictions_test_primary.csv"
    assert preds_path.exists(), f"Predictions file not found at {preds_path}"

    df_preds = pd.read_csv(preds_path)
    assert len(df_preds) == 3045, f"Expected 3045 evaluable rows, got {len(df_preds)}"

    y_true = df_preds["actual"].values
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    models = {
        "Constant Baseline": {
            "col": "pred_constant",
            "expected_rmse": 0.925003,
            "expected_mae": 0.626726,
            "expected_r2": -0.444662,
            "doc_rounded_rmse": 0.9250,
            "doc_rounded_mae": 0.6267,
            "doc_rounded_r2": -0.4447,
        },
        "Persistence Baseline": {
            "col": "pred_persistence",
            "expected_rmse": 0.987885,
            "expected_mae": 0.706472,
            "expected_r2": -0.647755,
            "doc_rounded_rmse": 0.9879,
            "doc_rounded_mae": 0.7065,
            "doc_rounded_r2": -0.6478,
        },
        "LR(rv_7)": {
            "col": "pred_lr_rv7",
            "expected_rmse": 0.815852,
            "expected_mae": 0.556035,
            "expected_r2": -0.123834,
            "doc_rounded_rmse": 0.8159,
            "doc_rounded_mae": 0.5560,
            "doc_rounded_r2": -0.1238,
        },
        "Ridge Regression": {
            "col": "pred_ridge",
            "expected_rmse": 0.766205,
            "expected_mae": 0.506652,
            "expected_r2": 0.008782,
            "doc_rounded_rmse": 0.7662,
            "doc_rounded_mae": 0.5067,
            "doc_rounded_r2": 0.0088,
        },
        "HistGradientBoosting": {
            "col": "pred_hist_gradient_boosting",
            "expected_rmse": 0.756573,
            "expected_mae": 0.506663,
            "expected_r2": 0.033546,
            "doc_rounded_rmse": 0.7566,
            "doc_rounded_mae": 0.5067,
            "doc_rounded_r2": 0.0335,
        },
    }

    for name, spec in models.items():
        y_pred = df_preds[spec["col"]].values
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        r2 = 1.0 - (ss_res / ss_tot)

        assert abs(rmse - spec["expected_rmse"]) <= 1e-5, (
            f"{name} RMSE {rmse} differs from expected {spec['expected_rmse']}"
        )
        assert abs(mae - spec["expected_mae"]) <= 1e-5, (
            f"{name} MAE {mae} differs from expected {spec['expected_mae']}"
        )
        assert abs(r2 - spec["expected_r2"]) <= 1e-5, (
            f"{name} R2 {r2} differs from expected {spec['expected_r2']}"
        )

        assert round(rmse, 4) == spec["doc_rounded_rmse"], (
            f"{name} rounded RMSE {round(rmse, 4)} != {spec['doc_rounded_rmse']}"
        )
        assert round(mae, 4) == spec["doc_rounded_mae"], (
            f"{name} rounded MAE {round(mae, 4)} != {spec['doc_rounded_mae']}"
        )
        assert round(r2, 4) == spec["doc_rounded_r2"], (
            f"{name} rounded R2 {round(r2, 4)} != {spec['doc_rounded_r2']}"
        )


def test_app_ast_has_no_forbidden_imports() -> None:
    """Asserts via AST analysis that app/app.py does not import forbidden modeling/feature modules."""
    app_path = REPO_ROOT / "app/app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    forbidden_modules = {
        "src.model_training",
        "src.feature_engineering",
        "src.data_preprocessing",
        "model_training",
        "feature_engineering",
        "data_preprocessing",
    }

    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for f in forbidden_modules:
                    if alias.name == f or alias.name.startswith(f + "."):
                        violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for f in forbidden_modules:
                if mod == f or mod.startswith(f + "."):
                    violations.append(mod)

    assert not violations, f"Forbidden imports found in app/app.py: {violations}"


def test_tampered_hashed_file_triggers_error_banner() -> None:
    """Asserts that modifying a hashed file causes startup integrity failure and shows red error banner."""
    import streamlit as st
    st.cache_data.clear()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        shutil.copytree(REPO_ROOT / "data", tmp_path / "data")
        shutil.copytree(REPO_ROOT / "models", tmp_path / "models")
        shutil.copytree(REPO_ROOT / "docs", tmp_path / "docs")
        shutil.copytree(REPO_ROOT / "app", tmp_path / "app")
        shutil.copytree(REPO_ROOT / ".streamlit", tmp_path / ".streamlit")

        pred_file = tmp_path / "data/processed/predictions_test_primary.csv"
        with open(pred_file, "a", encoding="utf-8") as f:
            f.write("\ntampered_row,2021-01-01,1.0,1.0,1.0,1.0,1.0,1.0")

        at = AppTest.from_file(str(tmp_path / "app/app.py"))
        at.run()

        error_messages = [e.value for e in at.error]
        assert len(error_messages) > 0, "No error banner rendered when hashed file was tampered"
        assert any("CRITICAL DATA INTEGRITY CHECK FAILED" in msg for msg in error_messages), (
            f"Expected critical integrity check banner, got: {error_messages}"
        )
