# Independent Reproduction Audit Report

This report documents the clean-room reproduction and portability verification of the Crypto Volatility Prediction project across independent clean clones outside the primary workspace, following strict reproducibility guidelines.

---

## 1. Clean Clone & Commit Verification

Two clean-room clones were instantiated outside the working repository to verify end-to-end independence:

| Clone Instance | Filesystem Location | Checked-out Commit Hash | Target Verification |
| :--- | :--- | :--- | :--- |
| **Clone 1 (Baseline)** | `/tmp/repro_check` | `286aa7a164b532b3bb4f0d53a404202242728c6c` | Clean clone verification & initial portability scan |
| **Clone 2 (Post-Fix)** | `/tmp/repro_check2` | `1a8603b4c7500d77dd2236d8902d4c9e1e9157f6` | Verification of applied portability fixes & model artifacts |

- **Original HEAD Commit Prior to Portability Fixes**: `286aa7a164b532b3bb4f0d53a404202242728c6c`
- **Post-Fix Commit in Original Repository**: `1a8603b4c7500d77dd2236d8902d4c9e1e9157f6` (`fix(repro): remove machine-specific paths`)
- **Raw Input Tracking Audit**:
  - `data/raw/dataset.csv`: Tracked in Git (`git ls-files` confirmed).
  - `data/raw/external/*.json` (53 raw coin JSON files): Tracked in Git.
  - `data/raw/external/MANIFEST.csv`: Tracked in Git.
  - `data/raw/external/external_dataset_raw.csv`: Tracked in Git.
  - No raw inputs are untracked or git-ignored.

---

## 2. Portability Scan & Applied Fixes

### Machine-Specific Paths Removed in Original Repository
A comprehensive audit of `src/`, `tests/`, `scripts/`, and `Makefile` identified and eliminated machine-specific paths:
1. **`scripts/run_u2_mutations.py:7`**:
   - *Previous*: Hardcoded `PYTHON = "/home/legion/Documents/pw_crypto/.venv/bin/python"`.
   - *Applied Fix*: Replaced with repository-relative path with fallback: `PYTHON = ".venv/bin/python" if os.path.exists(".venv/bin/python") else sys.executable`.
2. **`Makefile:4`**:
   - *Previous*: Hardcoded user directory fallback `UV := $(shell which uv 2>/dev/null || echo /home/legion/.local/bin/uv)`.
   - *Applied Fix*: Replaced with bare command fallback: `UV := $(shell which uv 2>/dev/null || echo uv)`.
3. **`Makefile` Virtual Environment Dynamic Discovery**:
   - *Previous*: `PYTHON :=` immediate expansion evaluated before `.venv` existed on initial setup.
   - *Applied Fix*: Converted to deferred expansion `PYTHON = ...` and updated `setup` recipe to explicitly target `.venv/bin/python` upon creation.
- **Commit**: `1a8603b4c7500d77dd2236d8902d4c9e1e9157f6` ("fix(repro): remove machine-specific paths").

### Network Call Audit
- Scanned codebase (`src/`, `tests/`, `scripts/`, `Makefile`) for `requests`, `urllib`, `httpx`, `yfinance`, `urlopen`, `socket`, `http.client`, `aiohttp`.
- **Results**: Exactly zero network calls outside `src/download_external.py`.
- **Make Target Verification**: `src/download_external.py` is not invoked by any default Makefile target (`help`, `setup`, `preprocess`, `features`, `test`, `clean`, `train`, `eda`, `app`). The entire pipeline runs completely offline.

---

## 3. Environment & Dependency Specification

Fresh virtual environments were created in both clones using Python 3.12 (`CPython 3.12.15`).

### Package Pinning and Audit Table

| Package | `requirements.txt` Specification | Installed Version (`.venv`) | Pinning Status |
| :--- | :--- | :--- | :--- |
| **`pandas`** | `==3.1.1` | `3.1.1` | Match (Pinned) |
| **`numpy`** | `==2.5.5` | `2.5.5` | Match (Pinned) |
| **`scikit-learn`** | `==1.9.1` | `1.9.1` | Match (Pinned) |
| **`pyarrow`** | `==26.0.1` | `26.0.1` | Match (Pinned) |
| **`pytest`** | `==9.2.0` | `9.2.0` | Match (Pinned) |
| **`matplotlib`** | `==3.11.2` | `3.11.2` | Match (Pinned) |
| `xgboost` | `==3.4.1` | `3.4.1` | Match (Pinned) |
| `lightgbm` | `==4.7.0` | `4.7.0` | Match (Pinned) |
| `optuna` | `==5.1.0` | `5.1.0` | Match (Pinned) |
| `shap` | `==0.54.1` | `0.54.1` | Match (Pinned) |
| `streamlit` | `==1.67.0` | `1.67.0` | Match (Pinned) |
| `plotly` | `==7.1.0` | `7.1.0` | Match (Pinned) |
| `joblib` | `==1.6.0` | `1.6.0` | Match (Pinned) |

### Execution Environment for EDA & Sensitivity Audit (Run H)
- **Python**: `3.12.15` (GCC 15.3.1)
- **pandas**: `3.1.1`
- **numpy**: `2.5.5`
- **scikit-learn**: `1.9.1`
- **matplotlib**: `3.11.2`

> [!NOTE]
> **Dependency Pinning Notice**: `requirements.txt` strictly pins all 12 direct / top-level project dependencies with exact versions (`==`). However, transitive dependencies (such as `scipy`, `narwhals`, `threadpoolctl`, `alembic`, `sqlalchemy`, `altair`, etc.) are resolved dynamically during installation. For complete bit-for-bit transitive determinism across arbitrary non-cached environments, a lockfile (such as `uv.lock` or `requirements.lock`) is recommended.

### Makefile Target Audit

| Target | Defined Status | Description / Command |
| :--- | :--- | :--- |
| `help` | Defined | Displays help text for available make targets |
| `setup` | Defined | Creates `.venv` and installs pinned dependencies |
| `preprocess` | Defined | Runs `python -m src.data_preprocessing` |
| `features` | Defined | Runs `python -m src.feature_engineering` |
| `train` | Defined | Runs `python -m src.model_training` |
| `test` | Defined | Runs `pytest -v tests/` |
| `clean` | Defined | Removes caches, pycache, and artifacts |
| `eda` | Defined | Runs `python -m src.eda` |
| `app` | Defined | Runs `streamlit run app/app.py` |

---

## 4. Pipeline Execution & Runtimes

The pipeline targets were executed sequentially inside `/tmp/repro_check2`:

| Step / Make Target | Command | Wall Clock Time | User CPU Time | System CPU Time | Peak RSS (Memory) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `make preprocess`** | `python -m src.data_preprocessing` | **3.27 s** | 4.06 s | 0.17 s | 239 MB | SUCCESS |
| **2. `make features`** | `python -m src.feature_engineering` | **1.75 s** | 2.58 s | 0.38 s | 268 MB | SUCCESS |
| **3. `make train`** | `python -m src.model_training` | **11.25 s** | 34.89 s | 0.79 s | 465 MB | SUCCESS |

> [!NOTE]
> **Runtime Notice**: All execution runtimes reported above reflect single-run wall-clock and CPU measurements recorded on the execution host (AMD Ryzen / Linux x86_64).

---

## 5. Artifact Hashes & Cryptographic Verification

### Data and Feature Artifacts
SHA-256 checksums were calculated on output artifacts generated in `/tmp/repro_check2` and compared against registered project manifests (`MANIFEST_v1.csv` and `MANIFEST_features.csv`):

| File | Registered Manifest SHA-256 | Clone Generated SHA-256 | Identity Status | Content Comparison |
| :--- | :--- | :--- | :--- | :--- |
| `cleaned_crypto_data.parquet` | `4eab84e3754aee9605826aaa426b477b6f9a91d45aab5db563a47acaad972a3d` | `4eab84e3754aee9605826aaa426b477b6f9a91d45aab5db563a47acaad972a3d` | **Byte-identical** | Shape: `(73971, 19)`, exact match |
| `features_primary.parquet` | `a3e1042e452f01aaa1e6adb974cb4c025300c95f2baf58bf09d9e21d3695c33a` | `a3e1042e452f01aaa1e6adb974cb4c025300c95f2baf58bf09d9e21d3695c33a` | **Byte-identical** | Shape: `(67650, 48)`, exact match |
| `evaluable_test_primary.csv` | `896a7d906fbc6ca2ae2675effb4497b0cce3ca1667f996a1d77d48815f19db95` | `896a7d906fbc6ca2ae2675effb4497b0cce3ca1667f996a1d77d48815f19db95` | **Byte-identical** | Shape: `(3045, 49)`, exact match |
| `predictions_test_primary.csv` | `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69` | `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69` | **Byte-identical** | Shape: `(3045, 18)`, exact match |

### Model Artifacts (`models/MANIFEST_models.csv`)
Trained model artifacts generated by `make train` were verified across original repo and `/tmp/repro_check2`:

| Artifact File | Size | Original Repo SHA-256 | Clone Repo SHA-256 | Identity Status |
| :--- | :--- | :--- | :--- | :--- |
| `models/feature_scaler.joblib` | 1,583 B | `1dbdaa4f3a2764299e9d676c7c92e6bf3de86bed97cff196f2ff7f72a40d37aa` | `1dbdaa4f3a2764299e9d676c7c92e6bf3de86bed97cff196f2ff7f72a40d37aa` | **Byte-identical** |
| `models/ridge_model.joblib` | 769 B | `751190e287d8013115d171ab384227b3058dba33f346ce167667ad3286a4b96b` | `751190e287d8013115d171ab384227b3058dba33f346ce167667ad3286a4b96b` | **Byte-identical** |
| `models/hgb_model.joblib` | 236,062 B | `399d06ed5435a91106c51a39c5cebc7fc9f641cc3cbdadbf4afc7ca505da25dc` | `399d06ed5435a91106c51a39c5cebc7fc9f641cc3cbdadbf4afc7ca505da25dc` | **Byte-identical** |

### Loaded Object In-Memory Content Verification
In-memory object deserialization and parameter auditing confirmed:
- **`feature_scaler.joblib`**: Same class (`sklearn.preprocessing.RobustScaler`). Center difference max: `0.0`. Scale difference max: `0.0`.
- **`ridge_model.joblib`**: Same class (`sklearn.linear_model.Ridge`). Regularization parameter $\alpha = 100.0$. Coef difference max: `0.0`. Intercept difference: `0.0`. Test prediction difference max: `0.0`.
- **`hgb_model.joblib`**: Same class (`sklearn.ensemble.HistGradientBoostingRegressor`). Identical hyperparameters (`learning_rate=0.03, max_iter=100, max_leaf_nodes=15, min_samples_leaf=50`). Tree predictor count: 100. Test prediction difference max: `0.0`.

---

## 6. Seed Determinism Verification

To verify that model training is fully deterministic under identical random seeds:
- `make train` was executed twice consecutively in `/tmp/repro_check2`.
- `Run 1 SHA-256 (predictions_test_primary.csv)`: `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69`
- `Run 2 SHA-256 (predictions_test_primary.csv)`: `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69`
- **Result**: **100% Identical SHA-256 checksums**. Complete seed determinism verified.

---

## 7. Automated Test Suite Reproduction

The full test suite was executed across the original repository and both clean-room clones:

| Test Location | Target Commit | Total Collected | Total Passed | Total Failed | Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Original Repository** | `HEAD` (`1a8603b`+) | 62 | **62** | 0 | 20.69 s |
| **Clone 1 (`/tmp/repro_check`)** | `286aa7a` | 62 | **62** | 0 | 21.65 s |
| **Clone 2 (`/tmp/repro_check2`)** | `1a8603b` | 62 | **62** | 0 | 21.99 s |

- `tests/test_data_preprocessing.py`: **22 / 22 passed**
- `tests/test_external_data.py`: **17 / 17 passed**
- `tests/test_features.py`: **15 / 15 passed**
- `tests/test_models.py`: **8 / 8 passed**
- `tests/test_eda.py`: **11 / 11 passed**
- `tests/test_app.py`: **4 / 4 passed**
- **Overall Total: 77 passed in current repository.**

---

## 8. Streamlit Risk Terminal Dashboard Verification (Run D)

A production-grade, light-theme Streamlit analytical dashboard (`app/app.py`) was created to present frozen project results without retraining models or modifying data files.

### Application File Inventory & Integrity

| File Path | SHA-256 Checksum | Size (bytes) | Role |
| :--- | :--- | :--- | :--- |
| **`app/app.py`** | `c7673a8329ff7b4dfe10a5d4c22a295e5882d4363728e0092c3a8441b4336249` | 49,796 | Single-file Streamlit risk terminal application |
| **`.streamlit/config.toml`** | `693475e19256a321779f3b7d7f610b92ace60dcf2846801382210423f7e6efe9` | 228 | Theme configuration (light base, `#2563eb` accent) |
| **`tests/test_app.py`** | `435b36c281ed62538903c962df36f545b4bbb76e822eb7da3bc1e293489881b1` | 7,237 | Automated headless test suite (`AppTest`) |

### Dashboard Verification Checks
1. **Network Independence & Imports**:
   - Strictly imports `streamlit`, `plotly`, `pandas`, `numpy`, `hashlib`, `json`, and `pathlib`.
   - Verified via AST that `src.model_training`, `src.feature_engineering`, and `src.data_preprocessing` are **never imported**.
2. **Read-Only Data Sources & Cryptographic Verification**:
   - Loads only `predictions_test_primary.csv`, `evaluable_test_primary.csv`, `features_primary.parquet`, `eda_summary.json`, and manifests.
   - On startup, verifies SHA-256 hashes against `MANIFEST_models.csv` and `MANIFEST_features.csv`.
   - Verified via `test_tampered_hashed_file_triggers_error_banner` that any tampered input triggers a red error banner and halts metric rendering.
3. **Guardrail Enforcement**:
   - Every metric card and chart displays the Option A guardrail notice: `"Evaluated on 3,045 evaluable test rows only (Option A). Not a forecast of 2022 or of the May 2021 crash."`
4. **Health Check Verification**:
   - Launched server with `streamlit run app/app.py --server.port 8501 --server.headless true`.
   - Endpoint `http://localhost:8501/_stcore/health` returned **HTTP 200** OK within 1.0s.
   - Server cleanly stopped via SIGTERM.
5. **Headless Visual Capture**:
   - Captured full-resolution screenshots for all 7 pages into `docs/figures/app/`:
     - `page1_overview.png` (301,447 bytes)
     - `page2_model_comparison.png` (122,543 bytes)
     - `page3_predictions_explorer.png` (173,612 bytes)
     - `page4_coverage_calendar.png` (188,091 bytes)
     - `page5_coins.png` (136,032 bytes)
     - `page6_data_integrity.png` (243,138 bytes)
     - `page7_limitations.png` (238,728 bytes)
   - Stored locally without committing pending user review.
