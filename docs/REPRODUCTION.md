# Independent Reproduction Audit Report

This report documents the clean-room reproduction of the Crypto Volatility Prediction project from a fresh clone outside the primary workspace, following strict reproducibility protocol guidelines.

---

## 1. P0 — Clean Clone Verification

- **Original Repository Path**: `/home/legion/Documents/pw_crypto/crypto-volatility-prediction`
- **Clone Destination**: `/tmp/repro_check`
- **HEAD Commit Hash (Original)**: `286aa7a164b532b3bb4f0d53a404202242728c6c`
- **HEAD Commit Hash (Clone)**: `286aa7a164b532b3bb4f0d53a404202242728c6c`
- **Commit Verification**: Exact match (`git rev-parse HEAD` matched on both).
- **Raw Input Tracking Audit**:
  - `data/raw/dataset.csv`: Tracked in Git (`git ls-files` confirmed).
  - `data/raw/external/*.json` (53 raw coin JSON files): Tracked in Git.
  - `data/raw/external/MANIFEST.csv`: Tracked in Git.
  - `data/raw/external/external_dataset_raw.csv`: Tracked in Git.
  - No raw input is untracked or git-ignored.

---

## 2. P1 — Portability Scan and Fixes

### Absolute Paths and References
A comprehensive scan was conducted across `src/`, `tests/`, `scripts/`, and `Makefile` for absolute paths (`/home/`, `/Users/`, Windows drives), usernames, or references outside the repository:
1. **`scripts/run_u2_mutations.py:7`**:
   - *Original*: `PYTHON = "/home/legion/Documents/pw_crypto/.venv/bin/python"`
   - *Fix*: Made relative to repo root: `PYTHON = ".venv/bin/python"`.
2. **`Makefile:4`**:
   - *Original*: `UV := $(shell which uv 2>/dev/null || echo /home/legion/.local/bin/uv)`
   - *Fix*: Portable executable discovery: `UV := $(shell which uv 2>/dev/null || echo uv)`.
3. **`Makefile` venv initialization timing**:
   - In Makefile `setup`, ensured dependency installation targets `.venv/bin/python` directly upon creation.

### Network Call Audit
- Scanned codebase (`src/`, `tests/`, `scripts/`, `Makefile`) for `requests`, `urllib`, `httpx`, `yfinance`, `urlopen`, `socket`, `http.client`, `aiohttp`.
- **Results**: Exactly zero network calls outside `src/download_external.py`.
- **Make Target Verification**: `src/download_external.py` is not invoked by any Makefile target (`help`, `setup`, `preprocess`, `features`, `test`, `clean`, `train`, `eda`, `app`). The entire pipeline operates offline using local raw datasets.

---

## 3. P2 — Environment Specification

A fresh virtual environment was provisioned inside the clone at `/tmp/repro_check/.venv` using Python 3.12 (`CPython 3.12.15`).

### Package Pinning and Version Audit

| Package | `requirements.txt` Specification | Installed Version (`.venv`) | Status |
| :--- | :--- | :--- | :--- |
| **`pandas`** | `==3.1.1` | `3.1.1` | Match (Pinned) |
| **`numpy`** | `==2.5.5` | `2.5.5` | Match (Pinned) |
| **`scikit-learn`** | `==1.9.1` | `1.9.1` | Match (Pinned) |
| **`pyarrow`** | `==26.0.1` | `26.0.1` | Match (Pinned) |
| **`pytest`** | `==9.2.0` | `9.2.0` | Match (Pinned) |
| `xgboost` | `==3.4.1` | `3.4.1` | Match (Pinned) |
| `lightgbm` | `==4.7.0` | `4.7.0` | Match (Pinned) |
| `optuna` | `==5.1.0` | `5.1.0` | Match (Pinned) |
| `shap` | `==0.54.1` | `0.54.1` | Match (Pinned) |
| `streamlit` | `==1.67.0` | `1.67.0` | Match (Pinned) |
| `plotly` | `==7.1.0` | `7.1.0` | Match (Pinned) |
| `joblib` | `==1.6.0` | `1.6.0` | Match (Pinned) |

*Conclusion*: 100% of dependencies are strictly pinned with `==`. Zero unpinned or mismatched packages.

### Makefile Target Audit

| Target | Defined Status | Description / Command |
| :--- | :--- | :--- |
| `help` | Defined | Displays help text for available make targets |
| `setup` | Defined | Creates `.venv` with Python 3.12 and installs dependencies |
| `preprocess` | Defined | Runs `python -m src.data_preprocessing` |
| `features` | Defined | Runs `python -m src.feature_engineering` |
| `train` | Defined | Runs `python -m src.model_training` |
| `test` | Defined | Runs `pytest -v tests/` |
| `clean` | Defined | Removes caches, pycache, and artifacts |
| `eda` | Defined (Placeholder) | Echoes placeholder message for future Phase 2 |
| `app` | Defined (Placeholder) | Runs `streamlit run app/app.py` |

---

## 4. P3 — Pipeline Execution and Runtimes

The pipeline targets were executed sequentially inside `/tmp/repro_check`:

| Step / Make Target | Command | Wall Clock Time | User CPU Time | System CPU Time | Peak RSS (Memory) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `make preprocess`** | `python -m src.data_preprocessing` | **3.27 s** | 4.06 s | 0.17 s | 239 MB | SUCCESS |
| **2. `make features`** | `python -m src.feature_engineering` | **1.75 s** | 2.58 s | 0.38 s | 268 MB | SUCCESS |
| **3. `make train`** | `python -m src.model_training` | **11.25 s** | 34.89 s | 0.79 s | 465 MB | SUCCESS |

---

## 5. P4 — Artifact Hashes and Content Verification

SHA-256 hashes were calculated on output artifacts generated in `/tmp/repro_check` and compared against the registered project manifests (`MANIFEST_v1.csv` and `MANIFEST_features.csv`).

| File | Registered Manifest SHA-256 | Clone Generated SHA-256 | Identity Status | Content Comparison |
| :--- | :--- | :--- | :--- | :--- |
| `cleaned_crypto_data.parquet` | `4eab84e3754aee9605826aaa426b477b6f9a91d45aab5db563a47acaad972a3d` | `4eab84e3754aee9605826aaa426b477b6f9a91d45aab5db563a47acaad972a3d` | **Byte-identical** | Exact match (73,971 rows × 19 cols) |
| `features_primary.parquet` | `a3e1042e452f01aaa1e6adb974cb4c025300c95f2baf58bf09d9e21d3695c33a` | `a3e1042e452f01aaa1e6adb974cb4c025300c95f2baf58bf09d9e21d3695c33a` | **Byte-identical** | Exact match (67,650 rows × 48 cols) |
| `evaluable_test_primary.csv` | `896a7d906fbc6ca2ae2675effb4497b0cce3ca1667f996a1d77d48815f19db95` | `896a7d906fbc6ca2ae2675effb4497b0cce3ca1667f996a1d77d48815f19db95` | **Byte-identical** | Exact match (3,045 rows × 49 cols) |
| `predictions_test_primary.csv` | *(Original repo)* `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69` | `c8878ff791b0dee233d70200f68a6455bd796d9f26ac98874ef2c6fcdee71d69` | **Byte-identical** | Exact match (3,045 rows × 18 cols) |

*Conclusion*: All core processed datasets and evaluation tables reproduced with **bit-level byte-identical fidelity**. No manifest updates were required or made.

---

## 6. P5 — Automated Test Suite Reproduction

`make test` was executed across both environments:

| Environment | Test Command | Tests Run | Passed | Failed | Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Clone (`/tmp/repro_check`)** | `make test` | 62 | **62** | 0 | 21.65 s |
| **Original Repo (`pw_crypto/...`)** | `make test` | 62 | **62** | 0 | 20.69 s |

- All 22 test items in `test_data_preprocessing.py`: **PASSED**
- All 17 test items in `test_external_data.py`: **PASSED**
- All 15 test items in `test_features.py`: **PASSED**
- All 8 test items in `test_models.py`: **PASSED**
- **Total: 62 passed in both locations.**
