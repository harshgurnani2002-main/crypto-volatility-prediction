.PHONY: setup preprocess features test clean train eda app help

PYTHON = $(shell if [ -f .venv/bin/python ]; then echo .venv/bin/python; elif [ -f ../.venv/bin/python ]; then echo ../.venv/bin/python; else echo python3; fi)
UV := $(shell which uv 2>/dev/null || echo uv)

help:
	@echo "Available commands:"
	@echo "  make setup      : Create virtual environment and install dependencies"
	@echo "  make preprocess : Ingest raw data, clean, and export processed Parquet"
	@echo "  make features   : Build leak-free features (primary group → features_primary.parquet)"
	@echo "  make test       : Run comprehensive pytest test suite"
	@echo "  make clean      : Remove build artifacts, caches, and temp files"
	@echo "  make train      : (Phase 4 placeholder) Train and tune models"
	@echo "  make eda        : (Phase 2 placeholder) Generate EDA reports"
	@echo "  make app        : (Phase 6 placeholder) Launch Streamlit Risk Terminal"

setup:
	@echo "Setting up environment and dependencies..."
	@if [ ! -d .venv ] && [ ! -d ../.venv ]; then \
		$(UV) venv --python 3.12 .venv; \
	fi
	@if [ -f .venv/bin/python ]; then \
		$(UV) pip install --python .venv/bin/python -r requirements.txt || .venv/bin/python -m pip install -r requirements.txt; \
	else \
		$(UV) pip install --python $(PYTHON) -r requirements.txt || $(PYTHON) -m pip install -r requirements.txt; \
	fi
	@echo "Setup completed successfully."

preprocess:
	@echo "Running data preprocessing pipeline..."
	@PYTHONPATH=. $(PYTHON) -m src.data_preprocessing
	@echo "Preprocessing complete."

features:
	@echo "Building leak-free features for primary coin group..."
	@PYTHONPATH=. $(PYTHON) -m src.feature_engineering
	@echo "Features complete."

test:
	@echo "Running unit and temporal integrity test suite..."
	@PYTHONPATH=. $(PYTHON) -m pytest -v tests/
	@echo "All tests passed."

clean:
	@echo "Cleaning up temporary files and caches..."
	@rm -rf __pycache__ src/__pycache__ tests/__pycache__ app/__pycache__ .pytest_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Clean completed."

train:
	@echo "Training baseline models on primary coin group..."
	@PYTHONPATH=. $(PYTHON) -m src.model_training
	@echo "Model training complete."

eda:
	@echo "Generating exploratory data analysis figures and summary..."
	@PYTHONPATH=. $(PYTHON) -m src.eda
	@echo "EDA complete."

app:
	@echo "Launching Streamlit Risk Terminal..."
	@PYTHONPATH=. $(PYTHON) -m streamlit run app/app.py
