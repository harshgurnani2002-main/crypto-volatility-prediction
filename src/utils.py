"""Utility helpers for logging, reproducibility, and file operations.

Follows institutional engineering standards: no raw print calls, strict typing,
and explicit error handling.
"""

import logging
import os
import random
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.config import SEED


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a structured logger.

    Args:
        name: Name of the logger (typically __name__).
        level: Logging level (defaults to logging.INFO).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def set_seed(seed: int = SEED) -> None:
    """Fixes random seeds across standard Python and NumPy for 100% reproducibility.

    Args:
        seed: Random seed integer (defaults to SEED in config.py).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """Ensures a directory exists, creating it and parents if necessary.

    Args:
        dir_path: Path to ensure exists.

    Returns:
        Path object of the verified directory.
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_parquet(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """Safely saves a pandas DataFrame to Parquet format with parent directory creation.

    Args:
        df: DataFrame to serialize.
        file_path: Destination path on disk.
    """
    path = Path(file_path)
    ensure_dir(path.parent)
    df.to_parquet(path, index=False, engine="pyarrow")


def load_parquet(file_path: Union[str, Path]) -> pd.DataFrame:
    """Loads a parquet file into a pandas DataFrame.

    Args:
        file_path: Source path on disk.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Parquet file not found at {path}")
    return pd.read_parquet(path, engine="pyarrow")
