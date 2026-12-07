"""Loading the credit card fraud dataset with basic checks."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# backend/financial_analysis/data_loader.py -> project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

# Time, 28 anonymised PCA components (V1-V28), Amount, and the label (Class)
EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the dataset file has not been downloaded yet."""


def load_creditcard(path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Read the CSV and confirm it contains the columns we expect."""
    path = Path(path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from Kaggle "
            "and place it in data/raw/."
        )

    df = pd.read_csv(path)

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    logger.info("Loaded %s rows x %s columns from %s", f"{len(df):,}", df.shape[1], path.name)
    return df