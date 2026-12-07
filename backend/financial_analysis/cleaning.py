"""Cleaning steps: missing values, duplicates, and basic validation."""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns that contain missing values."""
    counts = df.isna().sum()
    report = pd.DataFrame(
        {"missing_count": counts, "missing_pct": (counts / len(df) * 100).round(4)}
    )
    return report[report["missing_count"] > 0]


def validate_fraud_dataset(df: pd.DataFrame) -> None:
    """Fail fast if the data breaks assumptions the rest of the pipeline relies on."""
    labels = set(df["Class"].dropna().unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"'Class' must contain only 0 or 1, found {sorted(labels)}")
    if (df["Amount"].dropna() < 0).any():
        raise ValueError("'Amount' contains negative values")
    if (df["Time"].dropna() < 0).any():
        raise ValueError("'Time' contains negative values")


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy of the data and a report of what changed.

    Steps:
      1. Validate the data (labels are 0/1, amounts and times are not negative).
      2. Drop rows with no label, because they cannot be used for training or testing.
      3. Fill remaining missing numeric values with the column median.
         The median is not pulled around by extreme values, unlike the mean.
      4. Remove exact duplicate rows, keeping the first copy.
    """
    validate_fraud_dataset(df)

    report = {
        "rows_before": len(df),
        "missing_values_before": int(df.isna().sum().sum()),
    }

    df = df.dropna(subset=["Class"]).copy()

    feature_cols = [c for c in df.select_dtypes(include="number").columns if c != "Class"]
    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)
    df["Class"] = df["Class"].astype(int)

    rows_before_dedup = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    report["duplicates_removed"] = rows_before_dedup - len(df)
    report["rows_after"] = len(df)
    report["fraud_count_after"] = int(df["Class"].sum())

    logger.info("Cleaning complete: %s", report)
    return df, report