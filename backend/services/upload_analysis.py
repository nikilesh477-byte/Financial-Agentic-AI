"""Analyse an uploaded transactions CSV.

Required columns are Time, Amount, and V1 to V28, the same columns as the credit
card dataset. A Class column is allowed but ignored, because uploaded transactions
are not labelled. Every score means 'potentially suspicious, requires review'.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from backend.financial_analysis.errors import FinancialAnalysisError
from backend.financial_analysis.transactions import (
    high_value_transactions,
    transaction_summary,
)
from backend.ml_models.features import RAW_REQUIRED, engineer_features
from backend.ml_models.predict import MESSAGES, explain, risk_level

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # roughly 35,000 transactions in the dataset's format
REVIEW_LIST_SIZE = 10
LEVELS = ("high", "elevated", "low")
NOTE = "Scores mean 'potentially suspicious, requires review'. They are not proof of fraud."


class UploadError(FinancialAnalysisError):
    """The file cannot be analysed. The message says what to fix."""


def read_transactions_csv(data: bytes) -> pd.DataFrame:
    """Parse and validate the uploaded bytes. Raises UploadError with the reason."""
    try:
        df = pd.read_csv(io.BytesIO(data))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise UploadError(f"Could not read the file as CSV: {exc}") from exc

    if df.empty:
        raise UploadError("The file has no transaction rows.")

    missing = [c for c in RAW_REQUIRED if c not in df.columns]
    if missing:
        raise UploadError(
            f"Missing required column(s): {missing}. Expected Time, Amount, and V1 to V28."
        )

    for column in RAW_REQUIRED:
        numbers = pd.to_numeric(df[column], errors="coerce")
        bad = int(numbers.isna().sum())
        if bad:
            raise UploadError(
                f"Column '{column}' has {bad} empty or non-numeric value(s). "
                "Every row needs a number."
            )
        df[column] = numbers.astype(float)

    if (df["Amount"] < 0).any():
        raise UploadError("'Amount' contains negative values. Amounts must be zero or more.")
    return df


def analyse_transactions(df: pd.DataFrame, bundle: dict) -> dict:
    """Score every row, then summarise the results and list the highest-risk rows."""
    X = engineer_features(df)
    scores = bundle["model"].predict_proba(X)[:, 1]
    levels = [risk_level(float(score)) for score in scores]

    review = []
    for position in np.argsort(-scores)[:REVIEW_LIST_SIZE]:
        level = levels[position]
        review.append({
            "row_number": int(position) + 1,  # counts data rows from 1, not the header line
            "risk_score": round(float(scores[position]), 4),
            "risk_level": level,
            "message": MESSAGES[level],
            "explanation": explain(X.iloc[position], bundle, top_n=3),
        })

    high = high_value_transactions(df, percentile=0.99, limit=0)
    return {
        "transaction_count": len(df),
        "amount_summary": transaction_summary(df),
        "high_value": {
            "threshold": high["threshold"],
            "transaction_count": high["transaction_count"],
            "share_of_total_amount_pct": high["share_of_total_amount_pct"],
        },
        "level_counts": {level: levels.count(level) for level in LEVELS},
        "review_list": review,
        "note": NOTE,
    }