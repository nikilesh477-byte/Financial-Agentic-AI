"""Transaction-level financial metrics.

Every function takes a DataFrame and returns plain Python values (dicts, lists,
ints, floats). That makes the results easy to test, and lets the FastAPI backend
and the LangGraph agent (Phase 9) return them as JSON without conversion.
"""
from __future__ import annotations

import pandas as pd

from backend.financial_analysis.errors import FinancialAnalysisError

AMOUNT_COL = "Amount"
TIME_COL = "Time"

# The Kaggle dataset stores Time as seconds since the first transaction, not as a date.
# Its description says the data covers September 2013, so we ASSUME the first
# transaction happened on 1 September 2013. Pass a different origin if you know better.
DEFAULT_ORIGIN = "2013-09-01"

PERIOD_NAMES = {"D": "daily", "M": "monthly"}


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a clear error if any required column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise FinancialAnalysisError(f"Missing required column(s): {missing}")


def _amounts(df: pd.DataFrame, amount_col: str) -> pd.Series:
    """Return the non-missing amounts, keeping their original row labels."""
    require_columns(df, [amount_col])
    amounts = df[amount_col].dropna()
    if amounts.empty:
        raise FinancialAnalysisError(f"No valid numeric values in '{amount_col}'.")
    return amounts


def transaction_summary(df: pd.DataFrame, amount_col: str = AMOUNT_COL) -> dict:
    """Count, total, average, median, min, and max of the transaction amounts."""
    amounts = _amounts(df, amount_col)
    return {
        "transaction_count": int(amounts.size),
        "total_amount": round(float(amounts.sum()), 2),
        "average_amount": round(float(amounts.mean()), 2),
        "median_amount": round(float(amounts.median()), 2),
        "min_amount": round(float(amounts.min()), 2),
        "max_amount": round(float(amounts.max()), 2),
    }


def add_timestamps(
    df: pd.DataFrame, origin: str = DEFAULT_ORIGIN, time_col: str = TIME_COL
) -> pd.DataFrame:
    """Return a copy with a 'timestamp' column built from seconds-since-start."""
    require_columns(df, [time_col])
    out = df.copy()
    out["timestamp"] = pd.Timestamp(origin) + pd.to_timedelta(out[time_col], unit="s")
    return out


def period_summary(
    df: pd.DataFrame,
    period: str = "M",
    date_col: str = "timestamp",
    amount_col: str = AMOUNT_COL,
) -> list[dict]:
    """Transaction count, total, and average for each day ("D") or month ("M")."""
    if period not in PERIOD_NAMES:
        raise FinancialAnalysisError(
            f"period must be one of {list(PERIOD_NAMES)}, got {period!r}"
        )
    require_columns(df, [date_col, amount_col])
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        raise FinancialAnalysisError(
            f"'{date_col}' must be a datetime column. Call add_timestamps() first."
        )

    work = df[[date_col, amount_col]].dropna()
    labels = work[date_col].dt.to_period(period).astype(str).rename("period")
    grouped = work.groupby(labels)[amount_col].agg(["count", "sum", "mean"])

    return [
        {
            "period": label,
            "transaction_count": int(row["count"]),
            "total_amount": round(float(row["sum"]), 2),
            "average_amount": round(float(row["mean"]), 2),
        }
        for label, row in grouped.iterrows()
    ]


def high_value_transactions(
    df: pd.DataFrame,
    threshold: float | None = None,
    percentile: float = 0.99,
    amount_col: str = AMOUNT_COL,
    limit: int = 20,
) -> dict:
    """Transactions at or above a cut-off.

    If `threshold` is not given, the cut-off is the `percentile` of all amounts.
    For example, 0.99 selects roughly the largest 1% of transactions.
    """
    amounts = _amounts(df, amount_col)

    if threshold is None:
        if not 0 < percentile < 1:
            raise FinancialAnalysisError("percentile must be between 0 and 1 (exclusive)")
        threshold = float(amounts.quantile(percentile))

    selected = amounts[amounts >= threshold].sort_values(ascending=False)
    total = float(amounts.sum())

    top = []
    for idx, value in selected.head(limit).items():
        item = {"row_index": int(idx), "amount": round(float(value), 2)}
        if TIME_COL in df.columns:
            item["time_seconds"] = round(float(df.loc[idx, TIME_COL]))
        top.append(item)

    return {
        "threshold": round(float(threshold), 2),
        "transaction_count": int(selected.size),
        "share_of_transactions_pct": round(selected.size / amounts.size * 100, 4),
        "share_of_total_amount_pct": (
            round(float(selected.sum()) / total * 100, 2) if total else 0.0
        ),
        "top_transactions": top,
    }