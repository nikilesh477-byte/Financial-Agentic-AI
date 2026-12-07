"""Phase 3 demo: runs the financial analysis functions on the real dataset.

Run from the project root:
    python -m backend.financial_analysis.demo
"""
from __future__ import annotations

import json

from backend.financial_analysis.cleaning import clean_dataset
from backend.financial_analysis.data_loader import load_creditcard
from backend.financial_analysis.ratios import compute_ratios
from backend.financial_analysis.transactions import (
    DEFAULT_ORIGIN,
    add_timestamps,
    high_value_transactions,
    period_summary,
    transaction_summary,
)

# Illustrative figures only. These are NOT real company numbers.
SAMPLE_STATEMENT = {
    "revenue": 500,
    "gross_profit": 200,
    "net_income": 50,
    "current_assets": 500,
    "current_liabilities": 250,
    "total_assets": 1000,
    "total_liabilities": 600,
    "shareholders_equity": 400,
}


def _section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    cleaned, _ = clean_dataset(load_creditcard())

    _section("1. Transaction summary")
    print(json.dumps(transaction_summary(cleaned), indent=2))

    stamped = add_timestamps(cleaned)
    print(f"\nAssumed start date for the Time column: {DEFAULT_ORIGIN}")

    _section("2. Daily summary")
    for row in period_summary(stamped, period="D"):
        print(row)

    _section("3. Monthly summary")
    for row in period_summary(stamped, period="M"):
        print(row)

    _section("4. High-value transactions (top 1% cut-off, 5 shown)")
    result = high_value_transactions(cleaned, percentile=0.99, limit=5)
    print(json.dumps(result, indent=2))

    _section("5. Financial ratios (ILLUSTRATIVE figures, not a real company)")
    for ratio in compute_ratios(SAMPLE_STATEMENT).values():
        print(f"{ratio['label']:<22}{ratio['value']!s:>10} {ratio['unit']}")


if __name__ == "__main__":
    main()