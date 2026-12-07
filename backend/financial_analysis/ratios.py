"""Financial ratios calculated from statement line items.

Pass the figures you have as a dict. A ratio whose inputs are missing, or whose
denominator is zero, returns None with a note saying why, so a partial statement
still produces every ratio it can support.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from backend.financial_analysis.errors import FinancialAnalysisError

# Each ratio is numerator / denominator, optionally shown as a percentage.
RATIO_DEFINITIONS: dict[str, dict] = {
    "current_ratio": {
        "label": "Current ratio",
        "numerator": "current_assets",
        "denominator": "current_liabilities",
        "as_percent": False,
        "meaning": "Short-term assets available per unit of short-term debt. Higher means more cushion.",
    },
    "debt_to_equity": {
        "label": "Debt-to-equity",
        "numerator": "total_liabilities",
        "denominator": "shareholders_equity",
        "as_percent": False,
        "meaning": "Debt carried per unit of shareholder equity. Higher means more reliance on borrowing.",
    },
    "debt_ratio": {
        "label": "Debt ratio",
        "numerator": "total_liabilities",
        "denominator": "total_assets",
        "as_percent": True,
        "meaning": "Share of the company's assets financed by debt.",
    },
    "gross_margin": {
        "label": "Gross margin",
        "numerator": "gross_profit",
        "denominator": "revenue",
        "as_percent": True,
        "meaning": "Share of revenue left after the direct cost of what was sold.",
    },
    "net_profit_margin": {
        "label": "Net profit margin",
        "numerator": "net_income",
        "denominator": "revenue",
        "as_percent": True,
        "meaning": "Share of revenue kept as profit after all costs.",
    },
    "return_on_assets": {
        "label": "Return on assets",
        "numerator": "net_income",
        "denominator": "total_assets",
        "as_percent": True,
        "meaning": "Profit earned from each unit of assets.",
    },
    "return_on_equity": {
        "label": "Return on equity",
        "numerator": "net_income",
        "denominator": "shareholders_equity",
        "as_percent": True,
        "meaning": "Profit earned for each unit of shareholder equity.",
    },
}


def _to_number(name: str, value: object) -> float | None:
    """Convert an input to float. None and NaN both mean 'missing'."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FinancialAnalysisError(f"'{name}' must be a number, got {value!r}") from exc
    return None if math.isnan(number) else number


def compute_ratios(items: Mapping[str, object]) -> dict[str, dict]:
    """Calculate every ratio that the supplied figures allow."""
    figures = {name: _to_number(name, value) for name, value in items.items()}
    results: dict[str, dict] = {}

    for key, spec in RATIO_DEFINITIONS.items():
        num_name, den_name = spec["numerator"], spec["denominator"]
        num, den = figures.get(num_name), figures.get(den_name)
        missing = [name for name in (num_name, den_name) if figures.get(name) is None]

        value, note = None, None
        if missing:
            note = f"missing input: {', '.join(missing)}"
        elif den == 0:
            note = f"{den_name} is zero, so the ratio is undefined"
        else:
            value = num / den * (100 if spec["as_percent"] else 1)

        formula = f"{num_name} / {den_name}" + (" x 100" if spec["as_percent"] else "")
        results[key] = {
            "label": spec["label"],
            "formula": formula,
            "value": None if value is None else round(value, 4),
            "unit": "%" if spec["as_percent"] else "x",
            "meaning": spec["meaning"],
            "note": note,
        }
    return results