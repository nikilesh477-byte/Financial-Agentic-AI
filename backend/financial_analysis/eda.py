"""Exploratory data analysis (EDA) for the credit card fraud dataset.

Run from the project root:
    python -m backend.financial_analysis.eda

Charts are saved to docs/figures/ so they can be reused in the README and report.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # write charts to files; never open pop-up windows
# The imports below must come after matplotlib.use("Agg").
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from backend.financial_analysis.cleaning import clean_dataset, missing_value_report
from backend.financial_analysis.data_loader import PROJECT_ROOT, load_creditcard

logger = logging.getLogger(__name__)

FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
LABELS = {0: "Legitimate", 1: "Fraud"}
COLORS = {0: "#2a9d8f", 1: "#e76f51"}


# ---------- tables ----------

def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """How many transactions are legitimate vs fraud, with percentages."""
    counts = df["Class"].value_counts().sort_index()
    table = pd.DataFrame({"count": counts, "percent": (counts / len(df) * 100).round(4)})
    table.index = table.index.map(LABELS)
    return table


def amount_summary_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, spread, and quartiles of Amount for each class."""
    table = df.groupby("Class")["Amount"].describe().round(2)
    table.index = table.index.map(LABELS)
    return table


def top_correlations_with_class(df: pd.DataFrame, top_n: int = 10) -> pd.Series:
    """Features most strongly (positively or negatively) correlated with fraud."""
    corr = df.corr(numeric_only=True)["Class"].drop("Class")
    strongest = corr.abs().sort_values(ascending=False).index[:top_n]
    return corr.loc[strongest]


def fraud_rate_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Time is seconds since the first transaction, so group it into hour buckets."""
    hour = (df["Time"] // 3600).astype(int).rename("hour")
    table = df.groupby(hour)["Class"].agg(transactions="count", frauds="sum")
    table["fraud_rate_pct"] = (table["frauds"] / table["transactions"] * 100).round(3)
    return table


# ---------- charts ----------

def _save(fig: Figure, filename: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def plot_class_distribution(df: pd.DataFrame) -> str:
    dist = class_distribution(df)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(dist.index, dist["count"], color=[COLORS[0], COLORS[1]])
    ax.bar_label(
        bars,
        labels=[f"{c:,}\n({p:.3f}%)" for c, p in zip(dist["count"], dist["percent"])],
    )
    ax.set_title("Transactions by class")
    ax.set_ylabel("Number of transactions")
    ax.set_ylim(0, dist["count"].max() * 1.15)
    return _save(fig, "01_class_distribution.png")


def plot_amount_by_class(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label in (0, 1):
        # log1p compresses the huge range of amounts so both classes are readable
        values = np.log1p(df.loc[df["Class"] == label, "Amount"])
        ax.hist(values, bins=50, density=True, alpha=0.6,
                color=COLORS[label], label=LABELS[label])
    ax.set_title("Transaction amounts (log scale) by class")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Share of transactions (density)")
    ax.legend()
    return _save(fig, "02_amount_by_class.png")


def plot_fraud_rate_by_hour(df: pd.DataFrame) -> str:
    table = fraud_rate_by_hour(df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(table.index, table["fraud_rate_pct"], color=COLORS[1])
    ax.set_title("Fraud rate by hour since first transaction")
    ax.set_xlabel("Hours since first transaction")
    ax.set_ylabel("Fraud rate (%)")
    return _save(fig, "03_fraud_rate_by_hour.png")


def plot_top_correlations(df: pd.DataFrame) -> str:
    corr = top_correlations_with_class(df, top_n=10).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(corr.index, corr.values,
            color=[COLORS[1] if v > 0 else COLORS[0] for v in corr.values])
    ax.set_title("Top 10 features correlated with fraud (Class)")
    ax.set_xlabel("Correlation with Class")
    return _save(fig, "04_top_correlations.png")


# ---------- main report ----------

def _print_section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def run_eda() -> None:
    """Load, clean, summarise, and chart the dataset."""
    raw = load_creditcard()

    _print_section("1. Overview")
    print(f"Rows: {len(raw):,}    Columns: {raw.shape[1]}")
    print(f"Extra duplicate copies: {int(raw.duplicated().sum()):,}")

    _print_section("2. Missing values")
    missing = missing_value_report(raw)
    print("No missing values in any column." if missing.empty else missing.to_string())

    cleaned, report = clean_dataset(raw)

    _print_section("3. Cleaning report")
    for key, value in report.items():
        print(f"{key:<26}{value:>12,}")

    _print_section("4. Class distribution (after cleaning)")
    print(class_distribution(cleaned).to_string())

    _print_section("5. Transaction amount by class")
    print(amount_summary_by_class(cleaned).to_string())

    _print_section("6. Features most correlated with fraud")
    print(top_correlations_with_class(cleaned).round(3).to_string())

    _print_section("7. Hours with the highest fraud rate")
    top_hours = fraud_rate_by_hour(cleaned).sort_values("fraud_rate_pct", ascending=False)
    print(top_hours.head(5).to_string())

    _print_section("8. Charts saved")
    for chart in (
        plot_class_distribution(cleaned),
        plot_amount_by_class(cleaned),
        plot_fraud_rate_by_hour(cleaned),
        plot_top_correlations(cleaned),
    ):
        print(chart)


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    run_eda()