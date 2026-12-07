import numpy as np
import pandas as pd
import pytest

from backend.financial_analysis.cleaning import clean_dataset
from backend.financial_analysis.data_loader import DEFAULT_CSV, load_creditcard
from backend.financial_analysis.errors import FinancialAnalysisError
from backend.financial_analysis.ratios import compute_ratios
from backend.financial_analysis.transactions import (
    add_timestamps,
    high_value_transactions,
    period_summary,
    transaction_summary,
)

# A small statement whose ratios can be checked by hand.
STATEMENT = {
    "revenue": 500,
    "gross_profit": 200,
    "net_income": 50,
    "current_assets": 500,
    "current_liabilities": 250,
    "total_assets": 1000,
    "total_liabilities": 600,
    "shareholders_equity": 400,
}


# ---------- transaction_summary ----------

def test_summary_totals_and_average():
    df = pd.DataFrame({"Amount": [10.0, 20.0, 30.0, 40.0]})
    s = transaction_summary(df)
    assert s["transaction_count"] == 4
    assert s["total_amount"] == 100.0
    assert s["average_amount"] == 25.0
    assert s["median_amount"] == 25.0
    assert s["min_amount"] == 10.0
    assert s["max_amount"] == 40.0


def test_summary_ignores_missing_amounts():
    df = pd.DataFrame({"Amount": [10.0, np.nan, 30.0]})
    s = transaction_summary(df)
    assert s["transaction_count"] == 2
    assert s["average_amount"] == 20.0


def test_summary_rejects_empty_input():
    with pytest.raises(FinancialAnalysisError, match="No valid"):
        transaction_summary(pd.DataFrame({"Amount": [np.nan]}))


def test_summary_requires_amount_column():
    with pytest.raises(FinancialAnalysisError, match="Amount"):
        transaction_summary(pd.DataFrame({"Value": [1.0]}))


# ---------- timestamps and periods ----------

def test_add_timestamps_converts_seconds_to_dates():
    df = pd.DataFrame({"Time": [0.0, 3600.0, 90000.0]})
    out = add_timestamps(df, origin="2013-09-01")
    assert out.loc[0, "timestamp"] == pd.Timestamp("2013-09-01 00:00:00")
    assert out.loc[1, "timestamp"] == pd.Timestamp("2013-09-01 01:00:00")
    assert out.loc[2, "timestamp"] == pd.Timestamp("2013-09-02 01:00:00")


def test_add_timestamps_does_not_modify_input():
    df = pd.DataFrame({"Time": [0.0]})
    add_timestamps(df)
    assert "timestamp" not in df.columns


def test_monthly_summary_groups_by_month():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2013-09-01", "2013-09-15", "2013-10-02"]),
        "Amount": [10.0, 30.0, 100.0],
    })
    rows = period_summary(df, period="M")
    assert rows == [
        {"period": "2013-09", "transaction_count": 2, "total_amount": 40.0, "average_amount": 20.0},
        {"period": "2013-10", "transaction_count": 1, "total_amount": 100.0, "average_amount": 100.0},
    ]


def test_daily_summary_groups_by_day():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2013-09-01 08:00", "2013-09-01 20:00", "2013-09-02 09:00"]),
        "Amount": [5.0, 5.0, 7.0],
    })
    rows = period_summary(df, period="D")
    assert [r["period"] for r in rows] == ["2013-09-01", "2013-09-02"]
    assert rows[0]["transaction_count"] == 2


def test_period_summary_rejects_bad_period():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2013-09-01"]), "Amount": [1.0]})
    with pytest.raises(FinancialAnalysisError, match="period must be"):
        period_summary(df, period="W")


def test_period_summary_requires_datetime_column():
    df = pd.DataFrame({"timestamp": ["2013-09-01"], "Amount": [1.0]})
    with pytest.raises(FinancialAnalysisError, match="datetime"):
        period_summary(df, period="M")


# ---------- high-value transactions ----------

def test_high_value_with_explicit_threshold():
    df = pd.DataFrame({"Amount": [5.0, 50.0, 500.0, 5000.0]})
    hv = high_value_transactions(df, threshold=100.0)
    assert hv["transaction_count"] == 2
    assert hv["top_transactions"][0]["amount"] == 5000.0
    assert hv["share_of_total_amount_pct"] == pytest.approx(99.01, abs=0.01)


def test_high_value_percentile_cutoff_and_limit():
    df = pd.DataFrame({"Amount": np.arange(1, 101, dtype=float)})
    hv = high_value_transactions(df, percentile=0.9, limit=3)
    assert hv["threshold"] == 90.1
    assert hv["transaction_count"] == 10
    assert [t["amount"] for t in hv["top_transactions"]] == [100.0, 99.0, 98.0]


def test_high_value_can_return_no_matches():
    df = pd.DataFrame({"Amount": [1.0, 2.0]})
    hv = high_value_transactions(df, threshold=1000.0)
    assert hv["transaction_count"] == 0
    assert hv["top_transactions"] == []
    assert hv["share_of_total_amount_pct"] == 0.0


def test_high_value_rejects_bad_percentile():
    with pytest.raises(FinancialAnalysisError, match="percentile"):
        high_value_transactions(pd.DataFrame({"Amount": [1.0]}), percentile=1.5)


# ---------- financial ratios ----------

def test_ratios_match_hand_calculations():
    r = compute_ratios(STATEMENT)
    assert r["current_ratio"]["value"] == pytest.approx(2.0)
    assert r["debt_to_equity"]["value"] == pytest.approx(1.5)
    assert r["debt_ratio"]["value"] == pytest.approx(60.0)  # percent
    assert r["gross_margin"]["value"] == pytest.approx(40.0)
    assert r["net_profit_margin"]["value"] == pytest.approx(10.0)
    assert r["return_on_assets"]["value"] == pytest.approx(5.0)
    assert r["return_on_equity"]["value"] == pytest.approx(12.5)
    assert r["debt_ratio"]["unit"] == "%"
    assert r["current_ratio"]["unit"] == "x"


def test_ratio_missing_input_is_reported():
    items = {k: v for k, v in STATEMENT.items() if k != "total_assets"}
    r = compute_ratios(items)
    assert r["debt_ratio"]["value"] is None
    assert "total_assets" in r["debt_ratio"]["note"]
    assert r["current_ratio"]["value"] == pytest.approx(2.0)  # unaffected


def test_ratio_zero_denominator_is_undefined():
    r = compute_ratios({**STATEMENT, "shareholders_equity": 0})
    assert r["debt_to_equity"]["value"] is None
    assert "zero" in r["debt_to_equity"]["note"]


def test_ratio_rejects_non_numeric_input():
    with pytest.raises(FinancialAnalysisError, match="revenue"):
        compute_ratios({"revenue": "lots"})


# ---------- real dataset (runs only once the CSV is downloaded) ----------

@pytest.mark.skipif(not DEFAULT_CSV.exists(), reason="creditcard.csv not downloaded yet")
def test_real_dataset_summary_and_daily_split():
    cleaned, _ = clean_dataset(load_creditcard())
    assert transaction_summary(cleaned)["transaction_count"] == 283726

    daily = period_summary(add_timestamps(cleaned), period="D")
    assert len(daily) == 2  # the data covers about 48 hours
    assert sum(d["transaction_count"] for d in daily) == 283726