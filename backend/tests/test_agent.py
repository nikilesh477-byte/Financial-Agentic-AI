import numpy as np
import pandas as pd

from backend.agent import tools
from backend.agent.graph import build_graph
from backend.agent.tools import TOOLS, financial_calculator, fraud_risk_check
from backend.config import settings


def _small_cleaned() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 5
    data = {"Time": np.arange(n, dtype=float) * 3600, "Amount": rng.uniform(1, 100, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    data["Class"] = [0, 0, 0, 0, 1]
    return pd.DataFrame(data)


def test_tool_names_are_what_the_model_will_see():
    assert {t.name for t in TOOLS} == {
        "financial_calculator",
        "fraud_risk_check",
        "annual_report_search",
    }


def test_calculator_returns_ratios_for_valid_input():
    out = financial_calculator.invoke(
        {"statement_json": '{"current_assets": 500, "current_liabilities": 250}'}
    )
    assert "Current ratio: 2.0 x" in out


def test_calculator_reports_bad_json():
    out = financial_calculator.invoke({"statement_json": "not json"})
    assert "valid JSON" in out


def test_calculator_marks_uncalculable_ratios():
    out = financial_calculator.invoke({"statement_json": '{"revenue": 500}'})
    assert "Gross margin: not calculable" in out


def test_fraud_check_rejects_out_of_range_row(monkeypatch):
    monkeypatch.setattr(tools, "_cleaned_data", _small_cleaned)
    out = fraud_risk_check.invoke({"transaction_row": 99})
    assert "out of range" in out


def test_fraud_check_explains_missing_model(monkeypatch):
    monkeypatch.setattr(tools, "_cleaned_data", _small_cleaned)

    def no_model():
        raise FileNotFoundError("No trained model found")

    monkeypatch.setattr(tools, "_model_bundle", no_model)
    out = fraud_risk_check.invoke({"transaction_row": 1})
    assert "not available" in out


def test_graph_builds_without_calling_the_network(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    graph = build_graph()
    assert hasattr(graph, "invoke")