import pytest
from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app

client = TestClient(app)

STATEMENT = {
    "revenue": 500, "gross_profit": 200, "net_income": 50,
    "current_assets": 500, "current_liabilities": 250,
    "total_assets": 1000, "total_liabilities": 600, "shareholders_equity": 400,
}


def test_analyze_returns_each_ratio():
    response = client.post("/analyze", json={"figures": STATEMENT})
    assert response.status_code == 200
    ratios = response.json()["ratios"]
    assert ratios["current_ratio"]["value"] == pytest.approx(2.0)
    assert ratios["debt_ratio"]["unit"] == "%"


def test_analyze_marks_missing_inputs_instead_of_failing():
    response = client.post("/analyze", json={"figures": {"revenue": 500}})
    assert response.status_code == 200
    assert response.json()["ratios"]["gross_margin"]["value"] is None


def test_analyze_rejects_empty_figures():
    assert client.post("/analyze", json={"figures": {}}).status_code == 422


def test_analyze_rejects_text_values():
    response = client.post("/analyze", json={"figures": {"revenue": "lots"}})
    assert response.status_code == 422


def test_graph_is_marked_unavailable_until_phase_7():
    response = client.get("/graph")
    assert response.status_code == 503
    assert "Phase 7" in response.json()["detail"]


def test_missing_metrics_file_gives_503(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "METRICS_PATH", tmp_path / "missing.json")
    response = client.get("/dashboard")
    assert response.status_code == 503
    assert "train" in response.json()["detail"].lower() or "script" in response.json()["detail"].lower()


def test_dashboard_reads_saved_model_metrics():
    if not routes.METRICS_PATH.exists():
        pytest.skip("Model not trained yet")
    body = client.get("/dashboard").json()
    assert "random_forest" in body["models"]
    assert len(body["top_features"]) == 10


def test_vector_benchmark_lists_four_backends():
    if not routes.BENCHMARK_PATH.exists():
        pytest.skip("Benchmark not run yet")
    rows = client.get("/vector-benchmark").json()
    assert len(rows) == 4
    assert {"name", "median_latency_ms", "recall_at_5"} <= set(rows[0])