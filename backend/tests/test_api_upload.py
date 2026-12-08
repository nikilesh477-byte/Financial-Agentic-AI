import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app
from backend.ml_models.model_config import MODEL_PATH
from backend.services import upload_analysis

client = TestClient(app)
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="fraud model not trained yet")


def make_transactions(n: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {"Time": rng.uniform(0, 172800, n), "Amount": rng.lognormal(3, 1, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    return pd.DataFrame(data)


def as_csv(df: pd.DataFrame) -> dict:
    return {"file": ("tx.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")}


def valid_transaction() -> dict:
    return {"Time": 1000.0, "Amount": 25.0, **{f"V{i}": 0.0 for i in range(1, 29)}}


# ---------- /predict ----------

def test_predict_rejects_missing_field():
    transaction = valid_transaction()
    del transaction["V14"]
    response = client.post("/predict", json={"transaction": transaction})
    assert response.status_code == 422
    assert "V14" in response.text


def test_predict_rejects_negative_amount():
    transaction = {**valid_transaction(), "Amount": -5.0}
    assert client.post("/predict", json={"transaction": transaction}).status_code == 422


@needs_model
def test_predict_returns_score_level_and_message():
    response = client.post("/predict", json={"transaction": valid_transaction()})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert body["risk_level"] in {"high", "elevated", "low"}
    assert "fraud" not in body["message"].lower()
    assert len(body["explanation"]) == 3


def test_predict_gives_503_when_model_is_missing(monkeypatch):
    def no_model():
        raise FileNotFoundError("No trained model found")

    monkeypatch.setattr(routes, "_load_model_bundle", no_model)
    response = client.post("/predict", json={"transaction": valid_transaction()})
    assert response.status_code == 503


# ---------- /upload ----------

@needs_model
def test_upload_summarises_and_ranks_review_list():
    response = client.post("/upload", files=as_csv(make_transactions(60)))
    assert response.status_code == 200
    body = response.json()
    assert body["transaction_count"] == 60
    assert sum(body["level_counts"].values()) == 60
    assert len(body["review_list"]) == 10
    scores = [item["risk_score"] for item in body["review_list"]]
    assert scores == sorted(scores, reverse=True)


def test_upload_rejects_missing_columns():
    df = make_transactions(5).drop(columns=["V5"])
    response = client.post("/upload", files=as_csv(df))
    assert response.status_code == 422
    assert "V5" in response.json()["detail"]

def test_upload_rejects_text_in_numeric_columns():
    df = make_transactions(5).astype({"Amount": object})  # allow text in this one column
    df.loc[2, "Amount"] = "lots"
    response = client.post("/upload", files=as_csv(df))
    assert response.status_code == 422
    assert "Amount" in response.json()["detail"]

def test_upload_rejects_negative_amounts():
    df = make_transactions(5)
    df.loc[0, "Amount"] = -1.0
    response = client.post("/upload", files=as_csv(df))
    assert response.status_code == 422
    assert "negative" in response.json()["detail"]


def test_upload_rejects_empty_file():
    response = client.post("/upload", files={"file": ("tx.csv", b"", "text/csv")})
    assert response.status_code == 422


def test_upload_rejects_files_over_the_size_limit(monkeypatch):
    monkeypatch.setattr(upload_analysis, "MAX_UPLOAD_BYTES", 100)
    response = client.post("/upload", files=as_csv(make_transactions(20)))
    assert response.status_code == 413