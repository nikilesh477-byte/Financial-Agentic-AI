import json

import numpy as np
import pandas as pd
import pytest

from backend.financial_analysis.errors import FinancialAnalysisError
from backend.ml_models.features import FEATURE_COLUMNS, engineer_features
from backend.ml_models.model_config import METRICS_PATH, MODEL_FILENAME
from backend.ml_models.predict import MESSAGES, load_bundle, predict_transactions, risk_level
from backend.ml_models.train import train_and_save


def make_synthetic(n: int = 2000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with the same columns as the real dataset. Fraud rows are shifted
    on V14 and V17 so the models have a real signal to learn."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < fraud_rate).astype(int)
    data = {"Time": rng.uniform(0, 172800, n), "Amount": rng.lognormal(3, 1, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    data["V14"] = np.where(labels == 1, rng.normal(-4, 1, n), data["V14"])
    data["V17"] = np.where(labels == 1, rng.normal(-3, 1, n), data["V17"])
    df = pd.DataFrame(data)
    df["Class"] = labels
    return df


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    results = train_and_save(make_synthetic(), n_estimators=20, max_depth=5, output_dir=out)
    return results, out


# ---------- features ----------

def test_features_are_the_expected_set():
    X = engineer_features(make_synthetic(50))
    assert list(X.columns) == FEATURE_COLUMNS
    assert "Time" not in X.columns
    assert "Amount" not in X.columns


def test_hour_and_log_amount_are_calculated():
    df = pd.DataFrame({
        "Time": [0.0, 3600.0 * 25],
        "Amount": [0.0, np.e - 1],
        **{f"V{i}": [0.0, 0.0] for i in range(1, 29)},
    })
    X = engineer_features(df)
    assert X["hour_of_day"].tolist() == [0, 1]
    assert X["log_amount"].tolist() == pytest.approx([0.0, 1.0])


def test_negative_amount_is_rejected():
    df = make_synthetic(10)
    df.loc[0, "Amount"] = -1.0
    with pytest.raises(FinancialAnalysisError, match="negative"):
        engineer_features(df)


def test_missing_raw_column_is_rejected():
    with pytest.raises(FinancialAnalysisError, match="Missing"):
        engineer_features(make_synthetic(10).drop(columns=["Time"]))


# ---------- risk levels and wording ----------

@pytest.mark.parametrize("score, level", [
    (0.0, "low"), (0.29, "low"), (0.3, "elevated"),
    (0.69, "elevated"), (0.7, "high"), (1.0, "high"),
])
def test_risk_levels(score, level):
    assert risk_level(score) == level


def test_messages_never_claim_fraud():
    for message in MESSAGES.values():
        assert "fraud" not in message.lower()
    assert "requires review" in MESSAGES["high"].lower()


# ---------- training ----------

def test_training_reports_every_model(trained):
    results, _ = trained
    assert set(results["models"]) == {"logistic_regression", "random_forest", "isolation_forest"}
    rf = results["models"]["random_forest"]
    assert rf["roc_auc"] > 0.9  # the synthetic signal is strong
    assert 0.0 <= rf["pr_auc"] <= 1.0
    assert results["data"]["fraud_in_test"] > 0


def test_confusion_matrix_covers_every_test_row(trained):
    results, _ = trained
    cm = results["models"]["random_forest"]["confusion_matrix"]
    assert sum(cm.values()) == results["data"]["test_rows"]


# ---------- saving, loading, prediction ----------

def test_saved_bundle_loads_with_profile(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert set(bundle["legitimate_profile"]["means"]) == set(FEATURE_COLUMNS)
    assert (out / "metrics.json").exists()


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        load_bundle(tmp_path / "missing.joblib")


def test_predictions_have_score_level_and_explanation(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    sample = make_synthetic(200, seed=1).drop(columns=["Class"])
    results = predict_transactions(sample, bundle=bundle)
    assert len(results) == 200
    for r in results:
        assert 0.0 <= r["risk_score"] <= 1.0
        assert r["risk_level"] in {"low", "elevated", "high"}
        assert r["message"] == MESSAGES[r["risk_level"]]
        assert len(r["explanation"]) == 3


def test_fraud_like_transactions_score_higher(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    df = make_synthetic(400, seed=2)
    scores = np.array([
        r["risk_score"]
        for r in predict_transactions(df.drop(columns=["Class"]), bundle=bundle)
    ])
    labels = df["Class"].to_numpy()
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_explanation_points_at_shifted_features(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    df = make_synthetic(400, seed=3)
    frauds = df[df["Class"] == 1].drop(columns=["Class"]).head(5)
    for result in predict_transactions(frauds, bundle=bundle):
        names = [item["feature"] for item in result["explanation"]]
        assert "V14" in names or "V17" in names


def test_predict_rejects_missing_columns(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    with pytest.raises(FinancialAnalysisError, match="Missing"):
        predict_transactions(pd.DataFrame({"Amount": [10.0]}), bundle=bundle)


def test_predict_empty_input_returns_empty_list(trained):
    _, out = trained
    bundle = load_bundle(out / MODEL_FILENAME)
    assert predict_transactions([], bundle=bundle) == []


# ---------- real model (runs only after you train on the real dataset) ----------

@pytest.mark.skipif(not METRICS_PATH.exists(), reason="Real model not trained yet")
def test_real_model_metrics_are_reasonable():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["data"]["fraud_in_test"] > 0
    assert metrics["models"]["random_forest"]["pr_auc"] > 0.5