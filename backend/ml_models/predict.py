"""Score transactions with the saved fraud model and explain each score.

A high score means "potentially suspicious, requires review". The module never
says that a transaction IS fraud.

Run from the project root to score a few held-out transactions:
    python -m backend.ml_models.predict
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from backend.financial_analysis.cleaning import clean_dataset
from backend.financial_analysis.data_loader import load_creditcard
from backend.ml_models.features import TARGET_COL, engineer_features
from backend.ml_models.model_config import MODEL_PATH, RISK_ELEVATED, RISK_HIGH
from backend.ml_models.train import split_raw

MESSAGES = {
    "high": "Potentially suspicious. Requires review.",
    "elevated": "Somewhat unusual compared with typical transactions. Consider monitoring.",
    "low": "No strong signal of suspicious activity.",
}


def risk_level(score: float) -> str:
    """Map a model score to a review priority band."""
    if score >= RISK_HIGH:
        return "high"
    if score >= RISK_ELEVATED:
        return "elevated"
    return "low"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load the trained model plus the statistics needed for explanations."""
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Train it first with: python -m backend.ml_models.train"
        )
    return joblib.load(path)


def explain(row: pd.Series, bundle: dict, top_n: int = 3) -> list[dict]:
    """List the features that look most unusual for this transaction.

    Each feature is scored by how far its value sits from the typical legitimate
    value (in standard deviations), multiplied by how much the model relies on it.
    This is an approximation to help a reviewer know where to look. It is not a
    causal explanation and it is not a verdict.
    """
    profile = bundle["legitimate_profile"]
    importances = bundle["model"].named_steps["model"].feature_importances_

    items = []
    for name, importance in zip(bundle["feature_columns"], importances):
        typical = profile["means"][name]
        spread = profile["stds"][name]
        value = float(row[name])
        z = (value - typical) / spread
        items.append({
            "feature": name,
            "value": round(value, 4),
            "typical_legitimate_value": round(typical, 4),
            "z_score": round(z, 2),
            "model_importance": round(float(importance), 4),
            "unusualness": round(abs(z) * float(importance), 4),
        })
    items.sort(key=lambda d: d["unusualness"], reverse=True)
    return items[:top_n]


def predict_transactions(
    records: pd.DataFrame | list[dict],
    bundle: dict | None = None,
    top_n: int = 3,
) -> list[dict]:
    """Score one or more raw transactions. Each needs Time, Amount, and V1-V28."""
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    if df.empty:
        return []
    if bundle is None:
        bundle = load_bundle()

    X = engineer_features(df)
    scores = bundle["model"].predict_proba(X)[:, 1]

    results = []
    for (_, row), score in zip(X.iterrows(), scores):
        level = risk_level(float(score))
        results.append({
            "risk_score": round(float(score), 4),
            "risk_level": level,
            "message": MESSAGES[level],
            "explanation": explain(row, bundle, top_n),
        })
    return results


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    cleaned, _ = clean_dataset(load_creditcard())
    _, raw_test = split_raw(cleaned)  # same split as training, so these rows were never trained on

    frauds = raw_test[raw_test[TARGET_COL] == 1].head(3)
    legit = raw_test[raw_test[TARGET_COL] == 0].head(2)
    sample = pd.concat([frauds, legit])

    for (_, row), result in zip(sample.iterrows(), predict_transactions(sample)):
        actual = "fraud" if row[TARGET_COL] == 1 else "legitimate"
        print(f"\nActual label (shown for this demo only): {actual}")
        print(f"Risk score {result['risk_score']}  |  level: {result['risk_level']}")
        print(result["message"])
        print("Most unusual features:")
        for item in result["explanation"]:
            print(f"  {item['feature']:<10} value {item['value']:>10}   "
                  f"typical legitimate {item['typical_legitimate_value']:>8}   z = {item['z_score']}")


if __name__ == "__main__":
    main()