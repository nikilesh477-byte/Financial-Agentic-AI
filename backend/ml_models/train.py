"""Train, evaluate, and save the fraud models.

Run from the project root:
    python -m backend.ml_models.train

Saves the Random Forest model and metrics.json to backend/ml_models/artifacts/.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.financial_analysis.cleaning import clean_dataset
from backend.financial_analysis.data_loader import load_creditcard
from backend.ml_models.features import FEATURE_COLUMNS, TARGET_COL, engineer_features
from backend.ml_models.model_config import (
    ARTIFACT_DIR,
    DECISION_THRESHOLD,
    METRICS_FILENAME,
    MODEL_FILENAME,
    RANDOM_STATE,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


def split_raw(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole rows, stratified by the fraud label, before any features are built."""
    return train_test_split(
        cleaned,
        test_size=TEST_SIZE,
        stratify=cleaned[TARGET_COL],
        random_state=RANDOM_STATE,
    )


def build_classifiers(n_estimators: int, max_depth: int) -> dict[str, Pipeline]:
    """Supervised models. class_weight='balanced' makes missed fraud cost more during
    training, instead of creating synthetic fraud rows."""
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "random_forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def classification_metrics(y_true: pd.Series, scores, threshold: float = DECISION_THRESHOLD) -> dict:
    """Metrics for a model that outputs a fraud-risk score between 0 and 1."""
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
    }


def isolation_forest_metrics(model: IsolationForest, X_train, X_test, y_test) -> dict:
    """Unsupervised comparison: the model never sees the labels during training."""
    model.fit(X_train)
    # score_samples is higher for normal points, so negate it: higher = more unusual.
    unusualness = -model.score_samples(X_test)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, unusualness)), 4),
        "pr_auc": round(float(average_precision_score(y_test, unusualness)), 4),
        "note": "Trained without labels. It ranks unusual transactions; it does not predict fraud directly.",
    }


def feature_importance_table(model: Pipeline, top_n: int = 10) -> list[dict]:
    importances = model.named_steps["model"].feature_importances_
    ranked = sorted(zip(FEATURE_COLUMNS, importances), key=lambda t: t[1], reverse=True)
    return [{"feature": name, "importance": round(float(value), 4)} for name, value in ranked[:top_n]]


def legitimate_profile(X: pd.DataFrame, y: pd.Series) -> dict:
    """Typical value and spread of each feature among legitimate transactions.
    Used later to explain why a transaction looks unusual."""
    legit = X[y == 0]
    return {
        "means": {col: float(v) for col, v in legit.mean().items()},
        "stds": {col: (float(v) if v > 0 else 1.0) for col, v in legit.std().items()},
    }


def save_artifacts(output_dir: Path, model: Pipeline, X_train: pd.DataFrame,
                   y_train: pd.Series, results: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "model_name": "random_forest",
        "feature_columns": FEATURE_COLUMNS,
        "legitimate_profile": legitimate_profile(X_train, y_train),
        "decision_threshold": DECISION_THRESHOLD,
    }
    joblib.dump(bundle, output_dir / MODEL_FILENAME)
    (output_dir / METRICS_FILENAME).write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved model and metrics to %s", output_dir)


def train_and_save(
    df: pd.DataFrame,
    n_estimators: int = 100,
    max_depth: int = 10,
    output_dir: Path | None = None,
) -> dict:
    """Clean, split, train all models, evaluate on the held-out test set, and optionally save."""
    cleaned, cleaning_report = clean_dataset(df)
    raw_train, raw_test = split_raw(cleaned)

    X_train = engineer_features(raw_train)
    y_train = raw_train[TARGET_COL].astype(int)
    X_test = engineer_features(raw_test)
    y_test = raw_test[TARGET_COL].astype(int)

    results: dict = {
        "data": {
            "rows_after_cleaning": len(cleaned),
            "duplicates_removed": cleaning_report["duplicates_removed"],
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "fraud_in_test": int(y_test.sum()),
        },
        "models": {},
    }

    fitted: dict[str, Pipeline] = {}
    for name, pipeline in build_classifiers(n_estimators, max_depth).items():
        pipeline.fit(X_train, y_train)
        scores = pipeline.predict_proba(X_test)[:, 1]
        results["models"][name] = classification_metrics(y_test, scores)
        fitted[name] = pipeline
        logger.info("Trained and evaluated %s", name)

    iso = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=RANDOM_STATE)
    results["models"]["isolation_forest"] = isolation_forest_metrics(iso, X_train, X_test, y_test)

    rf = fitted["random_forest"]
    results["top_features"] = feature_importance_table(rf)

    if output_dir is not None:
        save_artifacts(output_dir, rf, X_train, y_train, results)
    return results


def print_report(results: dict) -> None:
    data = results["data"]
    print(f"Train rows: {data['train_rows']:,}   Test rows: {data['test_rows']:,}   "
          f"Fraud in test: {data['fraud_in_test']}")

    print(f"\n{'model':<22}{'precision':>10}{'recall':>9}{'f1':>8}{'ROC-AUC':>9}{'PR-AUC':>9}")
    for name, m in results["models"].items():
        print(f"{name:<22}{m.get('precision', '-'):>10}{m.get('recall', '-'):>9}"
              f"{m.get('f1', '-'):>8}{m['roc_auc']:>9}{m['pr_auc']:>9}")

    cm = results["models"]["random_forest"]["confusion_matrix"]
    print(f"\nRandom Forest at threshold {DECISION_THRESHOLD}:")
    print(f"  Caught {cm['tp']} of {cm['tp'] + cm['fn']} fraud cases in the test set")
    print(f"  Flagged {cm['fp']:,} legitimate transactions for review (false alarms)")

    print("\nMost influential features (global):")
    for item in results["top_features"]:
        print(f"  {item['feature']:<14}{item['importance']}")


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    results = train_and_save(load_creditcard(), output_dir=ARTIFACT_DIR)
    print_report(results)
    print(f"\nSaved to: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()