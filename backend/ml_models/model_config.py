"""Paths and tuning constants for the fraud model."""
from backend.financial_analysis.data_loader import PROJECT_ROOT

RANDOM_STATE = 42
TEST_SIZE = 0.2

# A score at or above this value counts as "flagged" when we compute precision and recall.
DECISION_THRESHOLD = 0.5

# Review priority bands. These are priorities for a human to look at, not probabilities of fraud.
RISK_ELEVATED = 0.3
RISK_HIGH = 0.7

ARTIFACT_DIR = PROJECT_ROOT / "backend" / "ml_models" / "artifacts"
MODEL_FILENAME = "random_forest_v1.joblib"
METRICS_FILENAME = "metrics.json"
MODEL_PATH = ARTIFACT_DIR / MODEL_FILENAME
METRICS_PATH = ARTIFACT_DIR / METRICS_FILENAME