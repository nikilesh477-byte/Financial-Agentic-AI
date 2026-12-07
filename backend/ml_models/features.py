"""Feature engineering for the fraud model.

Raw input columns: Time, Amount, and V1-V28 (PCA components from the dataset).

Model features:
  - V1..V28: kept as provided.
  - log_amount: log(1 + Amount). Amounts run from 0 to about 25,000, and the log
    scale stops a handful of very large amounts from dominating the model.
  - hour_of_day: hour of the day (0-23) derived from Time. Raw Time is not used
    because it only records position within the dataset's 48-hour window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.financial_analysis.errors import FinancialAnalysisError
from backend.financial_analysis.transactions import require_columns

TARGET_COL = "Class"
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_REQUIRED = ["Time", "Amount", *V_COLUMNS]
FEATURE_COLUMNS = [*V_COLUMNS, "log_amount", "hour_of_day"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction rows into the model's input features."""
    require_columns(df, RAW_REQUIRED)
    amount = df["Amount"].astype(float)
    if (amount < 0).any():
        raise FinancialAnalysisError("'Amount' contains negative values")

    X = df[V_COLUMNS].astype(float).copy()
    X["log_amount"] = np.log1p(amount)
    X["hour_of_day"] = ((df["Time"].astype(float) // 3600) % 24).astype(int)
    return X[FEATURE_COLUMNS]