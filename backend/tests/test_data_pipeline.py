import numpy as np
import pandas as pd
import pytest

from backend.financial_analysis.cleaning import clean_dataset, validate_fraud_dataset
from backend.financial_analysis.data_loader import (
    DEFAULT_CSV,
    EXPECTED_COLUMNS,
    DatasetNotFoundError,
    load_creditcard,
)


def make_sample(n: int = 10) -> pd.DataFrame:
    """A tiny synthetic dataset with the same columns as the real one."""
    rng = np.random.default_rng(42)
    data = {
        "Time": np.arange(n, dtype=float),
        "Amount": rng.uniform(1, 100, n),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    data["Class"] = [0] * (n - 1) + [1]
    return pd.DataFrame(data)[EXPECTED_COLUMNS]


# ---------- loading ----------

def test_missing_file_raises_helpful_error(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="Download creditcard"):
        load_creditcard(tmp_path / "nope.csv")


def test_loads_valid_csv(tmp_path):
    path = tmp_path / "creditcard.csv"
    make_sample(10).to_csv(path, index=False)
    df = load_creditcard(path)
    assert df.shape == (10, 31)


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "creditcard.csv"
    make_sample(10).drop(columns=["V5"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="V5"):
        load_creditcard(path)


# ---------- validation and cleaning ----------

def test_clean_removes_duplicate_rows():
    sample = make_sample(10)
    with_duplicate = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    cleaned, report = clean_dataset(with_duplicate)
    assert len(cleaned) == 10
    assert report["duplicates_removed"] == 1


def test_clean_fills_missing_amount_with_median():
    sample = make_sample(10)
    sample.loc[3, "Amount"] = np.nan
    expected_median = sample["Amount"].median()  # pandas ignores NaN here
    cleaned, report = clean_dataset(sample)
    assert cleaned["Amount"].isna().sum() == 0
    assert cleaned.loc[3, "Amount"] == pytest.approx(expected_median)
    assert report["missing_values_before"] == 1


def test_rows_without_label_are_dropped():
    sample = make_sample(10).astype({"Class": "float"})
    sample.loc[0, "Class"] = np.nan
    cleaned, _ = clean_dataset(sample)
    assert len(cleaned) == 9
    assert cleaned["Class"].isna().sum() == 0


def test_invalid_label_is_rejected():
    sample = make_sample(10)
    sample.loc[0, "Class"] = 2
    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_fraud_dataset(sample)


def test_negative_amount_is_rejected():
    sample = make_sample(10)
    sample.loc[0, "Amount"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        validate_fraud_dataset(sample)


# ---------- real dataset (runs only once the CSV is downloaded) ----------

@pytest.mark.skipif(not DEFAULT_CSV.exists(), reason="creditcard.csv not downloaded yet")
def test_real_dataset_has_expected_shape():
    df = load_creditcard()
    assert df.shape == (284807, 31)