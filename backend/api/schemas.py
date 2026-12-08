"""Request and response shapes for the API.

FastAPI uses these classes to check incoming data, reject bad input with a clear
error, and document each endpoint in Swagger at /docs.
"""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator

from backend.ml_models.features import RAW_REQUIRED


def _example_transaction() -> dict[str, float]:
    example = {"Time": 86400.0, "Amount": 149.62, **{f"V{i}": 0.0 for i in range(1, 29)}}
    example.update({"V14": -4.0, "V17": -3.0})  # unusual values the model relies on most
    return example


class AnalyzeRequest(BaseModel):
    figures: dict[str, float | None] = Field(
        description="Statement line items. Leave a figure as null if you do not have it.",
        examples=[{"revenue": 500, "net_income": 50, "total_assets": 1000}],
    )

    @field_validator("figures")
    @classmethod
    def check_figures(cls, value: dict[str, float | None]) -> dict[str, float | None]:
        if not value:
            raise ValueError("Provide at least one statement figure.")
        for name, number in value.items():
            if number is not None and not math.isfinite(number):
                raise ValueError(f"'{name}' must be a finite number.")
        return value


class RatioResult(BaseModel):
    label: str
    formula: str
    value: float | None
    unit: str
    meaning: str
    note: str | None


class AnalyzeResponse(BaseModel):
    ratios: dict[str, RatioResult]


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class DashboardResponse(BaseModel):
    data: dict[str, int | float]
    models: dict[str, dict]
    top_features: list[FeatureImportance]


class BenchmarkRow(BaseModel):
    name: str
    build_seconds: float
    memory_mb: float
    median_latency_ms: float
    recall_at_1: float
    recall_at_5: float
    precision_at_5: float
    mrr: float
    agreement_with_exact: float


class TransactionIn(BaseModel):
    transaction: dict[str, float] = Field(
        description="One transaction: Time, Amount, and V1 to V28.",
        examples=[_example_transaction()],
    )

    @field_validator("transaction")
    @classmethod
    def check_transaction(cls, value: dict[str, float]) -> dict[str, float]:
        missing = [c for c in RAW_REQUIRED if c not in value]
        if missing:
            raise ValueError(
                f"Missing field(s): {missing}. A transaction needs Time, Amount, and V1 to V28."
            )
        if value["Amount"] < 0:
            raise ValueError("Amount cannot be negative.")
        for name, number in value.items():
            if not math.isfinite(number):
                raise ValueError(f"'{name}' must be a finite number.")
        return value


class FeatureExplanation(BaseModel):
    feature: str
    value: float
    typical_legitimate_value: float
    z_score: float
    model_importance: float
    unusualness: float


class PredictResponse(BaseModel):
    risk_score: float
    risk_level: str
    message: str
    explanation: list[FeatureExplanation]


class ReviewItem(BaseModel):
    row_number: int
    risk_score: float
    risk_level: str
    message: str
    explanation: list[FeatureExplanation]


class UploadResponse(BaseModel):
    transaction_count: int
    amount_summary: dict[str, float]
    high_value: dict[str, float]
    level_counts: dict[str, int]
    review_list: list[ReviewItem]
    note: str


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        examples=["How many employees does the company have?"],
    )


class RetrieveRequest(QuestionRequest):
    k: int = Field(default=5, ge=1, le=10, description="How many passages to return")


class PassageOut(BaseModel):
    chunk_id: str
    page: int
    score: float
    text: str


class RetrieveResponse(BaseModel):
    question: str
    passages: list[PassageOut]


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str]


class ReportInfo(BaseModel):
    filename: str | None = None
    title: str | None = None
    page_count: int | None = None
    pages_with_text: int | None = None
    chunk_count: int | None = None
    indexed_at: str | None = None
    note: str | None = None