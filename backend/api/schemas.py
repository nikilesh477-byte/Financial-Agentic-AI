"""Request and response shapes for the API.

FastAPI uses these classes to check incoming data, reject bad input with a clear
error, and document each endpoint in Swagger at /docs.
"""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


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