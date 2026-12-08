"""Endpoints for ratio analysis, model results, and vector benchmark results.

Part 1 of Phase 10. None of these endpoints calls Gemini or loads the embedding model.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from backend.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BenchmarkRow,
    DashboardResponse,
)
from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.financial_analysis.ratios import compute_ratios
from backend.ml_models.model_config import METRICS_PATH

logger = logging.getLogger(__name__)
router = APIRouter()

BENCHMARK_PATH = PROJECT_ROOT / "docs" / "benchmark_results.json"


def _read_json(path: Path, what: str) -> dict | list:
    """Read a saved result file, or return 503 with the command that creates it."""
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{what} not found at {path.name}. Run the matching script first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Calculate every financial ratio that the supplied figures allow."""
    logger.info("Ratio analysis requested with %d figures", len(request.figures))
    return AnalyzeResponse(ratios=compute_ratios(request.figures))


@router.get("/dashboard", response_model=DashboardResponse)
def dashboard() -> DashboardResponse:
    """Results from the saved fraud model, for the frontend's overview page."""
    metrics = _read_json(METRICS_PATH, "Model metrics")
    return DashboardResponse(
        data=metrics["data"],
        models=metrics["models"],
        top_features=metrics["top_features"],
    )


@router.get("/vector-benchmark", response_model=list[BenchmarkRow])
def vector_benchmark() -> list[dict]:
    """Results of the Phase 6 comparison of FAISS, ChromaDB, and Qdrant."""
    return _read_json(BENCHMARK_PATH, "Benchmark results")


@router.get("/graph", status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
def graph() -> None:
    """Placeholder. The financial knowledge graph (Neo4j) is built in Phase 7."""
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="The knowledge graph is not built yet. It arrives in Phase 7.",
    )