"""Endpoints for ratios, the fraud model, transaction uploads, the annual report,
chat, and the vector benchmark.

Part 3 of Phase 10. /retrieve uses only the embedding model. /chat calls Gemini.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.agent.graph import run_agent
from backend.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BenchmarkRow,
    ChatResponse,
    DashboardResponse,
    PassageOut,
    PredictResponse,
    QuestionRequest,
    ReportInfo,
    RetrieveRequest,
    RetrieveResponse,
    TransactionIn,
    UploadResponse,
)
from backend.config import settings
from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.financial_analysis.ratios import compute_ratios
from backend.ml_models.model_config import METRICS_PATH, MODEL_PATH
from backend.ml_models.predict import load_bundle, predict_transactions
from backend.rag.embeddings import embed_query
from backend.rag.vector_store import VectorStore
from backend.services import report_service, upload_analysis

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


@lru_cache(maxsize=1)
def _load_model_bundle() -> dict:
    """Load the fraud model once, then keep it in memory until the server restarts."""
    return load_bundle(MODEL_PATH)


def _model_or_503() -> dict:
    try:
        return _load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


def _store_or_503() -> VectorStore:
    try:
        return report_service.active_index()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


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


@router.post("/predict", response_model=PredictResponse)
def predict(request: TransactionIn) -> PredictResponse:
    """Score one transaction with the saved fraud model."""
    bundle = _model_or_503()
    result = predict_transactions([request.transaction], bundle=bundle)[0]
    return PredictResponse(**result)


@router.post("/upload", response_model=UploadResponse)
def upload(
    file: UploadFile = File(..., description="CSV with Time, Amount, and V1 to V28"),
) -> dict:
    """Score every transaction in a CSV and return a summary plus the highest-risk rows."""
    data = file.file.read(upload_analysis.MAX_UPLOAD_BYTES + 1)
    if len(data) > upload_analysis.MAX_UPLOAD_BYTES:
        limit_mb = upload_analysis.MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The file is larger than {limit_mb} MB. Split it into smaller files.",
        )
    df = upload_analysis.read_transactions_csv(data)
    bundle = _model_or_503()
    logger.info("Scoring %d uploaded transactions", len(df))
    return upload_analysis.analyse_transactions(df, bundle)


@router.post("/report", response_model=ReportInfo)
def upload_report(
    file: UploadFile = File(..., description="An annual report in PDF format"),
) -> dict:
    """Replace the active report with an uploaded PDF. Indexing a full report takes several minutes."""
    data = file.file.read(report_service.MAX_PDF_BYTES + 1)
    if len(data) > report_service.MAX_PDF_BYTES:
        limit_mb = report_service.MAX_PDF_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The file is larger than {limit_mb} MB.",
        )
    try:
        return report_service.replace_report(
            data, file.filename or "uploaded.pdf", report_service.get_embedder()
        )
    except report_service.ReportError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/report", response_model=ReportInfo)
def get_report() -> dict:
    """Details of the report the system is currently using."""
    try:
        return report_service.report_info()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    """Find the report passages closest to a question. Uses the embedding model, not Gemini."""
    store = _store_or_503()
    query = embed_query(report_service.get_embedder(), request.question)
    hits = store.search(query, k=request.k)
    return RetrieveResponse(
        question=request.question,
        passages=[
            PassageOut(
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                score=round(score, 3),
                text=" ".join(chunk.text.split())[:600],
            )
            for chunk, score in hits
        ],
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: QuestionRequest) -> ChatResponse:
    """Answer a question with the agent, which chooses between the calculator, the fraud
    model, and the report search. Calls Gemini, so it counts against the daily quota."""
    if not settings.llm_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM_API_KEY is not set in .env. Chat needs a Gemini key.",
        )
    try:
        result = run_agent(request.question)
    except Exception as exc:
        logger.exception("The agent failed to answer")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"The assistant could not answer ({type(exc).__name__}). "
                "If this persists, check the Gemini daily quota in AI Studio."
            ),
        ) from exc
    return ChatResponse(**result)


