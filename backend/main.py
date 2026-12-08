"""FastAPI application entry point."""
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router as api_router
from backend.config import settings
from backend.financial_analysis.errors import FinancialAnalysisError

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    description="Agentic AI-Powered Financial Intelligence and Risk Analysis System",
    version="0.1.0",
)

# CORS lets the React frontend (a different origin) call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.exception_handler(FinancialAnalysisError)
async def financial_error_handler(request: Request, exc: FinancialAnalysisError) -> JSONResponse:
    """Input the financial calculations cannot use gets a 422 response with the reason."""
    logger.warning("Rejected request to %s: %s", request.url.path, exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/")
def root() -> dict:
    """Welcome route."""
    return {
        "message": f"{settings.app_name} API is running",
        "docs": "/docs",
        "version": app.version,
    }


@app.get("/health")
def health() -> dict:
    """Used by the frontend's 'API connection status' indicator later."""
    logger.info("Health check called")
    return {"status": "ok", "environment": settings.app_env}