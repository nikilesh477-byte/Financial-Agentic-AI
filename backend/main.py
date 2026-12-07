"""FastAPI application entry point."""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings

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