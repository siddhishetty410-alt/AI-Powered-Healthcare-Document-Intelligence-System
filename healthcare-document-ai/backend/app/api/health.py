"""Health check endpoint."""
from fastapi import APIRouter
from pydantic import BaseModel
from backend.app.core.config import get_settings
from backend.app.ocr.engine import get_ocr_engine

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    llm_configured: bool
    ocr_engine: str
    ocr_available: bool
    database: str


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """
    Returns application health information.
    Use this endpoint to verify the service is running and check
    which components are properly configured.
    """
    settings = get_settings()
    ocr = get_ocr_engine()

    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=settings.app_version,
        llm_configured=settings.is_llm_configured,
        ocr_engine=settings.ocr_engine,
        ocr_available=ocr.is_available(),
        database=settings.database_url.split("///")[0] if ":///" in settings.database_url else "connected",
    )
