"""
DocuMind AI — FastAPI Application Entry Point
----------------------------------------------
Run with:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import get_settings
from backend.app.core.exceptions import (
    DocuMindError,
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileTypeError,
    LLMNotConfiguredError,
    LLMProviderError,
    OCREngineNotAvailableError,
)
from backend.app.core.logging_config import setup_logging
from backend.app.database.connection import create_tables

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    setup_logging()
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    logger.info("DB=%s | OCR=%s | LLM=%s/%s",
                settings.database_url.split("///")[0],
                settings.ocr_engine,
                settings.llm_provider,
                settings.llm_model)

    # Ensure required directories exist
    settings.get_upload_path()
    settings.get_eval_results_path()
    settings.get_rag_index_path()
    Path("logs").mkdir(exist_ok=True)

    create_tables()
    logger.info("Database tables verified")
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    """
    Application factory.
    Using a factory function means the app can be created with different
    configurations in tests without affecting the global state.
    """
    settings = get_settings()

    application = FastAPI(
        title="DocuMind AI",
        description=(
            "## AI-Powered Document Intelligence Platform\n\n"
            "Upload healthcare and insurance documents to extract structured information "
            "using OCR + LLM, validate fields, run evaluations, and query documents with RAG.\n\n"
            "### Quick Start\n"
            "1. `POST /api/upload-document` — Upload a PDF or image\n"
            "2. `POST /api/extract` — Run OCR + AI extraction\n"
            "3. `GET /api/documents/{id}` — View results\n"
            "4. `POST /api/review/{id}` — Correct any errors\n"
        ),
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Import and register routers ---
    # Imported inside the factory so env vars are set before module-level
    # code in each router runs (important for tests).
    from backend.app.api.health import router as health_router
    from backend.app.api.documents import router as documents_router
    from backend.app.api.evaluation import router as evaluation_router
    from backend.app.api.rag import router as rag_router

    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(evaluation_router)
    application.include_router(rag_router)

    # --- Exception handlers ---
    @application.exception_handler(DocumentNotFoundError)
    async def _doc_not_found(request: Request, exc: DocumentNotFoundError):
        return JSONResponse(status_code=404, content={"detail": exc.message})

    @application.exception_handler(InvalidFileTypeError)
    async def _invalid_file(request: Request, exc: InvalidFileTypeError):
        return JSONResponse(status_code=422, content={"detail": exc.message})

    @application.exception_handler(FileTooLargeError)
    async def _file_too_large(request: Request, exc: FileTooLargeError):
        return JSONResponse(status_code=413, content={"detail": exc.message})

    @application.exception_handler(LLMNotConfiguredError)
    async def _llm_not_configured(request: Request, exc: LLMNotConfiguredError):
        return JSONResponse(
            status_code=503,
            content={"detail": exc.message, "hint": exc.detail},
        )

    @application.exception_handler(LLMProviderError)
    async def _llm_error(request: Request, exc: LLMProviderError):
        return JSONResponse(status_code=502, content={"detail": exc.message})

    @application.exception_handler(OCREngineNotAvailableError)
    async def _ocr_unavailable(request: Request, exc: OCREngineNotAvailableError):
        return JSONResponse(
            status_code=503,
            content={
                "detail": exc.message,
                "hint": "Set OCR_ENGINE=mock in .env to run without Tesseract",
            },
        )

    @application.exception_handler(DocuMindError)
    async def _generic_error(request: Request, exc: DocuMindError):
        return JSONResponse(status_code=500, content={"detail": exc.message})

    @application.get("/", include_in_schema=False)
    def root():
        s = get_settings()
        return {
            "app": s.app_name,
            "version": s.app_version,
            "docs": "/docs",
            "health": "/health",
        }

    return application


# Module-level app instance used by uvicorn
app = create_app()
