"""
DocuMind AI — FastAPI Application Entry Point
----------------------------------------------
This file wires together all the components:
  - Application configuration
  - Database initialisation
  - API routes
  - Exception handlers
  - CORS middleware
  - Swagger documentation

Run with: uvicorn backend.main:app --reload
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import documents, evaluation, health, rag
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
    """
    Application startup and shutdown events.
    asynccontextmanager is the modern FastAPI way to handle startup/shutdown
    (replaces the deprecated @app.on_event decorators).
    """
    # Startup
    setup_logging()
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    logger.info("Database: %s", settings.database_url.split("///")[0])
    logger.info("OCR engine: %s", settings.ocr_engine)
    logger.info("LLM provider: %s | model: %s", settings.llm_provider, settings.llm_model)

    # Ensure required directories exist
    settings.get_upload_path()
    settings.get_eval_results_path()
    settings.get_rag_index_path()
    Path("logs").mkdir(exist_ok=True)

    # Create database tables
    create_tables()
    logger.info("Database tables created/verified")

    yield

    # Shutdown
    logger.info("Shutting down %s", settings.app_name)


settings = get_settings()

app = FastAPI(
    title="DocuMind AI",
    description="""
## AI-Powered Document Intelligence Platform

Upload healthcare and insurance documents to:
- **Extract** structured information using OCR + LLM
- **Validate** extracted fields with Pydantic
- **Review** and correct AI predictions
- **Evaluate** extraction accuracy with ground-truth data
- **Ask questions** about documents using RAG

### Quick Start
1. `POST /api/upload-document` — Upload a PDF or image
2. `POST /api/extract` — Run OCR + AI extraction
3. `GET /api/documents/{id}` — View results
4. `POST /api/review/{id}` — Correct any errors
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow the Streamlit frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins + ["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(evaluation.router)
app.include_router(rag.router)


# ------------------------------------------------------------------ #
#  Exception handlers                                                 #
# ------------------------------------------------------------------ #

@app.exception_handler(DocumentNotFoundError)
async def document_not_found_handler(request: Request, exc: DocumentNotFoundError):
    return JSONResponse(status_code=404, content={"detail": exc.message})


@app.exception_handler(InvalidFileTypeError)
async def invalid_file_type_handler(request: Request, exc: InvalidFileTypeError):
    return JSONResponse(status_code=422, content={"detail": exc.message})


@app.exception_handler(FileTooLargeError)
async def file_too_large_handler(request: Request, exc: FileTooLargeError):
    return JSONResponse(status_code=413, content={"detail": exc.message})


@app.exception_handler(LLMNotConfiguredError)
async def llm_not_configured_handler(request: Request, exc: LLMNotConfiguredError):
    return JSONResponse(
        status_code=503,
        content={"detail": exc.message, "hint": exc.detail},
    )


@app.exception_handler(LLMProviderError)
async def llm_provider_error_handler(request: Request, exc: LLMProviderError):
    return JSONResponse(status_code=502, content={"detail": exc.message})


@app.exception_handler(OCREngineNotAvailableError)
async def ocr_not_available_handler(request: Request, exc: OCREngineNotAvailableError):
    return JSONResponse(
        status_code=503,
        content={"detail": exc.message, "hint": "Set OCR_ENGINE=mock in .env to run without Tesseract"},
    )


@app.exception_handler(DocuMindError)
async def generic_documind_handler(request: Request, exc: DocuMindError):
    return JSONResponse(status_code=500, content={"detail": exc.message})


@app.get("/", include_in_schema=False)
def root():
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }
