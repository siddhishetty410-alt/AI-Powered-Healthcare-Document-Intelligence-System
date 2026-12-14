"""
DocuMind AI — Document API Schemas
-------------------------------------
Request and response shapes for document-related API endpoints.
"""

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field

from backend.app.models.document import DocumentStatus
from backend.app.schemas.extraction import ExtractedFields


class DocumentUploadResponse(BaseModel):
    """Returned when a document is successfully uploaded."""
    document_id: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    status: DocumentStatus
    message: str


class DocumentSummary(BaseModel):
    """Brief document info for list views."""
    document_id: str
    original_filename: str
    file_type: str
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime
    has_extraction: bool
    has_review: bool


class DocumentDetail(BaseModel):
    """Full document details including OCR and extraction results."""
    document_id: str
    original_filename: str
    file_type: str
    file_size_bytes: int | None
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime

    # OCR
    ocr_engine: str | None = None
    ocr_text: str | None = None
    ocr_processing_time_seconds: float | None = None
    ocr_page_count: int | None = None
    ocr_error: str | None = None

    # Extraction
    extracted_fields: ExtractedFields | None = None
    extraction_model: str | None = None
    extraction_prompt_version: str | None = None
    extraction_processing_time_seconds: float | None = None
    extraction_input_tokens: int | None = None
    extraction_output_tokens: int | None = None
    extraction_error: str | None = None

    # Validation
    validation_passed: bool | None = None
    validation_errors: list[str] | None = None

    # Review
    has_review: bool = False
    review_summary: dict[str, Any] | None = None

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """Paginated document list."""
    total: int
    page: int
    page_size: int
    documents: list[DocumentSummary]


class ExtractionRequest(BaseModel):
    """Request to run extraction on an already-uploaded document."""
    document_id: str
    model_override: str | None = Field(
        None,
        description="Override the default LLM model for this extraction"
    )
    prompt_version: str | None = Field(
        None,
        description="Use a specific prompt version (default: latest)"
    )
    force_rerun: bool = Field(
        False,
        description="Re-run even if extraction results already exist"
    )


class ReviewRequest(BaseModel):
    """Human correction request for a document."""
    corrected_fields: ExtractedFields
    reviewer_notes: str | None = None
    is_approved: bool = False


class ReviewResponse(BaseModel):
    """Returned after saving a human review."""
    document_id: str
    review_id: str
    changed_fields: list[str]
    is_approved: bool
    message: str
