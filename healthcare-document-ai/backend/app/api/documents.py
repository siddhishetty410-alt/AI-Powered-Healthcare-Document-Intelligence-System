"""
DocuMind AI — Document API Routes
------------------------------------
Handles: upload, extraction, listing, detail, review.
"""

import json
import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.exceptions import (
    DocumentNotFoundError,
    InvalidFileTypeError,
    FileTooLargeError,
)
from backend.app.database.connection import get_db
from backend.app.extraction.extractor import ExtractionService
from backend.app.models.document import Document, DocumentStatus
from backend.app.models.review import DocumentReview
from backend.app.ocr.engine import get_ocr_engine
from backend.app.rag.rag_service import RAGService
from backend.app.schemas.document import (
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
    ExtractionRequest,
    ReviewRequest,
    ReviewResponse,
)
from backend.app.schemas.extraction import ExtractedFields

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Documents"])

settings = get_settings()


def _get_document_or_404(document_id: str, db: Session) -> Document:
    """Shared helper: fetch document from DB or raise 404."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )
    return doc


def _validate_upload(file: UploadFile) -> None:
    """Validate file type and check size limit."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in settings.allowed_file_extensions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file type '{suffix}'. Allowed: {settings.allowed_file_extensions}",
        )


# ------------------------------------------------------------------ #
#  Upload                                                             #
# ------------------------------------------------------------------ #

@router.post(
    "/upload-document",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF or image document",
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a PDF, PNG, or JPG document.

    - Validates file type and size.
    - Saves the file to the upload directory.
    - Creates a database record with status=uploaded.
    - Returns a unique document_id for subsequent requests.
    """
    _validate_upload(file)

    document_id = str(uuid.uuid4())
    suffix = Path(file.filename or "file").suffix.lower()
    safe_filename = f"{document_id}{suffix}"
    upload_path = settings.get_upload_path() / safe_filename

    # Read and check file size
    contents = await file.read()
    if len(contents) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum size of {settings.max_file_size_mb}MB",
        )

    # Save to disk
    with open(upload_path, "wb") as f:
        f.write(contents)

    # Persist document record
    doc = Document(
        id=document_id,
        original_filename=file.filename or safe_filename,
        file_path=str(upload_path),
        file_size_bytes=len(contents),
        file_type=suffix.lstrip("."),
        status=DocumentStatus.UPLOADED,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    logger.info("Document uploaded: id=%s file=%s size=%d", document_id, file.filename, len(contents))

    return DocumentUploadResponse(
        document_id=document_id,
        original_filename=file.filename or safe_filename,
        file_type=doc.file_type,
        file_size_bytes=len(contents),
        status=DocumentStatus.UPLOADED,
        message="Document uploaded successfully. Use POST /api/extract to process it.",
    )


# ------------------------------------------------------------------ #
#  Extract                                                            #
# ------------------------------------------------------------------ #

@router.post(
    "/extract",
    summary="Run OCR and AI extraction on an uploaded document",
)
def extract_document(
    request: ExtractionRequest,
    db: Session = Depends(get_db),
):
    """
    Run OCR followed by LLM-based field extraction on an uploaded document.

    Steps:
      1. Load the document from storage.
      2. Run OCR to extract text.
      3. Send OCR text to the LLM with an extraction prompt.
      4. Validate extracted fields with Pydantic + business rules.
      5. Persist results and return structured JSON.
    """
    doc = _get_document_or_404(request.document_id, db)

    if doc.extracted_json and not request.force_rerun:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Extraction already completed. Use force_rerun=true to re-run.",
        )

    file_path = Path(doc.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document file not found on disk: {file_path.name}",
        )

    # --- OCR ---
    doc.status = DocumentStatus.OCR_PROCESSING
    db.commit()

    ocr_engine = get_ocr_engine()
    ocr_result = ocr_engine.process_document(file_path)

    if ocr_result.error:
        doc.status = DocumentStatus.OCR_FAILED
        doc.ocr_error = ocr_result.error
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"OCR failed: {ocr_result.error}",
        )

    doc.ocr_text = ocr_result.text
    doc.ocr_engine = ocr_result.engine
    doc.ocr_processing_time_seconds = ocr_result.processing_time_seconds
    doc.ocr_page_count = ocr_result.page_count
    doc.status = DocumentStatus.OCR_COMPLETE
    db.commit()

    # --- LLM Extraction ---
    doc.status = DocumentStatus.EXTRACTING
    db.commit()

    extractor = ExtractionService()
    extraction = extractor.extract(
        document_id=doc.id,
        ocr_text=ocr_result.text,
        prompt_version=request.prompt_version,
        ocr_time_seconds=ocr_result.processing_time_seconds,
    )

    if extraction.extraction_error:
        doc.status = DocumentStatus.EXTRACTION_FAILED
        doc.extraction_error = extraction.extraction_error
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Extraction failed: {extraction.extraction_error}",
        )

    # Persist extraction results
    doc.extracted_json = json.dumps(extraction.extracted_fields.model_dump())
    doc.extraction_model = extraction.model_used
    doc.extraction_prompt_version = extraction.prompt_version
    doc.extraction_processing_time_seconds = extraction.extraction_time_seconds
    doc.extraction_input_tokens = extraction.input_tokens
    doc.extraction_output_tokens = extraction.output_tokens
    doc.validation_passed = extraction.validation_passed
    doc.validation_errors_json = json.dumps(extraction.validation_errors)
    doc.status = DocumentStatus.VALIDATED if extraction.validation_passed else DocumentStatus.EXTRACTED
    db.commit()

    # Index into RAG (non-blocking)
    try:
        rag = RAGService()
        rag.index_document(
            document_id=doc.id,
            source_filename=doc.original_filename,
            ocr_text=ocr_result.text,
            page_texts=ocr_result.page_texts,
        )
    except Exception as e:
        logger.warning("RAG indexing failed for %s: %s", doc.id, e)

    logger.info(
        "Extraction complete: doc=%s fields=%d validation=%s",
        doc.id,
        extraction.extracted_field_count,
        "PASS" if extraction.validation_passed else "FAIL",
    )

    return {
        "document_id": doc.id,
        "status": doc.status,
        "extracted_fields": extraction.extracted_fields.model_dump(),
        "evidence_fields": extraction.evidence_fields.model_dump() if extraction.evidence_fields else None,
        "validation_passed": extraction.validation_passed,
        "validation_errors": extraction.validation_errors,
        "ocr_time_seconds": extraction.ocr_time_seconds,
        "extraction_time_seconds": extraction.extraction_time_seconds,
        "total_time_seconds": extraction.total_time_seconds,
        "model_used": extraction.model_used,
        "prompt_version": extraction.prompt_version,
    }


# ------------------------------------------------------------------ #
#  List documents                                                     #
# ------------------------------------------------------------------ #

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all uploaded documents",
)
def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status_filter: DocumentStatus | None = Query(None, alias="status"),
    db: Session = Depends(get_db),
):
    """Return a paginated list of uploaded documents."""
    query = db.query(Document)
    if status_filter:
        query = query.filter(Document.status == status_filter)

    total = query.count()
    documents = (
        query.order_by(Document.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    summaries = [
        DocumentSummary(
            document_id=doc.id,
            original_filename=doc.original_filename,
            file_type=doc.file_type,
            status=doc.status,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            has_extraction=doc.extracted_json is not None,
            has_review=doc.review is not None,
        )
        for doc in documents
    ]

    return DocumentListResponse(
        total=total,
        page=page,
        page_size=page_size,
        documents=summaries,
    )


# ------------------------------------------------------------------ #
#  Document detail                                                    #
# ------------------------------------------------------------------ #

@router.get(
    "/documents/{document_id}",
    response_model=DocumentDetail,
    summary="Get full document details",
)
def get_document(document_id: str, db: Session = Depends(get_db)):
    """Return full details for a single document including OCR and extraction results."""
    doc = _get_document_or_404(document_id, db)

    extracted_fields = None
    if doc.extracted_json:
        try:
            extracted_fields = ExtractedFields(**json.loads(doc.extracted_json))
        except Exception:
            pass

    validation_errors = []
    if doc.validation_errors_json:
        try:
            validation_errors = json.loads(doc.validation_errors_json)
        except Exception:
            pass

    review_summary = None
    if doc.review:
        review_summary = {
            "review_id": doc.review.id,
            "is_approved": doc.review.is_approved,
            "reviewed_at": str(doc.review.reviewed_at) if doc.review.reviewed_at else None,
            "reviewer_notes": doc.review.reviewer_notes,
        }

    return DocumentDetail(
        document_id=doc.id,
        original_filename=doc.original_filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        ocr_engine=doc.ocr_engine,
        ocr_text=doc.ocr_text,
        ocr_processing_time_seconds=doc.ocr_processing_time_seconds,
        ocr_page_count=doc.ocr_page_count,
        ocr_error=doc.ocr_error,
        extracted_fields=extracted_fields,
        extraction_model=doc.extraction_model,
        extraction_prompt_version=doc.extraction_prompt_version,
        extraction_processing_time_seconds=doc.extraction_processing_time_seconds,
        extraction_input_tokens=doc.extraction_input_tokens,
        extraction_output_tokens=doc.extraction_output_tokens,
        extraction_error=doc.extraction_error,
        validation_passed=doc.validation_passed,
        validation_errors=validation_errors,
        has_review=doc.review is not None,
        review_summary=review_summary,
    )


# ------------------------------------------------------------------ #
#  Human review                                                       #
# ------------------------------------------------------------------ #

@router.post(
    "/review/{document_id}",
    response_model=ReviewResponse,
    summary="Submit human corrections for extracted fields",
)
def submit_review(
    document_id: str,
    request: ReviewRequest,
    db: Session = Depends(get_db),
):
    """
    Save human corrections for a document's extracted fields.

    The original AI prediction is preserved — corrections are stored separately.
    This allows audit trails and before/after comparison.
    """
    from datetime import datetime, timezone

    doc = _get_document_or_404(document_id, db)

    if not doc.extracted_json:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No extraction results to review. Run extraction first.",
        )

    original = json.loads(doc.extracted_json)
    corrected = request.corrected_fields.model_dump()

    # Identify changed fields
    changed_fields = [
        k for k in corrected
        if str(original.get(k)) != str(corrected.get(k))
        and not (original.get(k) is None and corrected.get(k) is None)
    ]

    # Create or update review record
    if doc.review:
        review = doc.review
        review.corrected_json = json.dumps(corrected)
        review.changed_fields_json = json.dumps(changed_fields)
        review.reviewer_notes = request.reviewer_notes
        review.is_approved = request.is_approved
        review.reviewed_at = datetime.now(timezone.utc)
    else:
        review = DocumentReview(
            document_id=document_id,
            original_prediction_json=doc.extracted_json,
            corrected_json=json.dumps(corrected),
            changed_fields_json=json.dumps(changed_fields),
            reviewer_notes=request.reviewer_notes,
            is_approved=request.is_approved,
            reviewed_at=datetime.now(timezone.utc),
        )
        db.add(review)

    doc.status = DocumentStatus.REVIEWED if request.is_approved else DocumentStatus.REVIEW_PENDING
    db.commit()
    db.refresh(review)

    logger.info(
        "Review saved: doc=%s changed=%s approved=%s",
        document_id, changed_fields, request.is_approved
    )

    return ReviewResponse(
        document_id=document_id,
        review_id=review.id,
        changed_fields=changed_fields,
        is_approved=request.is_approved,
        message="Review saved successfully." if request.is_approved else "Review saved. Mark as approved when ready.",
    )


# ------------------------------------------------------------------ #
#  Search                                                             #
# ------------------------------------------------------------------ #

@router.get(
    "/search",
    summary="Search documents by extracted field values",
)
def search_documents(
    query: str = Query(..., min_length=2),
    db: Session = Depends(get_db),
):
    """
    Simple text search across extracted JSON fields.
    Returns documents where the OCR text or extracted fields contain the query.
    """
    q = f"%{query.lower()}%"
    docs = (
        db.query(Document)
        .filter(
            Document.ocr_text.ilike(q)
            | Document.extracted_json.ilike(q)
            | Document.original_filename.ilike(q)
        )
        .order_by(Document.created_at.desc())
        .limit(50)
        .all()
    )

    return {
        "query": query,
        "total": len(docs),
        "results": [
            {
                "document_id": d.id,
                "filename": d.original_filename,
                "status": d.status,
                "created_at": d.created_at,
            }
            for d in docs
        ],
    }
