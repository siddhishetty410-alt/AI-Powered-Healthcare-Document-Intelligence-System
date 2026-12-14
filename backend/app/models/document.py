"""
DocuMind AI — Document Database Model
---------------------------------------
Represents a document throughout its full lifecycle:
  upload → OCR → extraction → validation → review

One row per uploaded document. The extracted JSON is stored as a text
column to avoid a separate table while keeping it queryable via JSON
functions in SQLite/PostgreSQL.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum as PyEnum

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    Enum,
    Boolean,
)
from sqlalchemy.orm import relationship

from backend.app.database.connection import Base


class DocumentStatus(str, PyEnum):
    UPLOADED = "uploaded"
    OCR_PROCESSING = "ocr_processing"
    OCR_COMPLETE = "ocr_complete"
    OCR_FAILED = "ocr_failed"
    EXTRACTING = "extracting"
    EXTRACTED = "extracted"
    EXTRACTION_FAILED = "extraction_failed"
    VALIDATED = "validated"
    REVIEW_PENDING = "review_pending"
    REVIEWED = "reviewed"
    ERROR = "error"


class Document(Base):
    __tablename__ = "documents"

    # Primary key — UUID so documents can be identified without exposing a
    # sequential integer that reveals how many documents exist
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    # File information
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, nullable=True)
    file_type = Column(String(10), nullable=False)  # pdf, png, jpg

    # Processing status
    status = Column(
        Enum(DocumentStatus),
        default=DocumentStatus.UPLOADED,
        nullable=False,
        index=True,
    )

    # OCR results
    ocr_engine = Column(String(50), nullable=True)
    ocr_text = Column(Text, nullable=True)
    ocr_processing_time_seconds = Column(Float, nullable=True)
    ocr_page_count = Column(Integer, nullable=True)
    ocr_error = Column(Text, nullable=True)

    # LLM extraction results (stored as JSON string)
    extracted_json = Column(Text, nullable=True)
    extraction_model = Column(String(100), nullable=True)
    extraction_prompt_version = Column(String(50), nullable=True)
    extraction_processing_time_seconds = Column(Float, nullable=True)
    extraction_input_tokens = Column(Integer, nullable=True)
    extraction_output_tokens = Column(Integer, nullable=True)
    extraction_error = Column(Text, nullable=True)

    # Validation
    validation_passed = Column(Boolean, nullable=True)
    validation_errors_json = Column(Text, nullable=True)

    # Metadata
    dataset_document_id = Column(String(50), nullable=True, index=True)
    document_type = Column(String(50), nullable=True)
    difficulty_level = Column(String(20), nullable=True)

    # Timestamps
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Relationships
    review = relationship("DocumentReview", back_populates="document", uselist=False)

    def __repr__(self) -> str:
        return f"<Document id={self.id} file={self.original_filename} status={self.status}>"
