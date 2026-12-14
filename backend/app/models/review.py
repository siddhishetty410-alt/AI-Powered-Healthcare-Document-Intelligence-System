"""
DocuMind AI — Human Review Model
----------------------------------
Stores human corrections alongside the original AI prediction.

Important design decision:
  We NEVER overwrite the AI prediction. The original extracted_json on
  the Document model stays intact. This table stores the corrected version
  separately so we can audit the difference and use it in evaluation.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, String, Text, Boolean
from sqlalchemy.orm import relationship

from backend.app.database.connection import Base


class DocumentReview(Base):
    __tablename__ = "document_reviews"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id = Column(String(36), ForeignKey("documents.id"), nullable=False, index=True)

    # The original AI prediction — copied here for reference, never modified
    original_prediction_json = Column(Text, nullable=True)

    # The human-corrected values
    corrected_json = Column(Text, nullable=True)

    # Which fields were changed (stored as JSON list of field names)
    changed_fields_json = Column(Text, nullable=True)

    # Notes from the reviewer
    reviewer_notes = Column(Text, nullable=True)

    # Status
    is_approved = Column(Boolean, default=False, nullable=False)

    # Timestamps
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    reviewed_at = Column(DateTime(timezone=True), nullable=True)

    # Relationship back to document
    document = relationship("Document", back_populates="review")

    def __repr__(self) -> str:
        return f"<DocumentReview doc={self.document_id} approved={self.is_approved}>"
