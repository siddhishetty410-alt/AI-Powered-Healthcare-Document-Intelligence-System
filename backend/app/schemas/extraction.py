"""
DocuMind AI — Extraction Schemas
----------------------------------
Pydantic models that define the structure of extracted healthcare fields.

Why separate schemas from DB models?
  DB models describe how data is stored. Schemas describe how data is
  transmitted (request/response). Keeping them separate means you can
  change the storage format without breaking the API, and vice versa.

Evidence fields:
  Each extracted field can optionally carry the supporting OCR text that
  justified the extraction. This makes the system auditable — you can
  trace every extracted value back to a specific piece of OCR text.
"""

from datetime import date
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator
import re


class FieldEvidence(BaseModel):
    """Evidence supporting a single extracted field."""
    value: Any = None
    evidence: str | None = Field(None, description="Verbatim OCR text that produced this value")
    status: Literal["extracted", "missing", "uncertain", "invalid"] = "missing"
    confidence_note: str | None = Field(
        None,
        description="Qualitative note about extraction reliability. Not a calibrated probability."
    )


class ExtractedFields(BaseModel):
    """
    Core extraction schema.

    Every field uses Optional because real documents are often incomplete.
    Missing fields return None — the LLM must never invent values.
    """
    patient_name: str | None = Field(None, description="Patient full name as it appears on the document")
    date_of_birth: str | None = Field(None, description="Date of birth in YYYY-MM-DD format")
    member_id: str | None = Field(None, description="Insurance member or patient ID")
    diagnosis_code: str | None = Field(None, description="ICD-style diagnosis code")
    date_of_service: str | None = Field(None, description="Date of service in YYYY-MM-DD format")
    provider_name: str | None = Field(None, description="Healthcare provider or hospital name")
    insurance_provider: str | None = Field(None, description="Insurance company name")
    claim_amount: float | None = Field(None, description="Claim amount in USD", ge=0)

    @field_validator("date_of_birth", "date_of_service", mode="before")
    @classmethod
    def normalise_date(cls, v: Any) -> str | None:
        """Accept YYYY-MM-DD, MM/DD/YYYY, DD-MM-YYYY and return YYYY-MM-DD."""
        if v is None or v == "":
            return None
        if isinstance(v, date):
            return v.isoformat()
        v = str(v).strip()
        # Try ISO format first
        if re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            return v
        # Try MM/DD/YYYY
        m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", v)
        if m:
            return f"{m.group(3)}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"
        # Try DD-MM-YYYY
        m = re.match(r"^(\d{1,2})-(\d{1,2})-(\d{4})$", v)
        if m:
            return f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}"
        return v  # Return as-is; validation will catch bad formats

    @field_validator("claim_amount", mode="before")
    @classmethod
    def parse_claim_amount(cls, v: Any) -> float | None:
        if v is None or v == "":
            return None
        if isinstance(v, (int, float)):
            return float(v)
        # Remove currency symbols and commas
        cleaned = re.sub(r"[,$£€\s]", "", str(v))
        try:
            return float(cleaned)
        except ValueError:
            return None


class ExtractedFieldsWithEvidence(BaseModel):
    """
    Extended extraction schema that includes per-field evidence.
    Used when the LLM returns evidence alongside extracted values.
    """
    patient_name: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    date_of_birth: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    member_id: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    diagnosis_code: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    date_of_service: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    provider_name: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    insurance_provider: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))
    claim_amount: FieldEvidence = Field(default_factory=lambda: FieldEvidence(status="missing"))

    def to_flat(self) -> ExtractedFields:
        """Convert evidence-wrapped schema to flat ExtractedFields."""
        return ExtractedFields(
            patient_name=self.patient_name.value,
            date_of_birth=self.date_of_birth.value,
            member_id=self.member_id.value,
            diagnosis_code=self.diagnosis_code.value,
            date_of_service=self.date_of_service.value,
            provider_name=self.provider_name.value,
            insurance_provider=self.insurance_provider.value,
            claim_amount=self.claim_amount.value,
        )


class ExtractionResult(BaseModel):
    """Full extraction result including metadata."""
    document_id: str
    extracted_fields: ExtractedFields
    evidence_fields: ExtractedFieldsWithEvidence | None = None
    ocr_text: str | None = None
    model_used: str | None = None
    prompt_version: str | None = None
    ocr_time_seconds: float | None = None
    extraction_time_seconds: float | None = None
    total_time_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    validation_passed: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    extraction_error: str | None = None

    @property
    def all_fields_null(self) -> bool:
        d = self.extracted_fields.model_dump()
        return all(v is None for v in d.values())

    @property
    def extracted_field_count(self) -> int:
        d = self.extracted_fields.model_dump()
        return sum(1 for v in d.values() if v is not None)
