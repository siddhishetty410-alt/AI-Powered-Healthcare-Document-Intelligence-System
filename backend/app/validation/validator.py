"""
DocuMind AI — Field Validator
--------------------------------
Business-rule validation on top of Pydantic schema validation.

Why a separate validation layer?
  Pydantic validates types and formats. Business rules validate meaning.
  For example, Pydantic accepts "9999-99-99" as a string, but we know
  that is not a valid date. Business rules catch that.

Design:
  - Returns (passed: bool, errors: list[str])
  - Never modifies the extracted data
  - Flags issues but does not block processing
"""

import re
import logging
from datetime import date, datetime

from backend.app.schemas.extraction import ExtractedFields

logger = logging.getLogger(__name__)

# Synthetic dataset constraints — must match the dataset generator
MEMBER_ID_PATTERN = re.compile(r"^MEM-\d{5}$")
DIAGNOSIS_CODE_PATTERN = re.compile(r"^[A-Z]\d{2}(\.\d{1,2})?$")
MIN_CLAIM_AMOUNT = 0.0
MAX_CLAIM_AMOUNT = 1_000_000.0  # Synthetic dataset upper bound


def validate_date_string(value: str, field_name: str) -> list[str]:
    """Validate that a string is a real calendar date."""
    errors = []
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", value):
        errors.append(f"{field_name}: expected YYYY-MM-DD format, got '{value}'")
        return errors
    try:
        parsed = date.fromisoformat(value)
        # Date must not be in the future (future DOB is impossible)
        if field_name == "date_of_birth" and parsed > date.today():
            errors.append(f"{field_name}: date {value} is in the future")
        # Date of service must not be before year 2000 for synthetic data
        if field_name == "date_of_service" and parsed.year < 2000:
            errors.append(f"{field_name}: date {value} seems too far in the past")
    except ValueError:
        errors.append(f"{field_name}: '{value}' is not a valid calendar date")
    return errors


def validate_extracted_fields(fields: ExtractedFields) -> tuple[bool, list[str]]:
    """
    Run business-rule validation on extracted fields.

    Returns:
        (passed, errors) where passed is True only when no errors found.
    """
    errors: list[str] = []

    # Date of birth validation
    if fields.date_of_birth is not None:
        errors.extend(validate_date_string(fields.date_of_birth, "date_of_birth"))

    # Date of service validation
    if fields.date_of_service is not None:
        errors.extend(validate_date_string(fields.date_of_service, "date_of_service"))

    # Claim amount validation
    if fields.claim_amount is not None:
        if fields.claim_amount < MIN_CLAIM_AMOUNT:
            errors.append(f"claim_amount: negative value {fields.claim_amount} is invalid")
        if fields.claim_amount > MAX_CLAIM_AMOUNT:
            errors.append(
                f"claim_amount: {fields.claim_amount} exceeds maximum expected value {MAX_CLAIM_AMOUNT}"
            )

    # Member ID format validation (soft — only warn, not block)
    if fields.member_id is not None:
        if not MEMBER_ID_PATTERN.match(fields.member_id):
            # This is a warning, not a hard error — real documents may have different formats
            logger.debug("member_id '%s' does not match expected MEM-NNNNN format", fields.member_id)

    # Diagnosis code format validation
    if fields.diagnosis_code is not None:
        if not DIAGNOSIS_CODE_PATTERN.match(fields.diagnosis_code.upper()):
            errors.append(
                f"diagnosis_code: '{fields.diagnosis_code}' does not match expected ICD format (e.g., Z00.00)"
            )

    # Empty string checks (should be None, not "")
    for field_name in ["patient_name", "provider_name", "insurance_provider"]:
        value = getattr(fields, field_name)
        if value is not None and value.strip() == "":
            errors.append(f"{field_name}: empty string extracted — should be null if not found")

    passed = len(errors) == 0
    return passed, errors


def compute_missing_field_rate(fields: ExtractedFields) -> float:
    """Return the fraction of fields that are null."""
    all_fields = fields.model_dump()
    total = len(all_fields)
    missing = sum(1 for v in all_fields.values() if v is None)
    return missing / total if total > 0 else 0.0
