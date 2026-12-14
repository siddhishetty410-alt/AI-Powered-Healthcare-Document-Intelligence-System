"""Tests for field validation logic."""

import pytest
from pydantic import ValidationError as PydanticValidationError
from backend.app.schemas.extraction import ExtractedFields
from backend.app.validation.validator import validate_extracted_fields, compute_missing_field_rate


class TestValidation:

    def test_valid_fields_pass(self):
        fields = ExtractedFields(
            patient_name="Synthetic Patient",
            date_of_birth="1990-03-15",
            member_id="MEM-10021",
            diagnosis_code="Z00.00",
            date_of_service="2026-01-15",
            provider_name="Sample Hospital",
            insurance_provider="Example Insurance",
            claim_amount=2500.0,
        )
        passed, errors = validate_extracted_fields(fields)
        assert passed is True
        assert len(errors) == 0

    def test_negative_claim_amount_rejected_by_schema(self):
        """
        Pydantic's ge=0 constraint rejects negative amounts at schema creation.
        This is the correct behaviour — the schema is the first line of defence.
        """
        with pytest.raises(PydanticValidationError) as exc_info:
            ExtractedFields(claim_amount=-100.0)
        errors = exc_info.value.errors()
        assert any("greater_than_equal" in str(e.get("type", "")) for e in errors)

    def test_future_date_of_birth_fails(self):
        fields = ExtractedFields(date_of_birth="2099-01-01")
        passed, errors = validate_extracted_fields(fields)
        assert passed is False
        assert any("future" in e for e in errors)

    def test_invalid_date_format_fails(self):
        fields = ExtractedFields(date_of_birth="not-a-date")
        passed, errors = validate_extracted_fields(fields)
        assert passed is False

    def test_invalid_diagnosis_code_fails(self):
        fields = ExtractedFields(diagnosis_code="INVALID")
        passed, errors = validate_extracted_fields(fields)
        assert passed is False

    def test_valid_diagnosis_code_passes(self):
        fields = ExtractedFields(diagnosis_code="Z00.00")
        passed, errors = validate_extracted_fields(fields)
        # Only check diagnosis-related errors
        diag_errors = [e for e in errors if "diagnosis" in e.lower()]
        assert len(diag_errors) == 0

    def test_all_null_fields_pass(self):
        """Missing fields should not fail validation — they are expected."""
        fields = ExtractedFields()
        passed, errors = validate_extracted_fields(fields)
        assert passed is True

    def test_missing_field_rate_all_null(self):
        fields = ExtractedFields()
        rate = compute_missing_field_rate(fields)
        assert rate == 1.0

    def test_missing_field_rate_all_filled(self):
        fields = ExtractedFields(
            patient_name="A",
            date_of_birth="1990-01-01",
            member_id="MEM-10001",
            diagnosis_code="Z00.00",
            date_of_service="2026-01-01",
            provider_name="B",
            insurance_provider="C",
            claim_amount=100.0,
        )
        rate = compute_missing_field_rate(fields)
        assert rate == 0.0

    def test_missing_field_rate_partial(self):
        fields = ExtractedFields(patient_name="A", member_id="MEM-10001")
        rate = compute_missing_field_rate(fields)
        assert 0.0 < rate < 1.0
