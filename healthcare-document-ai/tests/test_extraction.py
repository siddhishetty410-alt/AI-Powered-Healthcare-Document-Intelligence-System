"""
Tests for the extraction pipeline.
Uses MockLLMClient — no API key required.
"""

import pytest
from backend.app.extraction.extractor import ExtractionService
from backend.app.extraction.llm_client import MockLLMClient
from backend.app.extraction.prompts import get_prompt, PROMPT_REGISTRY
from backend.app.schemas.extraction import ExtractedFields, ExtractionResult


SAMPLE_OCR_TEXT = """HEALTHCARE CLAIM FORM
Patient Name: Synthetic Patient Alpha
Date of Birth: 1990-03-15
Member ID: MEM-10021
Insurance Provider: Example Health Insurance Co.
Date of Service: 2026-01-15
Provider Name: Sample Medical Center
Diagnosis Code: Z00.00
Claim Amount: $2,500.00
"""


class TestExtractionService:

    def setup_method(self):
        """Use MockLLMClient so tests run without API credentials."""
        self.service = ExtractionService(llm_client=MockLLMClient())

    def test_extraction_returns_result(self):
        result = self.service.extract(
            document_id="test-001",
            ocr_text=SAMPLE_OCR_TEXT,
        )
        assert isinstance(result, ExtractionResult)
        assert result.document_id == "test-001"

    def test_extraction_finds_patient_name(self):
        result = self.service.extract(
            document_id="test-002",
            ocr_text=SAMPLE_OCR_TEXT,
        )
        assert result.extracted_fields.patient_name is not None
        assert len(result.extracted_fields.patient_name) > 0

    def test_extraction_finds_member_id(self):
        result = self.service.extract(
            document_id="test-003",
            ocr_text=SAMPLE_OCR_TEXT,
        )
        assert result.extracted_fields.member_id is not None

    def test_extraction_finds_claim_amount(self):
        result = self.service.extract(
            document_id="test-004",
            ocr_text=SAMPLE_OCR_TEXT,
        )
        assert result.extracted_fields.claim_amount is not None
        assert result.extracted_fields.claim_amount > 0

    def test_empty_ocr_text_returns_empty_result(self):
        result = self.service.extract(
            document_id="test-005",
            ocr_text="",
        )
        assert result.extraction_error is not None
        assert result.all_fields_null

    def test_extraction_includes_timing(self):
        result = self.service.extract(
            document_id="test-006",
            ocr_text=SAMPLE_OCR_TEXT,
        )
        assert result.extraction_time_seconds is not None
        assert result.extraction_time_seconds >= 0

    def test_evidence_fields_populated_with_v2_prompt(self):
        result = self.service.extract(
            document_id="test-007",
            ocr_text=SAMPLE_OCR_TEXT,
            prompt_version="v2",
        )
        assert result.evidence_fields is not None
        # At least one field should have evidence
        evidence_dict = result.evidence_fields.model_dump()
        any_evidence = any(
            v.get("evidence") is not None
            for v in evidence_dict.values()
        )
        assert any_evidence


class TestExtractedFieldsSchema:

    def test_date_normalisation_slash_format(self):
        fields = ExtractedFields(date_of_birth="03/15/1990")
        assert fields.date_of_birth == "1990-03-15"

    def test_date_normalisation_iso_format(self):
        fields = ExtractedFields(date_of_birth="1990-03-15")
        assert fields.date_of_birth == "1990-03-15"

    def test_claim_amount_strips_currency(self):
        fields = ExtractedFields(claim_amount="$2,500.00")
        assert fields.claim_amount == 2500.00

    def test_claim_amount_accepts_float(self):
        fields = ExtractedFields(claim_amount=1234.56)
        assert fields.claim_amount == 1234.56

    def test_null_fields_allowed(self):
        fields = ExtractedFields()
        assert fields.patient_name is None
        assert fields.claim_amount is None

    def test_all_fields_null_property(self):
        result = ExtractionResult(
            document_id="x",
            extracted_fields=ExtractedFields(),
        )
        assert result.all_fields_null is True

    def test_extracted_field_count(self):
        fields = ExtractedFields(
            patient_name="Test Patient",
            member_id="MEM-10001",
            claim_amount=500.0,
        )
        result = ExtractionResult(document_id="x", extracted_fields=fields)
        assert result.extracted_field_count == 3


class TestPrompts:

    def test_all_prompt_versions_available(self):
        assert "v1" in PROMPT_REGISTRY
        assert "v2" in PROMPT_REGISTRY

    def test_get_prompt_returns_correct_version(self):
        p = get_prompt("v1")
        assert p.version == "v1"

    def test_get_prompt_default_is_v2(self):
        p = get_prompt(None)
        assert p.version == "v2"

    def test_prompt_has_format_placeholder(self):
        p = get_prompt("v1")
        # Should have {ocr_text} placeholder
        assert "{ocr_text}" in p.user_prompt_template

    def test_unknown_prompt_raises_error(self):
        with pytest.raises(ValueError):
            get_prompt("v99")
