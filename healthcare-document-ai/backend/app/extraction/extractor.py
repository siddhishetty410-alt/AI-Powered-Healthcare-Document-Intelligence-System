"""
DocuMind AI — Extraction Service
-----------------------------------
Orchestrates the full extraction pipeline:
  OCR text → LLM prompt → JSON response → Pydantic validation → ExtractionResult

This is the most important service in the application. Here is what it does:

1. Receives OCR text from the OCR engine.
2. Selects the appropriate prompt template.
3. Sends the text to the LLM.
4. Parses the JSON response.
5. Maps it to the correct Pydantic schema (flat or evidence-based).
6. Runs business-rule validation.
7. Returns a fully populated ExtractionResult.

What prevents hallucination?
  - The prompt explicitly says "return null if not found".
  - We validate the response against known constraints (date format, numeric amounts).
  - Evidence mode (v2 prompt) requires the LLM to quote the supporting text,
    making invented values easier to detect during human review.
"""

import json
import logging
import time
from pathlib import Path

from backend.app.core.config import get_settings
from backend.app.core.exceptions import ExtractionError, MalformedLLMResponseError
from backend.app.extraction.llm_client import BaseLLMClient, get_llm_client
from backend.app.extraction.prompts import get_prompt
from backend.app.schemas.extraction import (
    ExtractedFields,
    ExtractedFieldsWithEvidence,
    ExtractionResult,
    FieldEvidence,
)
from backend.app.validation.validator import validate_extracted_fields

logger = logging.getLogger(__name__)


class ExtractionService:
    """
    Runs LLM-based information extraction on OCR text.

    Inject a custom LLM client for testing:
        service = ExtractionService(llm_client=MockLLMClient())
    """

    def __init__(self, llm_client: BaseLLMClient | None = None):
        self._llm = llm_client or get_llm_client()
        self._settings = get_settings()

    def extract(
        self,
        document_id: str,
        ocr_text: str,
        prompt_version: str | None = None,
        model_override: str | None = None,
        ocr_time_seconds: float | None = None,
    ) -> ExtractionResult:
        """
        Run extraction on OCR text and return structured ExtractionResult.

        Args:
            document_id: Unique document identifier.
            ocr_text: Text from OCR engine.
            prompt_version: Use a specific prompt version (default: v2).
            model_override: Override the LLM model for this call.
            ocr_time_seconds: OCR time to include in the result metadata.

        Returns:
            ExtractionResult with extracted fields and metadata.
        """
        if not ocr_text or not ocr_text.strip():
            logger.warning("Empty OCR text for document %s", document_id)
            return ExtractionResult(
                document_id=document_id,
                extracted_fields=ExtractedFields(),
                ocr_text=ocr_text,
                validation_passed=False,
                validation_errors=["OCR text is empty — cannot extract fields"],
                extraction_error="Empty OCR text",
            )

        prompt = get_prompt(prompt_version)
        effective_version = prompt.version

        # Truncate very long OCR text to avoid exceeding token limits
        # 12000 chars ≈ 3000 tokens, well within context windows of modern LLMs
        truncated_text = ocr_text[:12000]
        if len(ocr_text) > 12000:
            logger.warning(
                "OCR text for document %s truncated from %d to 12000 chars",
                document_id, len(ocr_text)
            )

        user_prompt = prompt.user_prompt_template.format(ocr_text=truncated_text)

        start_time = time.monotonic()
        try:
            llm_response = self._llm.chat(
                system_prompt=prompt.system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as e:
            elapsed = time.monotonic() - start_time
            logger.error("LLM call failed for document %s: %s", document_id, e)
            return ExtractionResult(
                document_id=document_id,
                extracted_fields=ExtractedFields(),
                ocr_text=ocr_text,
                model_used=self._settings.llm_model,
                prompt_version=effective_version,
                ocr_time_seconds=ocr_time_seconds,
                extraction_time_seconds=elapsed,
                total_time_seconds=(ocr_time_seconds or 0) + elapsed,
                extraction_error=str(e),
            )

        extraction_time = time.monotonic() - start_time

        # Parse JSON response
        try:
            raw_data = self._llm.parse_json_response(llm_response)
        except MalformedLLMResponseError as e:
            logger.error("Malformed LLM response for document %s: %s", document_id, e.message)
            return ExtractionResult(
                document_id=document_id,
                extracted_fields=ExtractedFields(),
                ocr_text=ocr_text,
                model_used=llm_response.model,
                prompt_version=effective_version,
                ocr_time_seconds=ocr_time_seconds,
                extraction_time_seconds=extraction_time,
                total_time_seconds=(ocr_time_seconds or 0) + extraction_time,
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                extraction_error=str(e),
            )

        # Map to schema — v2 returns evidence-wrapped fields, v1 returns flat
        if effective_version == "v2":
            flat_fields, evidence_fields = self._parse_v2_response(raw_data)
        else:
            flat_fields = self._parse_v1_response(raw_data)
            evidence_fields = None

        # Validate extracted fields
        validation_passed, validation_errors = validate_extracted_fields(flat_fields)

        total_time = (ocr_time_seconds or 0) + extraction_time

        result = ExtractionResult(
            document_id=document_id,
            extracted_fields=flat_fields,
            evidence_fields=evidence_fields,
            ocr_text=ocr_text,
            model_used=llm_response.model,
            prompt_version=effective_version,
            ocr_time_seconds=ocr_time_seconds,
            extraction_time_seconds=extraction_time,
            total_time_seconds=total_time,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            validation_passed=validation_passed,
            validation_errors=validation_errors,
        )

        logger.info(
            "Extraction complete: doc=%s fields_found=%d validation=%s time=%.2fs",
            document_id,
            result.extracted_field_count,
            "PASS" if validation_passed else "FAIL",
            total_time,
        )
        return result

    def _parse_v1_response(self, raw_data: dict) -> ExtractedFields:
        """Parse flat v1 response into ExtractedFields."""
        try:
            return ExtractedFields(**raw_data)
        except Exception as e:
            logger.warning("Failed to parse v1 response: %s. Using empty fields.", e)
            return ExtractedFields()

    def _parse_v2_response(
        self, raw_data: dict
    ) -> tuple[ExtractedFields, ExtractedFieldsWithEvidence]:
        """
        Parse evidence-wrapped v2 response.
        Returns both a flat ExtractedFields and a full ExtractedFieldsWithEvidence.
        """
        evidence_dict: dict = {}
        flat_dict: dict = {}

        field_names = [
            "patient_name", "date_of_birth", "member_id", "diagnosis_code",
            "date_of_service", "provider_name", "insurance_provider", "claim_amount"
        ]

        for field_name in field_names:
            raw_field = raw_data.get(field_name, {})

            if isinstance(raw_field, dict):
                value = raw_field.get("value")
                evidence = raw_field.get("evidence")
                status = raw_field.get("status", "missing" if value is None else "extracted")
            else:
                # Handle flat value (LLM sometimes ignores evidence format)
                value = raw_field if raw_field != "" else None
                evidence = None
                status = "missing" if value is None else "extracted"

            flat_dict[field_name] = value
            evidence_dict[field_name] = FieldEvidence(
                value=value,
                evidence=evidence,
                status=status,
            )

        try:
            flat_fields = ExtractedFields(**flat_dict)
        except Exception as e:
            logger.warning("ExtractedFields validation failed during parse: %s", e)
            flat_fields = ExtractedFields()

        evidence_fields = ExtractedFieldsWithEvidence(**evidence_dict)
        return flat_fields, evidence_fields


def save_extraction_result(result: ExtractionResult, output_dir: str | Path) -> Path:
    """Save an ExtractionResult as a JSON file for debugging and audit trails."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result.document_id}_extraction.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, indent=2, default=str)

    return output_path
