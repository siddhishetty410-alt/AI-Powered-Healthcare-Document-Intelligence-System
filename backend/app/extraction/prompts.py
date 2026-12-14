"""
DocuMind AI — Extraction Prompts
-----------------------------------
Versioned prompt templates for LLM-based information extraction.

Why versioned prompts?
  When we compare extraction quality between prompt versions, we need
  to know exactly which prompt produced which result. Versioning lets
  the evaluation system link results to the prompt that generated them.

Design principles applied here:
  1. Chain-of-thought instruction: tell the LLM to find evidence first.
  2. Explicit null instruction: "if not found, return null" prevents hallucination.
  3. Format specification: request JSON in a known schema.
  4. Negative examples: "do not invent" reinforces the null rule.
  5. Evidence requirement: asking for supporting text makes the extraction auditable.
"""

from dataclasses import dataclass


@dataclass
class PromptTemplate:
    version: str
    system_prompt: str
    user_prompt_template: str


# ------------------------------------------------------------------
# Version 1 — Standard extraction prompt
# ------------------------------------------------------------------

PROMPT_V1 = PromptTemplate(
    version="v1",
    system_prompt="""You are a healthcare document information extraction specialist.
Your task is to extract specific fields from OCR-extracted text of healthcare and insurance documents.

IMPORTANT RULES:
1. Only extract information that is explicitly present in the text.
2. If a field is not found, return null — never invent or infer values.
3. Do not correct or improve names, codes, or identifiers.
4. Return dates in YYYY-MM-DD format only.
5. Return claim_amount as a numeric value without currency symbols.
6. Return your response as valid JSON only — no explanation text outside the JSON.
""",
    user_prompt_template="""Extract the following fields from this healthcare document text.

DOCUMENT TEXT:
{ocr_text}

FIELDS TO EXTRACT:
- patient_name: Full name of the patient as it appears in the document
- date_of_birth: Patient's date of birth (YYYY-MM-DD format)
- member_id: Insurance member ID or patient ID
- diagnosis_code: Medical diagnosis code (e.g., ICD-style codes like Z00.00)
- date_of_service: Date medical service was provided (YYYY-MM-DD format)
- provider_name: Name of the healthcare provider or hospital
- insurance_provider: Name of the insurance company
- claim_amount: Total claim amount as a number (e.g., 2500.00)

Return ONLY this JSON structure:
{{
  "patient_name": "...",
  "date_of_birth": "...",
  "member_id": "...",
  "diagnosis_code": "...",
  "date_of_service": "...",
  "provider_name": "...",
  "insurance_provider": "...",
  "claim_amount": null
}}

Use null for any field not found in the document. Do not guess.""",
)


# ------------------------------------------------------------------
# Version 2 — Evidence-based extraction prompt
# ------------------------------------------------------------------

PROMPT_V2 = PromptTemplate(
    version="v2",
    system_prompt="""You are a healthcare document information extraction specialist.
Your task is to extract specific fields from OCR text and provide the supporting evidence for each extracted value.

IMPORTANT RULES:
1. Only extract information explicitly present in the text.
2. For each field, quote the exact text that supports your extraction.
3. If a field is not found, set value to null and status to "missing".
4. If a field is found but you are uncertain about its interpretation, set status to "uncertain".
5. Never invent, infer, or correct values.
6. Return dates in YYYY-MM-DD format.
7. Return claim_amount as a number without currency symbols.
8. Return valid JSON only.
""",
    user_prompt_template="""Extract the following fields from this healthcare document.
For each field, provide the extracted value and the evidence (verbatim text from the document).

DOCUMENT TEXT:
{ocr_text}

Return ONLY this JSON structure where status is one of: "extracted", "missing", "uncertain":
{{
  "patient_name": {{"value": null, "evidence": null, "status": "missing"}},
  "date_of_birth": {{"value": null, "evidence": null, "status": "missing"}},
  "member_id": {{"value": null, "evidence": null, "status": "missing"}},
  "diagnosis_code": {{"value": null, "evidence": null, "status": "missing"}},
  "date_of_service": {{"value": null, "evidence": null, "status": "missing"}},
  "provider_name": {{"value": null, "evidence": null, "status": "missing"}},
  "insurance_provider": {{"value": null, "evidence": null, "status": "missing"}},
  "claim_amount": {{"value": null, "evidence": null, "status": "missing"}}
}}""",
)


# Registry of all prompt versions
PROMPT_REGISTRY: dict[str, PromptTemplate] = {
    "v1": PROMPT_V1,
    "v2": PROMPT_V2,
}

DEFAULT_PROMPT_VERSION = "v2"


def get_prompt(version: str | None = None) -> PromptTemplate:
    """Return the specified prompt version, or the default if None."""
    version = version or DEFAULT_PROMPT_VERSION
    if version not in PROMPT_REGISTRY:
        raise ValueError(f"Unknown prompt version '{version}'. Available: {list(PROMPT_REGISTRY)}")
    return PROMPT_REGISTRY[version]
