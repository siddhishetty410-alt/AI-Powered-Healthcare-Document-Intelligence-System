"""
DocuMind AI — LLM Client
--------------------------
Configurable LLM provider interface.

Why an abstraction layer?
  Different LLM providers have slightly different APIs. This module wraps
  them so the extraction service can call chat() without knowing which
  provider is active. Switching providers means changing LLM_PROVIDER
  in .env, not rewriting extraction code.

Supported providers:
  - openai   : OpenAI API (GPT-4o-mini, GPT-4o, etc.)
  - mock     : Returns realistic synthetic extraction JSON (no API cost)

Adding a new provider:
  1. Add a subclass of BaseLLMClient
  2. Register it in get_llm_client()
"""

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from backend.app.core.config import get_settings
from backend.app.core.exceptions import LLMNotConfiguredError, LLMProviderError, MalformedLLMResponseError

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    raw_response: dict | None = None


class BaseLLMClient(ABC):
    """Interface for all LLM providers."""

    @abstractmethod
    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a chat completion request and return the response."""

    def parse_json_response(self, response: LLMResponse) -> dict:
        """
        Parse the LLM response as JSON.
        Handles common issues:
          - Markdown code fences (```json ... ```)
          - Leading/trailing whitespace
          - Partial JSON (raises MalformedLLMResponseError)
        """
        content = response.content.strip()

        # Remove markdown code fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first line (```json or ```) and last line (```)
            content = "\n".join(lines[1:-1]).strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            # Try to find JSON within the text (LLM sometimes adds explanation)
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(content[start:end])
                except json.JSONDecodeError:
                    pass
            raise MalformedLLMResponseError(
                f"LLM returned non-JSON response: {str(e)}",
                detail=content[:500],
            ) from e


# ------------------------------------------------------------------ #
#  OpenAI-compatible client                                           #
# ------------------------------------------------------------------ #

class OpenAIClient(BaseLLMClient):
    """
    Client for OpenAI API (and compatible APIs like Together, Groq, Ollama).
    Compatible with any provider that implements the OpenAI chat completions spec.

    Why OpenAI format?
      Most modern LLM providers expose an OpenAI-compatible API, so one
      client implementation works across many providers by just changing
      the base_url in settings.
    """

    def __init__(self):
        settings = get_settings()
        if not settings.llm_api_key:
            raise LLMNotConfiguredError(
                "LLM_API_KEY is not set. Set it in your .env file or switch LLM_PROVIDER=mock",
                detail="Configure LLM_PROVIDER=mock to run without an API key.",
            )
        try:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
            )
            self._model = settings.llm_model
            self._max_tokens = settings.llm_max_tokens
            self._temperature = settings.llm_temperature
        except ImportError as e:
            raise LLMNotConfiguredError(
                "openai package is not installed. Run: pip install openai",
                detail=str(e),
            ) from e

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send chat completion request to OpenAI API."""
        start = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                response_format={"type": "json_object"},  # Request JSON output mode
            )
        except Exception as e:
            raise LLMProviderError(
                f"OpenAI API call failed: {str(e)}",
                detail=str(e),
            ) from e

        elapsed = time.monotonic() - start
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_seconds=elapsed,
        )


# ------------------------------------------------------------------ #
#  Mock client (testing and development)                              #
# ------------------------------------------------------------------ #

class MockLLMClient(BaseLLMClient):
    """
    Returns realistic synthetic extraction JSON without calling any API.

    When is this useful?
      - Running tests without API credentials
      - Local development when you want to test the pipeline quickly
      - Demonstrating the UI without incurring API costs

    The mock response matches the structure returned by real LLMs using
    prompt v2 (evidence-based). This means tests cover the full parsing
    pipeline even without a real API key.
    """

    MOCK_RESPONSE_V2 = {
        "patient_name": {
            "value": "Synthetic Patient Alpha",
            "evidence": "Patient Name: Synthetic Patient Alpha",
            "status": "extracted"
        },
        "date_of_birth": {
            "value": "1990-03-15",
            "evidence": "Date of Birth: 1990-03-15",
            "status": "extracted"
        },
        "member_id": {
            "value": "MEM-10021",
            "evidence": "Member ID: MEM-10021",
            "status": "extracted"
        },
        "diagnosis_code": {
            "value": "Z00.00",
            "evidence": "Diagnosis Code: Z00.00",
            "status": "extracted"
        },
        "date_of_service": {
            "value": "2026-01-15",
            "evidence": "Date of Service: 2026-01-15",
            "status": "extracted"
        },
        "provider_name": {
            "value": "Sample Medical Center",
            "evidence": "Provider Name: Sample Medical Center",
            "status": "extracted"
        },
        "insurance_provider": {
            "value": "Example Health Insurance Co.",
            "evidence": "Insurance Provider: Example Health Insurance Co.",
            "status": "extracted"
        },
        "claim_amount": {
            "value": 2500.00,
            "evidence": "Claim Amount: $2,500.00",
            "status": "extracted"
        }
    }

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        import json as _json
        time.sleep(0.05)  # Simulate minimal latency
        return LLMResponse(
            content=_json.dumps(self.MOCK_RESPONSE_V2),
            model="mock-llm",
            input_tokens=len(user_prompt.split()),
            output_tokens=150,
            latency_seconds=0.05,
        )


# ------------------------------------------------------------------ #
#  Factory                                                            #
# ------------------------------------------------------------------ #

def get_llm_client() -> BaseLLMClient:
    """Return the LLM client configured in settings."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "mock":
        logger.info("Using MockLLMClient (LLM_PROVIDER=mock)")
        return MockLLMClient()

    if provider in ("openai", "together", "groq"):
        try:
            client = OpenAIClient()
            logger.info("Using OpenAIClient with model=%s", settings.llm_model)
            return client
        except LLMNotConfiguredError as e:
            logger.warning("%s. Falling back to MockLLMClient.", e.message)
            return MockLLMClient()

    logger.warning("Unknown LLM provider '%s'. Using MockLLMClient.", provider)
    return MockLLMClient()
