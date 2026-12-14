"""
DocuMind AI — Custom Exceptions
---------------------------------
Centralised exception hierarchy.
Having specific exception types lets us return precise HTTP status codes
from API exception handlers instead of catching generic Exception everywhere.
"""


class DocuMindError(Exception):
    """Base class for all application errors."""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


# --- Document errors ---

class DocumentNotFoundError(DocuMindError):
    """Raised when a requested document ID does not exist in the database."""


class DocumentAlreadyExistsError(DocuMindError):
    """Raised when a duplicate document is uploaded."""


class InvalidFileTypeError(DocuMindError):
    """Raised when the uploaded file has an unsupported extension."""


class FileTooLargeError(DocuMindError):
    """Raised when the uploaded file exceeds the configured size limit."""


class FileStorageError(DocuMindError):
    """Raised when saving an uploaded file fails."""


# --- OCR errors ---

class OCRError(DocuMindError):
    """Base class for OCR processing failures."""


class OCREngineNotAvailableError(OCRError):
    """Raised when the configured OCR engine cannot be initialised."""


class PDFConversionError(OCRError):
    """Raised when a PDF cannot be converted to images for OCR."""


class EmptyDocumentError(OCRError):
    """Raised when OCR produces no text from the document."""


# --- Extraction errors ---

class ExtractionError(DocuMindError):
    """Base class for LLM extraction failures."""


class LLMProviderError(ExtractionError):
    """Raised when the LLM API returns an error."""


class LLMNotConfiguredError(ExtractionError):
    """Raised when no LLM API key is configured and the provider is not mock."""


class MalformedLLMResponseError(ExtractionError):
    """Raised when the LLM returns a response that cannot be parsed as JSON."""


# --- Validation errors ---

class ValidationError(DocuMindError):
    """Raised when extracted data fails Pydantic or business-rule validation."""


# --- RAG errors ---

class RAGError(DocuMindError):
    """Base class for RAG system errors."""


class IndexNotBuiltError(RAGError):
    """Raised when a query is made before the RAG index is built."""


# --- Evaluation errors ---

class EvaluationError(DocuMindError):
    """Base class for evaluation pipeline errors."""


class GroundTruthNotFoundError(EvaluationError):
    """Raised when no ground-truth file exists for a document."""


class ExperimentNotFoundError(EvaluationError):
    """Raised when a requested experiment ID does not exist."""
