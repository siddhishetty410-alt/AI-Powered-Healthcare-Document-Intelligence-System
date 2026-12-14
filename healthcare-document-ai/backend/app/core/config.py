"""
DocuMind AI — Application Configuration
----------------------------------------
All settings are loaded from environment variables (or .env file).
No secrets are hardcoded here.

Why Pydantic Settings?
  It reads from environment variables, validates types automatically,
  and gives clear errors when required configuration is missing.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "DocuMind AI"
    app_version: str = "1.0.0"
    debug: bool = False
    secret_key: str = "dev-secret-key-change-in-production"

    # --- Database ---
    database_url: str = "sqlite:///./documind.db"

    # --- File Storage ---
    upload_dir: str = "data/uploaded_documents"
    max_file_size_mb: int = 50

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    # --- OCR ---
    ocr_engine: Literal["tesseract", "paddleocr", "mock"] = "tesseract"
    tesseract_cmd: str = "tesseract"

    # --- LLM ---
    llm_provider: Literal["openai", "anthropic", "together", "mock"] = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 2000
    llm_temperature: float = 0.0

    # --- Embeddings ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- RAG ---
    vector_store: Literal["faiss", "chromadb"] = "faiss"
    rag_chunk_size: int = 512
    rag_chunk_overlap: int = 50
    rag_top_k: int = 5
    rag_index_path: str = "data/rag_index"

    # --- Evaluation ---
    eval_results_dir: str = "data/evaluation_results"

    # --- Dataset ---
    dataset_dir: str = "dataset"
    dataset_seed: int = 42

    # --- Logging ---
    log_level: str = "INFO"
    log_file: str = "logs/documind.log"

    # --- CORS ---
    allowed_origins: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    @field_validator("llm_temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError("LLM temperature must be between 0.0 and 2.0")
        return v

    def get_upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_eval_results_path(self) -> Path:
        path = Path(self.eval_results_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_rag_index_path(self) -> Path:
        path = Path(self.rag_index_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def is_llm_configured(self) -> bool:
        """Returns True when a real LLM provider is configured with an API key."""
        return self.llm_provider != "mock" and bool(self.llm_api_key)

    @property
    def allowed_file_extensions(self) -> set[str]:
        return {".pdf", ".png", ".jpg", ".jpeg"}


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    @lru_cache ensures the .env file is read only once per process.
    """
    return Settings()
