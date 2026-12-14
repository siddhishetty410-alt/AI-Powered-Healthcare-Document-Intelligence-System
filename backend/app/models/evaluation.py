"""
DocuMind AI — Evaluation Experiment Model
------------------------------------------
Stores the configuration and aggregate results of each evaluation run.

An "experiment" is one complete run of the evaluation pipeline with a
specific model, prompt version, and dataset subset.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, Boolean

from backend.app.database.connection import Base


class EvaluationExperiment(Base):
    __tablename__ = "evaluation_experiments"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    # Experiment identity
    experiment_name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)

    # Configuration
    llm_model = Column(String(100), nullable=True)
    llm_provider = Column(String(50), nullable=True)
    ocr_engine = Column(String(50), nullable=True)
    prompt_version = Column(String(50), nullable=True)
    embedding_model = Column(String(100), nullable=True)
    dataset_version = Column(String(50), nullable=True)
    dataset_subset = Column(String(50), nullable=True)  # clean, noisy, incomplete, all
    document_count = Column(Integer, nullable=True)
    random_seed = Column(Integer, nullable=True)

    # Overall accuracy metrics
    overall_precision = Column(Float, nullable=True)
    overall_recall = Column(Float, nullable=True)
    overall_f1 = Column(Float, nullable=True)
    exact_document_match_rate = Column(Float, nullable=True)
    missing_field_rate = Column(Float, nullable=True)
    invalid_extraction_rate = Column(Float, nullable=True)

    # Performance metrics
    avg_ocr_latency_seconds = Column(Float, nullable=True)
    avg_extraction_latency_seconds = Column(Float, nullable=True)
    avg_total_latency_seconds = Column(Float, nullable=True)
    median_total_latency_seconds = Column(Float, nullable=True)

    # Cost metrics (measured or estimated)
    total_input_tokens = Column(Integer, nullable=True)
    total_output_tokens = Column(Integer, nullable=True)
    cost_per_document_usd = Column(Float, nullable=True)
    total_cost_usd = Column(Float, nullable=True)
    cost_is_estimate = Column(Boolean, default=True)
    pricing_date = Column(String(20), nullable=True)

    # Detailed results (stored as JSON strings)
    field_metrics_json = Column(Text, nullable=True)   # per-field P/R/F1
    per_document_results_json = Column(Text, nullable=True)  # doc-level breakdown
    results_csv_path = Column(String(512), nullable=True)
    results_json_path = Column(String(512), nullable=True)

    # Timestamps
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<EvaluationExperiment id={self.id} name={self.experiment_name}>"
