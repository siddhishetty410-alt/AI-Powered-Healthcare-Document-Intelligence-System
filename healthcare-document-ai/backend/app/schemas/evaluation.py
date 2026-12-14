"""
DocuMind AI — Evaluation Schemas
-----------------------------------
Request/response shapes for evaluation and experiment endpoints.
"""

from datetime import datetime
from pydantic import BaseModel, Field


class FieldMetrics(BaseModel):
    """Per-field precision, recall and F1."""
    field_name: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    exact_match_count: int = 0
    total_count: int = 0
    exact_match_rate: float | None = None
    null_in_ground_truth: int = 0
    null_in_prediction: int = 0


class EvaluationSummary(BaseModel):
    """High-level evaluation metrics for one experiment."""
    experiment_id: str
    experiment_name: str
    dataset_subset: str | None = None
    document_count: int | None = None
    llm_model: str | None = None
    ocr_engine: str | None = None
    prompt_version: str | None = None

    overall_precision: float | None = None
    overall_recall: float | None = None
    overall_f1: float | None = None
    exact_document_match_rate: float | None = None
    missing_field_rate: float | None = None
    invalid_extraction_rate: float | None = None

    avg_total_latency_seconds: float | None = None
    cost_per_document_usd: float | None = None
    cost_is_estimate: bool = True

    created_at: datetime | None = None


class ExperimentDetail(EvaluationSummary):
    """Full experiment detail including per-field metrics."""
    field_metrics: list[FieldMetrics] = Field(default_factory=list)
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    total_cost_usd: float | None = None
    pricing_date: str | None = None
    results_csv_path: str | None = None
    results_json_path: str | None = None


class EvaluationListResponse(BaseModel):
    """List of all evaluation experiments."""
    total: int
    experiments: list[EvaluationSummary]


class ModelComparisonRow(BaseModel):
    """One row in a model comparison table."""
    experiment_id: str
    configuration_name: str
    llm_model: str | None = None
    prompt_version: str | None = None
    overall_precision: float | None = None
    overall_recall: float | None = None
    overall_f1: float | None = None
    exact_document_match_rate: float | None = None
    avg_latency_seconds: float | None = None
    cost_per_document_usd: float | None = None
    cost_is_estimate: bool = True
    status: str = "completed"  # completed, not_run, failed


class ModelComparisonResponse(BaseModel):
    """Comparison table for multiple configurations."""
    configurations: list[ModelComparisonRow]
    comparison_notes: str | None = None
