"""Evaluation and model comparison API routes."""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.models.evaluation import EvaluationExperiment
from backend.app.schemas.evaluation import (
    EvaluationListResponse,
    EvaluationSummary,
    ExperimentDetail,
    ModelComparisonResponse,
    ModelComparisonRow,
    FieldMetrics,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Evaluation"])


@router.get(
    "/evaluation",
    response_model=EvaluationListResponse,
    summary="List all evaluation experiments",
)
def list_experiments(db: Session = Depends(get_db)):
    """Return all evaluation experiments with their summary metrics."""
    experiments = (
        db.query(EvaluationExperiment)
        .order_by(EvaluationExperiment.created_at.desc())
        .all()
    )
    summaries = [_to_summary(e) for e in experiments]
    return EvaluationListResponse(total=len(summaries), experiments=summaries)


@router.get(
    "/evaluation/{experiment_id}",
    response_model=ExperimentDetail,
    summary="Get detailed results for one experiment",
)
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Return full details including per-field metrics."""
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    summary = _to_summary(exp)
    field_metrics = []
    if exp.field_metrics_json:
        try:
            raw = json.loads(exp.field_metrics_json)
            field_metrics = [FieldMetrics(**f) for f in raw]
        except Exception:
            pass

    return ExperimentDetail(
        **summary.model_dump(),
        field_metrics=field_metrics,
        total_input_tokens=exp.total_input_tokens,
        total_output_tokens=exp.total_output_tokens,
        total_cost_usd=exp.total_cost_usd,
        pricing_date=exp.pricing_date,
        results_csv_path=exp.results_csv_path,
        results_json_path=exp.results_json_path,
    )


@router.get(
    "/model-comparison",
    response_model=ModelComparisonResponse,
    summary="Compare all evaluation experiments side by side",
)
def model_comparison(db: Session = Depends(get_db)):
    """Return a comparison table of all experiments."""
    experiments = db.query(EvaluationExperiment).order_by(EvaluationExperiment.created_at).all()

    rows = [
        ModelComparisonRow(
            experiment_id=e.id,
            configuration_name=e.experiment_name,
            llm_model=e.llm_model,
            prompt_version=e.prompt_version,
            overall_precision=e.overall_precision,
            overall_recall=e.overall_recall,
            overall_f1=e.overall_f1,
            exact_document_match_rate=e.exact_document_match_rate,
            avg_latency_seconds=e.avg_total_latency_seconds,
            cost_per_document_usd=e.cost_per_document_usd,
            cost_is_estimate=e.cost_is_estimate,
        )
        for e in experiments
    ]

    return ModelComparisonResponse(
        configurations=rows,
        comparison_notes="All experiments use the same synthetic dataset. "
                         "Costs marked as estimated use documented provider pricing.",
    )


def _to_summary(exp: EvaluationExperiment) -> EvaluationSummary:
    return EvaluationSummary(
        experiment_id=exp.id,
        experiment_name=exp.experiment_name,
        dataset_subset=exp.dataset_subset,
        document_count=exp.document_count,
        llm_model=exp.llm_model,
        ocr_engine=exp.ocr_engine,
        prompt_version=exp.prompt_version,
        overall_precision=exp.overall_precision,
        overall_recall=exp.overall_recall,
        overall_f1=exp.overall_f1,
        exact_document_match_rate=exp.exact_document_match_rate,
        missing_field_rate=exp.missing_field_rate,
        avg_total_latency_seconds=exp.avg_total_latency_seconds,
        cost_per_document_usd=exp.cost_per_document_usd,
        cost_is_estimate=exp.cost_is_estimate,
        created_at=exp.created_at,
    )
