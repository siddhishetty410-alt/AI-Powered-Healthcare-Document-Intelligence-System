"""
DocuMind AI — Evaluation Metrics
------------------------------------
Computes extraction quality metrics by comparing predictions to ground truth.

Methodology:
  For each field in each document, we classify the extraction as:

  True Positive (TP):
    - Ground truth has a value AND prediction has the same (or normalized) value.

  False Positive (FP):
    - Ground truth is null AND prediction has a value  (invented value)
    OR ground truth has a value AND prediction has a DIFFERENT value.

  False Negative (FN):
    - Ground truth has a value AND prediction is null (missed extraction).

  True Negative (TN):
    - Ground truth is null AND prediction is null (correctly left empty).
    Note: TNs are excluded from P/R/F1 to avoid inflating metrics on fields
    that are routinely absent. We track them separately.

Precision = TP / (TP + FP)   — "Of all extracted values, how many were correct?"
Recall    = TP / (TP + FN)   — "Of all expected values, how many were found?"
F1        = 2 * P * R / (P + R)

Exact document match:
  A document is an exact match if ALL fields match ground truth.

Null handling:
  - If ground truth field is null: a null prediction is a TN, a non-null prediction is a FP.
  - If ground truth field is non-null: a null prediction is a FN.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

EXTRACTION_FIELDS = [
    "patient_name",
    "date_of_birth",
    "member_id",
    "diagnosis_code",
    "date_of_service",
    "provider_name",
    "insurance_provider",
    "claim_amount",
]


def normalize_value(value: Any, field_name: str) -> str | None:
    """
    Normalize a field value for comparison.
    Handles:
      - Case-insensitive name comparisons
      - Date format normalization
      - Amount rounding
    """
    if value is None:
        return None

    v = str(value).strip()

    if field_name in ("patient_name", "provider_name", "insurance_provider"):
        return v.lower()

    if field_name == "claim_amount":
        # Remove currency symbols, commas, whitespace
        cleaned = re.sub(r"[,$£€\s]", "", v)
        try:
            return f"{float(cleaned):.2f}"
        except ValueError:
            return v

    if field_name in ("date_of_birth", "date_of_service"):
        # Normalise common date formats to YYYY-MM-DD
        v = re.sub(r"[/\.]", "-", v)
        return v

    return v.lower()


def values_match(pred: Any, truth: Any, field_name: str) -> bool:
    """Return True if prediction matches ground truth after normalization."""
    if pred is None and truth is None:
        return True
    if pred is None or truth is None:
        return False
    return normalize_value(pred, field_name) == normalize_value(truth, field_name)


@dataclass
class FieldMetricsAccumulator:
    """Accumulates TP/FP/FN counts for a single field across documents."""
    field_name: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    total_documents: int = 0

    @property
    def precision(self) -> float | None:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else None

    @property
    def recall(self) -> float | None:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    @property
    def exact_match_rate(self) -> float:
        correct = self.tp + self.tn
        return correct / self.total_documents if self.total_documents > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "field_name": self.field_name,
            "true_positives": self.tp,
            "false_positives": self.fp,
            "false_negatives": self.fn,
            "true_negatives": self.tn,
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1": round(self.f1, 4) if self.f1 is not None else None,
            "exact_match_rate": round(self.exact_match_rate, 4),
            "total_documents": self.total_documents,
            "null_in_ground_truth": self.tn + self.fp,  # Docs where GT is null
        }


@dataclass
class EvaluationResults:
    """Aggregate evaluation results across all documents."""
    experiment_id: str
    document_count: int = 0
    exact_document_matches: int = 0
    field_accumulators: dict[str, FieldMetricsAccumulator] = field(default_factory=dict)
    per_document_results: list[dict] = field(default_factory=list)
    missing_field_counts: int = 0
    total_field_slots: int = 0

    def __post_init__(self):
        for field_name in EXTRACTION_FIELDS:
            self.field_accumulators[field_name] = FieldMetricsAccumulator(field_name)

    @property
    def exact_document_match_rate(self) -> float:
        return (
            self.exact_document_matches / self.document_count
            if self.document_count > 0 else 0.0
        )

    @property
    def missing_field_rate(self) -> float:
        return (
            self.missing_field_counts / self.total_field_slots
            if self.total_field_slots > 0 else 0.0
        )

    @property
    def overall_precision(self) -> float | None:
        all_p = [a.precision for a in self.field_accumulators.values() if a.precision is not None]
        return sum(all_p) / len(all_p) if all_p else None

    @property
    def overall_recall(self) -> float | None:
        all_r = [a.recall for a in self.field_accumulators.values() if a.recall is not None]
        return sum(all_r) / len(all_r) if all_r else None

    @property
    def overall_f1(self) -> float | None:
        p, r = self.overall_precision, self.overall_recall
        if p is None or r is None:
            return None
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    def to_summary_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "document_count": self.document_count,
            "exact_document_matches": self.exact_document_matches,
            "exact_document_match_rate": round(self.exact_document_match_rate, 4),
            "missing_field_rate": round(self.missing_field_rate, 4),
            "overall_precision": round(self.overall_precision, 4) if self.overall_precision else None,
            "overall_recall": round(self.overall_recall, 4) if self.overall_recall else None,
            "overall_f1": round(self.overall_f1, 4) if self.overall_f1 else None,
            "field_metrics": [a.to_dict() for a in self.field_accumulators.values()],
        }


def evaluate_document(
    prediction: dict,
    ground_truth: dict,
    document_id: str,
) -> tuple[bool, dict]:
    """
    Evaluate one document's prediction against its ground truth.

    Returns:
        (is_exact_match, per_field_result_dict)
    """
    per_field = {}
    all_match = True

    for field_name in EXTRACTION_FIELDS:
        pred_val = prediction.get(field_name)
        truth_val = ground_truth.get(field_name)

        match = values_match(pred_val, truth_val, field_name)

        if truth_val is None and pred_val is None:
            outcome = "true_negative"
        elif truth_val is None and pred_val is not None:
            outcome = "false_positive"
            all_match = False
        elif truth_val is not None and pred_val is None:
            outcome = "false_negative"
            all_match = False
        elif match:
            outcome = "true_positive"
        else:
            outcome = "false_positive"
            all_match = False

        per_field[field_name] = {
            "predicted": pred_val,
            "ground_truth": truth_val,
            "outcome": outcome,
            "match": match,
        }

    return all_match, {
        "document_id": document_id,
        "is_exact_match": all_match,
        "fields": per_field,
    }


def run_evaluation(
    predictions: list[dict],
    ground_truths: list[dict],
    document_ids: list[str],
    experiment_id: str,
) -> EvaluationResults:
    """
    Evaluate a list of predictions against their ground truths.

    Args:
        predictions: List of extracted field dicts.
        ground_truths: List of ground-truth field dicts.
        document_ids: Document IDs in the same order.
        experiment_id: Identifier for this evaluation run.

    Returns:
        EvaluationResults with all computed metrics.
    """
    if not (len(predictions) == len(ground_truths) == len(document_ids)):
        raise ValueError("predictions, ground_truths, and document_ids must have equal length")

    results = EvaluationResults(experiment_id=experiment_id)
    results.document_count = len(predictions)

    for pred, truth, doc_id in zip(predictions, ground_truths, document_ids):
        is_match, doc_result = evaluate_document(pred, truth, doc_id)
        results.per_document_results.append(doc_result)

        if is_match:
            results.exact_document_matches += 1

        for field_name in EXTRACTION_FIELDS:
            acc = results.field_accumulators[field_name]
            acc.total_documents += 1
            outcome = doc_result["fields"][field_name]["outcome"]

            if outcome == "true_positive":
                acc.tp += 1
            elif outcome == "false_positive":
                acc.fp += 1
            elif outcome == "false_negative":
                acc.fn += 1
                results.missing_field_counts += 1
            elif outcome == "true_negative":
                acc.tn += 1

            results.total_field_slots += 1
            if pred.get(field_name) is None:
                results.missing_field_counts += 0  # Already counted as FN above

    logger.info(
        "Evaluation complete: docs=%d exact_match=%.1f%% F1=%s",
        results.document_count,
        results.exact_document_match_rate * 100,
        f"{results.overall_f1:.3f}" if results.overall_f1 is not None else "N/A",
    )
    return results
