"""
DocuMind AI — Evaluation Pipeline
-------------------------------------
Runs a full evaluation experiment:
  1. Load ground-truth JSON files from dataset/ground_truth/
  2. Run OCR + extraction on each document (or load existing predictions)
  3. Compute metrics using evaluation/metrics.py
  4. Save results as CSV and JSON
  5. Persist experiment to database
"""

import csv
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.evaluation.metrics import run_evaluation, EXTRACTION_FIELDS, EvaluationResults
from backend.app.extraction.extractor import ExtractionService
from backend.app.models.evaluation import EvaluationExperiment
from backend.app.ocr.engine import get_ocr_engine

logger = logging.getLogger(__name__)

DatasetSubset = Literal["clean", "noisy", "incomplete", "all"]


def load_ground_truth(gt_dir: Path) -> dict[str, dict]:
    """Load all ground-truth JSON files. Returns {doc_id: gt_dict}."""
    ground_truths: dict[str, dict] = {}
    for gt_file in sorted(gt_dir.glob("*.json")):
        doc_id = gt_file.stem  # filename without .json
        with open(gt_file, encoding="utf-8") as f:
            ground_truths[doc_id] = json.load(f)
    logger.info("Loaded %d ground-truth files from %s", len(ground_truths), gt_dir)
    return ground_truths


def load_manifest(dataset_dir: Path) -> list[dict]:
    """Load dataset manifest to get document metadata."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning("Manifest not found at %s", manifest_path)
        return []
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def filter_manifest_by_subset(
    manifest: list[dict],
    subset: DatasetSubset,
) -> list[str]:
    """Return document IDs matching the requested subset."""
    if subset == "all":
        return [item["document_id"] for item in manifest]
    return [
        item["document_id"]
        for item in manifest
        if item.get("difficulty_level") == subset
        or item.get("document_type") == subset
    ]


def save_results_csv(results: EvaluationResults, output_path: Path) -> None:
    """Save per-document evaluation results as CSV."""
    rows = []
    for doc_result in results.per_document_results:
        row = {
            "document_id": doc_result["document_id"],
            "is_exact_match": doc_result["is_exact_match"],
        }
        for field_name in EXTRACTION_FIELDS:
            field_data = doc_result["fields"].get(field_name, {})
            row[f"{field_name}_predicted"] = field_data.get("predicted")
            row[f"{field_name}_ground_truth"] = field_data.get("ground_truth")
            row[f"{field_name}_outcome"] = field_data.get("outcome")
        rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    logger.info("Saved CSV results to %s", output_path)


def save_results_json(results: EvaluationResults, output_path: Path) -> None:
    """Save full evaluation summary as JSON."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results.to_summary_dict(), f, indent=2, default=str)
    logger.info("Saved JSON results to %s", output_path)


class EvaluationPipeline:
    """
    Runs a complete evaluation experiment.

    Usage:
        pipeline = EvaluationPipeline(db=db_session)
        experiment = pipeline.run(
            experiment_name="gpt-4o-mini-v2-prompt",
            dataset_subset="clean",
        )
    """

    def __init__(self, db: Session | None = None):
        self._db = db
        self._settings = get_settings()
        self._ocr = get_ocr_engine()
        self._extractor = ExtractionService()

    def run(
        self,
        experiment_name: str,
        dataset_subset: DatasetSubset = "all",
        prompt_version: str | None = None,
        description: str | None = None,
        max_documents: int | None = None,
        use_existing_predictions: bool = False,
    ) -> EvaluationExperiment:
        """
        Run a full evaluation experiment.

        Args:
            experiment_name: Human-readable experiment name.
            dataset_subset: "clean", "noisy", "incomplete", or "all".
            prompt_version: Prompt version to use (default: v2).
            description: Optional description of this experiment.
            max_documents: Limit the number of documents (for quick tests).
            use_existing_predictions: Load predictions from disk instead of re-running.

        Returns:
            EvaluationExperiment database record with all results.
        """
        experiment_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc)

        logger.info("Starting evaluation experiment: %s (id=%s)", experiment_name, experiment_id)

        dataset_dir = Path(self._settings.dataset_dir)
        gt_dir = dataset_dir / "ground_truth"
        docs_dir = dataset_dir / "documents"
        predictions_dir = dataset_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        # Load ground truth
        ground_truths = load_ground_truth(gt_dir)

        # Filter by subset
        manifest = load_manifest(dataset_dir)
        if manifest:
            doc_ids = filter_manifest_by_subset(manifest, dataset_subset)
            # Only keep docs that have ground truth
            doc_ids = [d for d in doc_ids if d in ground_truths]
        else:
            doc_ids = list(ground_truths.keys())

        if max_documents:
            doc_ids = doc_ids[:max_documents]

        if not doc_ids:
            raise ValueError(f"No documents found for subset '{dataset_subset}' with ground truth")

        logger.info("Evaluating %d documents (subset=%s)", len(doc_ids), dataset_subset)

        predictions: list[dict] = []
        gt_list: list[dict] = []
        latencies: list[float] = []
        input_tokens_total = 0
        output_tokens_total = 0

        for doc_id in doc_ids:
            gt = ground_truths[doc_id]

            # Try to find the document file
            pred = self._get_or_create_prediction(
                doc_id=doc_id,
                docs_dir=docs_dir,
                predictions_dir=predictions_dir,
                prompt_version=prompt_version,
                use_existing=use_existing_predictions,
            )

            if pred is not None:
                predictions.append(pred.get("extracted_fields", pred))
                latencies.append(pred.get("total_time_seconds", 0.0) or 0.0)
                input_tokens_total += pred.get("input_tokens", 0) or 0
                output_tokens_total += pred.get("output_tokens", 0) or 0
            else:
                # Document file missing — treat as all-null prediction
                logger.warning("Could not get prediction for %s, using null prediction", doc_id)
                predictions.append({f: None for f in EXTRACTION_FIELDS})
                latencies.append(0.0)

            gt_list.append({f: gt.get(f) for f in EXTRACTION_FIELDS})

        # Run evaluation
        eval_results = run_evaluation(predictions, gt_list, doc_ids, experiment_id)

        # Compute latency stats
        avg_latency = sum(latencies) / len(latencies) if latencies else None
        import statistics
        median_latency = statistics.median(latencies) if latencies else None

        # Save results
        output_dir = self._settings.get_eval_results_path()
        csv_path = output_dir / f"{experiment_id}_results.csv"
        json_path = output_dir / f"{experiment_id}_results.json"
        save_results_csv(eval_results, csv_path)
        save_results_json(eval_results, json_path)

        completed_at = datetime.now(timezone.utc)

        # Build database record
        summary = eval_results.to_summary_dict()
        experiment = EvaluationExperiment(
            id=experiment_id,
            experiment_name=experiment_name,
            description=description,
            llm_model=self._settings.llm_model,
            llm_provider=self._settings.llm_provider,
            ocr_engine=self._settings.ocr_engine,
            prompt_version=prompt_version or "v2",
            dataset_subset=dataset_subset,
            document_count=len(doc_ids),
            random_seed=self._settings.dataset_seed,
            overall_precision=summary.get("overall_precision"),
            overall_recall=summary.get("overall_recall"),
            overall_f1=summary.get("overall_f1"),
            exact_document_match_rate=summary.get("exact_document_match_rate"),
            missing_field_rate=summary.get("missing_field_rate"),
            avg_total_latency_seconds=avg_latency,
            median_total_latency_seconds=median_latency,
            total_input_tokens=input_tokens_total,
            total_output_tokens=output_tokens_total,
            field_metrics_json=json.dumps(summary.get("field_metrics", [])),
            per_document_results_json=json.dumps(eval_results.per_document_results),
            results_csv_path=str(csv_path),
            results_json_path=str(json_path),
            started_at=started_at,
            completed_at=completed_at,
        )

        if self._db is not None:
            self._db.add(experiment)
            self._db.commit()
            self._db.refresh(experiment)
            logger.info("Experiment saved to database: %s", experiment_id)

        return experiment

    def _get_or_create_prediction(
        self,
        doc_id: str,
        docs_dir: Path,
        predictions_dir: Path,
        prompt_version: str | None,
        use_existing: bool,
    ) -> dict | None:
        """Load an existing prediction or create one by running OCR + extraction."""
        pred_file = predictions_dir / f"{doc_id}_prediction.json"

        if use_existing and pred_file.exists():
            with open(pred_file, encoding="utf-8") as f:
                return json.load(f)

        # Find the document file
        doc_file = None
        for ext in [".pdf", ".png", ".jpg", ".jpeg"]:
            candidate = docs_dir / f"{doc_id}{ext}"
            if candidate.exists():
                doc_file = candidate
                break

        if doc_file is None:
            return None

        # Run OCR
        try:
            ocr_result = self._ocr.process_document(doc_file)
        except Exception as e:
            logger.error("OCR failed for %s: %s", doc_id, e)
            return None

        # Run extraction
        extraction_result = self._extractor.extract(
            document_id=doc_id,
            ocr_text=ocr_result.text,
            prompt_version=prompt_version,
            ocr_time_seconds=ocr_result.processing_time_seconds,
        )

        # Save prediction
        pred_data = extraction_result.model_dump()
        with open(pred_file, "w", encoding="utf-8") as f:
            json.dump(pred_data, f, indent=2, default=str)

        return pred_data
