"""Tests for evaluation metrics computation."""

import pytest
from backend.app.evaluation.metrics import (
    evaluate_document,
    run_evaluation,
    normalize_value,
    values_match,
    EXTRACTION_FIELDS,
)


class TestNormalization:

    def test_name_lowercased(self):
        assert normalize_value("John Smith", "patient_name") == "john smith"

    def test_amount_formatted(self):
        assert normalize_value(2500.0, "claim_amount") == "2500.00"
        assert normalize_value("$2,500.00", "claim_amount") == "2500.00"

    def test_null_returns_none(self):
        assert normalize_value(None, "patient_name") is None


class TestValuesMatch:

    def test_exact_match(self):
        assert values_match("John Smith", "john smith", "patient_name") is True

    def test_case_insensitive_name(self):
        assert values_match("JOHN SMITH", "John Smith", "patient_name") is True

    def test_amount_match_with_formatting(self):
        assert values_match(2500.0, "$2,500.00", "claim_amount") is True

    def test_both_null_match(self):
        assert values_match(None, None, "patient_name") is True

    def test_one_null_no_match(self):
        assert values_match("John", None, "patient_name") is False
        assert values_match(None, "John", "patient_name") is False


class TestEvaluateDocument:

    def test_all_correct_is_exact_match(self):
        pred = {
            "patient_name": "John Smith",
            "date_of_birth": "1990-01-01",
            "member_id": "MEM-10001",
            "diagnosis_code": "Z00.00",
            "date_of_service": "2026-01-15",
            "provider_name": "City Hospital",
            "insurance_provider": "ABC Insurance",
            "claim_amount": 1000.0,
        }
        truth = pred.copy()
        is_match, result = evaluate_document(pred, truth, "doc-001")
        assert is_match is True

    def test_one_wrong_field_not_exact_match(self):
        pred = {"patient_name": "Wrong Name", **{f: None for f in EXTRACTION_FIELDS if f != "patient_name"}}
        truth = {"patient_name": "Correct Name", **{f: None for f in EXTRACTION_FIELDS if f != "patient_name"}}
        is_match, result = evaluate_document(pred, truth, "doc-002")
        assert is_match is False
        assert result["fields"]["patient_name"]["outcome"] == "false_positive"

    def test_missing_prediction_is_false_negative(self):
        pred = {f: None for f in EXTRACTION_FIELDS}
        truth = {f: None for f in EXTRACTION_FIELDS}
        truth["patient_name"] = "John Smith"
        is_match, result = evaluate_document(pred, truth, "doc-003")
        assert result["fields"]["patient_name"]["outcome"] == "false_negative"

    def test_both_null_is_true_negative(self):
        pred = {f: None for f in EXTRACTION_FIELDS}
        truth = {f: None for f in EXTRACTION_FIELDS}
        is_match, result = evaluate_document(pred, truth, "doc-004")
        for field in EXTRACTION_FIELDS:
            assert result["fields"][field]["outcome"] == "true_negative"


class TestRunEvaluation:

    def _make_perfect_data(self, n: int):
        fields = {
            "patient_name": "John Smith",
            "date_of_birth": "1990-01-01",
            "member_id": "MEM-10001",
            "diagnosis_code": "Z00.00",
            "date_of_service": "2026-01-15",
            "provider_name": "City Hospital",
            "insurance_provider": "ABC Insurance",
            "claim_amount": 1000.0,
        }
        preds = [fields.copy() for _ in range(n)]
        truths = [fields.copy() for _ in range(n)]
        ids = [f"doc-{i:03d}" for i in range(n)]
        return preds, truths, ids

    def test_perfect_predictions_gives_f1_one(self):
        preds, truths, ids = self._make_perfect_data(5)
        results = run_evaluation(preds, truths, ids, "exp-001")
        assert results.overall_f1 == pytest.approx(1.0, abs=0.01)

    def test_exact_document_match_rate_perfect(self):
        preds, truths, ids = self._make_perfect_data(5)
        results = run_evaluation(preds, truths, ids, "exp-002")
        assert results.exact_document_match_rate == 1.0

    def test_all_null_predictions_gives_zero_precision(self):
        preds = [{f: None for f in EXTRACTION_FIELDS} for _ in range(3)]
        truths = [
            {f: "value" if f == "patient_name" else None for f in EXTRACTION_FIELDS}
            for _ in range(3)
        ]
        ids = ["doc-001", "doc-002", "doc-003"]
        results = run_evaluation(preds, truths, ids, "exp-003")
        acc = results.field_accumulators["patient_name"]
        assert acc.recall == pytest.approx(0.0)

    def test_mismatched_lengths_raises_error(self):
        with pytest.raises(ValueError):
            run_evaluation([{}], [{}, {}], ["a", "b"], "exp-err")
