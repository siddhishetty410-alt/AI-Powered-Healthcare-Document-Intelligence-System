"""
API endpoint tests using FastAPI TestClient.
No real API keys, OCR engine, or RAG model required.
Environment variables are set by conftest.py before any import.
"""

import io as _io
import pathlib
import unittest.mock as mock
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with lifespan disabled for speed.
    We call create_tables() manually so the DB schema exists.
    """
    # Env vars already set by conftest.py
    from backend.app.core.config import get_settings
    get_settings.cache_clear()

    # Create tables manually (lifespan won't run with lifespan=False)
    from backend.app.database.connection import create_tables
    create_tables()

    from backend.main import create_app
    test_app = create_app()

    with TestClient(test_app, raise_server_exceptions=True) as c:
        yield c

    # Cleanup
    for db_name in ["test_all_documind.db", "documind.db"]:
        p = pathlib.Path(db_name)
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────
#  Health
# ─────────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_contains_app_name(self, client):
        data = client.get("/health").json()
        assert "app_name" in data
        assert data["status"] == "healthy"

    def test_health_shows_ocr_engine(self, client):
        data = client.get("/health").json()
        assert "ocr_engine" in data
        assert data["ocr_available"] is True


# ─────────────────────────────────────────────────────────────────
#  Upload
# ─────────────────────────────────────────────────────────────────

class TestDocumentUpload:

    @staticmethod
    def _make_png() -> bytes:
        from PIL import Image
        img = Image.new("RGB", (100, 100), color="white")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_upload_valid_png_returns_201(self, client):
        response = client.post(
            "/api/upload-document",
            files={"file": ("test_doc.png", self._make_png(), "image/png")},
        )
        assert response.status_code == 201
        data = response.json()
        assert "document_id" in data
        assert data["file_type"] == "png"

    def test_upload_returns_uuid(self, client):
        response = client.post(
            "/api/upload-document",
            files={"file": ("another.png", self._make_png(), "image/png")},
        )
        assert response.status_code == 201
        doc_id = response.json()["document_id"]
        assert len(doc_id) == 36  # UUID format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

    def test_upload_invalid_extension_returns_422(self, client):
        response = client.post(
            "/api/upload-document",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert response.status_code == 422

    def test_upload_csv_rejected(self, client):
        response = client.post(
            "/api/upload-document",
            files={"file": ("data.csv", b"a,b,c", "text/csv")},
        )
        assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────
#  Document list
# ─────────────────────────────────────────────────────────────────

class TestDocumentList:

    def test_list_returns_200(self, client):
        response = client.get("/api/documents")
        assert response.status_code == 200

    def test_list_has_required_fields(self, client):
        data = client.get("/api/documents").json()
        assert "total" in data
        assert "documents" in data
        assert "page" in data

    def test_list_pagination_params(self, client):
        response = client.get("/api/documents?page=1&page_size=5")
        assert response.status_code == 200


# ─────────────────────────────────────────────────────────────────
#  Document detail
# ─────────────────────────────────────────────────────────────────

class TestDocumentDetail:

    def test_nonexistent_document_returns_404(self, client):
        response = client.get("/api/documents/nonexistent-uuid-00000")
        assert response.status_code == 404

    def test_uploaded_document_is_retrievable(self, client):
        from PIL import Image
        img = Image.new("RGB", (50, 50), "white")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")

        upload = client.post(
            "/api/upload-document",
            files={"file": ("detail_test.png", buf.getvalue(), "image/png")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["document_id"]

        detail = client.get(f"/api/documents/{doc_id}")
        assert detail.status_code == 200
        data = detail.json()
        assert data["document_id"] == doc_id
        assert data["original_filename"] == "detail_test.png"


# ─────────────────────────────────────────────────────────────────
#  Extraction
# ─────────────────────────────────────────────────────────────────

class TestExtraction:

    def test_extract_nonexistent_doc_returns_404(self, client):
        response = client.post("/api/extract", json={"document_id": "does-not-exist"})
        assert response.status_code == 404

    def test_full_pipeline_upload_then_extract(self, client):
        """Upload a PNG, then extract — mock the RAG indexing to avoid loading models."""
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (500, 300), "white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 20), "Patient Name: Test Patient Alpha", fill="black")
        draw.text((20, 50), "Member ID: MEM-10001", fill="black")
        draw.text((20, 80), "Claim Amount: $1500.00", fill="black")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")

        # Upload
        upload = client.post(
            "/api/upload-document",
            files={"file": ("extract_test.png", buf.getvalue(), "image/png")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["document_id"]

        # Extract with RAG mocked
        with mock.patch(
            "backend.app.api.documents.RAGService.index_document",
            return_value=3,
        ):
            extract = client.post("/api/extract", json={"document_id": doc_id})

        assert extract.status_code == 200
        data = extract.json()
        assert data["document_id"] == doc_id
        assert "extracted_fields" in data
        # With mock LLM, all fields should be populated
        fields = data["extracted_fields"]
        assert fields.get("patient_name") is not None

    def test_duplicate_extraction_returns_409(self, client):
        """Second extraction on same doc returns 409 without force_rerun."""
        from PIL import Image
        img = Image.new("RGB", (50, 50), "white")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")

        upload = client.post(
            "/api/upload-document",
            files={"file": ("dup_test.png", buf.getvalue(), "image/png")},
        )
        doc_id = upload.json()["document_id"]

        with mock.patch("backend.app.api.documents.RAGService.index_document", return_value=1):
            client.post("/api/extract", json={"document_id": doc_id})
            # Second extract without force_rerun
            second = client.post("/api/extract", json={"document_id": doc_id})

        assert second.status_code == 409


# ─────────────────────────────────────────────────────────────────
#  Human review
# ─────────────────────────────────────────────────────────────────

class TestHumanReview:

    def _upload_and_extract(self, client) -> str:
        from PIL import Image
        img = Image.new("RGB", (50, 50), "white")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        upload = client.post(
            "/api/upload-document",
            files={"file": ("review_test.png", buf.getvalue(), "image/png")},
        )
        doc_id = upload.json()["document_id"]
        with mock.patch("backend.app.api.documents.RAGService.index_document", return_value=1):
            client.post("/api/extract", json={"document_id": doc_id})
        return doc_id

    def test_review_before_extraction_returns_400(self, client):
        from PIL import Image
        img = Image.new("RGB", (50, 50), "white")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        upload = client.post(
            "/api/upload-document",
            files={"file": ("no_extract.png", buf.getvalue(), "image/png")},
        )
        doc_id = upload.json()["document_id"]
        review = client.post(
            f"/api/review/{doc_id}",
            json={
                "corrected_fields": {"patient_name": "Test"},
                "is_approved": False,
            },
        )
        assert review.status_code == 400

    def test_review_saves_corrections(self, client):
        doc_id = self._upload_and_extract(client)
        review = client.post(
            f"/api/review/{doc_id}",
            json={
                "corrected_fields": {
                    "patient_name": "Corrected Patient Name",
                    "member_id": "MEM-99999",
                },
                "reviewer_notes": "Corrected patient name",
                "is_approved": True,
            },
        )
        assert review.status_code == 200
        data = review.json()
        assert data["is_approved"] is True
        assert "review_id" in data


# ─────────────────────────────────────────────────────────────────
#  Evaluation
# ─────────────────────────────────────────────────────────────────

class TestEvaluationEndpoint:

    def test_evaluation_list_returns_200(self, client):
        response = client.get("/api/evaluation")
        assert response.status_code == 200
        data = response.json()
        assert "experiments" in data
        assert "total" in data

    def test_nonexistent_experiment_returns_404(self, client):
        response = client.get("/api/evaluation/nonexistent-exp-id-12345")
        assert response.status_code == 404

    def test_model_comparison_returns_200(self, client):
        response = client.get("/api/model-comparison")
        assert response.status_code == 200


# ─────────────────────────────────────────────────────────────────
#  Search
# ─────────────────────────────────────────────────────────────────

class TestSearch:

    def test_search_requires_query(self, client):
        response = client.get("/api/search")
        assert response.status_code == 422  # missing required param

    def test_search_returns_results_structure(self, client):
        response = client.get("/api/search?query=patient")
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "total" in data


# ─────────────────────────────────────────────────────────────────
#  RAG
# ─────────────────────────────────────────────────────────────────

class TestRAGEndpoint:

    def test_rag_query_returns_response(self, client):
        """RAG query works even with empty index (returns graceful message)."""
        response = client.post(
            "/api/rag/query",
            json={"question": "What is the patient name?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "answer_supported" in data
        assert "question" in data

    def test_rag_query_too_short_rejected(self, client):
        response = client.post(
            "/api/rag/query",
            json={"question": "hi"},
        )
        assert response.status_code == 422

    def test_rag_status_returns_200(self, client):
        response = client.get("/api/rag/status")
        assert response.status_code == 200
        data = response.json()
        assert "is_built" in data
        assert "chunk_count" in data
