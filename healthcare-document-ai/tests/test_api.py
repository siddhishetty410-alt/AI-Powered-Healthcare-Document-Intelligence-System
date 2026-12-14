"""
API endpoint tests using FastAPI TestClient.
No real API keys or OCR engine required.
"""

import io
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Create TestClient using in-memory SQLite database."""
    import os
    os.environ["DATABASE_URL"] = "sqlite:///./test_documind.db"
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["OCR_ENGINE"] = "mock"

    from backend.main import app
    with TestClient(app) as c:
        yield c

    # Cleanup test database
    import pathlib
    test_db = pathlib.Path("test_documind.db")
    if test_db.exists():
        test_db.unlink()


class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_contains_app_name(self, client):
        response = client.get("/health")
        data = response.json()
        assert "app_name" in data
        assert data["status"] == "healthy"

    def test_health_shows_ocr_engine(self, client):
        response = client.get("/health")
        data = response.json()
        assert "ocr_engine" in data


class TestDocumentUpload:

    def _make_png(self) -> bytes:
        """Create a minimal valid PNG."""
        from PIL import Image
        import io
        img = Image.new("RGB", (100, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_upload_valid_png(self, client):
        png_bytes = self._make_png()
        response = client.post(
            "/api/upload-document",
            files={"file": ("test_doc.png", png_bytes, "image/png")},
        )
        assert response.status_code == 201
        data = response.json()
        assert "document_id" in data
        assert data["file_type"] == "png"

    def test_upload_invalid_extension_rejected(self, client):
        response = client.post(
            "/api/upload-document",
            files={"file": ("test.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 422

    def test_upload_returns_document_id(self, client):
        png_bytes = self._make_png()
        response = client.post(
            "/api/upload-document",
            files={"file": ("another.png", png_bytes, "image/png")},
        )
        assert response.status_code == 201
        doc_id = response.json()["document_id"]
        assert len(doc_id) == 36  # UUID format


class TestDocumentList:

    def test_list_documents_returns_200(self, client):
        response = client.get("/api/documents")
        assert response.status_code == 200

    def test_list_documents_has_total(self, client):
        response = client.get("/api/documents")
        data = response.json()
        assert "total" in data
        assert "documents" in data

    def test_list_documents_pagination(self, client):
        response = client.get("/api/documents?page=1&page_size=5")
        assert response.status_code == 200


class TestDocumentDetail:

    def test_nonexistent_document_returns_404(self, client):
        response = client.get("/api/documents/nonexistent-id-12345")
        assert response.status_code == 404


class TestExtraction:

    def test_extract_nonexistent_document_returns_404(self, client):
        response = client.post(
            "/api/extract",
            json={"document_id": "nonexistent-id"},
        )
        assert response.status_code == 404

    def test_full_pipeline_upload_and_extract(self, client):
        """Full integration: upload → extract → verify."""
        from PIL import Image
        import io as _io

        # Create a PNG with some text-like content
        img = Image.new("RGB", (400, 300), color="white")
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.text((20, 20), "Patient Name: Test Patient", fill="black")
        draw.text((20, 50), "Member ID: MEM-10001", fill="black")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        # Upload
        upload_resp = client.post(
            "/api/upload-document",
            files={"file": ("pipeline_test.png", png_bytes, "image/png")},
        )
        assert upload_resp.status_code == 201
        doc_id = upload_resp.json()["document_id"]

        # Extract
        extract_resp = client.post(
            "/api/extract",
            json={"document_id": doc_id},
        )
        assert extract_resp.status_code == 200
        data = extract_resp.json()
        assert "extracted_fields" in data
        assert data["document_id"] == doc_id


class TestEvaluationEndpoint:

    def test_evaluation_list_returns_200(self, client):
        response = client.get("/api/evaluation")
        assert response.status_code == 200

    def test_nonexistent_experiment_returns_404(self, client):
        response = client.get("/api/evaluation/nonexistent-exp")
        assert response.status_code == 404


class TestRAGEndpoint:

    def test_rag_query_returns_response(self, client):
        response = client.post(
            "/api/rag/query",
            json={"question": "What is the patient name?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "answer_supported" in data

    def test_rag_status_returns_200(self, client):
        response = client.get("/api/rag/status")
        assert response.status_code == 200
        data = response.json()
        assert "is_built" in data
