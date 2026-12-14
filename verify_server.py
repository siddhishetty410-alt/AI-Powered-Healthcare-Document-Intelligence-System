"""Verify the FastAPI app imports and creates tables without errors."""
import os, sys, pathlib

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_URL", "sqlite:///./verify_server.db")
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("OCR_ENGINE", "mock")
os.environ.setdefault("LOG_LEVEL", "WARNING")

result_file = ROOT / "server_verify_results.txt"
lines = []

try:
    from backend.app.core.config import get_settings
    get_settings.cache_clear()
    s = get_settings()
    lines.append(f"OK Config loaded: app={s.app_name}, llm={s.llm_provider}, ocr={s.ocr_engine}")
except Exception as e:
    lines.append(f"FAIL Config: {e}")

try:
    from backend.app.database.connection import create_tables
    create_tables()
    lines.append("OK Database tables created")
except Exception as e:
    lines.append(f"FAIL Database: {e}")

try:
    from backend.main import app
    lines.append(f"OK FastAPI app created: {app.title}")
    routes = [r.path for r in app.routes if hasattr(r, 'path')]
    lines.append(f"OK Routes registered: {len(routes)}")
    expected = ["/health", "/api/upload-document", "/api/extract",
                "/api/documents", "/api/evaluation", "/api/rag/query"]
    for ep in expected:
        found = any(ep in r for r in routes)
        lines.append(f"{'OK' if found else 'MISSING'} Endpoint: {ep}")
except Exception as e:
    lines.append(f"FAIL App: {e}")

try:
    from backend.app.ocr.engine import get_ocr_engine
    ocr = get_ocr_engine()
    lines.append(f"OK OCR engine: {ocr.__class__.__name__}, available={ocr.is_available()}")
except Exception as e:
    lines.append(f"FAIL OCR: {e}")

try:
    from backend.app.extraction.extractor import ExtractionService
    from backend.app.extraction.llm_client import MockLLMClient
    svc = ExtractionService(llm_client=MockLLMClient())
    r = svc.extract("verify-001", "Patient Name: Test\nMember ID: MEM-99999\nClaim Amount: $1000")
    lines.append(f"OK Extraction: fields={r.extracted_field_count} validation={r.validation_passed}")
except Exception as e:
    lines.append(f"FAIL Extraction: {e}")

result = "\n".join(lines)
result_file.write_text(result + "\n", encoding="utf-8")
print(result)

# Cleanup
db = ROOT / "verify_server.db"
if db.exists():
    try: db.unlink()
    except: pass
