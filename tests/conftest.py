"""
pytest configuration for DocuMind AI tests.
Sets environment variables before any module imports happen,
so the app always runs with mock providers during testing.
"""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so `backend.*` imports resolve
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Force mock providers — tests must run without API keys or Tesseract
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_documind.db")
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("LLM_API_KEY", "")
os.environ.setdefault("OCR_ENGINE", "mock")
os.environ.setdefault("DEBUG", "false")
os.environ.setdefault("LOG_LEVEL", "WARNING")

# Clear cached settings so env overrides are picked up
from backend.app.core.config import get_settings
get_settings.cache_clear()
