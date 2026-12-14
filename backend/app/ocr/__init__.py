"""OCR package."""
from backend.app.ocr.engine import get_ocr_engine, OCRResult, BaseOCREngine
from backend.app.ocr.preprocessor import preprocess_for_ocr

__all__ = ["get_ocr_engine", "OCRResult", "BaseOCREngine", "preprocess_for_ocr"]
