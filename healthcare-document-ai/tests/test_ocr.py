"""Tests for OCR engine and preprocessor."""

import pytest
from PIL import Image
from backend.app.ocr.engine import MockOCREngine, get_ocr_engine
from backend.app.ocr.preprocessor import preprocess_for_ocr, to_grayscale, pil_to_cv2


class TestMockOCREngine:

    def setup_method(self):
        self.engine = MockOCREngine()

    def test_is_available(self):
        assert self.engine.is_available() is True

    def test_extract_text_returns_string(self):
        img = Image.new("RGB", (100, 100), "white")
        text = self.engine.extract_text_from_image(img)
        assert isinstance(text, str)
        assert len(text) > 0

    def test_process_document_returns_result(self, tmp_path):
        # Create a test image
        img = Image.new("RGB", (200, 200), "white")
        img_path = tmp_path / "test.png"
        img.save(str(img_path))

        result = self.engine.process_document(img_path)
        assert result.text
        assert result.page_count == 1
        assert result.engine == "MockOCREngine"
        assert result.error is None

    def test_processing_time_is_set(self, tmp_path):
        img = Image.new("RGB", (100, 100), "white")
        path = tmp_path / "t.png"
        img.save(str(path))
        result = self.engine.process_document(path)
        assert result.processing_time_seconds is not None
        assert result.processing_time_seconds >= 0


class TestPreprocessor:

    def test_pil_to_cv2_shape(self):
        img = Image.new("RGB", (100, 80), "white")
        cv = pil_to_cv2(img)
        assert cv.shape == (80, 100, 3)

    def test_to_grayscale_reduces_channels(self):
        import numpy as np
        img = Image.new("RGB", (100, 100), "white")
        cv = pil_to_cv2(img)
        gray = to_grayscale(cv)
        assert len(gray.shape) == 2  # H x W, no colour channel

    def test_preprocess_returns_pil_image(self):
        img = Image.new("RGB", (200, 200), "white")
        result = preprocess_for_ocr(img)
        assert isinstance(result, Image.Image)

    def test_preprocess_does_not_crash_on_small_image(self):
        img = Image.new("RGB", (50, 50), "white")
        result = preprocess_for_ocr(img)
        assert isinstance(result, Image.Image)


class TestGetOCREngine:

    def test_returns_engine(self, monkeypatch):
        """With OCR_ENGINE=mock, get_ocr_engine returns MockOCREngine."""
        from backend.app.core.config import get_settings
        import os
        os.environ["OCR_ENGINE"] = "mock"
        # Clear lru_cache so new env var is picked up
        get_settings.cache_clear()
        engine = get_ocr_engine()
        assert engine.is_available()
