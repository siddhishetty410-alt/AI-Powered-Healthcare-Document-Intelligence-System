"""
DocuMind AI — OCR Engine
--------------------------
Modular OCR interface that supports Tesseract and a mock engine.

Why modular?
  Different documents may need different OCR engines. The DocumentProcessor
  calls run_ocr() without knowing which engine is active. Swapping engines
  requires changing OCR_ENGINE in .env only.

Why Tesseract?
  - Open source, no API cost, runs locally.
  - pytesseract is a mature Python wrapper.
  - Good accuracy on clean English text.
  - PaddleOCR is an alternative with better accuracy on complex layouts
    but heavier dependencies — it can be added as another engine class.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from backend.app.core.config import get_settings
from backend.app.core.exceptions import (
    OCREngineNotAvailableError,
    PDFConversionError,
)
from backend.app.ocr.preprocessor import preprocess_for_ocr

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Result from OCR processing a document."""
    text: str
    page_count: int
    engine: str
    processing_time_seconds: float
    page_texts: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


# ------------------------------------------------------------------ #
#  Abstract base                                                       #
# ------------------------------------------------------------------ #

class BaseOCREngine(ABC):
    """Interface that every OCR engine must implement."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the engine and its dependencies are installed."""

    @abstractmethod
    def extract_text_from_image(self, image: Image.Image) -> str:
        """Run OCR on a single PIL Image and return extracted text."""

    def process_document(self, file_path: str | Path) -> OCRResult:
        """
        Process a PDF or image file end-to-end.
        Handles PDF → image conversion, preprocessing, and per-page OCR.
        """
        file_path = Path(file_path)
        start_time = time.monotonic()
        pages: list[str] = []

        try:
            if file_path.suffix.lower() == ".pdf":
                images = self._pdf_to_images(file_path)
            else:
                images = [Image.open(file_path).convert("RGB")]

            for i, img in enumerate(images):
                logger.debug("OCR processing page %d/%d", i + 1, len(images))
                preprocessed = preprocess_for_ocr(img)
                text = self.extract_text_from_image(preprocessed)
                pages.append(text)

        except PDFConversionError:
            raise
        except Exception as e:
            logger.error("OCR failed for %s: %s", file_path.name, e)
            elapsed = time.monotonic() - start_time
            return OCRResult(
                text="",
                page_count=0,
                engine=self.__class__.__name__,
                processing_time_seconds=elapsed,
                error=str(e),
            )

        full_text = "\n\n--- PAGE BREAK ---\n\n".join(pages)
        elapsed = time.monotonic() - start_time

        return OCRResult(
            text=full_text,
            page_count=len(pages),
            engine=self.__class__.__name__,
            processing_time_seconds=elapsed,
            page_texts=pages,
        )

    @staticmethod
    def _pdf_to_images(pdf_path: Path) -> list[Image.Image]:
        """
        Convert each PDF page to a PIL Image at 200 DPI.
        Uses PyMuPDF (fitz) which handles most PDF types including scanned PDFs.
        """
        try:
            doc = fitz.open(str(pdf_path))
            images = []
            # 200 DPI → scale factor ≈ 200/72 ≈ 2.78
            matrix = fitz.Matrix(200 / 72, 200 / 72)
            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
            doc.close()
            return images
        except Exception as e:
            raise PDFConversionError(
                f"Failed to convert PDF to images: {pdf_path.name}",
                detail=str(e),
            ) from e


# ------------------------------------------------------------------ #
#  Tesseract engine                                                    #
# ------------------------------------------------------------------ #

class TesseractEngine(BaseOCREngine):
    """
    OCR using pytesseract (Python wrapper for Tesseract).

    Installation:
      pip install pytesseract
      Windows: install Tesseract binary from https://github.com/UB-Mannheim/tesseract/wiki
               then set TESSERACT_CMD to its path in .env
      Linux:   sudo apt-get install tesseract-ocr
      macOS:   brew install tesseract
    """

    def __init__(self):
        try:
            import pytesseract
            self._pytesseract = pytesseract
            settings = get_settings()
            if settings.tesseract_cmd and settings.tesseract_cmd != "tesseract":
                pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        except ImportError as e:
            raise OCREngineNotAvailableError(
                "pytesseract is not installed. Run: pip install pytesseract",
                detail=str(e),
            ) from e

    def is_available(self) -> bool:
        try:
            self._pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def extract_text_from_image(self, image: Image.Image) -> str:
        """
        Run Tesseract with --oem 3 --psm 1:
          oem 3 = best available OCR engine (LSTM + legacy)
          psm 1 = auto page segmentation with OSD
        """
        config = "--oem 3 --psm 1"
        text = self._pytesseract.image_to_string(image, config=config)
        return text.strip()


# ------------------------------------------------------------------ #
#  Mock engine (for testing without Tesseract installed)              #
# ------------------------------------------------------------------ #

class MockOCREngine(BaseOCREngine):
    """
    Returns synthetic OCR text without calling any real OCR engine.
    Used in automated tests and development when Tesseract is not installed.
    """

    MOCK_TEXT = """HEALTHCARE CLAIM FORM

Patient Name: Synthetic Patient Alpha
Date of Birth: 1990-03-15
Member ID: MEM-10021
Insurance Provider: Example Health Insurance Co.

Date of Service: 2026-01-15
Provider Name: Sample Medical Center

Diagnosis Code: Z00.00

Service Description: Annual wellness examination
Claim Amount: $2,500.00

Authorized by: Dr. Sample Provider
Provider NPI: 1234567890
"""

    def is_available(self) -> bool:
        return True

    def extract_text_from_image(self, image: Image.Image) -> str:
        return self.MOCK_TEXT

    def process_document(self, file_path: str | Path) -> OCRResult:
        """Skip actual file reading; return mock text immediately."""
        return OCRResult(
            text=self.MOCK_TEXT,
            page_count=1,
            engine="MockOCREngine",
            processing_time_seconds=0.05,
            page_texts=[self.MOCK_TEXT],
            metadata={"mock": True},
        )


# ------------------------------------------------------------------ #
#  Factory function                                                    #
# ------------------------------------------------------------------ #

def get_ocr_engine() -> BaseOCREngine:
    """
    Return the OCR engine configured in settings.
    Falls back to MockOCREngine if the configured engine is unavailable.
    """
    settings = get_settings()
    engine_name = settings.ocr_engine.lower()

    if engine_name == "mock":
        logger.info("Using MockOCREngine (configured explicitly)")
        return MockOCREngine()

    if engine_name == "tesseract":
        try:
            engine = TesseractEngine()
            if engine.is_available():
                logger.info("Using TesseractEngine")
                return engine
            else:
                logger.warning(
                    "Tesseract binary not found. "
                    "Falling back to MockOCREngine. "
                    "Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
                )
        except OCREngineNotAvailableError as e:
            logger.warning("TesseractEngine unavailable: %s. Falling back to mock.", e.message)
        return MockOCREngine()

    logger.warning("Unknown OCR engine '%s'. Using MockOCREngine.", engine_name)
    return MockOCREngine()
