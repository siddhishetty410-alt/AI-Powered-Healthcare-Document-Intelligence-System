"""
DocuMind AI — Image Preprocessor
-----------------------------------
Applies image enhancement operations before OCR to improve text recognition.

Why preprocess?
  Scanned documents often have noise, uneven lighting, skew, and low contrast.
  OCR engines work best on clean, high-contrast, horizontally aligned images.
  Each step here addresses a specific degradation type.

Design principle:
  Preprocessing is NOT applied blindly to every document. The pipeline
  evaluates whether each operation improves OCR output on that specific image.
"""

import logging
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to an OpenCV BGR array."""
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR array to a PIL Image."""
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert to grayscale.
    Why: OCR engines work on intensity, not colour. Grayscale reduces
    data size and removes colour noise.
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def denoise(image: np.ndarray) -> np.ndarray:
    """
    Apply non-local means denoising.
    Why: Scanner noise and JPEG compression create random pixel variations
    that can be misread as text marks.
    h=10 is the filter strength — higher values remove more noise but blur text.
    """
    if len(image.shape) == 2:
        return cv2.fastNlMeansDenoising(image, h=10)
    return cv2.fastNlMeansDenoisingColored(image, h=10)


def apply_threshold(image: np.ndarray) -> np.ndarray:
    """
    Apply adaptive thresholding to binarise the image.
    Why: Creates a black-and-white image where text is black and background
    is white. Adaptive thresholding handles uneven illumination across the page.
    blockSize=11 means each pixel is thresholded based on an 11×11 neighbourhood.
    """
    gray = to_grayscale(image)
    return cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Correct page rotation by detecting the dominant text angle.
    Why: Scanned pages are often slightly rotated (1–5 degrees). OCR accuracy
    drops significantly on rotated text because character segmentation assumes
    horizontal baselines.

    Method: Hough transform on edges to find line angles, then rotate to 0°.
    Falls back to original image if angle detection fails.
    """
    gray = to_grayscale(image)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

    if lines is None or len(lines) == 0:
        return image

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 45:  # Only near-horizontal lines
            angles.append(angle)

    if not angles:
        return image

    median_angle = float(np.median(angles))

    # Only correct if the skew is meaningful (> 0.5 degrees)
    if abs(median_angle) < 0.5:
        return image

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    logger.debug("Deskewed image by %.2f degrees", median_angle)
    return rotated


def enhance_contrast(image: Image.Image, factor: float = 1.5) -> Image.Image:
    """
    Enhance image contrast using PIL.
    Why: Faded documents have low contrast between text and background.
    factor=1.5 means 50% more contrast than original (1.0 = unchanged).
    """
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def resize_for_ocr(image: np.ndarray, target_dpi: int = 300) -> np.ndarray:
    """
    Upscale small images to improve OCR accuracy.
    Why: OCR performs best at ~300 DPI. Very small images (< 100px wide)
    have insufficient pixel density for character recognition.
    """
    h, w = image.shape[:2]
    if w < 800:  # Heuristic: images narrower than 800px are probably low resolution
        scale = 800 / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        logger.debug("Resized image from %dx%d to %dx%d", w, h, new_w, new_h)
    return image


def preprocess_for_ocr(
    image: Image.Image,
    apply_grayscale: bool = True,
    apply_denoise: bool = True,
    apply_deskew: bool = True,
    apply_threshold: bool = False,
    apply_contrast: bool = True,
    apply_resize: bool = True,
) -> Image.Image:
    """
    Apply a configurable preprocessing pipeline to a PIL Image.

    Returns:
        Preprocessed PIL Image ready for OCR.

    Note on apply_threshold:
        Thresholding converts the image to pure black and white.
        It helps with clean documents but can destroy information in
        already-noisy images. Set to False for most cases.
    """
    cv_image = pil_to_cv2(image)

    if apply_resize:
        cv_image = resize_for_ocr(cv_image)

    if apply_deskew:
        try:
            cv_image = deskew(cv_image)
        except Exception as e:
            logger.warning("Deskew failed, skipping: %s", e)

    if apply_denoise:
        try:
            cv_image = denoise(cv_image)
        except Exception as e:
            logger.warning("Denoise failed, skipping: %s", e)

    if apply_grayscale:
        cv_image = to_grayscale(cv_image)
        pil_result = Image.fromarray(cv_image)
    else:
        pil_result = cv2_to_pil(cv_image)

    if apply_contrast:
        pil_result = enhance_contrast(pil_result)

    if apply_threshold:
        cv_image = pil_to_cv2(pil_result)
        thresholded = apply_threshold(cv_image)  # type: ignore
        pil_result = Image.fromarray(thresholded)

    return pil_result
