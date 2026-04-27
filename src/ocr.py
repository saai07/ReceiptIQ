"""OCR module using EasyOCR for text detection and recognition."""

import easyocr
import numpy as np

_reader = None


def _get_reader() -> easyocr.Reader:
    """Lazily initialize and cache the EasyOCR reader."""
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(['en'], gpu=False)
    return _reader


def run_ocr(image: np.ndarray) -> list:
    """Run EasyOCR on a preprocessed image, filtering results below 0.3 confidence."""
    reader = _get_reader()
    raw_results = reader.readtext(image)

    ocr_results = []
    for bbox, text, confidence in raw_results:
        if confidence < 0.3:
            continue

        ocr_results.append({
            "text": text,
            "confidence": float(confidence),
            "bbox": bbox
        })

    return ocr_results
