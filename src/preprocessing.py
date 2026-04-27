"""Image preprocessing for receipt images before OCR."""

import os
import cv2
import numpy as np
from config import PROCESSED_DIR


def preprocess_image(image_path: str) -> np.ndarray:
    """Load, clean, and threshold a receipt image for OCR."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    deskewed = _deskew(gray)
    denoised = cv2.fastNlMeansDenoising(deskewed, h=10, templateWindowSize=7, searchWindowSize=21)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(denoised)

    thresholded = cv2.adaptiveThreshold(
        contrast_enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        11, 2
    )

    filename = os.path.basename(image_path)
    output_path = os.path.join(PROCESSED_DIR, filename)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    cv2.imwrite(output_path, thresholded)

    return thresholded


def _deskew(image: np.ndarray) -> np.ndarray:
    """Correct skew using moments-based rotation."""
    inverted = cv2.bitwise_not(image)
    moments = cv2.moments(inverted)

    if abs(moments["mu02"]) < 1e-2:
        return image

    skew = moments["mu11"] / moments["mu02"]
    angle = np.degrees(np.arctan(skew))
    angle = max(-15, min(15, angle))

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed = cv2.warpAffine(
        image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    return deskewed
