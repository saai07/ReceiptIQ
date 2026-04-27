"""Utility functions for file I/O and directory setup."""

import os
import json
from config import RAW_DIR, PROCESSED_DIR, JSON_OUTPUT_DIR, SUMMARY_OUTPUT_DIR, FLAGGED_OUTPUT_DIR


def load_image_paths(directory: str) -> list:
    """Return sorted list of JPG/PNG image paths from a directory."""
    supported_extensions = {".jpg", ".jpeg", ".png"}
    image_paths = []

    if not os.path.exists(directory):
        return image_paths

    for filename in sorted(os.listdir(directory)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in supported_extensions:
            image_paths.append(os.path.join(directory, filename))

    return image_paths


def save_json(data: dict, path: str) -> None:
    """Save a dictionary as pretty-printed JSON, creating parent dirs if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def ensure_dirs() -> None:
    """Create all required output directories."""
    dirs = [RAW_DIR, PROCESSED_DIR, JSON_OUTPUT_DIR, SUMMARY_OUTPUT_DIR, FLAGGED_OUTPUT_DIR]

    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
