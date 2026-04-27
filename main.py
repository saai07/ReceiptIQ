"""Main pipeline for ReceiptIQ receipt processing."""

import os
import sys
import json
import traceback

from config import RAW_DIR, JSON_OUTPUT_DIR, FLAGGED_OUTPUT_DIR, CONFIDENCE_THRESHOLD
from src.utils import load_image_paths, save_json, ensure_dirs
from src.preprocessing import preprocess_image
from src.ocr import run_ocr
from src.extractor import extract_fields
from src.confidence import compute_final_confidence, flag_low_confidence
from src.summary import generate_summary


def process_receipt(image_path: str) -> dict:
    """Process a single receipt image through the full OCR pipeline."""
    filename = os.path.splitext(os.path.basename(image_path))[0]

    processed_image = preprocess_image(image_path)
    ocr_results = run_ocr(processed_image)

    if not ocr_results:
        print(f"  Warning: No text detected in {filename}")
        return None

    extracted = extract_fields(ocr_results)
    extracted = compute_final_confidence(extracted, ocr_results)

    flagged = flag_low_confidence(extracted, CONFIDENCE_THRESHOLD)
    if flagged:
        flagged_path = os.path.join(FLAGGED_OUTPUT_DIR, f"{filename}.json")
        save_json(flagged, flagged_path)
        print(f"  Flagged {len(flagged)} low-confidence field(s)")

    output_path = os.path.join(JSON_OUTPUT_DIR, f"{filename}.json")
    save_json(extracted, output_path)

    return extracted


def main():
    """Run the full pipeline on all images in data/raw/."""
    ensure_dirs()
    image_paths = load_image_paths(RAW_DIR)

    if not image_paths:
        print(f"No images found in {RAW_DIR}/")
        print("Place receipt images (JPG/PNG) in the data/raw/ directory and run again.")
        sys.exit(0)

    print(f"Found {len(image_paths)} receipt image(s) to process.\n")

    all_receipts = []
    processed_count = 0

    for image_path in image_paths:
        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(JSON_OUTPUT_DIR, f"{base_name}.json")

        if os.path.exists(output_path):
            print(f"Skipping: {filename} (already processed)")
            try:
                with open(output_path, 'r', encoding='utf-8') as f:
                    all_receipts.append(json.load(f))
            except Exception:
                pass
            continue

        print(f"Processing: {filename}...")

        try:
            result = process_receipt(image_path)
            if result is not None:
                all_receipts.append(result)
                processed_count += 1
                print(f"  Done: {filename}")
            else:
                print(f"  Skipped: {filename} (no data extracted)")

        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            traceback.print_exc()
            continue

    if all_receipts:
        summary = generate_summary(all_receipts)
        print(f"\nSummary: ${summary['total_spend']:.2f} total across {summary['num_transactions']} transaction(s)")

    print(f"\nDone. Processed {processed_count} receipts.")


if __name__ == "__main__":
    main()
