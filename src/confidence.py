"""Hybrid confidence scoring combining LLM, OCR, and pattern validation."""

import re


def compute_final_confidence(extracted: dict, ocr_results: list) -> dict:
    """Compute weighted confidence: 50% LLM + 30% OCR + 20% pattern bonus."""
    fields_to_score = ["store_name", "date", "total_amount"]

    for field in fields_to_score:
        if field not in extracted or not isinstance(extracted[field], dict):
            continue

        field_value = str(extracted[field].get("value", ""))
        llm_conf = float(extracted[field].get("confidence", 0.0))
        avg_ocr_conf = _compute_ocr_confidence(field_value, ocr_results)
        pattern_bonus = _compute_pattern_bonus(field, field_value)

        final_score = (llm_conf * 0.5) + (avg_ocr_conf * 0.3) + (pattern_bonus * 0.2)
        final_score = max(0.0, min(1.0, final_score))

        extracted[field]["confidence"] = round(final_score, 4)

    return extracted


def _compute_ocr_confidence(field_value: str, ocr_results: list) -> float:
    """Average OCR confidence for words that appear in the field value."""
    if not field_value or not ocr_results:
        return 0.0

    field_lower = field_value.lower()
    matching_confidences = []

    for result in ocr_results:
        word = result.get("text", "").strip().lower()
        if word and word in field_lower:
            matching_confidences.append(result.get("confidence", 0.0))

    if not matching_confidences:
        return 0.0

    return sum(matching_confidences) / len(matching_confidences)


def _compute_pattern_bonus(field: str, value: str) -> float:
    """Return 0.05 bonus if field value matches expected regex pattern."""
    if not value:
        return 0.0

    if field == "date":
        if re.search(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", value):
            return 0.05

    if field == "total_amount":
        if re.search(r"[\$£€₹]?\d+\.\d{2}", value):
            return 0.05

    return 0.0


def flag_low_confidence(receipt_data: dict, threshold: float) -> dict:
    """Return fields with confidence below the threshold."""
    flagged = {}
    fields_to_check = ["store_name", "date", "total_amount"]

    for field in fields_to_check:
        if field not in receipt_data or not isinstance(receipt_data[field], dict):
            continue

        confidence = receipt_data[field].get("confidence", 0.0)
        if confidence < threshold:
            flagged[field] = {
                "field": field,
                "value": receipt_data[field].get("value", ""),
                "confidence": confidence
            }

    return flagged
