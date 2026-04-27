"""Field extraction using Groq (Llama 3) for structured receipt parsing."""

import json
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL

EXTRACTION_PROMPT = """You are a receipt data extractor. Given raw OCR text from a receipt image, extract structured information and return ONLY a valid JSON object.

Return exactly this JSON format:
{
  "store_name": {"value": "...", "confidence": 0.0},
  "date": {"value": "...", "confidence": 0.0},
  "items": [{"name": "...", "price": "..."}],
  "total_amount": {"value": "...", "confidence": 0.0}
}

For confidence scores (0.0 to 1.0):
- Rate how certain you are about each field based on clarity of the text
- Use 0.0 if field is not found
- Items array can be empty if not found"""


def extract_fields(ocr_results: list) -> dict:
    """Extract structured receipt fields from OCR results using Groq."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set in the environment.")

    client = Groq(api_key=GROQ_API_KEY)

    sorted_results = sorted(ocr_results, key=lambda r: _get_y_coordinate(r["bbox"]))
    combined_text = "\n".join([r["text"] for r in sorted_results])

    if not combined_text.strip():
        return _empty_result()

    max_retries = 2
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": f"OCR Text:\n{combined_text}"}
                ],
                response_format={"type": "json_object"},
                temperature=0
            )

            response_text = response.choices[0].message.content.strip()
            parsed = json.loads(response_text)
            return parsed

        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            if attempt < max_retries:
                continue

    raise ValueError(
        f"Failed to parse Groq response as JSON after {max_retries + 1} attempts. "
        f"Last error: {last_error}"
    )


def _get_y_coordinate(bbox) -> float:
    """Get average y-coordinate from a bounding box for vertical sorting."""
    try:
        y_values = [point[1] for point in bbox]
        return sum(y_values) / len(y_values)
    except (IndexError, TypeError):
        return 0.0


def _empty_result() -> dict:
    """Return an empty result structure."""
    return {
        "store_name": {"value": "", "confidence": 0.0},
        "date": {"value": "", "confidence": 0.0},
        "items": [],
        "total_amount": {"value": "", "confidence": 0.0}
    }
