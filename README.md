# ReceiptIQ

Receipt OCR pipeline that reads scanned/photographed receipts, pulls out structured data (store name, date, items, total), and scores how confident it is about each field. Uses EasyOCR for the text detection side and Groq (Llama 3 70B) for the actual field extraction.

## How it works

The pipeline has three main stages:

1. **Preprocessing & OCR** — Each receipt image goes through a cleanup step (grayscale, deskew, denoise, contrast boost, adaptive threshold) and then gets fed to EasyOCR. This gives us word-level text with bounding boxes and confidence scores.

2. **Field extraction** — All the OCR text gets stitched together (sorted top-to-bottom using bounding box coordinates) and sent to Llama 3 70B through Groq's API. The model extracts store name, date, line items, and total amount, and also self-reports a confidence score for each field.

3. **Confidence scoring** — I didn't want to rely on just the LLM's confidence, so the final score for each field is a weighted blend:
   - 50% from the LLM's own confidence
   - 30% from average OCR confidence of matching words
   - 20% from regex pattern validation (date formats, currency patterns, etc.)
   
   Anything that drops below 0.7 gets flagged for review.

## Tech stack

- **OpenCV** — image preprocessing (deskew, denoise, CLAHE, thresholding)
- **EasyOCR** — text detection and recognition
- **Groq + Llama 3 70B** — structured field extraction via LLM
- **Python**, **NumPy**, **Pillow** — glue code and image handling

## Setup

You need Python 3.9+ and a Groq API key ([get one here](https://console.groq.com/keys)).

```bash
cd ReceiptIQ

python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

Add your API key to `.env`:

```
GROQ_API_KEY=your_key_here
```

## Usage

Drop receipt images (jpg/png) into `data/raw/` and run:

```bash
python main.py
```

Output:

```
Found 3 receipt image(s) to process.

Processing: receipt_001.jpg...
  Done: receipt_001.jpg
Processing: receipt_002.png...
  Flagged 1 low-confidence field(s)
  Done: receipt_002.png

Summary: $127.45 total across 3 transaction(s)
Done. Processed 3 receipts.
```

## Output

```
outputs/
├── json/          # extracted data per receipt
├── summary/       # aggregate spend summary
└── flagged/       # fields that fell below confidence threshold
```

Example extracted receipt (`outputs/json/receipt_001.json`):

```json
{
  "store_name": {"value": "Whole Foods Market", "confidence": 0.87},
  "date": {"value": "04/25/2026", "confidence": 0.92},
  "items": [
    {"name": "Organic Bananas", "price": "2.99"},
    {"name": "Almond Milk", "price": "4.49"}
  ],
  "total_amount": {"value": "$12.48", "confidence": 0.94}
}
```

Flagged fields (`outputs/flagged/`) only contain entries where confidence < 0.7:

```json
{
  "date": {
    "field": "date",
    "value": "04/2?/2026",
    "confidence": 0.43
  }
}
```


## What I'd improve next

- Fine-tune EasyOCR on receipt-specific fonts (especially thermal print)
- Better deskewing (Hough transform instead of moments-based)
- Add multi-language support
- Extract more detail from line items (quantities, tax breakdowns)
- Build a simple web UI for drag-and-drop uploads
- Add receipt deduplication based on store + date + total
