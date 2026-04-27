"""Configuration for the ReceiptIQ pipeline."""

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
JSON_OUTPUT_DIR = "outputs/json"
SUMMARY_OUTPUT_DIR = "outputs/summary"
FLAGGED_OUTPUT_DIR = "outputs/flagged"

CONFIDENCE_THRESHOLD = 0.7
GROQ_MODEL = "llama-3.3-70b-versatile"
