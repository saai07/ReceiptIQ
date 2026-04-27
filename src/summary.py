"""Summary generation — aggregates spend across all processed receipts."""

import os
import re
from src.utils import save_json
from config import SUMMARY_OUTPUT_DIR


def generate_summary(all_receipts: list) -> dict:
    """Compute total spend, transaction count, and per-store breakdown."""
    total_spend = 0.0
    num_transactions = 0
    spend_per_store = {}

    for receipt in all_receipts:
        total_field = receipt.get("total_amount", {})
        if not isinstance(total_field, dict):
            continue

        confidence = total_field.get("confidence", 0.0)
        if confidence < 0.5:
            continue

        raw_value = str(total_field.get("value", ""))
        amount = _parse_currency(raw_value)

        if amount is None:
            continue

        total_spend += amount
        num_transactions += 1

        store_field = receipt.get("store_name", {})
        store_name = "Unknown"
        if isinstance(store_field, dict):
            store_name = store_field.get("value", "Unknown") or "Unknown"

        if store_name in spend_per_store:
            spend_per_store[store_name] += amount
        else:
            spend_per_store[store_name] = amount

    total_spend = round(total_spend, 2)
    spend_per_store = {k: round(v, 2) for k, v in spend_per_store.items()}

    summary = {
        "total_spend": total_spend,
        "num_transactions": num_transactions,
        "spend_per_store": spend_per_store
    }

    os.makedirs(SUMMARY_OUTPUT_DIR, exist_ok=True)
    summary_path = os.path.join(SUMMARY_OUTPUT_DIR, "summary.json")
    save_json(summary, summary_path)

    return summary


def _parse_currency(value: str) -> float:
    """Strip currency symbols and parse as float."""
    if not value:
        return None

    cleaned = re.sub(r"[\$£€₹,\s]", "", value.strip())

    try:
        return float(cleaned)
    except ValueError:
        return None
