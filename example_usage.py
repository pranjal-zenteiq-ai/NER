"""
Example: Using the NER tag extractor as a library.

Run:
    uv run python example_usage.py
"""

import asyncio
import json

from app.services.ner import ner_service


async def main() -> None:
    # ── 1. Load model (once at app startup) ──────────
    print("Loading NER model …")
    ner_service.load_model()
    print("Model ready.\n")

    # ── 2. Test with Hindi + English mixed content ───
    content = (
        "भारत के प्रधानमंत्री (Prime Minister of India) देश के वास्तविक "
        "कार्यकारी प्रमुख (Head of Government) और मंत्रिपरिषद के नेता होते हैं। "
        "वर्तमान में श्री नरेन्द्र मोदी भारत के प्रधानमंत्री हैं। "
        "#भारत #PrimeMinister #Tech"
    )
    print(f"Content:\n{content}\n")

    # ── 3. Extract tags ──────────────────────────────
    result = await ner_service.extract_tags(content)

    print("Tags:", result["tags"])
    print("\nGrouped:")
    print(json.dumps(result["tags_by_type"], indent=2, ensure_ascii=False))
    print(f"\nProcessing time: {result['processing_time_ms']} ms")


if __name__ == "__main__":
    asyncio.run(main())
