"""
Async NER service — loads the HuggingFace pipeline once
and exposes an async method to extract deduplicated tags.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict

from transformers import (  # type: ignore[import-untyped]
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline as hf_pipeline,
)

from app.config import settings

logger = logging.getLogger(__name__)


class NERService:
    """Singleton-style NER service. Call ``load_model()`` at startup."""

    def __init__(self) -> None:
        self._pipeline = None
        self._is_loaded = False

    # ── lifecycle ────────────────────────────────────────

    def load_model(self) -> None:
        """Synchronously load tokenizer + model. Call once at app startup."""
        cfg = settings.model
        logger.info("Loading NER model: %s (device=%s)", cfg.name, cfg.device)

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.name,
            strip_accents=False,
            use_fast=True,
        )
        model = AutoModelForTokenClassification.from_pretrained(cfg.name)

        self._pipeline = hf_pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy=None,
            device=cfg.device,
        )
        self._is_loaded = True
        logger.info("NER model loaded successfully.")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    # ── public async API ────────────────────────────────

    async def extract_tags(self, text: str) -> dict:
        """
        Extract deduplicated NER tags + user hashtags from *text*.

        Returns
        -------
        dict with keys:
            tags         – flat list[str] of unique tags
            tags_by_type – dict[str, list[str]] grouped by entity type
            processing_time_ms – float
        """
        start = time.perf_counter()

        # 1. Extract user-supplied hashtags (e.g. #AI #Delhi)
        user_hashtags = self._extract_hashtags(text)

        # 2. Run NER inference off the event loop
        ner_tags_by_type = await asyncio.to_thread(self._run_ner, text)  # type: ignore

        # 3. Merge into a single dedup set per type + a global dedup set
        all_tags: set[str] = set()
        grouped: dict[str, list[str]] = {}

        for label, tag_set in ner_tags_by_type.items():
            sorted_tags = sorted(tag_set)
            grouped[label] = sorted_tags
            all_tags.update(tag_set)

        if user_hashtags:
            grouped["HASHTAG"] = sorted(user_hashtags)
            all_tags.update(user_hashtags)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return {
            "tags": sorted(all_tags),
            "tags_by_type": grouped,
            "processing_time_ms": float(f"{elapsed_ms:.2f}"),
        }

    # ── private helpers ─────────────────────────────────

    def _extract_hashtags(self, text: str) -> set[str]:
        """Pull #hashtag tokens from the raw content."""
        pattern = settings.tags.hashtag_pattern
        matches = pattern.findall(text)
        min_len = settings.tags.min_tag_length
        return {
            self._normalise(m) for m in matches if len(m) >= min_len
        }

    def _normalise(self, tag: str) -> str:
        """Lowercase, collapse whitespace, strip."""
        return re.sub(r"\s+", " ", tag).strip().lower()

    def _run_ner(self, text: str) -> dict[str, set[str]]:
        """
        Synchronous NER inference + entity grouping.
        Returns ``{label: set_of_tags}`` filtered to allowed types.
        """
        if self._pipeline is None:
            raise RuntimeError("NER model not loaded. Call load_model() first.")

        try:
            token_results = self._pipeline(text)
        except Exception:
            logger.exception("NER inference failed")
            token_results = []

        # ── group contiguous tokens into spans ──────────
        allowed = settings.tags.allowed_entity_types
        min_len = settings.tags.min_tag_length

        current_label: str | None = None
        current_start: int | None = None
        current_end: int | None = None

        raw_spans: dict[str, list[str]] = defaultdict(list)

        def flush() -> None:
            nonlocal current_label, current_start, current_end
            if (
                current_label is not None
                and current_start is not None
                and current_end is not None
            ):
                span = text[current_start:current_end]
                span = re.sub(r"\s+", " ", span).strip()
                if span and current_label in allowed:
                    raw_spans[current_label].append(span)
            current_label = current_start = current_end = None

        for tok in token_results:
            # Resolve entity label
            if "entity_group" in tok and tok["entity_group"] is not None:
                label = tok["entity_group"]
            else:
                ent = (tok.get("entity") or "").upper()
                if ent in ("O", ""):
                    label = None
                elif "-" in ent:
                    label = ent.split("-", 1)[1]
                else:
                    label = ent

            if label is None:
                flush()
                continue

            start = tok.get("start")
            end = tok.get("end")

            if start is None or end is None:
                cleaned = self._clean_token(tok.get("word", ""))
                if cleaned and label in allowed:
                    raw_spans[label].append(cleaned)
                flush()
                continue

            tolerance = 1
            if (
                current_label == label
                and current_end is not None
                and start <= current_end + tolerance
            ):
                current_end = max(current_end, end)
            else:
                flush()
                current_label = label
                current_start = start
                current_end = end

        flush()

        # ── deduplicate into sets (normalised) ──────────
        result: dict[str, set[str]] = {}
        for label, spans in raw_spans.items():
            tag_set: set[str] = set()
            for s in spans:
                normed = self._normalise(s)
                if len(normed) >= min_len:
                    tag_set.add(normed)
            if tag_set:
                result[label] = tag_set

        return result

    @staticmethod
    def _clean_token(word: str) -> str:
        if word is None:
            return ""
        word = word.replace("##", "").replace("\u2581", " ")
        return re.sub(r"\s+", " ", word).strip()


# Module-level singleton
ner_service = NERService()
