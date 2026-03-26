"""
NER tag extraction service.

Loads a HuggingFace NER pipeline once and provides an async method
to extract deduplicated, filtered tags from any text content.
Supports Devanagari and other Indic scripts natively.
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

# ── Hashtag regex ────────────────────────────────────
# Matches #hashtags in Latin, Devanagari, and other Indic scripts.
# Defined in Python (not YAML) so that unicode ranges work correctly.
_HASHTAG_RE = re.compile(
    r"#("
    r"[A-Za-z0-9_"
    r"\u0900-\u097F"   # Devanagari
    r"\u0980-\u09FF"   # Bengali
    r"\u0A00-\u0A7F"   # Gurmukhi
    r"\u0A80-\u0AFF"   # Gujarati
    r"\u0B00-\u0B7F"   # Odia
    r"\u0B80-\u0BFF"   # Tamil
    r"\u0C00-\u0C7F"   # Telugu
    r"\u0C80-\u0CFF"   # Kannada
    r"\u0D00-\u0D7F"   # Malayalam
    r"]+"
    r")"
)


def _normalise(tag: str) -> str:
    """Lowercase, collapse whitespace, strip."""
    return re.sub(r"\s+", " ", tag).strip().lower()


class NERService:
    """
    NER tag extraction service.

    Usage::

        from app.services.ner import ner_service

        ner_service.load_model()                       # once at startup
        result = await ner_service.extract_tags(text)  # per request
    """

    def __init__(self) -> None:
        self._pipeline = None
        self._is_loaded = False

    # ── lifecycle ────────────────────────────────────

    def load_model(self) -> None:
        """Load tokenizer + model into memory. Call once at startup."""
        cfg = settings.model
        logger.info("Loading NER model: %s (device=%s)", cfg.name, cfg.device)

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.name, strip_accents=False, use_fast=True,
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
        logger.info("NER model loaded.")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    # ── public async API ─────────────────────────────

    async def extract_tags(self, text: str) -> dict:
        """
        Extract deduplicated NER tags + user hashtags from *text*.

        Returns a dict with:
            tags              – flat sorted list of unique tags
            tags_by_type      – dict grouped by entity type + "HASHTAG"
            processing_time_ms – elapsed time
        """
        start = time.perf_counter()

        # 1. Pull out user-supplied #hashtags
        user_hashtags = self._extract_hashtags(text)

        # 2. Run NER inference in a background thread (non-blocking)
        ner_tags = await asyncio.to_thread(self._run_ner, text)  # type: ignore[arg-type]

        # 3. Merge everything into a single dedup set
        all_tags: set[str] = set()
        grouped: dict[str, list[str]] = {}

        for label, tag_set in ner_tags.items():
            sorted_tags = sorted(tag_set)
            grouped[label] = sorted_tags
            all_tags.update(tag_set)

        if user_hashtags:
            grouped["HASHTAG"] = sorted(user_hashtags)
            all_tags.update(user_hashtags)

        elapsed = (time.perf_counter() - start) * 1000

        return {
            "tags": sorted(all_tags),
            "tags_by_type": grouped,
            "processing_time_ms": round(elapsed, 2),
        }

    # ── private helpers ──────────────────────────────

    @staticmethod
    def _extract_hashtags(text: str) -> set[str]:
        """Find #hashtags (Latin + Indic scripts) and return normalised set."""
        min_len = settings.tags.min_tag_length
        return {
            _normalise(m)
            for m in _HASHTAG_RE.findall(text)
            if len(m) >= min_len
        }

    @staticmethod
    def _clean_token(word: str) -> str:
        """Remove wordpiece / sentencepiece markers from a sub-token."""
        if not word:
            return ""
        return re.sub(r"\s+", " ", word.replace("##", "").replace("\u2581", " ")).strip()

    def _run_ner(self, text: str) -> dict[str, set[str]]:
        """
        Synchronous NER inference.
        Groups contiguous sub-tokens into spans, filters by allowed
        entity types, and deduplicates into sets.
        """
        if self._pipeline is None:
            raise RuntimeError("NER model not loaded. Call load_model() first.")

        try:
            tokens = self._pipeline(text)
        except Exception:
            logger.exception("NER inference failed")
            tokens = []

        allowed = settings.tags.allowed_entity_types
        min_len = settings.tags.min_tag_length

        # State for grouping contiguous tokens into spans
        cur_label: str | None = None
        cur_start: int | None = None
        cur_end: int | None = None
        raw_spans: dict[str, list[str]] = defaultdict(list)

        def flush() -> None:
            nonlocal cur_label, cur_start, cur_end
            if cur_label and cur_start is not None and cur_end is not None:
                span = re.sub(r"\s+", " ", text[cur_start:cur_end]).strip()
                if span and cur_label in allowed:
                    raw_spans[cur_label].append(span)
            cur_label = cur_start = cur_end = None

        for tok in tokens:
            # ── resolve entity label ──
            label: str | None
            if "entity_group" in tok and tok["entity_group"] is not None:
                label = str(tok["entity_group"]).upper()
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

            # Fallback: no character offsets available
            if start is None or end is None:
                cleaned = self._clean_token(tok.get("word", ""))
                if cleaned and label in allowed:
                    raw_spans[label].append(cleaned)
                flush()
                continue

            # Extend current span if same label and contiguous
            if cur_label == label and cur_end is not None and start <= cur_end + 1:
                cur_end = max(cur_end, end)
            else:
                flush()
                cur_label = label
                cur_start = start
                cur_end = end

        flush()

        # ── deduplicate spans into sets ──
        result: dict[str, set[str]] = {}
        for label, spans in raw_spans.items():
            tag_set = {_normalise(s) for s in spans if len(_normalise(s)) >= min_len}
            if tag_set:
                result[label] = tag_set

        return result


# Module-level singleton
ner_service = NERService()
