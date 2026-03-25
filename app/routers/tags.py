"""
/api/v1/tags endpoint — accepts post content, returns extracted tags.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas import TagRequest, TagResponse
from app.services.ner import ner_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["tags"])


@router.post(
    "/tags",
    response_model=TagResponse,
    status_code=status.HTTP_200_OK,
    summary="Extract NER tags from post content",
    description=(
        "Accepts post content (with optional #hashtags), runs NER inference, "
        "filters to relevant entity types, deduplicates, and returns clean tags."
    ),
)
async def extract_tags(body: TagRequest) -> TagResponse:
    if not ner_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="NER model is not loaded yet. Please try again shortly.",
        )

    try:
        result = await ner_service.extract_tags(body.content)
    except Exception:
        logger.exception("Tag extraction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Tag extraction failed. See server logs for details.",
        )

    return TagResponse(
        tags=result["tags"],
        tags_by_type=result["tags_by_type"],
        processing_time_ms=result["processing_time_ms"],
    )
