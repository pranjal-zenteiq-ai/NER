"""
Pydantic request / response schemas for the NER tag endpoint.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TagRequest(BaseModel):
    """POST body for tag extraction."""

    content: str = Field(
        ...,
        min_length=1,
        description="The post content to extract tags from.",
        examples=[
            "Narendra Modi met Joe Biden in New Delhi. #diplomacy"
        ],
    )


class TagResponse(BaseModel):
    """Response containing extracted tags."""

    tags: list[str] = Field(
        description="Flat, deduplicated list of all extracted tags (NER + user hashtags)."
    )
    tags_by_type: dict[str, list[str]] = Field(
        description=(
            "Tags grouped by entity type (e.g. PER, LOC, ORG) "
            "plus a 'HASHTAG' key for user-supplied hashtags."
        )
    )
    processing_time_ms: float = Field(
        description="End-to-end processing time in milliseconds."
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
