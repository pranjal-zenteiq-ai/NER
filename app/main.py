"""
FastAPI application entry-point.

Start with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers.tags import router as tags_router
from app.schemas import HealthResponse
from app.services.ner import ner_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):  # noqa: ARG001
    """Load the NER model once at startup; clean up on shutdown."""
    logger.info("Starting up — loading NER model …")
    ner_service.load_model()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="NER Tag Extraction API",
    description=(
        "Extracts Named-Entity-Recognition tags from post content. "
        "Filters to relevant entity types, deduplicates, "
        "and merges user-supplied #hashtags."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.server.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(tags_router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=ner_service.is_loaded,
    )
