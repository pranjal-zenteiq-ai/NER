"""
Configuration loader — reads config.yaml and exposes typed settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "Venkatesh4342/NER-Indian-xlm-roberta"
    device: int = -1


@dataclass(frozen=True, slots=True)
class TagsConfig:
    allowed_entity_types: frozenset[str] = field(
        default_factory=lambda: frozenset({"PER", "LOC", "ORG", "PERSON", "LOCATION", "ORGANIZATION"})
    )
    min_tag_length: int = 2


@dataclass(frozen=True, slots=True)
class Settings:
    model: ModelConfig = field(default_factory=ModelConfig)
    tags: TagsConfig = field(default_factory=TagsConfig)


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from YAML. Falls back to defaults if file is missing."""
    config_path = path or _CONFIG_PATH

    if not config_path.exists():
        return Settings()

    with open(config_path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    model_raw = raw.get("model", {})
    tags_raw = raw.get("tags", {})

    allowed = tags_raw.get("allowed_entity_types", ["PER", "LOC", "ORG", "PERSON", "LOCATION", "ORGANIZATION"])

    return Settings(
        model=ModelConfig(
            name=model_raw.get("name", "Venkatesh4342/NER-Indian-xlm-roberta"),
            device=int(model_raw.get("device", -1)),
        ),
        tags=TagsConfig(
            allowed_entity_types=frozenset(str(t).upper() for t in allowed),
            min_tag_length=int(tags_raw.get("min_tag_length", 2)),
        ),
    )


# Module-level singleton — import `settings` wherever needed
settings: Settings = load_settings()
