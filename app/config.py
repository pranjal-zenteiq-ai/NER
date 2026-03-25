"""
Configuration loader — reads config.yaml and exposes typed settings.
"""

from __future__ import annotations

import re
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
        default_factory=lambda: frozenset({"PER", "LOC", "ORG"})
    )
    min_tag_length: int = 2
    hashtag_pattern: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"#([A-Za-z0-9_\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F"
            r"\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F"
            r"\u0C80-\u0CFF\u0D00-\u0D7F]+)"
        )
    )


@dataclass(frozen=True, slots=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: tuple[str, ...] = ("*",)


@dataclass(frozen=True, slots=True)
class Settings:
    model: ModelConfig = field(default_factory=ModelConfig)
    tags: TagsConfig = field(default_factory=TagsConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def _parse_tags_config(raw: dict[str, Any]) -> TagsConfig:
    allowed = raw.get("allowed_entity_types", ["PER", "LOC", "ORG"])
    pattern_str = raw.get(
        "hashtag_pattern",
        r"#([A-Za-z0-9_\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F"
        r"\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F"
        r"\u0C80-\u0CFF\u0D00-\u0D7F]+)",
    )
    return TagsConfig(
        allowed_entity_types=frozenset(str(t).upper() for t in allowed),
        min_tag_length=int(raw.get("min_tag_length", 2)),
        hashtag_pattern=re.compile(pattern_str),
    )


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from YAML. Falls back to defaults if file is missing."""
    config_path = path or _CONFIG_PATH

    if not config_path.exists():
        return Settings()

    with open(config_path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    model_raw = raw.get("model", {})
    tags_raw = raw.get("tags", {})
    server_raw = raw.get("server", {})

    return Settings(
        model=ModelConfig(
            name=model_raw.get("name", "Venkatesh4342/NER-Indian-xlm-roberta"),
            device=int(model_raw.get("device", -1)),
        ),
        tags=_parse_tags_config(tags_raw),
        server=ServerConfig(
            host=server_raw.get("host", "0.0.0.0"),
            port=int(server_raw.get("port", 8000)),
            cors_origins=tuple(server_raw.get("cors_origins", ["*"])),
        ),
    )


# Module-level singleton — import `settings` wherever needed
settings: Settings = load_settings()
