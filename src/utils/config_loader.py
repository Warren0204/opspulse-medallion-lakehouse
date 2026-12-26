"""Configuration loader and validator for OpsPulse pipeline metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "sources_config.json"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate config/sources_config.json."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = json.load(handle)

    required_sections = {"project", "hubs", "apis", "mock_api", "sources", "quality"}
    missing = required_sections - set(config.keys())
    if missing:
        raise ValueError(f"Missing required config sections: {sorted(missing)}")

    return config


def get_source_config(
    source_name: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve metadata for a single configured source."""
    cfg = config if config is not None else load_config()
    sources = cfg["sources"]
    if source_name not in sources:
        available = ", ".join(sorted(sources.keys()))
        raise KeyError(f"Unknown source '{source_name}'. Available sources: {available}")
    return sources[source_name]


def get_enabled_sources(config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Return only enabled source configurations."""
    cfg = config if config is not None else load_config()
    return {
        name: details
        for name, details in cfg["sources"].items()
        if details.get("enabled", True)
    }
