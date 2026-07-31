"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    config_dir = Path(config_dir or "configs")
    return {
        "default": load_yaml(config_dir / "default.yaml"),
        "models": load_yaml(config_dir / "models.yaml"),
        "generation": load_yaml(config_dir / "generation.yaml"),
    }
