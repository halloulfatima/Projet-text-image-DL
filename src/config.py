"""Configuration loading and environment-variable expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_environment(value: Any) -> Any:
    """Expand ${NAME} and ${NAME:-default} recursively in configuration values."""
    if isinstance(value, str):
        return ENV_PATTERN.sub(
            lambda match: os.environ.get(match.group(1), match.group(2) or ""),
            value,
        )
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, expanding environment variables in its values."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    config = _expand_environment(loaded)
    generation = config.get("generation", {})
    if "output_root" in generation:
        output_root = Path(str(generation["output_root"])).expanduser()
        if not output_root.is_absolute():
            generation["output_root"] = str(
                (config_path.parent.parent / output_root).resolve()
            )
    return config
