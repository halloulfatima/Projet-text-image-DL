"""Paths derived from the configured experiment data root."""

from pathlib import Path
from typing import Any


def data_root(config: dict[str, Any]) -> Path:
    """Return the configured data directory, creating no files."""
    return Path(config["generation"]["output_root"]).expanduser()


def results_path(config: dict[str, Any]) -> Path:
    """Return the image-results CSV path under the data root."""
    return data_root(config) / config["generation"]["results_csv"]


def images_path(config: dict[str, Any]) -> Path:
    """Return the generated image directory under the data root."""
    return data_root(config) / config["generation"]["images_directory"]


def human_ratings_path(config: dict[str, Any]) -> Path:
    """Return the human-ratings CSV path under the data root."""
    return data_root(config) / config["generation"]["human_ratings_csv"]
