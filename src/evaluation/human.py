"""Stratified image sampling and immediate blind-rating persistence."""

from __future__ import annotations

import csv
import logging
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.prompts import load_prompts
from src.utils.csv_store import append_row, read_rows
from src.utils.paths import data_root, human_ratings_path, results_path

LOGGER = logging.getLogger(__name__)
SAMPLE_FIELDS = [
    "blind_id", "subject_id", "category", "formulation", "model_id", "seed",
    "reference_description", "details_to_check", "image_path",
]
RATING_FIELDS = [
    "blind_id", "evaluator_id", "task", "rating", "comment", "rated_at",
]


def make_blind_sample(
    config: dict[str, Any], project_root: str | Path
) -> list[dict[str, str]]:
    """Create or reuse a stratified sample balanced across categories, models, and prompts."""
    results_file = results_path(config)
    if not results_file.is_file():
        raise FileNotFoundError(f"No image-results CSV found: {results_file}")
    with results_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"mock", "image_path"}.issubset(reader.fieldnames):
            raise ValueError("Image-results CSV is missing required columns.")
        results = [
            row for row in reader
            if row["mock"].lower() != "true" and row["image_path"].strip()
        ]
    root = data_root(config).resolve()
    available = [
        row for row in results
        if _valid_image(root, row["image_path"])
        and row.get("subject_id", "") != "custom"
    ]
    if not available:
        raise ValueError("No real protocol images are available for human evaluation.")
    prompt_rows = load_prompts(Path(project_root) / config["prompts"]["csv_path"], config)
    detail_prompts = {
        row["subject_id"]: row["prompt"]
        for row in prompt_rows
        if row["formulation"] == "keywords"
    }
    sample_path = root / config["generation"]["human_sample_csv"]
    if sample_path.is_file():
        existing = read_rows(sample_path)
        if existing:
            return existing
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in available:
        key = (row["category"], row["model_id"], row["formulation"])
        groups.setdefault(key, []).append(row)
    randomizer = secrets.SystemRandom()
    for group in groups.values():
        randomizer.shuffle(group)
    chosen: list[dict[str, str]] = []
    while len(chosen) < min(int(config["evaluation"]["human_sample_size"]), len(available)):
        progressed = False
        group_order = list(groups.values())
        randomizer.shuffle(group_order)
        for group in group_order:
            if group and len(chosen) < int(config["evaluation"]["human_sample_size"]):
                chosen.append(group.pop())
                progressed = True
        if not progressed:
            break
    randomizer.shuffle(chosen)
    sample = [
        {
            "blind_id": secrets.token_hex(8),
            "subject_id": row["subject_id"],
            "category": row["category"],
            "formulation": row["formulation"],
            "model_id": row["model_id"],
            "seed": row["seed"],
            "reference_description": row["reference_description"],
            "details_to_check": detail_prompts[row["subject_id"]],
            "image_path": row["image_path"],
        }
        for row in chosen
    ]
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(sample)
    LOGGER.info("Created a blind human-evaluation sample of %d images.", len(sample))
    return sample


def save_rating(
    config: dict[str, Any],
    blind_id: str,
    evaluator_id: str,
    task: str,
    rating: int,
    comment: str = "",
) -> None:
    """Persist one quality or relevance rating immediately."""
    if task not in {"quality", "relevance", "detail_adherence"}:
        raise ValueError("Task must be quality, relevance, or detail_adherence.")
    minimum = int(config["evaluation"]["rating_min"])
    maximum = int(config["evaluation"]["rating_max"])
    if not minimum <= int(rating) <= maximum:
        raise ValueError(f"Rating must be between {minimum} and {maximum}.")
    if not evaluator_id.strip():
        raise ValueError("Evaluator ID must not be empty.")
    sample_path = data_root(config) / config["generation"]["human_sample_csv"]
    sample = read_rows(sample_path)
    if not any(row["blind_id"] == blind_id for row in sample):
        raise ValueError("Blind image ID does not belong to the current evaluation sample.")
    ratings_path = human_ratings_path(config)
    if any(
        row["blind_id"] == blind_id
        and row["evaluator_id"] == evaluator_id.strip()
        and row["task"] == task
        for row in read_rows(ratings_path)
    ):
        raise ValueError("This evaluator has already rated this image for this task.")
    append_row(
        ratings_path,
        {
            "blind_id": blind_id,
            "evaluator_id": evaluator_id.strip(),
            "task": task,
            "rating": int(rating),
            "comment": comment.strip(),
            "rated_at": datetime.now(timezone.utc).isoformat(),
        },
        RATING_FIELDS,
    )


def _valid_image(root: Path, relative_path: str) -> bool:
    """Return whether a sample image exists inside the configured data root."""
    candidate = (root / relative_path).resolve()
    return root in candidate.parents and candidate.is_file()
