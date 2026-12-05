"""Prompt catalog loading and protocol validation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = {
    "subject_id",
    "category",
    "reference_description",
    "formulation",
    "prompt",
}


def load_prompts(path: str | Path, config: dict[str, Any]) -> list[dict[str, str]]:
    """Load prompt rows and verify the 20-subject, five-formulation design."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Prompt catalog not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"Prompt CSV must contain columns: {sorted(REQUIRED_COLUMNS)}")
        rows = list(reader)
    if any(not row["prompt"].strip() or not row["reference_description"].strip() for row in rows):
        raise ValueError("Every prompt and reference description must be non-empty.")
    expected = list(config["prompts"]["expected_formulations"])
    subject_ids = sorted({row["subject_id"] for row in rows})
    if len(subject_ids) != int(config["prompts"]["expected_subjects"]):
        raise ValueError(f"Expected 20 subjects; found {len(subject_ids)}.")
    for subject_id in subject_ids:
        subject_rows = [row for row in rows if row["subject_id"] == subject_id]
        formulations = [row["formulation"] for row in subject_rows]
        if len(subject_rows) != len(expected) or sorted(formulations) != sorted(expected):
            raise ValueError(f"{subject_id} must have exactly one row for each formulation.")
        if len({row["reference_description"] for row in subject_rows}) != 1:
            raise ValueError(f"{subject_id} must have one shared reference description.")
    return rows


def select_subjects(
    rows: list[dict[str, str]], subject_ids: list[str] | None = None
) -> list[dict[str, str]]:
    """Filter prompt rows while preserving catalog order."""
    if subject_ids is None:
        return rows
    requested = set(subject_ids)
    known = {row["subject_id"] for row in rows}
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown subject IDs: {sorted(unknown)}")
    return [row for row in rows if row["subject_id"] in requested]
