"""Resumable, protocol-driven batch generation."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.engine import DiffusionEngine
from src.generation.prompts import load_prompts, select_subjects
from src.utils.csv_store import append_row, read_rows, upsert_row
from src.utils.paths import images_path, results_path
from src.utils.versioning import code_version

LOGGER = logging.getLogger(__name__)
RESULT_FIELDS = [
    "subject_id", "category", "formulation", "model_id", "model_repository",
    "prompt", "reference_description", "seed", "width", "height", "steps",
    "guidance_scale", "scheduler", "negative_prompt", "image_path",
    "clip_score", "clip_iqa", "pick_score", "image_reward", "generated_at",
    "code_version", "mock",
]


def run_generation(
    config: dict[str, Any],
    project_root: str | Path,
    subject_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    engine: DiffusionEngine | None = None,
) -> int:
    """Generate missing model/prompt/seed combinations and append each CSV row."""
    root = Path(project_root)
    catalog_path = root / config["prompts"]["csv_path"]
    rows = select_subjects(load_prompts(catalog_path, config), subject_ids)
    models = [
        model for model in config["models"]
        if model_ids is None or model["id"] in set(model_ids)
    ]
    if model_ids and {model["id"] for model in models} != set(model_ids):
        raise ValueError(f"Unknown model IDs: {sorted(set(model_ids) - {m['id'] for m in models})}")
    image_root = images_path(config)
    csv_path = results_path(config)
    existing = read_rows(csv_path)
    existing_keys = {
        (row["subject_id"], row["formulation"], row["model_id"], row["seed"])
        for row in existing
    }
    data_root = image_root.parent.resolve()
    completed = set()
    for row in existing:
        image_file = (data_root / row.get("image_path", "")).resolve()
        if (
            row.get("mock", "").lower() != "true"
            and image_file.is_file()
            and data_root in image_file.parents
        ):
            completed.add(
                (row["subject_id"], row["formulation"], row["model_id"], row["seed"])
            )
    active_engine = engine or DiffusionEngine()
    version = code_version(config, root)
    generated = 0
    try:
        for model_config in models:
            active_engine.load(model_config)
            for row in rows:
                for seed in config["project"]["random_seeds"]:
                    key = (row["subject_id"], row["formulation"], model_config["id"], str(seed))
                    if config["generation"]["resume"] and key in completed:
                        LOGGER.info("Skipping completed combination %s", key)
                        continue
                    relative_path = Path(
                        model_config["id"], row["subject_id"], row["formulation"],
                        f"seed-{seed}.png",
                    )
                    image_file = image_root / relative_path
                    image_file.parent.mkdir(parents=True, exist_ok=True)
                    image = active_engine.generate(
                        prompt=row["prompt"],
                        negative_prompt="",
                        seed=int(seed),
                        width=int(model_config["width"]),
                        height=int(model_config["height"]),
                        steps=int(model_config["steps"]),
                        guidance_scale=float(model_config["guidance_scale"]),
                        prompt_label=f"{row['subject_id']}/{row['formulation']}",
                    )
                    image.save(image_file, format="PNG")
                    record = {
                        "subject_id": row["subject_id"],
                        "category": row["category"],
                        "formulation": row["formulation"],
                        "model_id": model_config["id"],
                        "model_repository": model_config["repository"],
                        "prompt": row["prompt"],
                        "reference_description": row["reference_description"],
                        "seed": seed,
                        "width": model_config["width"],
                        "height": model_config["height"],
                        "steps": model_config["steps"],
                        "guidance_scale": model_config["guidance_scale"],
                        "scheduler": model_config["scheduler"],
                        "negative_prompt": "",
                        "image_path": (
                            Path(config["generation"]["images_directory"]) / relative_path
                        ).as_posix(),
                        "clip_score": "",
                        "clip_iqa": "",
                        "pick_score": "",
                        "image_reward": "",
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                        "code_version": version,
                        "mock": False,
                    }
                    if key in existing_keys:
                        upsert_row(
                            csv_path,
                            record,
                            RESULT_FIELDS,
                            ["subject_id", "formulation", "model_id", "seed"],
                        )
                    else:
                        append_row(csv_path, record, RESULT_FIELDS)
                    completed.add(key)
                    existing_keys.add(key)
                    generated += 1
                    LOGGER.info("Generated %s", image_file)
    finally:
        active_engine.release()
    return generated


def run_configured_stage(
    config: dict[str, Any], project_root: str | Path, stage: str
) -> int:
    """Run one predeclared stage: pilot, first batch, or remaining subjects."""
    stages = config["generation"]["stages"]
    stage_keys = {
        "pilot": "pilot_subject_ids",
        "first_batch": "first_batch_subject_ids",
        "remaining": "remaining_subject_ids",
    }
    if stage not in stage_keys:
        raise ValueError(f"Unsupported stage {stage!r}; choose one of {sorted(stage_keys)}.")
    return run_generation(config, project_root, stages[stage_keys[stage]])
