"""Separate small-sample prompt-control ablations, isolated from primary results."""

from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.engine import DiffusionEngine
from src.generation.prompts import load_prompts
from src.utils.csv_store import append_row, upsert_row
from src.utils.paths import data_root
from src.utils.versioning import code_version

LOGGER = logging.getLogger(__name__)
ABLATION_FIELDS = [
    "ablation_id", "subject_id", "category", "model_id", "formulation",
    "condition", "prompt", "reference_description", "negative_prompt",
    "seed", "width", "height",
    "steps", "guidance_scale", "scheduler", "image_path", "generated_at",
    "code_version", "clip_score", "clip_iqa",
]


def run_ablations(
    config: dict[str, Any], project_root: str | Path
) -> int:
    """Run negative-prompt, CFG, and word-order comparisons in a separate CSV."""
    root = Path(project_root)
    prompt_rows = load_prompts(root / config["prompts"]["csv_path"], config)
    sample_ids = set(config["ablations"]["sample_subject_ids"])
    sample = [row for row in prompt_rows if row["subject_id"] in sample_ids]
    if {row["subject_id"] for row in sample} != sample_ids:
        raise ValueError(f"Ablation subjects are not all in the prompt catalog: {sample_ids}")
    output_path = data_root(config) / config["ablations"]["output_csv"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = _read_csv(output_path)
    existing_keys = {
        (
            row["ablation_id"], row["subject_id"], row["model_id"],
            row["condition"], row["seed"],
        )
        for row in existing_rows
    }
    completed = {
        row["image_path"] for row in existing_rows if _image_exists(data_root(config), row["image_path"])
    }
    image_root = data_root(config)
    code = code_version(config, root)
    engine = DiffusionEngine()
    generated = 0
    try:
        for model_config in config["models"]:
            engine.load(model_config)
            grouped_prompts: dict[str, list[dict[str, str]]] = {}
            for row in sample:
                grouped_prompts.setdefault(row["subject_id"], []).append(row)
            for subject_id, subject_rows in grouped_prompts.items():
                prompt_row = subject_rows[0]
                subject_prompts = {row["formulation"]: row for row in subject_rows}
                variants = _conditions(subject_prompts, model_config, config)
                for ablation_id, condition, formulation, prompt, negative, guidance in variants:
                    for seed in config["ablations"]["random_seeds"]:
                        relative_image = (
                            Path(config["ablations"]["image_directory"])
                            / ablation_id / model_config["id"] / prompt_row["subject_id"]
                            / condition.replace(" ", "_") / f"seed-{seed}.png"
                        )
                        image_path = image_root / relative_image
                        relative_key = relative_image.as_posix()
                        if relative_key in completed:
                            continue
                        image_path.parent.mkdir(parents=True, exist_ok=True)
                        image = engine.generate(
                            prompt=prompt,
                            negative_prompt=negative,
                            seed=int(seed),
                            width=int(model_config["width"]),
                            height=int(model_config["height"]),
                            steps=int(model_config["steps"]),
                            guidance_scale=float(guidance),
                            prompt_label=f"{subject_id}/{ablation_id}/{condition}",
                        )
                        image.save(image_path, format="PNG")
                        record = {
                            "ablation_id": ablation_id,
                            "subject_id": prompt_row["subject_id"],
                            "category": prompt_row["category"],
                            "model_id": model_config["id"],
                            "formulation": formulation,
                            "condition": condition,
                            "prompt": prompt,
                            "reference_description": prompt_row["reference_description"],
                            "negative_prompt": negative,
                            "seed": seed,
                            "width": model_config["width"],
                            "height": model_config["height"],
                            "steps": model_config["steps"],
                            "guidance_scale": guidance,
                            "scheduler": model_config["scheduler"],
                            "image_path": relative_key,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                            "code_version": code,
                            "clip_score": "",
                            "clip_iqa": "",
                        }
                        key = (
                            ablation_id, subject_id, model_config["id"], condition, str(seed)
                        )
                        if key in existing_keys:
                            upsert_row(
                                output_path,
                                record,
                                ABLATION_FIELDS,
                                [
                                    "ablation_id", "subject_id", "model_id",
                                    "condition", "seed",
                                ],
                            )
                        else:
                            append_row(output_path, record, ABLATION_FIELDS)
                        existing_keys.add(key)
                        completed.add(relative_key)
                        generated += 1
                        LOGGER.info("Generated ablation image %s", image_path)
    finally:
        engine.release()
    return generated


def _conditions(
    by_formulation: dict[str, dict[str, str]],
    model: dict[str, Any],
    config: dict[str, Any],
) -> list[tuple[str, str, str, str, str, float]]:
    """Produce the predeclared conditions for one subject and model."""
    attributes = by_formulation["attributes"]
    conditions = []
    for mode in config["ablations"]["negative_prompt"]["comparison"]:
        negative = (
            config["ablations"]["negative_prompt"]["text"] if mode == "with" else ""
        )
        conditions.append(
            ("negative_prompt", mode, "attributes", attributes["prompt"], negative,
             float(model["guidance_scale"]))
        )
    for value in config["ablations"]["guidance_scale"][model["id"]]:
        conditions.append(
            ("guidance_scale", f"cfg_{value:g}", "attributes",
             attributes["prompt"], "", float(value))
        )
    for formulation in config["ablations"]["word_order_formulations"]:
        prompt = by_formulation[formulation]["prompt"]
        conditions.append(
            ("word_order", formulation, formulation, prompt, "",
             float(model["guidance_scale"]))
        )
    return conditions


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read an existing ablation CSV without treating a missing file as an error."""
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _image_exists(root: Path, relative_path: str) -> bool:
    """Check that the path is within the data root and points to a file."""
    resolved_root = root.resolve()
    image_path = (root / relative_path).resolve()
    return resolved_root in image_path.parents and image_path.is_file()
