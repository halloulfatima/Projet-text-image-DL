"""Single-image generation from the interactive interface."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.engine import DiffusionEngine
from src.generation.runner import RESULT_FIELDS
from src.utils.csv_store import append_row
from src.utils.paths import data_root
from src.utils.versioning import code_version


def generate_custom_image(
    config: dict[str, Any],
    project_root: str | Path,
    model_id: str,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    guidance_scale: float,
) -> Path:
    """Generate an interactive image and record it as a non-protocol row."""
    if not prompt.strip():
        raise ValueError("Le prompt ne peut pas être vide.")
    model_configs = {model["id"]: model for model in config["models"]}
    if model_id not in model_configs:
        raise ValueError(f"Modèle inconnu : {model_id}")
    model_config = dict(model_configs[model_id])
    model_config["steps"] = int(steps)
    model_config["guidance_scale"] = float(guidance_scale)
    engine = DiffusionEngine()
    try:
        engine.load(model_config)
        image = engine.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=int(seed),
            width=int(model_config["width"]),
            height=int(model_config["height"]),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
        )
        relative_path = Path("custom", model_id, f"{uuid.uuid4().hex}.png")
        image_path = data_root(config) / config["generation"]["images_directory"] / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path, format="PNG")
    finally:
        engine.release()
    row = {
        "subject_id": "custom",
        "category": "custom",
        "formulation": "custom",
        "model_id": model_id,
        "model_repository": model_config["repository"],
        "prompt": prompt,
        "reference_description": prompt,
        "seed": int(seed),
        "width": model_config["width"],
        "height": model_config["height"],
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "scheduler": model_config["scheduler"],
        "negative_prompt": negative_prompt,
        "image_path": (
            Path(config["generation"]["images_directory"]) / relative_path
        ).as_posix(),
        "clip_score": "",
        "clip_iqa": "",
        "pick_score": "",
        "image_reward": "",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "code_version": code_version(config, project_root),
        "mock": False,
    }
    from src.utils.paths import results_path

    append_row(results_path(config), row, RESULT_FIELDS)
    return image_path
