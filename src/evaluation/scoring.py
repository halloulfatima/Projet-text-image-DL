"""Reference-based CLIPScore and optional CLIP-IQA scoring."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from src.utils.paths import data_root, results_path

LOGGER = logging.getLogger(__name__)


def score_results(config: dict[str, Any], project_root: str | Path) -> int:
    """Score non-mock experiment images and update their existing CSV rows."""
    csv_path = results_path(config)
    if not csv_path.is_file():
        raise FileNotFoundError(f"No generated-image results found: {csv_path}")
    frame = pd.read_csv(csv_path, keep_default_na=False)
    if "mock" not in frame or "image_path" not in frame:
        raise ValueError(f"Unexpected image-results schema in {csv_path}")
    eligible = frame.index[
        (frame["mock"].astype(str).str.lower() != "true")
        & frame["image_path"].astype(str).ne("")
    ].tolist()
    if not eligible:
        raise ValueError("No real generated images are available for scoring.")
    clip_scores: dict[int, float] = {}
    iqa_scores: dict[int, float] = {}
    if config["evaluation"]["calculate_clip_score"]:
        clip_scores = _calculate_clip_scores(frame.loc[eligible], config, project_root)
    if config["evaluation"]["calculate_clip_iqa"]:
        iqa_scores = _calculate_clip_iqa(frame.loc[eligible], config, project_root)
    for index, value in clip_scores.items():
        frame.loc[index, "clip_score"] = value
    for index, value in iqa_scores.items():
        frame.loc[index, "clip_iqa"] = value
    frame.to_csv(csv_path, index=False)
    LOGGER.info("Updated automatic scores for %d images in %s", len(eligible), csv_path)
    return len(eligible)


def score_ablations(config: dict[str, Any], project_root: str | Path) -> int:
    """Score the separate ablation CSV without merging it into primary results."""
    csv_path = data_root(config) / config["ablations"]["output_csv"]
    if not csv_path.is_file():
        raise FileNotFoundError(f"No ablation results found: {csv_path}")
    frame = pd.read_csv(csv_path, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"Ablation results contain no rows: {csv_path}")
    indices = frame.index[frame["image_path"].astype(str).ne("")].tolist()
    clip_scores: dict[int, float] = {}
    iqa_scores: dict[int, float] = {}
    if config["evaluation"]["calculate_clip_score"]:
        clip_scores = _calculate_clip_scores(frame.loc[indices], config, project_root)
    if config["evaluation"]["calculate_clip_iqa"]:
        iqa_scores = _calculate_clip_iqa(frame.loc[indices], config, project_root)
    for index, value in clip_scores.items():
        frame.loc[index, "clip_score"] = value
    for index, value in iqa_scores.items():
        frame.loc[index, "clip_iqa"] = value
    frame.to_csv(csv_path, index=False)
    LOGGER.info("Updated ablation scores for %d images in %s", len(indices), csv_path)
    return len(indices)


def _calculate_clip_scores(
    rows: pd.DataFrame, config: dict[str, Any], project_root: str | Path
) -> dict[int, float]:
    """Compute cosine similarity between each image and its shared reference text."""
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as error:
        raise RuntimeError("CLIPScore requires torch and transformers.") from error
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = config["evaluation"]["clip_model"]
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    root = data_root(config)
    output: dict[int, float] = {}
    with torch.inference_mode():
        for index, row in rows.iterrows():
            image_path = _image_file(root, row["image_path"])
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            inputs = processor(
                text=[str(row["reference_description"])],
                images=[image],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
            image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
            text_features = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            cosine_similarity = (image_features * text_features).sum()
            output[index] = float(torch.clamp(cosine_similarity * 100.0, min=0.0).item())
    del model, processor, inputs, image_features, text_features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output


def _calculate_clip_iqa(
    rows: pd.DataFrame, config: dict[str, Any], project_root: str | Path
) -> dict[int, float]:
    """Compute no-reference CLIP-IQA scores using the configured PyIQA metric."""
    try:
        import torch
        import pyiqa
    except ImportError as error:
        raise RuntimeError("CLIP-IQA requires torch and pyiqa.") from error
    import numpy as np

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = pyiqa.create_metric(config["evaluation"]["clip_iqa_metric"], device=device)
    root = data_root(config)
    output: dict[int, float] = {}
    with torch.inference_mode():
        for index, row in rows.iterrows():
            image_path = _image_file(root, row["image_path"])
            with Image.open(image_path) as source:
                pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
            output[index] = float(metric(image_tensor).item())
    del metric, image_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output


def _image_file(root: Path, relative_path: str) -> Path:
    """Resolve and validate an image path constrained to the data root."""
    root_resolved = root.resolve()
    image_path = (root / relative_path).resolve()
    if root_resolved not in image_path.parents:
        raise ValueError(f"Image path escapes the configured data directory: {relative_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Generated image is missing: {image_path}")
    return image_path
