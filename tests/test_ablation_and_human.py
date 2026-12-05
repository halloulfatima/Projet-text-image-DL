"""Ablation design and human-rating persistence tests."""

import csv
from pathlib import Path

import pytest

from src.config import load_config
from src.evaluation.human import save_rating
from src.generation.ablation import _conditions

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ablation_conditions_are_separate_and_predeclared() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "experiment.yaml")
    with (PROJECT_ROOT / "data" / "prompts.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    subject = {row["formulation"]: row for row in rows if row["subject_id"] == "OBJ01"}
    conditions = _conditions(subject, config["models"][0], config)
    assert len(conditions) == 7
    assert {row[0] for row in conditions} == {
        "negative_prompt", "guidance_scale", "word_order"
    }


def test_human_rating_is_saved_and_duplicate_is_rejected(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "experiment.yaml")
    config["generation"]["output_root"] = str(tmp_path)
    sample_path = tmp_path / config["generation"]["human_sample_csv"]
    sample_path.parent.mkdir(parents=True)
    sample_path.write_text("blind_id\nblind-a\n", encoding="utf-8")

    save_rating(config, "blind-a", "rater-1", "detail_adherence", 4, "Visible")
    ratings_path = tmp_path / config["generation"]["human_ratings_csv"]
    with ratings_path.open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 1
    with pytest.raises(ValueError, match="already rated"):
        save_rating(config, "blind-a", "rater-1", "detail_adherence", 4)
