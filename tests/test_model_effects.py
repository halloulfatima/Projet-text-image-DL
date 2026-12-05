"""Model-by-formulation contrast tests."""

import csv
from pathlib import Path

from src.analysis.statistics import analyze_results
from src.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_model_effect_table_compares_paired_prompt_contrasts(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "experiment.yaml")
    config["generation"]["output_root"] = str(tmp_path)
    results_file = tmp_path / config["generation"]["results_csv"]
    results_file.parent.mkdir(parents=True)
    fields = ["subject_id", "formulation", "model_id", "clip_score", "mock"]
    with results_file.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for subject in ("S1", "S2", "S3", "S4"):
            for model_id, effect in (("sdxl", 1.0), ("sd15", 3.0)):
                for formulation, base_value in (
                    ("base", 10.0),
                    ("attributes", 0.0),
                    ("context", 0.0),
                    ("style", 0.0),
                    ("keywords", 0.0),
                ):
                    value = 10.0 + effect if formulation == "attributes" else base_value
                    writer.writerow(
                        {
                            "subject_id": subject,
                            "formulation": formulation,
                            "model_id": model_id,
                            "clip_score": value,
                            "mock": "False",
                        }
                    )

    tables = analyze_results(config, PROJECT_ROOT)
    effects = tables["model_effects"]
    attributes = effects[effects["formulation"] == "attributes"].iloc[0]
    assert attributes["n_subjects"] == 4
    assert attributes["mean_effect_difference"] == -2.0
    assert len(effects) == 4
