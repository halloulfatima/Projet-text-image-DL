"""Configuration and prompt-catalog protocol tests."""

from pathlib import Path

from src.config import load_config
from src.generation.prompts import load_prompts

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_prompt_catalog_has_expected_balanced_design() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "experiment.yaml")
    rows = load_prompts(PROJECT_ROOT / "data" / "prompts.csv", config)
    assert len(rows) == 100
    assert len({row["subject_id"] for row in rows}) == 20
    assert {row["category"] for row in rows} == {
        "object", "attributes", "counting", "spatial_relations", "scene"
    }


def test_config_expands_environment_variable(tmp_path, monkeypatch) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("path: ${STUDY_OUTPUT:-fallback}\n", encoding="utf-8")
    monkeypatch.setenv("STUDY_OUTPUT", "external-drive")
    assert load_config(config_file)["path"] == "external-drive"
