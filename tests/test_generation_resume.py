"""Generation resume and output-row tests with a deterministic fake pipeline."""

from pathlib import Path

from PIL import Image

from src.config import load_config
from src.generation.runner import run_generation
from src.utils.csv_store import read_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    """Minimal image engine for GPU-free generation tests."""

    def __init__(self) -> None:
        self.loaded = []
        self.generated = []
        self.released = False

    def load(self, model_config) -> None:
        self.loaded.append(model_config["id"])

    def generate(self, **parameters):
        self.generated.append(parameters)
        return Image.new("RGB", (parameters["width"], parameters["height"]), "white")

    def release(self) -> None:
        self.released = True


def test_runner_skips_existing_image_combinations(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "experiment.yaml")
    config["generation"]["output_root"] = str(tmp_path / "drive")
    config["project"]["random_seeds"] = [42, 123]
    fake = FakeEngine()

    first_count = run_generation(
        config, PROJECT_ROOT, ["OBJ01"], ["sdxl"], engine=fake
    )
    assert first_count == 10
    assert fake.released
    rows = read_rows(tmp_path / "drive" / "results" / "images.csv")
    assert len(rows) == 10
    assert all(row["mock"] == "False" for row in rows)
    assert all((tmp_path / "drive" / row["image_path"]).is_file() for row in rows)

    second_fake = FakeEngine()
    second_count = run_generation(
        config, PROJECT_ROOT, ["OBJ01"], ["sdxl"], engine=second_fake
    )
    assert second_count == 0
    assert second_fake.released
