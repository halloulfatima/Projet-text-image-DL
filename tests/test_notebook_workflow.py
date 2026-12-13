"""Colab notebook safety and workflow checks."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "colab_workflow.ipynb"


def _code_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def test_clone_cell_pulls_existing_repo_and_runs_tests_after_install() -> None:
    cells = _code_cells()
    clone_cell = next(source for source in cells if "git" in source and "repository_url" in source)
    assert '"pull", "--ff-only"' in clone_cell
    assert "FileExistsError" not in clone_cell
    install_index = next(i for i, source in enumerate(cells) if "%pip install -r requirements.txt" in source)
    assert "!python -m pytest -q" in cells[install_index + 1]


def test_gpu_benchmarks_are_outside_experimental_results() -> None:
    benchmark = next(source for source in _code_cells() if "benchmark_prompt" in source)
    assert "for model_config in config[\"models\"]" in benchmark
    assert "engine.generate(" in benchmark
    assert "inference_seconds" in benchmark
    assert "max_memory_allocated" in benchmark
    assert "max_memory_reserved" in benchmark
    assert '"diagnostics" / "benchmark"' in benchmark
    assert "results_csv" not in benchmark


def test_full_stages_are_gated_and_pilot_is_verified() -> None:
    cells = _code_cells()
    assert any("RUN_FULL = False" in source for source in cells)
    pilot_check = next(source for source in cells if "expected_pilot_keys" in source)
    assert "len(pilot_frame) != 60" in pilot_check
    assert "len(actual_pilot_keys) != 60" in pilot_check
    assert "Path.is_file" in pilot_check
    assert "display(NotebookImage" in pilot_check
    assert "estimated_full_hours" in pilot_check
    first_batch = next(source for source in cells if '"first_batch"' in source)
    final_batch = next(source for source in cells if '"remaining"' in source)
    ablations = next(source for source in cells if "run_ablations" in source)
    for source in (first_batch, final_batch, ablations):
        assert "if RUN_FULL and PILOT_VERIFIED:" in source


def test_analysis_command_is_opt_in_after_human_collection() -> None:
    analysis = _code_cells()[-1]
    assert "ANALYZE_NOW = False" in analysis
    assert "if ANALYZE_NOW:" in analysis
    assert '["python", "-m", "src.cli", "analyze"]' in analysis
