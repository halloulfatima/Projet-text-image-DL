"""Command-line entry point for the experiment."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from src.analysis.plots import plot_formulation_scores
from src.analysis.statistics import analyze_results, save_analysis
from src.config import load_config
from src.evaluation.scoring import score_ablations, score_results
from src.generation.ablation import run_ablations
from src.generation.runner import run_configured_stage
from src.logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser and all supported workflow commands."""
    parser = argparse.ArgumentParser(description="Prompt wording image-generation study")
    parser.add_argument("--config", default="configs/experiment.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generation = subparsers.add_parser("generate", help="Run one predeclared generation stage")
    generation.add_argument(
        "--stage", choices=["pilot", "first_batch", "remaining"], required=True
    )
    subparsers.add_parser("ablations", help="Run separate small-sample ablations")
    subparsers.add_parser("score", help="Compute automatic image scores")
    subparsers.add_parser("score-ablations", help="Score the separate ablation experiment")
    subparsers.add_parser("analyze", help="Analyze results and write tables")
    ui = subparsers.add_parser("ui", help="Launch the Gradio interface")
    ui.add_argument("--mock", action="store_true", help="Use non-experimental placeholders")
    ui.add_argument("--share", action="store_true", help="Create a temporary Gradio share link")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute one CLI workflow and return a process status."""
    configure_logging()
    arguments = build_parser().parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = Path(arguments.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config: dict[str, Any] = load_config(config_path)
    if arguments.command == "generate":
        generated = run_configured_stage(config, project_root, arguments.stage)
        logging.info("Generated %d new images.", generated)
    elif arguments.command == "ablations":
        generated = run_ablations(config, project_root)
        logging.info("Generated %d separate ablation images.", generated)
    elif arguments.command == "score":
        count = score_results(config, project_root)
        logging.info("Scored %d images.", count)
        ablation_path = (
            Path(config["generation"]["output_root"]) / config["ablations"]["output_csv"]
        )
        if ablation_path.is_file():
            ablation_count = score_ablations(config, project_root)
            logging.info("Scored %d separate ablation images.", ablation_count)
    elif arguments.command == "score-ablations":
        count = score_ablations(config, project_root)
        logging.info("Scored %d separate ablation images.", count)
    elif arguments.command == "analyze":
        tables = save_analysis(config, project_root)
        results = analyze_results(config, project_root)
        summary = results["summary"]
        if not summary.empty:
            figure = (
                Path(config["generation"]["output_root"])
                / config["generation"]["analysis_directory"]
                / "formulation_scores.png"
            )
            plot_formulation_scores(summary, figure)
        logging.info("Wrote analysis tables: %s", tables)
    elif arguments.command == "ui":
        from src.ui.app import launch_app

        auth = None
        if arguments.share:
            username = os.environ.get("GRADIO_USERNAME")
            password = os.environ.get("GRADIO_PASSWORD")
            if not username or not password:
                raise ValueError(
                    "Set GRADIO_USERNAME and GRADIO_PASSWORD outside the source code "
                    "before using --share."
                )
            auth = (username, password)
        launch_app(config, project_root, arguments.mock, arguments.share, auth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
