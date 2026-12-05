"""Simple publication-oriented score plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_formulation_scores(
    summary: pd.DataFrame, output_path: str | Path
) -> Path:
    """Plot formulation means with subject-level standard deviations."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        raise ValueError("No scored formulation summaries are available to plot.")
    scores = list(summary["score"].dropna().unique())
    models = list(summary["model_id"].dropna().unique())
    figure, axes = plt.subplots(
        max(1, len(scores)), max(1, len(models)),
        figsize=(5 * max(1, len(models)), 3.5 * max(1, len(scores))),
        squeeze=False,
    )
    for row_index, score in enumerate(scores):
        for column_index, model in enumerate(models):
            axis = axes[row_index][column_index]
            data = summary[(summary["score"] == score) & (summary["model_id"] == model)]
            axis.bar(data["formulation"], data["mean"], yerr=data["std"], capsize=3)
            axis.set_title(f"{model} — {score}")
            axis.tick_params(axis="x", rotation=25)
            axis.set_ylabel("Moyenne (± écart-type entre sujets)")
    figure.tight_layout()
    figure.savefig(target, dpi=160)
    plt.close(figure)
    return target
