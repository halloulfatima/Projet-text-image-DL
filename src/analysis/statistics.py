"""Repeated-measures tests, human agreement, and score correlations."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.paths import data_root, human_ratings_path, results_path

SCORE_COLUMNS = ["clip_score", "clip_iqa", "pick_score", "image_reward"]


def analyze_results(
    config: dict[str, Any], project_root: str | Path
) -> dict[str, pd.DataFrame]:
    """Aggregate seeds by subject, then run Friedman and Holm-corrected Wilcoxon tests."""
    csv_path = results_path(config)
    if not csv_path.is_file():
        raise FileNotFoundError(f"No image-results CSV found: {csv_path}")
    frame = pd.read_csv(csv_path, keep_default_na=False)
    if "mock" in frame:
        frame = frame[frame["mock"].astype(str).str.lower() != "true"].copy()
    if "subject_id" in frame:
        frame = frame[frame["subject_id"] != "custom"].copy()
    outputs: dict[str, list[dict[str, Any]]] = {
        "summary": [], "friedman": [], "wilcoxon_holm": [], "model_effects": [],
    }
    for score in SCORE_COLUMNS:
        if score not in frame.columns:
            continue
        frame[score] = pd.to_numeric(frame[score], errors="coerce")
        scored = frame.dropna(subset=[score])
        if scored.empty:
            continue
        aggregated = (
            scored.groupby(["model_id", "subject_id", "formulation"], as_index=False)[score]
            .mean()
        )
        for (model_id, formulation), group in aggregated.groupby(["model_id", "formulation"]):
            values = group[score].to_numpy(dtype=float)
            outputs["summary"].append(
                {
                    "score": score,
                    "model_id": model_id,
                    "formulation": formulation,
                    "n_subjects": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                }
            )
        for model_id, model_rows in aggregated.groupby("model_id"):
            wide = model_rows.pivot(index="subject_id", columns="formulation", values=score)
            required = list(config["prompts"]["expected_formulations"])
            if not set(required).issubset(wide.columns):
                continue
            complete = wide[required].dropna()
            if len(complete) < 2:
                continue
            if len(required) >= 3:
                friedman = stats.friedmanchisquare(
                    *(complete[column].to_numpy() for column in required)
                )
                outputs["friedman"].append(
                    {
                        "score": score,
                        "model_id": model_id,
                        "n_subjects": len(complete),
                        "statistic": float(friedman.statistic),
                        "p_value": float(friedman.pvalue),
                    }
                )
            pair_results = []
            for first, second in itertools.combinations(required, 2):
                differences = complete[first].to_numpy() - complete[second].to_numpy()
                if np.allclose(differences, 0):
                    statistic, p_value = 0.0, 1.0
                else:
                    result = stats.wilcoxon(
                        complete[first],
                        complete[second],
                        zero_method="wilcox",
                        alternative="two-sided",
                    )
                    statistic, p_value = float(result.statistic), float(result.pvalue)
                pair_results.append(
                    {
                        "score": score,
                        "model_id": model_id,
                        "formulation_a": first,
                        "formulation_b": second,
                        "n_subjects": len(complete),
                        "statistic": statistic,
                        "p_value": p_value,
                    }
                )
            adjusted = holm_adjust([row["p_value"] for row in pair_results])
            for row, adjusted_p in zip(pair_results, adjusted):
                row["p_holm"] = adjusted_p
                outputs["wilcoxon_holm"].append(row)
        _append_model_effect_tests(frame, score, outputs["model_effects"])
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    frames["human_agreement"] = _human_agreement(config)
    frames["human_correlations"] = _human_correlations(config, frame, project_root)
    frames["ablation_summary"] = _ablation_summary(config)
    return frames


def _ablation_summary(config: dict[str, Any]) -> pd.DataFrame:
    """Summarize separate ablation scores after aggregating seeds per subject."""
    path = data_root(config) / config["ablations"]["output_csv"]
    columns = [
        "ablation_id", "score", "model_id", "condition",
        "n_subjects", "mean", "std",
    ]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, keep_default_na=False)
    results = []
    for score in ("clip_score", "clip_iqa"):
        if score not in frame:
            continue
        frame[score] = pd.to_numeric(frame[score], errors="coerce")
        scored = frame.dropna(subset=[score])
        subject_means = scored.groupby(
            ["ablation_id", "model_id", "condition", "subject_id"], as_index=False
        )[score].mean()
        for (ablation_id, model_id, condition), group in subject_means.groupby(
            ["ablation_id", "model_id", "condition"]
        ):
            values = group[score].to_numpy(dtype=float)
            results.append(
                {
                    "ablation_id": ablation_id,
                    "score": score,
                    "model_id": model_id,
                    "condition": condition,
                    "n_subjects": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                }
            )
    return pd.DataFrame(results, columns=columns)


def _append_model_effect_tests(
    frame: pd.DataFrame, score: str, output: list[dict[str, Any]]
) -> None:
    """Compare each formulation-versus-base effect across the two models."""
    models = list(frame["model_id"].dropna().unique())
    if len(models) != 2:
        return
    model_contrasts = {}
    for model in models:
        data = frame[frame["model_id"] == model].copy()
        data[score] = pd.to_numeric(data[score], errors="coerce")
        aggregated = data.dropna(subset=[score]).groupby(
            ["subject_id", "formulation"], as_index=False
        )[score].mean()
        wide = aggregated.pivot(index="subject_id", columns="formulation", values=score)
        if "base" not in wide:
            return
        model_contrasts[model] = wide.subtract(wide["base"], axis=0)
    formulations = set.intersection(
        *(set(contrasts.columns) for contrasts in model_contrasts.values())
    ) - {"base"}
    pair_rows = []
    for formulation in sorted(formulations):
        first, second = models
        paired = pd.concat(
            [
                model_contrasts[first][formulation].rename("first"),
                model_contrasts[second][formulation].rename("second"),
            ],
            axis=1,
        ).dropna()
        if len(paired) < 2:
            continue
        if np.allclose(paired["first"], paired["second"]):
            statistic, p_value = 0.0, 1.0
        else:
            test = stats.wilcoxon(paired["first"], paired["second"], alternative="two-sided")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        pair_rows.append(
            {
                "score": score,
                "formulation": formulation,
                "model_a": first,
                "model_b": second,
                "n_subjects": len(paired),
                "mean_effect_model_a": float(paired["first"].mean()),
                "mean_effect_model_b": float(paired["second"].mean()),
                "mean_effect_difference": float((paired["first"] - paired["second"]).mean()),
                "statistic": statistic,
                "p_value": p_value,
            }
        )
    adjusted = holm_adjust([row["p_value"] for row in pair_rows])
    for row, adjusted_p in zip(pair_rows, adjusted):
        row["p_holm"] = adjusted_p
        output.append(row)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return monotone Holm-Bonferroni adjusted p-values in input order."""
    if not p_values:
        return []
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(count, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def _human_agreement(config: dict[str, Any]) -> pd.DataFrame:
    """Estimate ordinal Krippendorff alpha for each human-evaluation task."""
    ratings_path = human_ratings_path(config)
    if not ratings_path.is_file():
        return pd.DataFrame(columns=["task", "n_items", "n_ratings", "krippendorff_alpha"])
    ratings = pd.read_csv(ratings_path)
    results = []
    for task, task_rows in ratings.groupby("task"):
        grouped = task_rows.groupby("blind_id")["rating"].apply(list)
        values = [np.asarray(row, dtype=float) for row in grouped if len(row) >= 2]
        all_ratings = np.concatenate(values) if values else np.asarray([], dtype=float)
        alpha = _ordinal_alpha(values)
        results.append(
            {
                "task": task,
                "n_items": len(values),
                "n_ratings": len(all_ratings),
                "krippendorff_alpha": alpha,
            }
        )
    return pd.DataFrame(results)


def _ordinal_alpha(items: list[np.ndarray]) -> float:
    """Calculate ordinal Krippendorff alpha while allowing missing raters."""
    if not items:
        return float("nan")
    pooled = np.concatenate(items)
    categories, counts = np.unique(pooled, return_counts=True)
    if len(categories) < 2:
        return float("nan")
    scale = float(categories[-1] - categories[0]) or 1.0

    def distance(first: float, second: float) -> float:
        return ((first - second) / scale) ** 2

    observed_pairs = 0.0
    observed_total = 0.0
    for item in items:
        for first, second in itertools.combinations(item, 2):
            observed_total += distance(float(first), float(second))
            observed_pairs += 1
    if not observed_pairs:
        return float("nan")
    observed = observed_total / observed_pairs
    expected_total = 0.0
    expected_pairs = 0.0
    for first, first_count in zip(categories, counts):
        for second, second_count in zip(categories, counts):
            if first == second:
                continue
            pairs = int(first_count) * int(second_count)
            expected_total += pairs * distance(float(first), float(second))
            expected_pairs += pairs
    if not expected_pairs:
        return float("nan")
    expected = expected_total / expected_pairs
    return float(1.0 - observed / expected) if expected else float("nan")


def _human_correlations(
    config: dict[str, Any], image_results: pd.DataFrame, project_root: str | Path
) -> pd.DataFrame:
    """Correlate mean blind ratings with image-level automatic scores."""
    ratings_path = human_ratings_path(config)
    sample_path = data_root(config) / config["generation"]["human_sample_csv"]
    if not ratings_path.is_file() or not sample_path.is_file():
        return pd.DataFrame(
            columns=["task", "human_score", "automatic_score", "n", "spearman_rho", "p_value"]
        )
    ratings = pd.read_csv(ratings_path)
    samples = pd.read_csv(sample_path)
    merged = (
        ratings.groupby(["blind_id", "task"], as_index=False)["rating"].mean()
        .merge(samples[["blind_id", "image_path"]], on="blind_id", how="inner")
        .merge(image_results, on="image_path", how="left")
    )
    results = []
    matched_scores = {"quality": "clip_iqa", "relevance": "clip_score"}
    for task, task_rows in merged.groupby("task"):
        score = matched_scores.get(task)
        if score is None or score not in task_rows.columns:
            continue
        usable = task_rows.copy()
        usable[score] = pd.to_numeric(usable[score], errors="coerce")
        usable = usable.dropna(subset=["rating", score])
        if len(usable) < 3:
            continue
        correlation = stats.spearmanr(usable["rating"], usable[score])
        results.append(
            {
                "task": task,
                "human_score": "rating",
                "automatic_score": score,
                "n": len(usable),
                "spearman_rho": float(correlation.statistic),
                "p_value": float(correlation.pvalue),
            }
        )
    return pd.DataFrame(results)


def save_analysis(
    config: dict[str, Any], project_root: str | Path
) -> dict[str, Path]:
    """Write all non-empty analysis tables as CSV and return their paths."""
    tables = analyze_results(config, project_root)
    output_dir = data_root(config) / config["generation"]["analysis_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in tables.items():
        output_path = output_dir / f"{name}.csv"
        table.to_csv(output_path, index=False)
        paths[name] = output_path
    return paths
