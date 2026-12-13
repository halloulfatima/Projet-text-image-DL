"""Four-tab French interface for generation, comparison, human ratings, and results."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from src.analysis.plots import plot_formulation_scores
from src.analysis.statistics import analyze_results
from src.evaluation.human import make_blind_sample, save_rating
from src.generation.custom import generate_custom_image
from src.generation.prompts import load_prompts
from src.ui.mock_images import create_mock_image
from src.utils.paths import data_root, results_path

LOGGER = logging.getLogger(__name__)


def build_demo(
    config: dict[str, Any],
    project_root: str | Path,
    mock_mode: bool = False,
) -> gr.Blocks:
    """Build the complete interface without starting a network listener."""
    root = Path(project_root)
    model_configs = {model["id"]: model for model in config["models"]}
    try:
        prompt_rows = load_prompts(root / config["prompts"]["csv_path"], config)
        subject_ids = sorted({row["subject_id"] for row in prompt_rows})
    except (FileNotFoundError, ValueError) as error:
        LOGGER.exception("Could not load comparison prompts.")
        prompt_rows = []
        subject_ids = []
        prompt_load_error = str(error)
    else:
        prompt_load_error = ""
    model_ids = list(model_configs)

    with gr.Blocks(title="Étude expérimentale — formulation des prompts") as demo:
        gr.Markdown(
            "# Influence de la formulation des prompts\n"
            "Interface de génération et d’évaluation. Les images du mode mock sont "
            "des formes géométriques factices et ne sont jamais ajoutées aux résultats."
        )

        with gr.Tab("Génération"):
            with gr.Row():
                generation_model = gr.Dropdown(
                    choices=model_ids, value=model_ids[0], label="Modèle"
                )
                generation_resolution = gr.Textbox(
                    value=f"{model_configs[model_ids[0]]['width']} × "
                    f"{model_configs[model_ids[0]]['height']}",
                    label="Résolution",
                    interactive=False,
                )
                generation_scheduler = gr.Textbox(
                    value=model_configs[model_ids[0]]["scheduler"],
                    label="Scheduler",
                    interactive=False,
                )
                generation_seed = gr.Number(
                    value=config["project"]["random_seeds"][0],
                    precision=0,
                    label="Seed",
                )
                generation_steps = gr.Slider(
                    minimum=config["interface"]["generation_steps_range"][0],
                    maximum=config["interface"]["generation_steps_range"][1],
                    value=model_configs[model_ids[0]]["steps"],
                    step=1,
                    label="Étapes d’inférence",
                )
                generation_cfg = gr.Slider(
                    minimum=config["interface"]["guidance_scale_range"][0],
                    maximum=config["interface"]["guidance_scale_range"][1],
                    value=model_configs[model_ids[0]]["guidance_scale"],
                    step=0.1,
                    label="Échelle CFG",
                )
            generation_prompt = gr.Textbox(
                label="Prompt (en anglais)", lines=4, placeholder="Describe an image..."
            )
            generation_negative = gr.Textbox(
                label="Negative prompt (optionnel)", lines=2
            )
            generate_button = gr.Button("Générer", variant="primary")
            generation_output = gr.Image(label="Image", type="pil")
            generation_status = gr.Markdown()

            def on_model_change(model_id: str) -> tuple[str, str, int, float]:
                selected = model_configs[model_id]
                return (
                    f"{selected['width']} × {selected['height']}",
                    selected["scheduler"],
                    int(selected["steps"]),
                    float(selected["guidance_scale"]),
                )

            generation_model.change(
                on_model_change,
                inputs=[generation_model],
                outputs=[
                    generation_resolution, generation_scheduler,
                    generation_steps, generation_cfg,
                ],
            )

            def on_generate(
                model_id: str,
                prompt: str,
                negative_prompt: str,
                seed: float,
                steps: float,
                guidance: float,
            ) -> tuple[Any, str]:
                if mock_mode:
                    return (
                        create_mock_image(prompt, int(seed)),
                        "Mode **mock** : image factice, non enregistrée dans les résultats.",
                    )
                try:
                    image_path = generate_custom_image(
                        config, root, model_id, prompt, negative_prompt,
                        int(seed), int(steps), float(guidance),
                    )
                    return str(image_path), f"Image enregistrée : `{image_path.name}`."
                except (FileNotFoundError, ValueError, RuntimeError) as error:
                    LOGGER.exception("Interactive image generation failed.")
                    return None, f"Échec explicite de la génération : {error}"

            generate_button.click(
                on_generate,
                inputs=[
                    generation_model, generation_prompt, generation_negative,
                    generation_seed, generation_steps, generation_cfg,
                ],
                outputs=[generation_output, generation_status],
            )

        with gr.Tab("Comparaison"):
            if prompt_load_error:
                gr.Markdown(f"Impossible de charger le catalogue : `{prompt_load_error}`")
            with gr.Row():
                comparison_subject = gr.Dropdown(
                    choices=subject_ids,
                    value=subject_ids[0] if subject_ids else None,
                    label="Sujet",
                )
                gr.Markdown(
                    "**Comparaison automatique : SDXL et SD 1.5**",
                    elem_classes=["comparison-models"],
                )
            compare_button = gr.Button("Afficher les cinq formulations")
            comparison_gallery = gr.Gallery(
                label="Comparaison côte à côte — cinq formulations pour chaque modèle",
                columns=5,
                height="auto",
                object_fit="contain",
            )
            comparison_status = gr.Markdown()

            def on_compare(subject_id: str) -> tuple[list[Any], str]:
                if not subject_id:
                    return [], "Sélectionnez un sujet."
                if mock_mode:
                    cards = []
                    for row in prompt_rows:
                        if row["subject_id"] == subject_id:
                            for model_id in model_ids:
                                cards.append(
                                    (
                                        create_mock_image(
                                            f"{row['prompt']}|{model_id}",
                                            seed=int(
                                                model_configs[model_id]["guidance_scale"] * 10
                                            )
                                            + len(row["prompt"]),
                                        ),
                                        f"{model_id} - {row['formulation']}",
                                    )
                                )
                    return cards, (
                        "Mode mock : 10 placeholders — 5 formulations pour chaque modèle. "
                        "Sans score ni résultat expérimental."
                    )
                path = results_path(config)
                if not path.is_file():
                    return [], "Aucune image réelle n’est encore enregistrée."
                frame = pd.read_csv(path, keep_default_na=False)
                selected = frame[
                    (frame["subject_id"] == subject_id)
                    & (frame["mock"].astype(str).str.lower() != "true")
                ]
                if selected.empty:
                    return [], "Images absentes pour cette sélection."
                gallery = []
                root_data = data_root(config)
                for model_id in model_ids:
                    model_rows = selected[selected["model_id"] == model_id]
                    for formulation in config["prompts"]["expected_formulations"]:
                        matching = model_rows[model_rows["formulation"] == formulation]
                        if matching.empty:
                            continue
                        image_path = root_data / matching.iloc[0]["image_path"]
                        if image_path.is_file():
                            gallery.append(
                                (str(image_path), f"{model_id} - {formulation}")
                            )
                if not gallery:
                    return [], "Aucune image réelle disponible pour ce sujet."
                return gallery, f"{len(gallery)} image(s) réelle(s) affichée(s)."

            compare_button.click(
                on_compare,
                inputs=[comparison_subject],
                outputs=[comparison_gallery, comparison_status],
            )

        with gr.Tab("Évaluation humaine"):
            gr.Markdown(
                "Les informations de modèle et de formulation sont masquées. "
                "Pour noter la qualité visuelle, choisissez « qualité » : aucune "
                "description n’est affichée. Pour la pertinence, seule la référence "
                "commune est affichée. Pour les détails, une liste de critères commune "
                "au sujet est affichée ; le prompt testé reste caché."
            )
            with gr.Row():
                evaluator_id = gr.Textbox(label="Code anonyme de l’évaluateur")
                rating_task = gr.Radio(
                    choices=[
                        ("Qualité visuelle (sans texte)", "quality"),
                        ("Pertinence (référence commune)", "relevance"),
                        ("Respect des détails (critères communs)", "detail_adherence"),
                    ],
                    value="quality",
                    label="Tâche",
                )
            load_sample_button = gr.Button("Charger une image aléatoire")
            human_image = gr.Image(label="Image à évaluer", type="filepath")
            reference_text = gr.Textbox(
                label="Référence commune (visible uniquement pour la pertinence)",
                interactive=False,
            )
            details_text = gr.Textbox(
                label="Critères (visibles uniquement pour les détails)",
                interactive=False,
            )
            sample_progress = gr.Markdown()
            sample_state = gr.State([])
            sample_index = gr.State(-1)
            current_state = gr.State(None)
            with gr.Row():
                human_rating = gr.Slider(
                    minimum=int(config["evaluation"]["rating_min"]),
                    maximum=int(config["evaluation"]["rating_max"]),
                    value=3,
                    step=1,
                    label=(
                        f"Note ({config['evaluation']['rating_min']}–"
                        f"{config['evaluation']['rating_max']})"
                    ),
                )
                human_comment = gr.Textbox(label="Commentaire (facultatif)")
            with gr.Row():
                save_rating_button = gr.Button("Enregistrer immédiatement", variant="primary")
                next_sample_button = gr.Button("Image suivante")
            rating_status = gr.Markdown()

            def load_next_sample(
                task: str, sample: list[dict[str, str]], index: int
            ) -> tuple[Any, str, str, list[dict[str, str]], int, Any, str]:
                if mock_mode:
                    return None, "", "", sample, index, None, (
                        "Évaluation humaine désactivée en mode mock."
                    )
                try:
                    if not sample:
                        sample = make_blind_sample(config, root)
                        secrets.SystemRandom().shuffle(sample)
                    index = (int(index) + 1) % len(sample)
                    record = sample[index]
                    image_path = data_root(config) / record["image_path"]
                    visible_reference = (
                        record["reference_description"] if task == "relevance" else ""
                    )
                    visible_details = (
                        record["details_to_check"] if task == "detail_adherence" else ""
                    )
                    return (
                        str(image_path),
                        visible_reference,
                        visible_details,
                        sample,
                        index,
                        record,
                        f"Image {index + 1} sur {len(sample)}. "
                        "Ordre aléatoire ; métadonnées de traitement masquées.",
                    )
                except (FileNotFoundError, ValueError) as error:
                    LOGGER.exception("Could not load the blind evaluation sample.")
                    return None, "", "", sample, index, None, f"Échantillon indisponible : {error}"

            def on_save_rating(
                evaluator: str, task: str, rating: float, comment: str, record: Any
            ) -> str:
                if mock_mode:
                    return "Aucune note n’est sauvegardée en mode mock."
                if not record:
                    return "Chargez d’abord une image réelle."
                try:
                    save_rating(
                        config, record["blind_id"], evaluator, task, int(rating), comment
                    )
                    return "Note enregistrée immédiatement."
                except ValueError as error:
                    LOGGER.exception("Could not save human rating.")
                    return f"Échec de sauvegarde : {error}"

            def show_task_text(task: str, record: Any) -> tuple[str, str]:
                """Show only the text allowed for the selected blind-rating task."""
                if not record:
                    return "", ""
                reference = record["reference_description"] if task == "relevance" else ""
                details = record["details_to_check"] if task == "detail_adherence" else ""
                return reference, details

            rating_task.change(
                show_task_text,
                inputs=[rating_task, current_state],
                outputs=[reference_text, details_text],
            )
            load_sample_button.click(
                load_next_sample,
                inputs=[rating_task, sample_state, sample_index],
                outputs=[
                    human_image, reference_text, details_text, sample_state, sample_index,
                    current_state, sample_progress,
                ],
            )
            next_sample_button.click(
                load_next_sample,
                inputs=[rating_task, sample_state, sample_index],
                outputs=[
                    human_image, reference_text, details_text, sample_state, sample_index,
                    current_state, sample_progress,
                ],
            )
            save_rating_button.click(
                on_save_rating,
                inputs=[evaluator_id, rating_task, human_rating, human_comment, current_state],
                outputs=[rating_status],
            )

        with gr.Tab("Résultats"):
            gr.Markdown(
                "Les tests utilisent les seeds agrégées par sujet. Les résultats "
                "des images mock ne sont jamais inclus."
            )
            results_button = gr.Button("Calculer tableaux et graphiques")
            result_status = gr.Markdown()
            summary_table = gr.Dataframe(label="Moyennes et écarts-types par sujet")
            friedman_table = gr.Dataframe(label="Tests de Friedman")
            wilcoxon_table = gr.Dataframe(label="Wilcoxon avec correction de Holm")
            agreement_table = gr.Dataframe(label="Accord inter-évaluateurs (alpha ordinal)")
            correlation_table = gr.Dataframe(label="Spearman automatique / humain")
            ablation_summary_table = gr.Dataframe(
                label="Ablations séparées (moyennes descriptives)"
            )
            result_plot = gr.Image(label="Graphique des scores", type="filepath")
            export_file = gr.File(label="Export CSV des images", interactive=False)

            def on_results() -> tuple[Any, Any, Any, Any, Any, Any, Any, str]:
                if mock_mode:
                    return None, None, None, None, None, None, None, None, (
                        "Mode mock : aucun résultat expérimental à analyser."
                    )
                try:
                    tables = analyze_results(config, root)
                    summary = tables["summary"]
                    plot_path = None
                    if not summary.empty:
                        plot_path = plot_formulation_scores(
                            summary,
                            data_root(config)
                            / config["generation"]["analysis_directory"]
                            / "formulation_scores.png",
                        )
                    csv_path = results_path(config)
                    return (
                        summary, tables["friedman"], tables["wilcoxon_holm"],
                        tables["human_agreement"], tables["human_correlations"],
                        tables["ablation_summary"],
                        str(plot_path) if plot_path else None,
                        str(csv_path) if csv_path.is_file() else None,
                        "Analyse terminée. Les cellules vides indiquent des scores non disponibles.",
                    )
                except (FileNotFoundError, ValueError, KeyError) as error:
                    LOGGER.exception("Could not calculate experiment results.")
                    return None, None, None, None, None, None, None, None, (
                        f"Analyse impossible : {error}"
                    )

            results_button.click(
                on_results,
                outputs=[
                    summary_table, friedman_table, wilcoxon_table, agreement_table,
                    correlation_table, ablation_summary_table, result_plot,
                    export_file, result_status,
                ],
            )
    return demo


def launch_app(
    config: dict[str, Any],
    project_root: str | Path,
    mock_mode: bool = False,
    share: bool = False,
    auth: tuple[str, str] | None = None,
) -> None:
    """Launch the interface with optional temporary sharing and caller-supplied auth."""
    if share and not auth:
        raise ValueError("Shared access requires credentials supplied outside source code.")
    demo = build_demo(config, project_root, mock_mode=mock_mode)
    demo.launch(
        server_name=config["interface"]["host"],
        server_port=int(config["interface"]["port"]),
        share=share,
        auth=auth,
        allowed_paths=[str(data_root(config).resolve())],
        show_error=True,
    )
