# Spécification complète du projet

## Sujet

« Generate images from textual descriptions and evaluate how prompt wording
affects visual quality and relevance. »

## Question de recherche

Comment la formulation d'un prompt influence-t-elle la qualité visuelle et la
pertinence des images, et cet effet est-il le même pour deux modèles ?

## Modèles

- `stabilityai/stable-diffusion-xl-base-1.0` (1024x1024, fp16)
- `stable-diffusion-v1-5/stable-diffusion-v1-5` (512x512, fp16)
- Un seul modèle chargé en mémoire à la fois. Aucun entraînement.

## Rôles

- VS Code : architecture, code, tests sans GPU, documentation et Git.
- Google Colab (GPU T4) : cloner le dépôt, générer, évaluer et lancer l'interface.
- GitHub : seule source du code. Aucune modification du code dans Colab.
- Google Drive : images, CSV et scores. Aucun modèle ni image lourde dans Git.

## Méthodologie

1. Formuler des hypothèses avant les expériences.
2. 20 sujets en 5 catégories de 4 : objet, attributs, comptage, relations
   spatiales et scène.
3. 5 formulations par sujet : base ; attributs (base + attributs) ; contexte
   (attributs + contexte) ; style (contexte + style) ; mots-clés (même contenu
   que la version attributs, en liste). Comparer chaque version à celle qui
   n'en diffère que par un facteur.
4. 3 seeds fixes (42, 123, 2026), identiques pour toutes les formulations.
5. Paramètres fixes par modèle : résolution, steps, CFG et scheduler.
6. Mêmes sujets et mêmes prompts pour les deux modèles (600 images au total).
7. Pilote : 2 sujets (60 images). Puis 10 sujets (2 par catégorie, 300 images),
   puis les 10 autres si le temps le permet, avec les mêmes réglages. Cette
   règle est fixée avant de regarder les résultats.
8. Sous-expériences séparées sur un petit échantillon : negative prompt
   (avec/sans), CFG et ordre des mots.
9. Prompts en anglais. Signaler tout prompt dépassant la limite de tokens CLIP.

## Évaluation

- Pertinence : CLIPScore de chaque image par rapport à UNE MÊME description de
  référence par sujet ; respect des détails ajoutés évalué à part.
- Qualité : CLIP-IQA ; PickScore ou ImageReward en option.
- Humaine : 3 à 5 évaluateurs, échelle 1-5, sur un échantillon stratifié, ordre
  aléatoire, modèle et formulation masqués. Qualité notée sans voir le texte.
- Statistiques : moyennes, écarts-types, tests de Friedman puis Wilcoxon avec
  correction de Holm (agréger les seeds par sujet), accord entre évaluateurs,
  corrélation de Spearman entre scores automatiques et humains. Signaler les
  limites liées au petit nombre de sujets.

## Interface (Gradio, en français), quatre onglets

1. Génération : modèle, prompt, negative prompt, seed et paramètres.
2. Comparaison : les 5 formulations d'un sujet côte à côte.
3. Évaluation humaine en aveugle, avec sauvegarde immédiate.
4. Résultats : tableaux, graphiques et export CSV.

Mode « mock » (images factices) pour tester sur PC sans GPU. Les images factices
ne vont jamais dans les résultats. Dans Colab : lien partagé temporaire protégé
par mot de passe, non écrit dans le code.

## Qualité du code

- Structure : `configs/`, `data/`, `src/` (generation, evaluation, analysis, ui,
  utils), `notebooks/`, `tests/`, `docs/`, `report/`, `README.md`,
  `requirements.txt`, `.gitignore`.
- Configuration en YAML, aucun chemin ni paramètre expérimental codé en dur.
- Fonctions courtes, typage, docstrings, logging, gestion des erreurs et pytest.
- Reprise après coupure : ne pas régénérer les images déjà faites.
- Chaque image a sa ligne CSV : sujet, formulation, modèle, prompt, seed,
  paramètres, chemin, scores, date et version du code (commit).
- Aucun token ni mot de passe dans le code.
- Dépendances listées dans `requirements.txt` avec des versions compatibles,
  à figer après un test réussi dans Colab.

## Exigences académiques

README, protocole expérimental, hypothèses, limites, éthique (biais, aucune
personne réelle, images signalées comme générées par IA), plan du rapport et de
la présentation.

## Contraintes de réalisation initiales

- Générer tout le projet en une fois, sans attendre de validation : tous les
  fichiers de `src/`, `configs/`, `data/prompts.csv` (20 sujets, 5 formulations),
  `notebooks/`, `tests/`, `docs/`, `README.md`, `requirements.txt`, `.gitignore`
  et ce `PROJECT_SPEC.md`.
- Créer directement les fichiers dans le dossier du projet. Chaque fichier doit
  être complet : aucun TODO, aucune fonction vide, aucun fragment remplaçant du
  code.
- Ensuite, lancer les tests et l'interface en mode mock, corriger les erreurs ;
  si l'exécution est impossible, le signaler clairement.
- Si la réponse est coupée, indiquer les fichiers restants et continuer à la
  demande « continue », sans recommencer.
- À la fin, donner l'arborescence, les commandes GitHub, les étapes Colab et la
  liste des validations GPU qui restent à faire.
- Expliquer brièvement en français le rôle des modules.
- Ne pas inventer de références, de résultats ni d'API ; signaler les éléments
  qui restent incertains.
