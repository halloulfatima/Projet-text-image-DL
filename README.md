# Influence de la formulation des prompts sur les images générées

Projet expérimental reproductible comparant Stable Diffusion XL Base et Stable
Diffusion 1.5. Le protocole primaire prévoit de croiser 20 sujets, cinq
formulations, trois seeds fixes et deux modèles (maximum 600 images). Aucun
entraînement n'est réalisé.

## État réel des résultats

Au 13 décembre 2026, la collecte présente les caractéristiques suivantes :

- 417 images expérimentales sont enregistrées et leurs fichiers sont présents :
  - 267 images SDXL ;
  - 150 images SD 1.5.
- Trois seeds ont été utilisés : 42, 123 et 2026.
- Toutes les formulations disponibles ont trois images par sujet et modèle,
  sauf la formulation `keywords` du sujet `SPA04` avec SDXL, où les trois
  images restent à générer.
- SDXL couvre 18 sujets ; SD 1.5 couvre les 10 sujets du premier lot.
- Le fichier `D:\donnees-colab\projet-texte-image\results\images.csv`
  contient aussi une image interactive personnalisée. Cette image n'appartient
  pas au protocole principal et doit être exclue des analyses.
- Toutes les 417 images expérimentales disposent d'un chemin d'image valide. Les
  scores CLIPScore et CLIP-IQA sont présents pour ces images.
- Un échantillon humain aveugle de 60 images a été créé dans
  `results/human_sample.csv`.
- La collecte des notes humaines n'a pas encore été effectuée :
  `results/human_ratings.csv` est absent.
- Les ablations ne sont pas encore produites : `results/ablations.csv` est absent.
- Les graphiques d'analyse disponibles sont conservés dans
  `results/analysis/`.

Les données réelles sont donc à considérer comme une collecte partielle :
les sujets, modèles et effectifs doivent être vérifiés avant toute analyse
conclusive. En particulier, la couverture SDXL/SD 1.5 est inégale et les
résultats humains ne sont pas disponibles.

## État du protocole

Les hypothèses et facteurs sont préspécifiés dans [docs/protocol.md](docs/protocol.md).
Le pilote porte sur `OBJ01` et `ATT01` (60 images). Le premier lot contient dix
sujets équilibrés (300 images au total, pilote inclus) ; les dix derniers sont
un lot complémentaire déclenché uniquement si le temps disponible le permet,
sans consulter les scores pour décider. Les paramètres restent inchangés.

Les images et résultats doivent résider sur Google Drive dans Colab. Le dépôt ne
contient que code, prompts textuels, tests et documentation. Le chemin de données
est défini par `EXPERIMENT_DATA_DIR` (défaut local : `outputs/`). Les dossiers de
résultats, images, checkpoints et caches sont exclus par `.gitignore`.

## Structure

```text
configs/experiment.yaml       Paramètres et lots préenregistrés
data/prompts.csv              20 sujets x 5 formulations, en anglais
src/config.py                 Chargement YAML et variables d'environnement
src/generation/               Pipelines, reprise, génération et ablations
src/evaluation/               CLIPScore, CLIP-IQA et évaluation humaine
src/analysis/                 Statistiques, tableaux et graphiques
src/ui/                       Interface Gradio française et mode mock
src/utils/                    CSV, chemins, version Git et logs
notebooks/colab_workflow.ipynb Workflow Colab / Drive / GPU
tests/                        Tests pytest sans GPU
docs/                         Protocole, éthique et limites
report/                        Plans du rapport et de la présentation
```

## Installation locale et mode mock

Utiliser Python 3.10–3.12 recommandé pour le runtime Colab visé. L'environnement
local peut se limiter aux dépendances de l'interface et des tests ; l'installation
complète installe aussi les bibliothèques GPU et d'évaluation :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install PyYAML Pillow pandas numpy scipy matplotlib "gradio>=5.9.1,<6" pytest
python -m pytest -q
python -m src.cli ui --mock
```

Le mode mock dessine uniquement des formes géométriques explicitement marquées.
Il n'enregistre aucune ligne dans `results/images.csv` et n'est pas utilisable
pour l'évaluation humaine ou les résultats. Sur une machine sans GPU, les
onglets comparaison et résultats signalent l'absence de données réelles.
L'installation de toutes les dépendances de `requirements.txt` est réservée au
runtime Colab ; elle comprend les composants GPU et CLIP-IQA.

Pour lancer l'interface sur les données réelles déjà collectées dans
`D:\donnees-colab\projet-texte-image` :

```powershell
$env:EXPERIMENT_DATA_DIR="D:\donnees-colab\projet-texte-image"
python -m src.cli ui
```

## Google Colab et Google Drive

1. Ouvrir `notebooks/colab_workflow.ipynb` dans un runtime avec GPU T4.
2. Cloner le dépôt GitHub depuis la première cellule ; ne pas éditer les fichiers
   du projet dans Colab.
3. Monter Drive et saisir le dossier de données. Le code, les prompts et la
   configuration restent issus du clone GitHub ; les images/CSV vont sur Drive.
4. Examiner la version de PyTorch fournie par Colab avant d'installer les
   dépendances. Ne pas remplacer sans raison le build CUDA préinstallé.
5. Exécuter les tests et le diagnostic GPU, puis le pilote. Vérifier les 60
   lignes/images, examiner les exemples et l'estimation de durée. Le notebook
   garde `RUN_FULL = False` par défaut ; saisir `RUN_FULL` dans la cellule
   d'autorisation après cette vérification pour permettre les étapes complètes.
   Lancer le dernier lot uniquement si le temps restant le permet, sans examiner
   les résultats pour cette décision.
6. Calculer les scores automatiques, puis lancer l'interface. Pour le partage,
   saisir un nom d'utilisateur et un mot de passe dans les invites ; ne jamais
   les coller dans le notebook, le dépôt ou une cellule enregistrée.
7. Après la collecte des notes, lancer explicitement la cellule d'analyse
   `ANALYZE_NOW` (désactivée par défaut). Télécharger les CSV depuis Drive et
   documenter les versions exactes des
   dépendances utilisées après vérification réussie sur T4.

Commandes de génération également disponibles dans l'environnement du projet :

```bash
python -m src.cli generate --stage pilot
python -m src.cli generate --stage first_batch
python -m src.cli generate --stage remaining
python -m src.cli ablations
python -m src.cli score
python -m src.cli analyze
```

La génération de lots est reprenable : une combinaison déjà inscrite dans le
CSV et dont l'image existe est ignorée. Si une image manque, elle est régénérée.
Le CSV principal est `results/images.csv` sous le répertoire de données. Les
ablations sont séparées dans `results/ablations.csv`.
Créer et pousser un commit avant une génération réelle : le SHA Git de ce commit
est alors inscrit dans chaque ligne ; sans dépôt/commit, le repli explicite vaut
`uncommitted`.

## Scores et statistiques

- CLIPScore : `max(100 × cosinus, 0)` entre les embeddings image et la description
  de référence commune au sujet. Le texte des formulations n'est pas utilisé
  comme référence variable.
- CLIP-IQA : métrique sans référence, produite par PyIQA ; une valeur plus élevée
  correspond à un meilleur score de la métrique, sans garantir une préférence
  humaine.
- PickScore et ImageReward sont indiqués comme pistes optionnelles, non calculés
  par défaut.
- Friedman est exécuté par modèle et score sur les données complètes, après
  moyenne des trois seeds par sujet. Les comparaisons Wilcoxon appariées entre
  formulations sont corrigées ensemble avec Holm.
- Accord humain : alpha ordinal de Krippendorff, adapté aux évaluations
  incomplètes ; corrélations automatiques/humaines : Spearman.

Les détails ajoutés aux prompts doivent également être codés dans une grille de
respect des contraintes, à appliquer en aveugle par les évaluateurs ; ils ne sont
pas confondus avec le CLIPScore de référence. Le petit nombre de sujets limite
fortement la puissance et la généralisation des tests.

## Sécurité, éthique et limites

Les prompts fournis ne décrivent aucune personne réelle. Ne pas ajouter de
personne identifiable ni présenter un contenu généré comme une photographie
authentique. Toute publication ou démonstration doit signaler les images comme
générées par IA. Les biais des données d'entraînement et des métriques doivent
être discutés ; CLIPScore et CLIP-IQA ne remplacent pas un jugement humain.
L'interface partagée est temporaire, protégée par authentification et ne doit
contenir aucun secret dans le code source.

Voir [docs/ethics_and_limits.md](docs/ethics_and_limits.md),
[docs/protocol.md](docs/protocol.md), [report/report_plan.md](report/report_plan.md)
et [report/presentation_plan.md](report/presentation_plan.md).

## GitHub

Après création d'un dépôt vide sur GitHub :

```powershell
cd "D:\Projet de DL"
git init -b main
git add .gitignore README.md PROJECT_SPEC.md requirements.txt configs data src notebooks tests docs report
git commit -m "Create reproducible prompt wording study"
git remote add origin https://github.com/<OWNER>/<REPOSITORY>.git
git push -u origin main
```

Ne pas ajouter les images, scores, mots de passe, modèles ou caches. Pour les
modifications ultérieures, effectuer les changements dans VS Code, les tester,
puis pousser le commit avant de re-cloner ou récupérer la version dans Colab.
