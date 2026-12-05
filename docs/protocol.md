# Protocole expérimental préenregistré

## Question et hypothèses

Question : comment le passage d'un prompt minimal à des attributs, un contexte,
un style ou une liste de mots-clés affecte-t-il la pertinence et la qualité
visuelle, et l'effet diffère-t-il entre SDXL et SD 1.5 ?

- H1 (pertinence) : ajouter des attributs visuels améliore le respect des détails
  comparé au prompt de base ; la pertinence générale est évaluée contre la même
  référence par sujet.
- H2 (contexte) : ajouter un contexte de scène améliore la cohérence de la scène,
  mais peut diminuer la fidélité aux objets ou attributs demandés.
- H3 (style) : un marqueur de style peut améliorer le score de qualité perçue,
  sans nécessairement améliorer la pertinence de la description de référence.
- H4 (formulation) : une liste de mots-clés contenant les mêmes éléments que la
  formulation « attributs » produit des scores différents de la phrase naturelle.
- H5 (modèle) : au moins un effet des formulations varie entre les deux modèles.

Ces hypothèses précèdent toute génération. Les métriques automatiques sont des
indicateurs, pas des critères de vérité. Les résultats du pilote servent à
vérifier le fonctionnement technique seulement et ne modifient ni les prompts,
ni les paramètres, ni la règle d'inclusion.

## Matériel et variables

Les prompts sont en anglais dans `data/prompts.csv`. Vingt sujets couvrent cinq
catégories équilibrées : objet (`OBJ`), attributs (`ATT`), comptage (`CNT`),
relations spatiales (`SPA`) et scène (`SCN`), quatre sujets par catégorie.
Chaque sujet a une description de référence inchangée et cinq formulations :

1. `base` : sujet minimal ;
2. `attributes` : sujet + propriétés visuelles ;
3. `context` : attributs + contexte ;
4. `style` : contexte + un marqueur de style ;
5. `keywords` : mêmes informations que `attributes`, présentées en liste.

Les comparaisons principales adjacentes isolent le facteur ajouté. La comparaison
`attributes`/`keywords` isole la présentation en phrase contre liste, tout en
conservant les mêmes mots-clés essentiels. Les contenus ne sont pas parfaitement
identiques dans toutes leurs nuances linguistiques : cet écart devra être reconnu
dans l'interprétation.

Les modèles, dimensions, étapes, CFG et scheduler sont dans
`configs/experiment.yaml`. Paramètres par défaut préenregistrés : SDXL 1024²,
30 steps, CFG 5 ; SD 1.5 512², 30 steps, CFG 7.5 ; scheduler
`DPMSolverMultistepScheduler`. Les trois seeds sont 42, 123 et 2026.

## Taille et déroulement

- Pilote : `OBJ01`, `ATT01`, deux modèles, cinq formulations, trois seeds = 60
  images.
- Premier lot : dix sujets, soit deux de chaque catégorie ; 300 images en tout.
  Les deux sujets du pilote y sont inclus et repris sans nouvelle génération, de
  sorte qu'après le pilote le lot produit au plus 240 images supplémentaires.
- Lot complémentaire : les dix sujets restants, au plus 300 images, exécuté
  seulement si le temps le permet.
- Maximum de l'expérience principale : 20 × 5 × 3 × 2 = 600 images.

La décision d'exécuter ou non le lot complémentaire repose uniquement sur le
temps et les ressources disponibles, jamais sur une inspection des scores ou
images par condition. Les étapes sont définies avant l'expérience dans YAML.
Une ligne de résultat est enregistrée immédiatement après chaque image ; une
reprise n'engendre pas de doublon si la ligne et le fichier existent.

## Sous-expériences

`python -m src.cli ablations` exécute des comparaisons distinctes, sur cinq sujets
(un par catégorie), les trois mêmes seeds et les deux modèles :

- negative prompt absent vs `blurry, distorted, low quality` ;
- trois niveaux de CFG propres à chaque modèle, autour de sa valeur principale ;
- formulation `attributes` en phrase vs `keywords` en liste.

Ces images vont dans un répertoire et un CSV distincts et ne sont pas ajoutées au
décompte des 600 images. Les réglages exploratoires et leur petit échantillon
impliquent des conclusions descriptives, pas une confirmation forte.

## Évaluation

### Automatique

CLIPScore est calculé comme `max(100 × cosinus(image, référence), 0)` avec
`openai/clip-vit-large-patch14`. Il compare chaque image à la seule
`reference_description` du sujet, identique pour les cinq formulations et les
deux modèles. Il ne prouve pas le
respect de tous les attributs nouvellement ajoutés ; une grille distincte de
présence/absence des détails est requise pour cette question.

CLIP-IQA mesure une qualité sans texte. L'interface ne calcule pas directement
PickScore ou ImageReward ; ces métriques restent optionnelles et doivent être
ajoutées et validées séparément avant utilisation.

Avant calcul, le module de génération vérifie le nombre de tokens avec le(s)
tokenizer(s) CLIP du pipeline et émet un avertissement si une limite est dépassée.
Les versions finales de dépendances et la présence des poids tokenizer doivent
être vérifiées sur Colab.

### Humaine

Échantillon stratifié aléatoire, équilibré en faisant tourner les catégories,
modèles et formulations, limité à 60 images par défaut. Au moins trois
évaluateurs (cible : 3 à 5) attribuent une note de 1 à 5. Identifiants, modèle et
formulation ne sont pas montrés. Pour la tâche « qualité », aucun texte n'est
affiché. Pour la tâche « pertinence », seule la description de référence commune
est montrée ; le prompt testé reste caché. Chaque note est écrite immédiatement
dans `results/human_ratings.csv`; le lien entre identifiant aveugle et traitement
est dans `results/human_sample.csv`, qui n'est pas présenté aux évaluateurs.

Les évaluateurs doivent noter indépendamment, sans discuter les images pendant
la collecte. L'échantillon de traitement est enregistré une fois, puis chaque
session d'interface le mélange en mémoire pour fournir un ordre aléatoire
distinct. Utiliser une session navigateur par évaluateur. La tâche de respect
des détails montre la liste commune de critères issue de la formulation
`keywords`, sans montrer la formulation générée.

### Statistiques

Calculer moyenne et écart-type des scores après agrégation des seeds au niveau
sujet, séparément par modèle et formulation. Appliquer Friedman aux cinq
formulations sur les sujets complets, puis les comparaisons Wilcoxon appariées
entre formulations avec correction de Holm. Les contrastes formulation-vs-base
sont aussi comparés entre modèles pour examiner si leurs effets diffèrent ;
l'absence de significativité n'est pas une preuve d'équivalence. Calculer
l'alpha ordinal de Krippendorff par tâche pour l'accord inter-évaluateurs et
Spearman entre qualité humaine et CLIP-IQA, puis pertinence humaine et CLIPScore,
appariés par image. Le respect humain des détails n'a pas de métrique automatique
d'équivalence dans cette version et reste rapporté séparément.

Documenter les valeurs manquantes, les intervalles d'incertitude si ajoutés, le
nombre réel de sujets complets et le faible pouvoir statistique. Ne pas
interpréter un résultat non significatif comme une preuve d'absence d'effet.

## Limites de conception

Les prompts sont traduits en anglais et les choix de couleur, d'objets, de style
et de mise en scène bornent l'espace des formulations. Les versions « contexte »
et « style » allongent le texte : leurs effets combinent l'information ajoutée
et la longueur. La graine fixe réduit la variation aléatoire mais ne garantit
pas une équivalence parfaite entre architectures. Les scores CLIP sont sensibles
aux biais et à l'alignement texte-image appris ; CLIP-IQA est un proxy de qualité.
Vingt sujets et trois seeds ne suffisent pas à généraliser à tous les prompts,
domaines ou modèles.
