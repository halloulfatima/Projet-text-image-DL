# Éthique, sécurité et limites

## Usage responsable

- Le jeu de prompts fourni ne vise aucune personne réelle et ne demande pas
  d'image d'une personne identifiable.
- Ne pas ajouter de noms, photos, données sensibles ou descriptions permettant
  d'identifier une personne sans consentement et examen éthique approprié.
- Marquer explicitement les images comme « générées par IA » dans toute
  présentation, rapport ou diffusion publique ; ne pas les faire passer pour
  des photographies documentaires.
- Respecter les conditions d'utilisation des deux modèles, les règles de
  stockage Drive et les droits des personnes qui participent à l'évaluation.
- Recueillir le consentement des évaluateurs, limiter les données personnelles
  aux codes anonymes, ne pas collecter de noms dans le CSV et supprimer les
  données humaines selon les règles de l'établissement.

## Biais et limites des mesures

Les modèles peuvent reproduire des stéréotypes présents dans leurs données
d'entraînement. Les sujets de l'expérience sont volontairement des objets et
scènes sans personne, ce qui ne supprime pas les biais visuels/culturels.
CLIPScore n'est pas une mesure parfaite de vérité ou de détail ; CLIP-IQA ne
représente pas tous les goûts ou contextes culturels. Une corrélation entre un
score automatique et une note humaine ne démontre ni causalité ni validité
universelle.

Le petit nombre de sujets et de seeds limite les conclusions statistiques.
Les prompts étendus sont plus longs que les prompts de base, et les effets
« contexte »/« style » ne peuvent donc pas isoler la longueur du prompt. Les
résultats sont spécifiques aux checkpoints, réglages, versions de bibliothèques
et matériel effectivement consignés.

## Confidentialité opérationnelle

Le code ne contient pas de token Hugging Face, mot de passe ou secret. Dans
Colab, utiliser les invites du notebook pour la connexion temporaire Gradio.
Ne pas enregistrer les valeurs de mot de passe dans le notebook. Les images
générées et résultats humains restent privés sur Drive sauf décision explicite
et consentement correspondant. Git ignore les sorties et les modèles.
