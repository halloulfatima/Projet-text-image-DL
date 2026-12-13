from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt


OUT = r"D:\Projet de DL\report\presentation_10min.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(18, 28, 45)
BLUE = RGBColor(82, 143, 255)
CYAN = RGBColor(77, 211, 209)
WHITE = RGBColor(248, 250, 252)
LIGHT = RGBColor(205, 214, 228)
GREY = RGBColor(139, 153, 174)
DARK_GREY = RGBColor(42, 55, 74)
GREEN = RGBColor(83, 200, 138)
ORANGE = RGBColor(244, 177, 78)
RED = RGBColor(234, 120, 120)


def set_bg(slide, color=NAVY):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def textbox(slide, x, y, w, h, text, size=20, color=WHITE, bold=False,
            align=PP_ALIGN.LEFT, font="Aptos", valign=MSO_ANCHOR.TOP):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = font
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return shape


def title(slide, text, subtitle=None, section="PROJET EXPERIMENTAL"):
    textbox(slide, 0.65, 0.35, 10.8, 0.55, text, 26, WHITE, True)
    textbox(slide, 11.4, 0.38, 1.25, 0.35, section, 9, CYAN, True, PP_ALIGN.RIGHT)
    slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.02),
                           Inches(12.0), Inches(0.025)).fill.solid()
    line = slide.shapes[-1]
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()
    if subtitle:
        textbox(slide, 0.65, 1.12, 12.0, 0.42, subtitle, 12, LIGHT)


def footer(slide, number, timing):
    textbox(slide, 0.65, 7.10, 4.0, 0.18, "Texte-image - formulation des prompts", 8, GREY)
    textbox(slide, 10.8, 7.10, 1.85, 0.18, timing, 8, GREY, False, PP_ALIGN.RIGHT)
    textbox(slide, 12.25, 7.10, 0.4, 0.18, str(number), 8, CYAN, True, PP_ALIGN.RIGHT)


def card(slide, x, y, w, h, heading, body, accent=BLUE):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_GREY
    shape.line.color.rgb = accent
    textbox(slide, x+0.18, y+0.15, w-0.36, 0.38, heading, 15, accent, True)
    textbox(slide, x+0.18, y+0.58, w-0.36, h-0.72, body, 11, WHITE)


def bullet_list(slide, x, y, w, h, items, size=17, accent=CYAN):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.margin_left = Inches(0.08)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.color.rgb = WHITE
        p.font.bold = False
        p.space_after = Pt(12)
        p.text = "● " + p.text
    return shape


# 1
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
textbox(slide, 0.75, 1.15, 11.8, 1.35,
        "Influence de la formulation\ndes prompts sur les images générées",
        34, WHITE, True)
textbox(slide, 0.78, 2.75, 10.8, 0.45,
        "Étude expérimentale reproductible - SDXL vs Stable Diffusion 1.5",
        18, CYAN, True)
textbox(slide, 0.78, 4.05, 10.8, 0.85,
        "Question : les détails ajoutés, le contexte, le style ou la présentation\n"
        "de liste changent-ils la qualité et la pertinence, différemment selon le modèle ?",
        18, LIGHT)
textbox(slide, 0.78, 6.45, 5.2, 0.32, "Présentation - 10 minutes", 10, GREY)
footer(slide, 1, "0:00-1:00")

# 2
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "1. Motivation et portée", "Un protocole contrôle les facteurs pour comparer deux générations.")
card(slide, 0.65, 1.75, 3.75, 2.05, "DÉFI",
     "Un prompt peut varier en contenu, longueur, structure et style.\n\n"
     "Les images sont difficiles à juger sans méthode commune.", CYAN)
card(slide, 4.78, 1.75, 3.75, 2.05, "QUESTION",
     "Comment la formulation influence-t-elle la qualité et la pertinence ?\n\n"
     "L'effet est-il identique pour SDXL et SD 1.5 ?", BLUE)
card(slide, 8.91, 1.75, 3.75, 2.05, "PÉRIMÈTRE",
     "20 sujets sans personne réelle.\n\n"
     "Aucun entraînement : seuls les prompts et paramètres sont comparés.", GREEN)
textbox(slide, 0.65, 4.35, 12.0, 0.55,
        "Référence commune par sujet  +  3 seeds  +  2 modèles  +  évaluation humaine",
        17, WHITE, True, PP_ALIGN.CENTER)
footer(slide, 2, "1:00-2:00")

# 3
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "2. Hypothèses préenregistrées", "Établies avant toute génération et non modifiées par les pilotes.")
hyp = [
    ("H1", "Les attributs améliorent le respect des détails."),
    ("H2", "Le contexte améliore la cohérence, parfois au prix de l'objet."),
    ("H3", "Le style améliore la qualité perçue, pas forcément la pertinence."),
    ("H4", "Phrase naturelle vs liste de mots produit des différences."),
    ("H5", "Au moins un effet de formulation varie entre les modèles."),
]
for i, (tag, text) in enumerate(hyp):
    y = 1.55 + i*1.0
    textbox(slide, 0.75, y, 0.75, 0.45, tag, 16, NAVY, True, PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE)
    box = slide.shapes[-1]
    box.fill.solid()
    box.fill.fore_color.rgb = CYAN
    textbox(slide, 1.72, y, 10.7, 0.48, text, 16, WHITE)
footer(slide, 3, "2:00-3:00")

# 4
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "3. Plan expérimental", "Pilote puis lots pré-définis : décision d'arrêt uniquement sur le temps.")
card(slide, 0.65, 1.55, 3.75, 2.15, "PILOTE",
     "OBJ01 + ATT01\n5 formulations × 2 modèles × 3 seeds\n60 images", CYAN)
card(slide, 4.78, 1.55, 3.75, 2.15, "LOT PRINCIPAL",
     "10 sujets équilibrés\n300 images au total\nPilote repris, sans doublon", BLUE)
card(slide, 8.91, 1.55, 3.75, 2.15, "LOT COMPLÉMENTAIRE",
     "10 sujets restants\n300 images supplémentaires\nUniquement si le temps le permet", GREEN)
textbox(slide, 0.65, 4.25, 12.0, 0.42,
        "5 × 3 × 20 × 2 = jusqu'à 600 images", 24, WHITE, True, PP_ALIGN.CENTER)
bullet_list(slide, 1.05, 5.15, 11.2, 1.2, [
    "20 sujets : objet, attribut, comptage, relation spatiale, scène.",
    "Seeds fixes : 42, 123, 2026. Ablations séparées sur 5 sujets.",
], 14)
footer(slide, 4, "3:00-4:00")

# 5
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "4. Cinq formulations contrôlées",
      "Exemple OBJ01 : une tasse - chaque étape ajoute un facteur.")
steps = [
    ("BASE", "A ceramic mug", CYAN),
    ("ATTRIBUTS", "A matte blue ceramic mug\nwith a small handle", BLUE),
    ("CONTEXTE", "… on a wooden kitchen table\nbeside a bright window", GREEN),
    ("STYLE", "… minimalist editorial\nillustration", ORANGE),
    ("MOTS-CLÉS", "ceramic mug, matte, blue,\nsmall handle", RED),
]
for i, (tag, text, col) in enumerate(steps):
    x = 0.55 + i*2.55
    card(slide, x, 1.75, 2.25, 3.15, tag, text, col)
    if i < 4:
        textbox(slide, x+2.25, 3.05, 0.30, 0.35, "→", 20, GREY, True, PP_ALIGN.CENTER)
textbox(slide, 0.65, 5.35, 12.0, 0.75,
        "Comparaisons principales adjacentes : attributs, contexte, style,\n"
        "et présentation naturelle vs liste.",
        15, LIGHT, True, PP_ALIGN.CENTER)
footer(slide, 5, "4:00-5:00")

# 6
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "5. Deux modèles, réglages fixes",
      "Un modèle chargé à la fois ; comparaison entre architectures au même protocole.")
card(slide, 0.65, 1.55, 5.75, 3.25, "STABLE DIFFUSION XL",
     "1024 × 1024\n30 steps\nCFG 5.0\nfloat16\n\n"
     "stabilityai/stable-diffusion-xl-base-1.0", CYAN)
card(slide, 6.93, 1.55, 5.75, 3.25, "STABLE DIFFUSION 1.5",
     "512 × 512\n30 steps\nCFG 7.5\nfloat16\n\n"
     "stable-diffusion-v1-5/stable-diffusion-v1-5", BLUE)
textbox(slide, 0.65, 5.32, 12.0, 0.55,
        "Scheduler commun : DPMSolverMultistepScheduler",
        16, WHITE, True, PP_ALIGN.CENTER)
textbox(slide, 0.65, 6.15, 12.0, 0.35,
        "Les réglages restent fixés avant l'analyse des images ou des scores.",
        12, LIGHT, False, PP_ALIGN.CENTER)
footer(slide, 6, "5:00-6:00")

# 7
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "6. Pipeline reproductible", "Du dépôt Git aux sorties tracées sur Google Drive.")
steps = [
    ("1", "VS CODE", "Tests, code,\nconfiguration"),
    ("2", "COLAB T4", "Génération,\nscoring"),
    ("3", "GOOGLE DRIVE", "Images,\nCSV, reprises"),
    ("4", "GRADIO", "Comparaison,\névaluation aveugle"),
]
for i, (n, head, body) in enumerate(steps):
    x = 0.55 + i*3.15
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.75),
                                   Inches(2.65), Inches(2.75))
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_GREY
    shape.line.color.rgb = [CYAN, BLUE, GREEN, ORANGE][i]
    textbox(slide, x+0.12, 1.95, 0.45, 0.45, n, 14, NAVY, True, PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE)
    nshape = slide.shapes[-1]
    nshape.fill.solid()
    nshape.fill.fore_color.rgb = [CYAN, BLUE, GREEN, ORANGE][i]
    textbox(slide, x+0.22, 2.55, 2.2, 0.42, head, 13, [CYAN, BLUE, GREEN, ORANGE][i], True, PP_ALIGN.CENTER)
    textbox(slide, x+0.22, 3.15, 2.2, 0.75, body, 13, WHITE, False, PP_ALIGN.CENTER)
    if i < 3:
        textbox(slide, x+2.68, 2.78, 0.42, 0.35, "→", 18, GREY, True, PP_ALIGN.CENTER)
bullet_list(slide, 0.75, 5.15, 11.9, 1.3, [
    "Reprise : une combinaison déjà enregistrée et dont l'image existe n'est pas régénérée.",
    "Chaque ligne conserve sujet, prompt, modèle, seed, paramètres, chemin et SHA Git.",
], 14)
footer(slide, 7, "6:00-7:00")

# 8
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "7. Évaluation automatique et humaine",
      "Deux dimensions séparées : pertinence et qualité.")
card(slide, 0.65, 1.55, 3.75, 3.15, "CLIPSCORE",
     "Image ↔ description de référence commune\n\n"
     "CLIP ViT-L/14\n\n"
     "Indique la pertinence, pas le respect de tous les détails.", CYAN)
card(slide, 4.78, 1.55, 3.75, 3.15, "CLIP-IQA",
     "Qualité visuelle sans référence texte\n\n"
     "Proxy de qualité, non préférence universelle.", BLUE)
card(slide, 8.91, 1.55, 3.75, 3.15, "ÉVALUATION HUMAINE",
     "3 à 5 évaluateurs\n60 images stratifiées\nNote qualité/pertinence sur 1-5\n\n"
     "Modèle et prompt masqués.", GREEN)
textbox(slide, 0.65, 5.20, 12.0, 0.45,
        "Grille aveugle distincte : présence / absence des détails ajoutés",
        15, ORANGE, True, PP_ALIGN.CENTER)
footer(slide, 8, "7:00-8:00")

# 9
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "8. Analyse statistique", "Résultats à produire : aucune valeur observée n'est encore avancée.")
card(slide, 0.65, 1.55, 5.75, 2.45, "AGRÉGATION",
     "3 seeds moyennées au niveau du sujet\n\n"
     "Résultats séparés SDXL / SD 1.5", CYAN)
card(slide, 6.93, 1.55, 5.75, 2.45, "TESTS",
     "Friedman sur les cinq formulations\n\n"
     "Wilcoxon apparié + correction de Holm", BLUE)
card(slide, 0.65, 4.45, 5.75, 1.55, "ACCORD HUMAIN",
     "Alpha ordinal de Krippendorff par tâche", GREEN)
card(slide, 6.93, 4.45, 5.75, 1.55, "CORRÉLATIONS",
     "Spearman : humains ↔ CLIPScore / CLIP-IQA", ORANGE)
footer(slide, 9, "8:00-9:00")

# 10
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(slide)
title(slide, "9-10. Limites, éthique et conclusion",
      "Une interprétation prudente est une exigence du protocole.")
card(slide, 0.65, 1.55, 3.75, 3.65, "LIMITES",
     "Petit nombre de sujets\nFaible puissance\nContexte / style confondus avec la longueur\nBiais des données et métriques\nRésultats propres aux checkpoints et réglages", RED)
card(slide, 4.78, 1.55, 3.75, 3.65, "ÉTHIQUE",
     "Aucune personne réelle\nImages marquées « générées par IA »\nÉvaluateurs anonymes et consentants\nRésultats privés sur Drive\nMots de passe hors du dépôt", ORANGE)
card(slide, 8.91, 1.55, 3.75, 3.65, "CONCLUSION",
     "Distinguer pertinence et qualité\nComparer les modèles sur des seeds fixes\nRapporter les résultats négatifs\nDocumenter toutes les versions\n\nProchaine étape : pilote GPU", GREEN)
textbox(slide, 0.65, 5.72, 12.0, 0.65,
        "Message final : le projet mesure l'effet de la formulation — "
        "il ne prétend pas établir une vérité universelle.",
        16, WHITE, True, PP_ALIGN.CENTER)
footer(slide, 10, "9:00-10:00")

prs.save(OUT)
print(OUT)
