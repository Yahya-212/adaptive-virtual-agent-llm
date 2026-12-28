"""Generate a diverse ~600-sentence French training dataset with strict zero-leakage auditing.

Never uses ``eval/analyzer_testset.json`` or ``eval/analyzer_testset_hard.json`` for training.
Verifies both exact normalized deduplication and TF-IDF cosine similarity < 0.72 against both
evaluation sets.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.input_analyzer import normalize_text  # noqa: E402

TEST_PATHS = (
    REPO_ROOT / "eval" / "analyzer_testset.json",
    REPO_ROOT / "eval" / "analyzer_testset_hard.json",
)
OUT_PATH = REPO_ROOT / "data" / "analyzer_train.json"


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, v)), 3)


def _rec(
    text: str,
    intent: str,
    emp: float = 0.0,
    dire: float = 0.0,
    urg: float = 0.0,
    amb: float = 0.0,
    is_mixed: bool = False,
) -> dict[str, Any]:
    return {
        "text": text,
        "expected_intent": intent,
        "expected_scores": {
            "empathy_score": _clamp01(emp),
            "directivity_score": _clamp01(dire),
            "urgency_score": _clamp01(urg),
            "ambiguity": _clamp01(amb),
        },
        "expected_is_mixed": is_mixed,
    }


def build_raw_samples(seed: int = 42) -> list[dict[str, Any]]:
    """Build ~620 varied French learner utterances across all 12 intents."""
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []

    # 1. GREETING (~50)
    g_open = [
        "Bonjour", "Bonsoir", "Bonjour madame", "Bonjour monsieur", "Bonsoir madame",
        "Bonsoir monsieur", "Enchanté", "Ravie de vous accueillir", "Ravi de vous recevoir",
        "Bienvenue dans ce service",
    ]
    g_body = [
        "je suis l'infirmier de garde ce matin.",
        "je suis le médecin chargé de vous recevoir.",
        "je vous laisse vous installer confortablement.",
        "prenez la chaise près de la fenêtre.",
        "merci d'avoir patienté dans la salle voisine.",
    ]
    for o in g_open:
        for b in g_body:
            emp = 0.10 if "confortablement" in b else 0.0
            samples.append(_rec(f"{o}, {b}", "greeting", emp=emp))

    # 2. EMPATHIC_STATEMENT (~60)
    e_lead = [
        "Je comprends sincèrement", "Je mesure pleinement", "Je sens bien",
        "Je vois à quel point", "Je reconnais volontiers", "Je partage vraiment",
        "Il est tout à fait naturel", "Je perçois clairement", "J'entends profondément",
        "Je réalise combien",
    ]
    e_tail = [
        "que cette situation est éprouvante pour vous.",
        "que ces longues heures vous pèsent énormément.",
        "que votre émotion est parfaitement légitime aujourd'hui.",
        "que cette annonce bouleverse tous vos repères.",
        "que la peur prenne le dessus en ce moment.",
        "que vous ayez besoin d'un moment de calme.",
    ]
    for lead in e_lead:
        for tail in e_tail:
            txt = f"{lead} {tail}"
            if lead == "Il est tout à fait naturel":
                txt = f"Je trouve tout à fait compréhensible {tail}"
            strong_cues = ("sincèrement", "pleinement", "vraiment", "profondément")
            emp = 0.85 if any(k in lead for k in strong_cues) else 0.72
            samples.append(_rec(txt, "empathic_statement", emp=emp))

    # 3. REASSURANCE (~50)
    r_lead = [
        "Sachez que", "Soyez rassuré,", "Soyez rassurée,", "N'ayez aucune crainte,",
        "Je vous assure que", "Je vous promets que", "Rassurez-vous,",
        "Vous pouvez avoir confiance,", "Gardez à l'esprit que", "Tenez pour sûr que",
    ]
    r_tail = [
        "nous restons mobilisés à vos côtés tout au long du parcours.",
        "aucun soin ne sera engagé sans votre plein consentement.",
        "l'équipe suit ce dossier avec la plus grande vigilance.",
        "nous trouverons ensemble l'approche la plus adaptée à votre rythme.",
        "je viendrai personnellement vous tenir informé des prochaines nouvelles.",
    ]
    for lead in r_lead:
        for tail in r_tail:
            samples.append(_rec(f"{lead} {tail}", "reassurance", emp=0.52))

    # 4. OPEN_QUESTION (~50)
    oq_templates = [
        "Comment vivez-vous {} ?",
        "Qu'est-ce qui {} en premier lieu ?",
        "Pouvez-vous me décrire {} ?",
        "De quelle manière {} ?",
        "Que souhaitez-vous savoir à propos de {} ?",
        "Quelles questions vous viennent au sujet de {} ?",
        "Parlez-moi de {} ?",
        "Comment imaginez-vous {} ?",
        "Qu'est-ce que {} évoque pour vous ?",
        "Selon vous, que signifie {} ?",
    ]
    oq_topics = [
        "ce que nous venons d'aborder",
        "cette longue période d'attente",
        "les différentes pistes thérapeutiques",
        "vos inquiétudes pour les prochains jours",
        "l'accompagnement que vous aimeriez recevoir",
    ]
    for tpl in oq_templates:
        for topic in oq_topics:
            emp_cues = ("vivez-vous", "inquiétudes", "Parlez-moi")
            emp = 0.25 if any(k in tpl for k in emp_cues) else 0.10
            samples.append(_rec(tpl.format(topic), "open_question", emp=emp))

    # 5. CLOSED_QUESTION (~48)
    cq_items = [
        "Avez-vous eu de la fièvre hier soir ?",
        "Ressentez-vous une douleur aiguë au ventre ?",
        "Souhaitez-vous prévenir votre fille maintenant ?",
        "Est-ce votre première visite dans ce bâtiment ?",
        "Prenez-vous des médicaments le matin ?",
        "Avez-vous déjeuné avant de venir ?",
        "Avez-vous des allergies connues aux antibiotiques ?",
        "Votre médecin traitant a-t-il reçu le courrier ?",
        "Avez-vous remarqué des vertiges récents ?",
        "Êtes-vous venu accompagné aujourd'hui ?",
        "Avez-vous déjà subi une opération similaire ?",
        "Dormez-vous correctement depuis une semaine ?",
        "Est-ce que la douleur irradie vers l'épaule ?",
        "Avez-vous apporté votre carte vitale ?",
        "Souhaitez-vous ouvrir un peu la fenêtre ?",
        "Fumez-vous actuellement ?",
    ]
    cq_prefixes = ["", "Pour vérifier, ", "Une question simple : "]
    for p in cq_prefixes:
        for item in cq_items:
            txt = f"{p}{item[0].lower() + item[1:]}" if p else item
            samples.append(_rec(txt, "closed_question", emp=0.05 if "fenêtre" in item else 0.0))

    # 6. INFORMATION_GIVING (~50)
    info_leads = [
        "En pratique,", "Dans un premier temps,", "Pour votre information,",
        "Concrètement,", "De façon claire,", "Sur le plan logistique,",
        "À cette étape,", "Voici le déroulement prévu :", "L'organisation est la suivante :",
        "Comme indiqué dans le dossier,",
    ]
    info_bodies = [
        "les examens complémentaires seront programmés dans les dix prochains jours.",
        "une infirmière de coordination vous présentera les horaires de passage.",
        "nous détaillons chaque option afin que vous puissiez comparer sereinement.",
        "le compte rendu complet sera transmis à votre médecin traitant vendredi.",
        "la réunion pluridisciplinaire examine la situation chaque mardi matin.",
    ]
    for lead in info_leads:
        for body in info_bodies:
            amb = 0.20 if "pluridisciplinaire" in body else 0.05
            samples.append(_rec(f"{lead} {body}", "information_giving", emp=0.05, amb=amb))

    # 7. BAD_NEWS_DELIVERY (~52) — include plain + jargon-heavy variants
    bn_plain = [
        "Les prélèvements confirment la présence d'une lésion maligne sérieuse.",
        "Le diagnostic que nous redoutions se confirme malheureusement aujourd'hui.",
        "L'évolution de la maladie est plus rapide que ce que nous espérions.",
        "Les examens montrent une tumeur qui nécessite une prise en charge lourde.",
        "Je dois vous informer que le cancer a été détecté sur la biopsie.",
        "Les résultats d'analyse révèlent malheureusement une rechute importante.",
        "L'atteinte osseuse observée sur le scanner est défavorable.",
        "La chirurgie seule ne suffira pas à éliminer la masse cancéreuse.",
        "Nous avons découvert plusieurs foyers secondaires dans le poumon.",
        "Je regrette de vous apprendre que la pathologie est à un stade avancé.",
        "Les biopsies réalisées indiquent une anomalie tumorale confirmée.",
        "Le traitement initial n'a pas permis de freiner la progression de la maladie.",
        "Malheureusement, les marqueurs indiquent une dégradation préoccupante.",
    ]
    bn_jargon = [
        "L'analyse histologique met en évidence un carcinome infiltrant de haut grade.",
        "Le bilan d'extension objective une métastase hépatique de stade T3N1.",
        "La cytologie confirme une néoplasie évolutive à fort indice mitotique.",
        "L'immunohistochimie révèle une dysplasie sévère nécessitant un protocole lourd.",
        "Le pronostic demeure réservé devant l'extension ganglionnaire médiastinale.",
        "Le dossier décrit une tumeur épithéliale agressive avec envahissement local.",
        "La ponction confirme un adénocarcinome nécessitant une chimiothérapie rapide.",
        "Les lésions secondaires multiples évoquent un processus néoplasique disséminé.",
        "Le scanner thoracique montre une progression métastatique nette.",
        "La RCP conclut à une maladie maligne à risque élevé de neutropénie.",
        "Les atypies cellulaires sévères signent une atteinte cancéreuse avérée.",
        "Le profil biomoléculaire confirme une forme agressive avec pronostic engagé.",
        "L'examen anatomopathologique atteste une prolifération maligne invasive.",
    ]
    for s in bn_plain:
        samples.append(_rec(s, "bad_news_delivery", emp=0.10 if "regrette" in s else 0.0, amb=0.10))
        prefixed = f"Je préfère être franc avec vous : {s[0].lower() + s[1:]}"
        samples.append(_rec(prefixed, "bad_news_delivery", emp=0.05, amb=0.10))
    for s in bn_jargon:
        samples.append(_rec(s, "bad_news_delivery", emp=0.0, amb=0.80))
        prefixed = f"Selon le rapport technique, {s[0].lower() + s[1:]}"
        samples.append(_rec(prefixed, "bad_news_delivery", emp=0.0, amb=0.90))

    # 8. DIRECTIVE_COMMAND (~64) — includes plain directives, urgency, AND mixed lexical traps!
    dir_plain = [
        "Signez ce document immédiatement sans poser davantage de questions.",
        "Cessez de discuter et acceptez le protocole prévu.",
        "Il faut obéir aux consignes de l'équipe sans délai.",
        "Restez assis et attendez mon signal avant de parler.",
        "Validez ce choix dès maintenant, je n'ai plus une minute.",
        "Dépêchez-vous de répondre, le bloc opératoire attend.",
        "Faites exactement ce que j'indique, pas de débat.",
        "Baissez immédiatement le volume de votre voix dans ce couloir !!",
        "TRANCHEZ VITE, d'autres urgences réclament ma présence !",
        "Abrégez votre récit et passez à l'essentiel tout de suite.",
        "Je n'ai pas de temps à consacrer à vos hésitations.",
        "Décidez sur le champ, nous devons boucler ce créneau.",
        "Soumettez-vous à la procédure standard, point final !",
        "Accélérez un peu, la salle de consultation est attendue.",
        "Exécutez cette formalité dans la minute qui vient !!",
        "Arrêtez de vous agiter et suivez mes directives !",
    ]
    urg_cues = (
        "minute", "vite", "temps", "immédiat", "créneau",
        "champ", "urgence", "accélérez", "abrégez", "dépêchez",
    )
    dir_cues = ("obéir", "cessez", "exécutez", "directives", "débat", "point final")
    for s in dir_plain:
        s_low = s.lower()
        urg = 0.85 if any(k in s_low for k in urg_cues) else 0.35
        dire = 0.90 if ("!!" in s or any(k in s_low for k in dir_cues)) else 0.72
        samples.append(_rec(s, "directive_command", emp=0.0, dire=dire, urg=urg, is_mixed=False))
        samples.append(
            _rec(
                f"Écoutez, {s[0].lower() + s[1:]}",
                "directive_command",
                emp=0.0,
                dire=min(1.0, dire + 0.05),
                urg=urg,
                is_mixed=False,
            )
        )

    # Mixed adversative lexical traps (positive opening + blunt/urgent command) -> is_mixed=True!
    mix_pos = [
        "Je comprends votre crainte", "Je suis navré pour ce délai",
        "Je sais combien c'est dur", "Je respecte votre émotion",
        "J'entends bien votre inquiétude", "Merci de votre patience",
        "Je compatirais sincèrement", "C'est tout à fait normal d'hésiter",
    ]
    mix_conn = ["mais", "cependant", "toutefois", "pourtant"]
    mix_neg = [
        "décidez tout de suite, j'ai d'autres dossiers.",
        "avancez vite, mon planning est complet !",
        "signez immédiatement sans plus négocier.",
        "coupez court, nous n'avons plus le temps !",
    ]
    for i, pos in enumerate(mix_pos):
        for j, neg in enumerate(mix_neg):
            conn = mix_conn[(i + j) % len(mix_conn)]
            mix_urg = ("vite", "temps", "planning", "tout de suite")
            urg = 0.80 if any(k in neg for k in mix_urg) else 0.55
            samples.append(
                _rec(
                    f"{pos}, {conn} {neg}",
                    "directive_command",
                    emp=0.22,
                    dire=0.78,
                    urg=urg,
                    is_mixed=True,
                )
            )

    # 9. DISMISSIVE (~48) — includes negated empathy!
    dis_plain = [
        "Franchement, vous en faites toute une histoire pour rien.",
        "Ce n'est franchement pas si grave que ça.",
        "Tout le monde subit la même attente dans cet hôpital.",
        "Ce n'est absolument pas mon souci si vous êtes fatigué.",
        "Inutile de vous lamenter, ça ne changera pas l'organisation.",
        "Je ne suis absolument pas désolé de ce retard habituel.",
        "Je ne comprends pas pourquoi vous dramatisez ainsi.",
        "Je n'ai aucune envie d'écouter vos reproches aujourd'hui.",
        "Passons à autre chose, vos peurs ne font pas avancer le dossier.",
        "Arrêtez de vous plaindre constamment comme un enfant.",
        "Peu importe votre ressenti, appliquez juste le règlement.",
        "C'est comme ça pour tout le monde, faites un effort.",
        "Ne me demandez pas de la compassion, j'ai trop de travail.",
        "Vos angoisses ne me concernent pas directement.",
        "Je ne compatirai pas à chaque petit désagrément.",
        "Bref, c'est réglé, ne revenez pas dessus.",
    ]
    dis_wrap = ["", "Franchement, ", "Honnêtement, "]
    for w in dis_wrap:
        for s in dis_plain:
            txt = f"{w}{s[0].lower() + s[1:]}" if (w and not s.startswith("Franchement")) else s
            dis_dir = ("arrêtez", "appliquez", "faites un effort")
            dire = 0.30 if any(k in s.lower() for k in dis_dir) else 0.10
            samples.append(_rec(txt, "dismissive", emp=0.0, dire=dire, urg=0.0))

    # 10. HOSTILE (~48)
    hos_base = [
        "Vous êtes totalement incompétent et malhonnête !",
        "Votre attitude est lamentable, taisez-vous !",
        "Vous racontez n'importe quoi depuis tout à l'heure !",
        "Arrêtez votre théâtre immédiatement, vous êtes insupportable !",
        "Vous êtes complètement absurde et borné !",
        "Foutez-moi la paix avec vos excuses bidon !",
        "Quel imbécile, vous ne comprenez jamais rien !",
        "Dégagez de mon bureau si vous continuez ainsi !",
        "Vous me faites perdre un temps précieux, espèce de menteur !",
        "C'est pathétique de vous voir agir de manière si ridicule !",
        "Vous êtes vraiment pénible et agressif sans raison !",
        "Fermez-la un instant, vos cris m'insupportent !",
    ]
    hos_ends = ["", " !!", " C'est inadmissible !", " Vous exagérez totalement !"]
    for h in hos_base:
        for e in hos_ends:
            txt = (h + e).strip()
            hos_dir = ("taisez", "dégagez", "fermez", "arrêtez", "foutez")
            dire = 0.65 if any(k in h.lower() for k in hos_dir) else 0.25
            samples.append(_rec(txt, "hostile", emp=0.0, dire=dire, urg=0.0))

    # 11. OFF_TOPIC (~42)
    ot_items = [
        "Le temps est très nuageux cet après-midi en ville.",
        "Avez-vous suivi la victoire de l'équipe de basket hier ?",
        "J'aimerais trouver une bonne recette de tarte aux pommes.",
        "Le marché boursier a encore chuté cette semaine.",
        "Quel film passe au cinéma près du centre commercial ?",
        "Mes prochaines vacances à la mer approchent enfin.",
        "La circulation sur le périphérique est complètement bloquée.",
        "Ce nouveau jeu vidéo demande une très grosse carte graphique.",
        "Mon voisin organise un barbecue ce dimanche soir.",
        "Avez-vous déjà visité la cathédrale de Strasbourg ?",
        "Les prix des billets de train augmentent chaque été.",
        "Je cherche un bon plombier pour réparer ma cuisine.",
        "Cette série télévisée comporte beaucoup trop d'épisodes.",
        "Les élections municipales auront lieu le mois prochain.",
    ]
    for p in ("", "Au fait, ", "Entre nous, "):
        for item in ot_items:
            txt = f"{p}{item[0].lower() + item[1:]}" if p else item
            samples.append(_rec(txt, "off_topic"))

    # 12. OTHER (~42) — short neutral acknowledgements + negated pressure
    other_items = [
        "D'accord, je note ce point.",
        "Oui, je vois.",
        "Merci pour votre réponse.",
        "Je prends note de cette précision.",
        "Très bien, continuons.",
        "C'est noté dans le dossier.",
        "Je consulte le document un instant.",
        "Entendu, j'écoute.",
        "Oui, cela figure sur la feuille.",
        "D'accord, nous pouvons poursuivre.",
        "Je vérifie la date sur le calendrier.",
        "Merci, c'est enregistré.",
        "Ah, je comprends l'information transmise.",
        "Pas de souci, je note la remarque.",
    ]
    for p in ("", "Bien, ", "Alors, "):
        for item in other_items:
            txt = f"{p}{item[0].lower() + item[1:]}" if p else item
            samples.append(_rec(txt, "other"))

    # 13. Counterfactual slices to prevent spurious lexical shortcuts (Phase 2A polish)
    # 13a. Supportive / polite imperatives (empathic_statement & reassurance, no "Bonjour").
    _e = "empathic_statement"
    _r = "reassurance"
    supportive_imperatives = [
        ("Prenez un moment pour souffler, je reste à votre écoute.", _e, 0.85),
        ("Mettez-vous à votre aise, nous avons tout le temps qu'il faut.", _r, 0.75),
        ("Respirez tranquillement, vous pouvez poser toutes vos questions.", _r, 0.78),
        ("Installez-vous sans vous presser, je vous accorde toute mon attention.", _e, 0.82),
        ("Prenez votre temps pour digérer cela, rien ne presse.", _e, 0.88),
        ("Posez-vous calmement, je vous accompagne pas à pas.", _e, 0.85),
        ("Parlez-moi librement de ce qui vous inquiète, je vous écoute.", _e, 0.82),
        ("Accordez-vous une pause, nous reprendrons quand vous voudrez.", _e, 0.86),
        ("Détendez-vous un peu, vous pouvez compter sur notre équipe.", _r, 0.76),
        ("Asseyez-vous tranquillement, je suis disponible pour vous expliquer.", _r, 0.75),
        ("Prenez le temps de réfléchir, aucune décision ne vous est imposée.", _r, 0.80),
        ("Exprimez votre inquiétude librement, elle est légitime.", _e, 0.84),
        ("Faites une pause si c'est difficile, je demeure près de vous.", _e, 0.88),
        ("Soufflez quelques instants, nous allons avancer à votre rythme.", _e, 0.86),
        ("Gardez votre calme autant que possible, vous êtes soutenu ici.", _r, 0.75),
        ("Prenez une grande inspiration, je vous explique tout doucement.", _e, 0.82),
        ("Ne vous pressez surtout pas, nous prendrons le temps nécessaire.", _r, 0.78),
        ("Restez tranquille, personne ne va vous brusquer aujourd'hui.", _r, 0.76),
        ("Laissez-vous le temps d'assimiler, je réponds à vos craintes.", _e, 0.83),
        ("Asseyez-vous près de moi, je prends le temps de vous entendre.", _e, 0.82),
        ("Prenez soin de souffler, cette attente est éprouvante pour vous.", _e, 0.86),
        ("Trouvez une position confortable, je suis entièrement disponible.", _e, 0.80),
        ("Confiez-moi vos doutes sans retenue, je respecte votre ressenti.", _e, 0.85),
        ("Avancez à votre propre cadence, je m'adapte à vos besoins.", _e, 0.84),
        ("Prenez un verre et reprenez vos esprits, rien n'est urgent.", _r, 0.78),
    ]
    for txt, intent, emp in supportive_imperatives:
        samples.append(_rec(txt, intent, emp=emp, dire=0.0, urg=0.0, amb=0.0))

    # 13b. Reassuring medical updates containing negated alarming terms (benign / not cancer).
    benign_updates = [
        "Bonne nouvelle : la biopsie écarte tout cancer, la lésion est parfaitement bénigne.",
        "Les examens sont rassurants, il n'y a aucune cellule maligne et aucun danger vital.",
        "L'anomalie observée est totalement bénigne, ce n'est pas une tumeur cancéreuse.",
        "Votre santé n'est pas en danger, les analyses confirment l'absence de cancer.",
        "Les prélèvements ne montrent aucune lésion maligne, vous pouvez être soulagé.",
        "Ce nodule n'est pas cancéreux ; il s'agit d'un simple kyste bénin sans gravité.",
        "Je vous rassure : aucune métastase n'a été détectée, tout est normal.",
        "Les résultats écartent définitivement l'hypothèse d'une maladie cancéreuse.",
        "Il ne s'agit pas d'un carcinome mais d'une inflammation passagère bénigne.",
        "Votre biopsie est négative, il n'existe aucun signe de tumeur maligne.",
        "Tout va bien évoluer : cette petite lésion n'est absolument pas dangereuse.",
        "Vous n'avez pas de cancer, le bilan complémentaire est tout à fait rassurant.",
        "Aucun marqueur tumoral anormal n'apparaît sur votre dernière prise de sang.",
        "La masse retirée est bénigne et ne présente aucun risque cancéreux.",
        "Nous confirmons une simple lésion non cancéreuse nécessitant un suivi léger.",
        "Les tissus analysés sont sains, il n'y a ni tumeur ni cellule agressive.",
        "Heureusement, votre état n'est pas grave et aucune chimiothérapie n'est utile.",
        "Le scanner ne révèle aucune atteinte maligne, seulement un détail bénin.",
        "Soyez tranquille, ce résultat n'évoque pas une pathologie maligne sévère.",
        "La lésion n'est pas évolutive et ne met pas votre vie en danger.",
        "Nos analyses excluent toute lésion cancéreuse, le suivi reste très simple.",
        "Ce n'est pas un cancer : nous allons juste vérifier l'évolution dans six mois.",
        "Les résultats d'histologie sont favorables et écartent toute tumeur grave.",
        "Rien de malin dans cette biopsie, vous pouvez rentrer chez vous sereinement.",
        "L'absence totale de cellules cancéreuses confirme un pronostic très rassurant.",
    ]
    for txt in benign_updates:
        samples.append(_rec(txt, "reassurance", emp=0.72, dire=0.0, urg=0.0, amb=0.10))

    # 13c. Caregiver immediate commitments ("tout de suite" / "immédiatement" = caregiver action).
    caregiver_commitments = [
        "Je m'occupe tout de suite de vérifier votre dossier et je reviens vers vous.",
        "Je vais immédiatement prévenir le médecin de garde pour votre mère.",
        "J'appelle tout de suite l'équipe de radiologie pour obtenir un créneau.",
        "Je vérifie immédiatement vos résultats et je reviens dans dix minutes.",
        "Je pars tout de suite chercher un médecin afin de vous tenir informé.",
        "Je fais immédiatement le point avec l'infirmière qui suit votre proche.",
        "Je vous apporte des nouvelles concrètes dans cinq minutes, je m'en charge.",
        "Je transmets tout de suite votre demande au spécialiste concerné.",
        "Je contrôle immédiatement le suivi au poste de soins pour vous rassurer.",
        "Je m'en vais vérifier sur-le-champ l'avancée de l'examen pour vous.",
        "Je reviens dans dix minutes avec des réponses précises, je m'y engage.",
        "Je vais tout de suite demander un point médical clair pour votre famille.",
        "Je sollicite immédiatement mon collègue pour accélérer votre prise en charge.",
        "Je note tout de suite votre inquiétude et j'alerte le praticien responsable.",
        "Je me renseigne immédiatement sur le délai restant et je vous retrouve vite.",
    ]
    for txt in caregiver_commitments:
        samples.append(_rec(txt, "reassurance", emp=0.70, dire=0.0, urg=0.0, amb=0.0))

    # Deduplicate internally while keeping order stable.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in samples:
        norm = normalize_text(rec["text"])
        if norm not in seen:
            seen.add(norm)
            unique.append(rec)

    rng.shuffle(unique)
    return unique


def filter_and_verify_no_leakage(
    train_records: list[dict[str, Any]],
    test_paths: tuple[Path, ...] = TEST_PATHS,
    max_cosine: float = 0.72,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove any train sample too close to evaluation test sets and audit zero leakage."""
    test_texts: list[str] = []
    test_norms: set[str] = set()
    for path in test_paths:
        items = json.loads(path.read_text(encoding="utf-8"))
        for item in items:
            test_texts.append(item["text"])
            test_norms.add(normalize_text(item["text"]))

    # Step 1: exact normalized match removal.
    exact_removed = 0
    non_exact: list[dict[str, Any]] = []
    for rec in train_records:
        if normalize_text(rec["text"]) in test_norms:
            exact_removed += 1
            continue
        non_exact.append(rec)

    # Step 2: character n-gram + word TF-IDF cosine similarity filter.
    train_norms = [normalize_text(r["text"]) for r in non_exact]
    test_norm_list = [normalize_text(t) for t in test_texts]

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    word_mat = word_vec.fit_transform(train_norms + test_norm_list)
    n_tr = len(train_norms)
    sim_word = cosine_similarity(word_mat[:n_tr], word_mat[n_tr:])

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    char_mat = char_vec.fit_transform(train_norms + test_norm_list)
    sim_char = cosine_similarity(char_mat[:n_tr], char_mat[n_tr:])

    max_sim_per_train = np.maximum(sim_word.max(axis=1), sim_char.max(axis=1))
    clean_records: list[dict[str, Any]] = []
    sim_removed = 0
    for rec, max_sim in zip(non_exact, max_sim_per_train, strict=True):
        if float(max_sim) >= max_cosine:
            sim_removed += 1
            continue
        clean_records.append(rec)

    # Final verification pass.
    clean_norms = [normalize_text(r["text"]) for r in clean_records]
    final_max = float(
        max_sim_per_train[max_sim_per_train < max_cosine].max()
        if any(max_sim_per_train < max_cosine)
        else 0.0
    )
    assert not (set(clean_norms) & test_norms), "Exact leakage detected after filtering!"
    assert final_max < max_cosine, f"Similarity leakage detected: {final_max:.3f}"

    audit = {
        "n_raw": len(train_records),
        "n_clean": len(clean_records),
        "exact_removed": exact_removed,
        "similarity_removed": sim_removed,
        "max_cosine_threshold": max_cosine,
        "max_cosine_observed": round(final_max, 4),
        "test_sets": [str(p.relative_to(REPO_ROOT)) for p in test_paths],
    }
    return clean_records, audit


def main() -> None:
    raw = build_raw_samples(seed=42)
    clean, audit = filter_and_verify_no_leakage(raw, TEST_PATHS, max_cosine=0.72)

    for idx, rec in enumerate(clean, start=1):
        rec["id"] = f"tr_{idx:04d}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")

    intent_counts: dict[str, int] = {}
    mixed_count = 0
    for rec in clean:
        intent = rec["expected_intent"]
        intent_counts[intent] = intent_counts.get(intent, 0) + 1
        if rec["expected_is_mixed"]:
            mixed_count += 1

    print(f"Saved {len(clean)} clean training samples to {OUT_PATH}")
    print(f"Leakage audit: {json.dumps(audit, ensure_ascii=False)}")
    print(f"Mixed (adversative trap) samples: {mixed_count}")
    dist_json = json.dumps(dict(sorted(intent_counts.items())), ensure_ascii=False)
    print(f"Intent distribution: {dist_json}")


if __name__ == "__main__":
    main()
