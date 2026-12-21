"""Pedagogical medical/crisis scenarios and canonical non-verbal mappings."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.config import Settings
from src.schemas import (
    EmotionalState,
    FacialExpression,
    Gaze,
    Gesture,
    NonVerbalCues,
    Phase,
    Posture,
    VoiceTone,
)

CLINICAL_DISCLAIMER_FR = (
    "Simulation pédagogique uniquement : cet agent virtuel n'a aucune valeur clinique "
    "ni diagnostique et ne remplace pas une validation médicale ou une supervision humaine."
)


class ScenarioSpec(BaseModel):
    """Immutable specification of a pedagogical simulation scenario."""

    scenario_id: str
    title: str
    agent_name: str
    agent_role: str
    learner_role: str
    persona_description: str
    scenario_facts: list[str]
    initial_state: EmotionalState
    baseline_state: EmotionalState
    fallback_utterances: dict[Phase, str]
    disclaimer: str = Field(default=CLINICAL_DISCLAIMER_FR)


CANONICAL_NON_VERBAL: dict[Phase, NonVerbalCues] = {
    Phase.ESCALATING: NonVerbalCues(
        facial_expression=FacialExpression.ANGRY,
        gaze=Gaze.DIRECT,
        posture=Posture.TENSE,
        gesture=Gesture.HAND_RAISED_STOP,
        voice_tone=VoiceTone.RAISED,
        intensity=0.85,
    ),
    Phase.DISTRESS: NonVerbalCues(
        facial_expression=FacialExpression.TEARFUL,
        gaze=Gaze.DOWN,
        posture=Posture.SLUMPED,
        gesture=Gesture.HANDS_ON_FACE,
        voice_tone=VoiceTone.TREMBLING,
        intensity=0.80,
    ),
    Phase.DEFENSIVE: NonVerbalCues(
        facial_expression=FacialExpression.FRUSTRATED,
        gaze=Gaze.AVERTED,
        posture=Posture.CLOSED,
        gesture=Gesture.ARMS_CROSSED,
        voice_tone=VoiceTone.SHARP,
        intensity=0.65,
    ),
    Phase.STABILIZED: NonVerbalCues(
        facial_expression=FacialExpression.RELIEVED,
        gaze=Gaze.DIRECT,
        posture=Posture.OPEN,
        gesture=Gesture.NODDING,
        voice_tone=VoiceTone.SOFT,
        intensity=0.45,
    ),
    Phase.DE_ESCALATING: NonVerbalCues(
        facial_expression=FacialExpression.ANXIOUS,
        gaze=Gaze.DIRECT,
        posture=Posture.CLOSED,
        gesture=Gesture.FIDGETING,
        voice_tone=VoiceTone.HESITANT,
        intensity=0.50,
    ),
    Phase.CALM: NonVerbalCues(
        facial_expression=FacialExpression.NEUTRAL,
        gaze=Gaze.DIRECT,
        posture=Posture.OPEN,
        gesture=Gesture.NONE,
        voice_tone=VoiceTone.SOFT,
        intensity=0.30,
    ),
}


def canonical_non_verbal_for(
    phase: Phase,
    state: EmotionalState,
    config: Settings,
) -> NonVerbalCues:
    """Return canonical non-verbal cues guaranteed consistent with both phase and state."""
    cues = CANONICAL_NON_VERBAL[phase].model_copy(deep=True)

    # Ensure state-level hard constraints are satisfied even if phase and state diverge.
    if state.stress > config.guardrail_high_stress_threshold:
        if cues.facial_expression == FacialExpression.RELIEVED:
            cues.facial_expression = FacialExpression.ANXIOUS
        if cues.posture == Posture.OPEN:
            cues.posture = Posture.TENSE
        if cues.gesture == Gesture.NODDING:
            cues.gesture = Gesture.FIDGETING

    if state.agitation > config.guardrail_high_agitation_threshold:
        if cues.voice_tone in {VoiceTone.SOFT, VoiceTone.FLAT}:
            cues.voice_tone = VoiceTone.RAISED

    return cues


SCENARIOS: dict[str, ScenarioSpec] = {
    "bad_news_diagnosis": ScenarioSpec(
        scenario_id="bad_news_diagnosis",
        title="Annonce d'un diagnostic difficile (SPIKES)",
        agent_name="Mme Martin",
        agent_role="Patiente (58 ans)",
        learner_role="Médecin",
        persona_description=(
            "Mme Martin, 58 ans, est venue chercher les résultats de sa biopsie. "
            "Elle est très inquiète et espère encore une bonne nouvelle."
        ),
        scenario_facts=[
            "Mme Martin a 58 ans et vit seule depuis deux ans.",
            "Elle a passé une biopsie la semaine dernière et attend les résultats.",
            "Les résultats indiquent une tumeur maligne nécessitant une prise en charge.",
            "L'apprenant joue le médecin chargé d'annoncer la nouvelle avec empathie.",
        ],
        initial_state=EmotionalState(stress=0.55, trust=0.50, agitation=0.25),
        baseline_state=EmotionalState(stress=0.45, trust=0.50, agitation=0.25),
        fallback_utterances={
            Phase.ESCALATING: (
                "Arrêtez une seconde, s'il vous plaît ! Tout va trop vite, "
                "je n'arrive plus à vous suivre."
            ),
            Phase.DISTRESS: (
                "C'est... c'est trop dur à entendre. J'ai l'impression que tout s'écroule "
                "autour de moi."
            ),
            Phase.DEFENSIVE: (
                "Je ne suis pas sûre de comprendre ce que vous me dites. "
                "Vous me cachez quelque chose ?"
            ),
            Phase.STABILIZED: (
                "Merci de prendre le temps de m'expliquer doucement. "
                "J'y vois un peu plus clair maintenant."
            ),
            Phase.DE_ESCALATING: (
                "D'accord... j'essaie de respirer. Pouvez-vous reprendre "
                "l'étape suivante lentement ?"
            ),
            Phase.CALM: (
                "Bonjour docteur, je suis prête à écouter les résultats "
                "de ma biopsie."
            ),
        },
    ),
    "er_waiting_relative": ScenarioSpec(
        scenario_id="er_waiting_relative",
        title="Désescalade aux urgences",
        agent_name="M. Durand",
        agent_role="Fils d'une patiente",
        learner_role="Infirmier·e",
        persona_description=(
            "M. Durand accompagne sa mère âgée de 82 ans qui attend aux urgences depuis "
            "quatre heures sans nouvelle claire. Il est inquiet, fatigué et irritable."
        ),
        scenario_facts=[
            "M. Durand est le fils d'une patiente de 82 ans présente aux urgences.",
            "Sa mère attend depuis 4 heures sans information récente.",
            "M. Durand craint que son état s'aggrave dans la salle d'attente.",
            "L'apprenant joue l'infirmier·e chargé·e de désamorcer la tension.",
        ],
        initial_state=EmotionalState(stress=0.60, trust=0.30, agitation=0.60),
        baseline_state=EmotionalState(stress=0.45, trust=0.45, agitation=0.40),
        fallback_utterances={
            Phase.ESCALATING: (
                "Ça suffit maintenant ! Ma mère attend depuis quatre heures "
                "et personne ne bouge !"
            ),
            Phase.DISTRESS: (
                "J'ai vraiment peur qu'il arrive quelque chose à ma mère "
                "pendant qu'on reste là sans rien savoir."
            ),
            Phase.DEFENSIVE: (
                "Vous me dites tous la même chose depuis le début. "
                "Je veux des réponses concrètes, pas des excuses."
            ),
            Phase.STABILIZED: (
                "Merci d'avoir vérifié et de me donner des nouvelles claires. "
                "Je me sens déjà plus rassuré pour ma mère."
            ),
            Phase.DE_ESCALATING: (
                "Bon... j'entends que vous êtes débordés, mais j'ai juste besoin "
                "de savoir où en est le dossier."
            ),
            Phase.CALM: (
                "Merci de venir me voir. Pouvez-vous me dire combien de temps "
                "ma mère va encore attendre ?"
            ),
        },
    ),
    "treatment_refusal": ScenarioSpec(
        scenario_id="treatment_refusal",
        title="Refus de traitement par méfiance",
        agent_name="M. Benali",
        agent_role="Patient (45 ans)",
        learner_role="Médecin",
        persona_description=(
            "M. Benali, 45 ans, refuse la chimiothérapie proposée par crainte des effets "
            "secondaires et suite à une mauvaise expérience médicale passée."
        ),
        scenario_facts=[
            "M. Benali a 45 ans et un cancer nécessitant une chimiothérapie.",
            "Un proche a mal vécu un traitement lourd par le passé, ce qui alimente sa peur.",
            "Il a lu des témoignages inquiétants en ligne et se méfie des protocoles proposés.",
            "L'apprenant joue le médecin qui cherche à instaurer un dialogue de confiance.",
        ],
        initial_state=EmotionalState(stress=0.50, trust=0.25, agitation=0.35),
        baseline_state=EmotionalState(stress=0.40, trust=0.45, agitation=0.25),
        fallback_utterances={
            Phase.ESCALATING: (
                "Non, arrêtez d'insister ! C'est mon corps, vous n'allez pas "
                "me forcer à prendre cette chimio !"
            ),
            Phase.DISTRESS: (
                "Je suis terrifié par ces effets secondaires. J'ai peur de ne plus "
                "être moi-même si j'accepte."
            ),
            Phase.DEFENSIVE: (
                "J'ai déjà entendu des promesses de médecins qui n'ont pas tenu. "
                "Pourquoi je devrais vous croire ?"
            ),
            Phase.STABILIZED: (
                "Je comprends mieux les options maintenant et j'apprécie que vous "
                "respectiez mon rythme. On peut en reparler."
            ),
            Phase.DE_ESCALATING: (
                "Je reste hésitant, mais je vois que vous m'écoutez vraiment. "
                "Quelles sont les alternatives concrètes ?"
            ),
            Phase.CALM: (
                "Bonjour docteur. Je ne suis pas encore convaincu par le traitement, "
                "mais je veux bien discuter."
            ),
        },
    ),
}


def get_scenario(scenario_id: str) -> ScenarioSpec:
    """Return a scenario specification by identifier or raise KeyError."""
    if scenario_id not in SCENARIOS:
        available = ", ".join(sorted(SCENARIOS))
        raise KeyError(f"Unknown scenario_id '{scenario_id}'. Available: {available}")
    return SCENARIOS[scenario_id]
