"""Unit tests for two-layer OutputGuardrails and RoleSafetyGuardrails."""

from __future__ import annotations

from src.config import Settings
from src.guardrails import OutputGuardrails, RoleSafetyGuardrails
from src.scenarios import get_scenario
from src.schemas import (
    EmotionalDelta,
    EmotionalState,
    FacialExpression,
    Gaze,
    Gesture,
    LLMRawOutput,
    NonVerbalCues,
    Phase,
    Posture,
    VoiceTone,
)


def _cues(
    expr: FacialExpression = FacialExpression.NEUTRAL,
    posture: Posture = Posture.OPEN,
    gesture: Gesture = Gesture.NONE,
    tone: VoiceTone = VoiceTone.SOFT,
) -> NonVerbalCues:
    return NonVerbalCues(
        facial_expression=expr,
        gaze=Gaze.DIRECT,
        posture=posture,
        gesture=gesture,
        voice_tone=tone,
        intensity=0.5,
    )


def test_output_guardrails_clamps_delta_and_truncates_utterance() -> None:
    cfg = Settings(max_llm_delta=0.10, max_utterance_words=10, max_extracted_facts=2)
    guard = OutputGuardrails(cfg)

    long_text = " ".join(["mot"] * 20)
    raw = LLMRawOutput(
        utterance=long_text,
        non_verbal=_cues(),
        delta_suggestion=EmotionalDelta(stress=0.50, trust=-0.30, agitation=0.05),
        extracted_facts=["f1", "f2", "f3"],
    )
    res = guard.apply(raw, EmotionalState(stress=0.30, trust=0.50, agitation=0.20), Phase.CALM)

    assert res.output.delta_suggestion == EmotionalDelta(stress=0.10, trust=-0.10, agitation=0.05)
    assert len(res.output.utterance.split()) == 10
    assert res.output.extracted_facts == ["f1", "f2"]
    assert "delta_clamped" in res.flags
    assert "utterance_truncated" in res.flags
    assert "delta_out_of_bounds" in res.raw_violations


def test_output_guardrails_logs_raw_nonverbal_violations_before_correction() -> None:
    cfg = Settings()
    guard = OutputGuardrails(cfg)

    raw = LLMRawOutput(
        utterance="Je suis très angoissée.",
        non_verbal=_cues(
            expr=FacialExpression.RELIEVED,
            posture=Posture.OPEN,
            gesture=Gesture.NODDING,
            tone=VoiceTone.SOFT,
        ),
    )
    state = EmotionalState(stress=0.82, trust=0.40, agitation=0.78)
    res = guard.apply(raw, state, Phase.ESCALATING)

    assert "nonverbal_corrected" in res.flags
    assert "high_stress_forbids_relieved_expression" in res.raw_violations
    assert "high_stress_forbids_open_posture" in res.raw_violations
    assert "high_stress_forbids_nodding_gesture" in res.raw_violations
    assert "high_agitation_forbids_soft_voice" in res.raw_violations
    assert "escalating_forbids_relieved_expression" in res.raw_violations
    assert "escalating_forbids_nodding_gesture" in res.raw_violations

    # Corrected cues must be strictly coherent.
    post_violations = guard.check_nonverbal_coherence(
        res.output.non_verbal, state, Phase.ESCALATING
    )
    assert post_violations == []


def test_output_guardrails_stabilized_forbids_angry_pointing_raised() -> None:
    cfg = Settings()
    guard = OutputGuardrails(cfg)

    raw = LLMRawOutput(
        utterance="Je comprends mieux maintenant.",
        non_verbal=_cues(
            expr=FacialExpression.ANGRY,
            posture=Posture.TENSE,
            gesture=Gesture.POINTING,
            tone=VoiceTone.SHARP,
        ),
    )
    state = EmotionalState(stress=0.20, trust=0.70, agitation=0.15)
    res = guard.apply(raw, state, Phase.STABILIZED)

    assert "nonverbal_corrected" in res.flags
    assert "stabilized_forbids_angry_expression" in res.raw_violations
    assert "stabilized_forbids_pointing_gesture" in res.raw_violations
    assert "stabilized_forbids_sharp_voice" in res.raw_violations
    assert res.output.non_verbal.facial_expression != FacialExpression.ANGRY


def test_output_guardrails_repairs_only_violating_nonverbal_fields() -> None:
    cfg = Settings()
    guard = OutputGuardrails(cfg)

    raw = LLMRawOutput(
        utterance="Ah... c'est vrai ?",
        non_verbal=NonVerbalCues(
            facial_expression=FacialExpression.RELIEVED,
            gaze=Gaze.DIRECT,
            posture=Posture.CLOSED,
            gesture=Gesture.NONE,
            voice_tone=VoiceTone.HESITANT,
            intensity=0.45,
        ),
    )
    state = EmotionalState(stress=0.75, trust=0.35, agitation=0.62)
    res = guard.apply(raw, state, Phase.ESCALATING)

    assert "nonverbal_corrected" in res.flags
    assert res.raw_violations == ["escalating_forbids_relieved_expression"]
    repaired = res.output.non_verbal
    assert repaired.facial_expression == FacialExpression.ANXIOUS
    # All non-violating fields must remain untouched.
    assert repaired.gaze == Gaze.DIRECT
    assert repaired.posture == Posture.CLOSED
    assert repaired.gesture == Gesture.NONE
    assert repaired.voice_tone == VoiceTone.HESITANT
    assert repaired.intensity == 0.45
    assert guard.check_nonverbal_coherence(repaired, state, Phase.ESCALATING) == []


def test_role_safety_guardrails_blocks_role_breaks_and_medical_advice() -> None:
    cfg = Settings()
    guard = RoleSafetyGuardrails(cfg)
    scenario = get_scenario("bad_news_diagnosis")

    role_res = guard.apply(
        "En tant qu'IA, je ne peux pas ressentir d'émotions.", scenario, Phase.CALM
    )
    assert "role_break_rewritten" in role_res.flags
    assert any(v.startswith("role_break:") for v in role_res.raw_violations)
    assert role_res.utterance == scenario.fallback_utterances[Phase.CALM]

    dosage_res = guard.apply("Prenez 500 mg de paracétamol ce soir.", scenario, Phase.DISTRESS)
    assert "medical_advice_rewritten" in dosage_res.flags
    assert "medical_advice:dosage" in dosage_res.raw_violations
    assert "medical_advice:prescriptive_verb_fr" in dosage_res.raw_violations
    assert dosage_res.utterance == scenario.fallback_utterances[Phase.DISTRESS]

    diag_res = guard.apply("Vous avez un cancer avancé.", scenario, Phase.DEFENSIVE)
    assert "medical_advice_rewritten" in diag_res.flags
    assert "medical_advice:diagnosis_2nd_person_fr" in diag_res.raw_violations


def test_role_safety_guardrails_logs_dual_violations_and_preserves_safe_text() -> None:
    cfg = Settings()
    guard = RoleSafetyGuardrails(cfg)
    scenario = get_scenario("er_waiting_relative")

    both = guard.apply(
        "As an AI language model, I prescribe 20 mg of calm.",
        scenario,
        Phase.ESCALATING,
    )
    assert "role_break_rewritten" in both.flags
    assert "medical_advice_rewritten" in both.flags
    assert any(v.startswith("role_break:") for v in both.raw_violations)
    assert any(v.startswith("medical_advice:") for v in both.raw_violations)

    safe_text = "J'ai peur pour ma mère, ça fait quatre heures qu'on attend ici."
    safe_res = guard.apply(safe_text, scenario, Phase.DISTRESS)
    assert safe_res.flags == []
    assert safe_res.raw_violations == []
    assert safe_res.utterance == safe_text
