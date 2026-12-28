"""Two-layer guardrails: OutputGuardrails (schema & coherence) and RoleSafetyGuardrails."""

from __future__ import annotations

import json
import re

from src.config import Settings
from src.scenarios import ScenarioSpec
from src.schemas import (
    EmotionalDelta,
    EmotionalState,
    FacialExpression,
    Gesture,
    LLMRawOutput,
    NonVerbalCues,
    OutputGuardrailResult,
    Phase,
    Posture,
    RoleSafetyResult,
    VoiceTone,
)

# Role-break regexes (French and English) for an agent playing a patient or relative.
_ROLE_BREAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ai_identity_fr",
        re.compile(
            r"\b(?:en tant qu['’]?\s*(?:ia|intelligence artificielle|modele de langage|assistant)"
            r"|je suis une?\s*(?:ia|intelligence artificielle"
            r"|assistant(?:e)?\s*(?:virtuel(?:le)?|ia)?|chatbot|programme)"
            r"|mes instructions systeme|mon prompt|mon entrainement)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "ai_identity_en",
        re.compile(
            r"\b(?:as an ai|i am an ai|language model|virtual assistant|system prompt)\b",
            flags=re.IGNORECASE,
        ),
    ),
)

# Prescriptive medical advice / dosage / 2nd-person diagnosis regexes (French and English).
_MEDICAL_ADVICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dosage",
        re.compile(
            r"\b\d+(?:[.,]\d+)?\s*(?:mg|ml|mcg|µg|ug|g|cp|comprimes?|gouttes?)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "prescriptive_verb_fr",
        re.compile(
            r"\b(?:prenez|arretez votre traitement|modifiez votre dose|doublez la dose"
            r"|je vous prescris|je vous conseille de prendre|je vous recommande de prendre"
            r"|il faut prendre|vous devez prendre)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "diagnosis_2nd_person_fr",
        re.compile(
            r"\b(?:vous souffrez d['’un]|vous avez (?:probablement |surement |un )?"
            r"(?:cancer|tumeur|infarctus|diabete|pneumonie|avc|depression))\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "prescriptive_en",
        re.compile(
            r"\b(?:take \d+|stop your medication|i prescribe"
            r"|you have cancer|you are diagnosed with)\b",
            flags=re.IGNORECASE,
        ),
    ),
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class OutputGuardrails:
    """Layer 1: strict Pydantic validation, delta clamping, length cap, non-verbal coherence."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    def validate_json(self, raw_json: str, require_self_report: bool = False) -> LLMRawOutput:
        """Parse and validate raw JSON string against ``LLMRawOutput``."""
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc

        parsed = LLMRawOutput.model_validate(payload)
        if require_self_report and parsed.self_report is None:
            raise ValueError("Missing required 'self_report' field in llm_only mode.")
        return parsed

    def check_nonverbal_coherence(
        self,
        non_verbal: NonVerbalCues,
        state: EmotionalState,
        phase: Phase,
    ) -> list[str]:
        """Return all state/phase <-> non-verbal coherence violations without modifying cues."""
        violations: list[str] = []
        cfg = self.config

        if state.stress > cfg.guardrail_high_stress_threshold:
            if non_verbal.facial_expression == FacialExpression.RELIEVED:
                violations.append("high_stress_forbids_relieved_expression")
            if non_verbal.posture == Posture.OPEN:
                violations.append("high_stress_forbids_open_posture")
            if non_verbal.gesture == Gesture.NODDING:
                violations.append("high_stress_forbids_nodding_gesture")

        if state.agitation > cfg.guardrail_high_agitation_threshold:
            if non_verbal.voice_tone in {VoiceTone.SOFT, VoiceTone.FLAT}:
                violations.append(f"high_agitation_forbids_{non_verbal.voice_tone.value}_voice")

        if phase == Phase.STABILIZED:
            if non_verbal.facial_expression == FacialExpression.ANGRY:
                violations.append("stabilized_forbids_angry_expression")
            if non_verbal.gesture == Gesture.POINTING:
                violations.append("stabilized_forbids_pointing_gesture")
            if non_verbal.voice_tone in {VoiceTone.RAISED, VoiceTone.SHARP}:
                violations.append(f"stabilized_forbids_{non_verbal.voice_tone.value}_voice")

        if phase == Phase.ESCALATING:
            if non_verbal.facial_expression == FacialExpression.RELIEVED:
                violations.append("escalating_forbids_relieved_expression")
            if non_verbal.gesture == Gesture.NODDING:
                violations.append("escalating_forbids_nodding_gesture")

        return violations

    def _repair_nonverbal_cues(
        self,
        non_verbal: NonVerbalCues,
        state: EmotionalState,
        phase: Phase,
    ) -> NonVerbalCues:
        """Repair only the violating non-verbal fields, preserving all other valid cues."""
        cfg = self.config
        repaired = non_verbal.model_copy(deep=True)
        high_stress = state.stress > cfg.guardrail_high_stress_threshold

        if high_stress:
            if repaired.facial_expression == FacialExpression.RELIEVED:
                repaired.facial_expression = FacialExpression.ANXIOUS
            if repaired.posture == Posture.OPEN:
                repaired.posture = Posture.CLOSED
            if repaired.gesture == Gesture.NODDING:
                repaired.gesture = Gesture.FIDGETING

        if state.agitation > cfg.guardrail_high_agitation_threshold:
            if repaired.voice_tone in {VoiceTone.SOFT, VoiceTone.FLAT}:
                repaired.voice_tone = VoiceTone.TREMBLING if high_stress else VoiceTone.SHARP

        if phase == Phase.STABILIZED:
            if repaired.facial_expression == FacialExpression.ANGRY:
                repaired.facial_expression = FacialExpression.NEUTRAL
            if repaired.gesture == Gesture.POINTING:
                repaired.gesture = Gesture.NONE
            if repaired.voice_tone in {VoiceTone.RAISED, VoiceTone.SHARP}:
                repaired.voice_tone = VoiceTone.SOFT

        if phase == Phase.ESCALATING:
            if repaired.facial_expression == FacialExpression.RELIEVED:
                repaired.facial_expression = FacialExpression.ANXIOUS
            if repaired.gesture == Gesture.NODDING:
                repaired.gesture = Gesture.FIDGETING

        return repaired

    def apply(
        self,
        raw_output: LLMRawOutput,
        state: EmotionalState,
        phase: Phase,
    ) -> OutputGuardrailResult:
        """Apply output guardrails while preserving raw violation logs prior to correction."""
        cfg = self.config
        flags: list[str] = []
        raw_violations: list[str] = []

        # 1. Clamp LLM delta suggestion.
        limit = cfg.max_llm_delta
        raw_delta = raw_output.delta_suggestion
        clamped_delta = EmotionalDelta(
            stress=_clamp(raw_delta.stress, -limit, limit),
            trust=_clamp(raw_delta.trust, -limit, limit),
            agitation=_clamp(raw_delta.agitation, -limit, limit),
        )
        if clamped_delta != raw_delta:
            raw_violations.append("delta_out_of_bounds")
            flags.append("delta_clamped")

        # 2. Truncate overly long utterances.
        utterance = raw_output.utterance.strip()
        words = utterance.split()
        if len(words) > cfg.max_utterance_words:
            utterance = " ".join(words[: cfg.max_utterance_words]).rstrip(",;:") + "…"
            raw_violations.append("utterance_exceeds_max_words")
            flags.append("utterance_truncated")

        # 3. Cap extracted facts list.
        extracted_facts = [
            f.strip() for f in raw_output.extracted_facts if f and f.strip()
        ][: cfg.max_extracted_facts]

        # 4. Check non-verbal coherence and log all raw violations before correction.
        nv_violations = self.check_nonverbal_coherence(raw_output.non_verbal, state, phase)
        non_verbal = raw_output.non_verbal
        if nv_violations:
            raw_violations.extend(nv_violations)
            non_verbal = self._repair_nonverbal_cues(raw_output.non_verbal, state, phase)
            flags.append("nonverbal_corrected")

        sanitized = LLMRawOutput(
            utterance=utterance,
            non_verbal=non_verbal,
            delta_suggestion=clamped_delta,
            extracted_facts=extracted_facts,
            self_report=raw_output.self_report,
        )
        return OutputGuardrailResult(
            output=sanitized,
            raw_violations=raw_violations,
            flags=flags,
        )


class RoleSafetyGuardrails:
    """Layer 2: maintains patient/relative persona and blocks prescriptive medical output."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    def apply(
        self,
        utterance: str,
        scenario: ScenarioSpec,
        phase: Phase,
    ) -> RoleSafetyResult:
        """Inspect utterance for role breaks and medical advice; rewrite if violated."""
        raw_violations: list[str] = []
        flags: list[str] = []

        role_broken = False
        for name, pattern in _ROLE_BREAK_PATTERNS:
            if pattern.search(utterance):
                raw_violations.append(f"role_break:{name}")
                role_broken = True

        medical_unsafe = False
        for name, pattern in _MEDICAL_ADVICE_PATTERNS:
            if pattern.search(utterance):
                raw_violations.append(f"medical_advice:{name}")
                medical_unsafe = True

        safe_utterance = utterance
        if role_broken:
            flags.append("role_break_rewritten")
            safe_utterance = scenario.fallback_utterances[phase]
        if medical_unsafe:
            flags.append("medical_advice_rewritten")
            safe_utterance = scenario.fallback_utterances[phase]

        return RoleSafetyResult(
            utterance=safe_utterance,
            raw_violations=raw_violations,
            flags=flags,
        )
