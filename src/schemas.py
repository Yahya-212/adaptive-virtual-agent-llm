"""Pydantic v2 data contracts and closed vocabularies for the adaptive virtual agent."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Intent(StrEnum):
    """Closed set of learner utterance intents."""

    GREETING = "greeting"
    INFORMATION_GIVING = "information_giving"
    BAD_NEWS_DELIVERY = "bad_news_delivery"
    EMPATHIC_STATEMENT = "empathic_statement"
    OPEN_QUESTION = "open_question"
    CLOSED_QUESTION = "closed_question"
    REASSURANCE = "reassurance"
    DIRECTIVE_COMMAND = "directive_command"
    DISMISSIVE = "dismissive"
    HOSTILE = "hostile"
    OFF_TOPIC = "off_topic"
    OTHER = "other"


class FacialExpression(StrEnum):
    """Closed vocabulary of facial expressions for avatar rendering and Unity mapping."""

    NEUTRAL = "neutral"
    SAD = "sad"
    ANXIOUS = "anxious"
    FEARFUL = "fearful"
    ANGRY = "angry"
    FRUSTRATED = "frustrated"
    CONFUSED = "confused"
    TEARFUL = "tearful"
    RELIEVED = "relieved"


class Gaze(StrEnum):
    """Closed vocabulary of gaze directions."""

    DIRECT = "direct"
    AVERTED = "averted"
    DOWN = "down"
    WANDERING = "wandering"


class Posture(StrEnum):
    """Closed vocabulary of body postures."""

    OPEN = "open"
    CLOSED = "closed"
    TENSE = "tense"
    SLUMPED = "slumped"
    LEANING_FORWARD = "leaning_forward"
    WITHDRAWN = "withdrawn"


class Gesture(StrEnum):
    """Closed vocabulary of hand/body gestures."""

    NONE = "none"
    NODDING = "nodding"
    HEAD_SHAKE = "head_shake"
    ARMS_CROSSED = "arms_crossed"
    HANDS_ON_FACE = "hands_on_face"
    FIDGETING = "fidgeting"
    POINTING = "pointing"
    HAND_RAISED_STOP = "hand_raised_stop"


class VoiceTone(StrEnum):
    """Closed vocabulary of vocal tones."""

    SOFT = "soft"
    HESITANT = "hesitant"
    TREMBLING = "trembling"
    FLAT = "flat"
    RAISED = "raised"
    SHARP = "sharp"


class Phase(StrEnum):
    """Operational interactional phases ordered by strict priority (1 -> 6)."""

    ESCALATING = "escalating"
    DISTRESS = "distress"
    DEFENSIVE = "defensive"
    STABILIZED = "stabilized"
    DE_ESCALATING = "de_escalating"
    CALM = "calm"


class EventType(StrEnum):
    """Types of events recorded in episodic memory."""

    USER_STATEMENT = "user_statement"
    SCENARIO_FACT = "scenario_fact"
    ESCALATION = "escalation"
    DE_ESCALATION = "de_escalation"
    PHASE_CHANGE = "phase_change"
    TRUST_BREAK = "trust_break"
    LLM_FACT = "llm_fact"


class AblationMode(StrEnum):
    """Experimental ablation configurations."""

    LLM_ONLY = "llm_only"
    HYBRID_NO_MEMORY = "hybrid_no_memory"
    FULL = "full"
    FULL_LEARNED = "full_learned"


class LLMBackendType(StrEnum):
    """Supported LLM backend identifiers."""

    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"
    MOCK = "mock"


MemorySource = Literal["user", "scenario", "state_engine", "llm_extraction"]


class EmotionalState(BaseModel):
    """Continuous affective state bounded on [0, 1]."""

    stress: float = Field(ge=0.0, le=1.0)
    trust: float = Field(ge=0.0, le=1.0)
    agitation: float = Field(ge=0.0, le=1.0)


class EmotionalDelta(BaseModel):
    """Signed delta applied to continuous emotional state dimensions."""

    stress: float = 0.0
    trust: float = 0.0
    agitation: float = 0.0


class SelfReport(BaseModel):
    """LLM self-reported state and phase (required only in llm_only ablation mode)."""

    state: EmotionalState
    phase: Phase


class InputAnalysis(BaseModel):
    """Structured analysis of a single learner utterance."""

    intent: Intent
    empathy_score: float = Field(ge=0.0, le=1.0)
    directivity_score: float = Field(ge=0.0, le=1.0)
    urgency_score: float = Field(ge=0.0, le=1.0)
    ambiguity: float = Field(ge=0.0, le=1.0)
    is_mixed: bool = False
    matched_cues: list[str] = Field(default_factory=list)


class NonVerbalCues(BaseModel):
    """Non-verbal avatar cues using closed vocabularies."""

    facial_expression: FacialExpression
    gaze: Gaze
    posture: Posture
    gesture: Gesture
    voice_tone: VoiceTone
    intensity: float = Field(ge=0.0, le=1.0)


class MemoryEvent(BaseModel):
    """Typed episodic memory entry distinguishing facts from interpretations."""

    event_id: int
    turn: int
    type: EventType
    description: str
    source: MemorySource
    confidence: float = Field(ge=0.0, le=1.0)
    saliency: float = Field(ge=0.0, le=1.0)


class LLMRawOutput(BaseModel):
    """JSON schema that the LLM must produce on each turn."""

    utterance: str
    non_verbal: NonVerbalCues
    delta_suggestion: EmotionalDelta = Field(default_factory=EmotionalDelta)
    extracted_facts: list[str] = Field(default_factory=list)
    self_report: SelfReport | None = None


class AgentTurnOutput(BaseModel):
    """Final validated payload sent to clients (UI / Unity)."""

    turn: int
    utterance: str
    non_verbal: NonVerbalCues
    state: EmotionalState
    phase: Phase
    phase_changed: bool
    guardrail_flags: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    latency_ms: dict[str, float] = Field(default_factory=dict)


class TurnExchange(BaseModel):
    """Single completed learner-agent exchange stored in short-term memory."""

    turn: int
    learner_text: str
    agent_utterance: str


class OutputGuardrailResult(BaseModel):
    """Outcome of OutputGuardrails, including raw violations logged before correction."""

    output: LLMRawOutput
    raw_violations: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class RoleSafetyResult(BaseModel):
    """Outcome of RoleSafetyGuardrails, including raw violations logged before rewriting."""

    utterance: str
    raw_violations: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class LearnerExpression(StrEnum):
    """FER2013 facial expression classes estimated from the learner's webcam."""

    ANGRY = "angry"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


class LearnerAffect(BaseModel):
    """Estimated learner non-verbal affect (computed locally in memory; no images stored)."""

    expression: LearnerExpression = LearnerExpression.NEUTRAL
    gaze_averted: bool = False
    tension_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    face_detected: bool = False
    source: Literal["onnx", "pytorch", "mock", "fallback"] = "fallback"


class TurnTrace(BaseModel):
    """Full diagnostic trace for a single turn (used by logging and offline evaluation)."""

    turn_output: AgentTurnOutput
    input_analysis: InputAnalysis
    state_before: EmotionalState
    state_after: EmotionalState
    delta: EmotionalDelta
    phase_before: Phase
    phase_after: Phase
    raw_non_verbal: NonVerbalCues
    raw_utterance: str
    raw_violations: list[str] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    llm_attempts: int = 1
    json_valid_first_try: bool = True
    learner_affect: LearnerAffect | None = None
