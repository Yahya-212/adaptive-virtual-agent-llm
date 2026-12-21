"""Centralized configuration for reproducible runs (pydantic-settings)."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.schemas import AblationMode, Intent, LLMBackendType


def default_weight_matrix() -> dict[str, dict[str, float]]:
    """Return the locked heuristic weight matrix W from plan section 2.E.1."""
    return {
        "stress": {
            "empathy": -0.15,
            "directivity": 0.10,
            "urgency": 0.15,
            "ambiguity": 0.10,
        },
        "trust": {
            "empathy": 0.15,
            "directivity": -0.10,
            "urgency": -0.05,
            "ambiguity": -0.10,
        },
        "agitation": {
            "empathy": -0.12,
            "directivity": 0.15,
            "urgency": 0.10,
            "ambiguity": 0.05,
        },
    }


def default_intent_biases() -> dict[str, dict[str, float]]:
    """Return per-intent additive biases b_v for stress, trust, and agitation."""
    return {
        Intent.GREETING.value: {"stress": -0.02, "trust": 0.03, "agitation": -0.02},
        Intent.INFORMATION_GIVING.value: {"stress": 0.0, "trust": 0.03, "agitation": -0.02},
        Intent.BAD_NEWS_DELIVERY.value: {"stress": 0.15, "trust": 0.0, "agitation": 0.05},
        Intent.EMPATHIC_STATEMENT.value: {"stress": -0.05, "trust": 0.08, "agitation": -0.05},
        Intent.OPEN_QUESTION.value: {"stress": -0.02, "trust": 0.04, "agitation": -0.02},
        Intent.CLOSED_QUESTION.value: {"stress": 0.0, "trust": 0.0, "agitation": 0.0},
        Intent.REASSURANCE.value: {"stress": -0.05, "trust": 0.05, "agitation": -0.05},
        Intent.DIRECTIVE_COMMAND.value: {"stress": 0.05, "trust": -0.05, "agitation": 0.08},
        Intent.DISMISSIVE.value: {"stress": 0.05, "trust": -0.10, "agitation": 0.08},
        Intent.HOSTILE.value: {"stress": 0.10, "trust": -0.15, "agitation": 0.15},
        Intent.OFF_TOPIC.value: {"stress": 0.02, "trust": -0.04, "agitation": 0.02},
        Intent.OTHER.value: {"stress": 0.0, "trust": 0.0, "agitation": 0.0},
    }


class Settings(BaseSettings):
    """All hyperparameters for the adaptive virtual agent system."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_backend: LLMBackendType = LLMBackendType.MOCK
    model_name: str = "qwen2.5:7b-instruct"
    temperature: float = 0.7
    repeat_penalty: float = 1.2
    seed: int = 42
    timeout_s: float = 30.0
    max_retries: int = 1
    max_utterance_words: int = 60
    max_extracted_facts: int = 2

    # Memory configuration
    short_term_window: int = 6
    max_episodic_events: int = 8
    user_event_saliency_default: float = 0.7
    user_event_saliency_high: float = 0.9
    state_engine_event_saliency: float = 0.7
    escalation_event_saliency: float = 0.85
    de_escalation_event_saliency: float = 0.75
    trust_break_event_saliency: float = 0.85
    llm_extraction_confidence: float = 0.6
    llm_extraction_saliency: float = 0.4
    trust_break_delta_threshold: float = -0.15
    escalation_event_threshold: float = 0.65

    # Input analyzer hyperparameters
    analyzer_type: Literal["rule_based", "learned"] = "rule_based"
    learned_analyzer_model_dir: str = "models/camembert_analyzer"
    learned_analyzer_device: Literal["auto", "cpu", "cuda"] = "auto"

    # Vision perception & late-fusion hyperparameters (Phase 2B)
    vision_enabled: bool = False
    vision_backend: Literal["auto", "onnx", "pytorch", "mock"] = "auto"
    vision_model_dir: str = "models/fer_vit"
    vision_weight: float = 0.25
    vision_gaze_yaw_threshold: float = 0.22
    vision_min_confidence: float = 0.25
    vision_tense_directivity_scale: float = 0.40
    vision_gaze_empathy_penalty: float = 0.35
    vision_warm_empathy_bonus: float = 0.25
    adversative_first_clause_weight: float = 0.5
    adversative_second_clause_weight: float = 1.5
    intensifier_multiplier: float = 1.35
    negation_window_tokens: int = 4
    intensifier_window_tokens: int = 3
    negated_empathy_dismissive_boost: float = 0.35
    negated_pressure_empathy_boost: float = 0.15
    exclamation_directivity_boost: float = 0.20
    all_caps_directivity_boost: float = 0.15
    all_caps_min_length: int = 3
    mixed_positive_threshold: float = 0.15
    mixed_negative_threshold: float = 0.20
    hostile_intent_threshold: float = 0.35
    dismissive_intent_threshold: float = 0.35
    directive_intent_threshold: float = 0.40
    urgency_intent_threshold: float = 0.45
    empathy_intent_threshold: float = 0.25
    reassurance_intent_threshold: float = 0.30
    bad_news_intent_threshold: float = 0.35
    off_topic_intent_threshold: float = 0.40
    greeting_intent_threshold: float = 0.30
    information_intent_threshold: float = 0.30

    # State engine update hyperparameters
    weight_matrix: dict[str, dict[str, float]] = Field(default_factory=default_weight_matrix)
    intent_biases: dict[str, dict[str, float]] = Field(default_factory=default_intent_biases)
    decay_kappa: float = 0.10
    lambda_llm: float = 0.30
    max_turn_delta: float = 0.25
    max_llm_delta: float = 0.10
    epsilon: float = 0.02
    min_dwell_turns: int = 2

    # Phase thresholds (strict priority 1 -> 6)
    escalating_agitation_enter: float = 0.65
    escalating_delta_enter: float = 0.15
    escalating_delta_min_agitation: float = 0.45
    escalating_agitation_exit: float = 0.55

    distress_stress_enter: float = 0.65
    distress_stress_exit: float = 0.57

    defensive_trust_enter: float = 0.35
    defensive_stress_enter: float = 0.45
    defensive_trust_exit: float = 0.42
    defensive_stress_exit: float = 0.38

    stabilized_stress_enter: float = 0.35
    stabilized_agitation_enter: float = 0.30
    stabilized_trust_enter: float = 0.55
    stabilized_stress_exit: float = 0.42
    stabilized_agitation_exit: float = 0.38
    stabilized_trust_exit: float = 0.48

    de_escalating_max_stress: float = 0.65
    de_escalating_max_agitation: float = 0.65
    de_escalating_consecutive_turns: int = 2

    # Guardrails thresholds
    guardrail_high_stress_threshold: float = 0.75
    guardrail_high_agitation_threshold: float = 0.70

    # Experiment & evaluation settings
    ablation_mode: AblationMode = AblationMode.FULL
    use_hysteresis: bool = True
    de_escalation_agitation_target: float = 0.40

    # Server & logging configuration (J2)
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = ""
    session_ttl_min: int = 30
    session_cleanup_interval_s: float = 60.0
    max_sessions: int = 100
    log_dir: str = "logs"

    def config_hash(self) -> str:
        """Return a deterministic 12-character SHA-256 hash of the configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
