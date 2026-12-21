"""Deterministic behavioral state engine with strict phase priority and hysteresis."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.config import Settings
from src.schemas import EmotionalDelta, EmotionalState, EventType, InputAnalysis, Phase

PRIORITY_ORDER: tuple[Phase, ...] = (
    Phase.ESCALATING,
    Phase.DISTRESS,
    Phase.DEFENSIVE,
    Phase.STABILIZED,
    Phase.DE_ESCALATING,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class StateStepResult(BaseModel):
    """Result returned by a single deterministic state engine transition."""

    state_before: EmotionalState
    state_after: EmotionalState
    delta: EmotionalDelta
    phase_before: Phase
    phase_after: Phase
    phase_changed: bool
    dwell: int
    events: list[tuple[EventType, str, float]] = Field(default_factory=list)


class BehavioralStateEngine:
    """Updates continuous affective state (stress, trust, agitation) and resolves phase.

    When ``config.lambda_llm == 0.0``, transitions are 100% deterministic with respect to
    ``InputAnalysis`` and completely independent of LLM outputs.
    """

    def __init__(
        self,
        config: Settings,
        initial_state: EmotionalState,
        baseline_state: EmotionalState,
    ) -> None:
        self.config = config
        self.state = initial_state.model_copy(deep=True)
        self.baseline = baseline_state.model_copy(deep=True)
        self.delta_history: list[EmotionalDelta] = []
        self.pending_llm_delta = EmotionalDelta()
        self.phase: Phase = self._resolve_initial_phase(self.state)
        self.dwell: int = 1

    def _resolve_initial_phase(self, state: EmotionalState) -> Phase:
        zero_delta = EmotionalDelta()
        for phase in PRIORITY_ORDER:
            if phase == Phase.DE_ESCALATING:
                continue
            if self._entry_condition(phase, state, zero_delta):
                return phase
        return Phase.CALM

    def _clamp_llm_delta(self, delta: EmotionalDelta) -> EmotionalDelta:
        limit = self.config.max_llm_delta
        return EmotionalDelta(
            stress=_clamp(delta.stress, -limit, limit),
            trust=_clamp(delta.trust, -limit, limit),
            agitation=_clamp(delta.agitation, -limit, limit),
        )

    def set_pending_llm_delta(self, delta: EmotionalDelta) -> None:
        """Store clamped LLM delta suggestion to be applied on the next turn (t + 1)."""
        self.pending_llm_delta = self._clamp_llm_delta(delta)

    def _is_de_escalating_entry(self, state: EmotionalState, current_delta: EmotionalDelta) -> bool:
        needed = self.config.de_escalating_consecutive_turns
        if len(self.delta_history) + 1 < needed:
            return False
        if (
            state.stress >= self.config.de_escalating_max_stress
            or state.agitation >= self.config.de_escalating_max_agitation
        ):
            return False
        recent = [*self.delta_history[-(needed - 1) :], current_delta]
        eps = self.config.epsilon
        return all(d.stress <= -eps and d.agitation <= -eps for d in recent)

    def _entry_condition(
        self,
        phase: Phase,
        state: EmotionalState,
        delta: EmotionalDelta,
    ) -> bool:
        cfg = self.config
        if phase == Phase.ESCALATING:
            return state.agitation >= cfg.escalating_agitation_enter or (
                delta.agitation >= cfg.escalating_delta_enter
                and state.agitation >= cfg.escalating_delta_min_agitation
            )
        if phase == Phase.DISTRESS:
            return state.stress >= cfg.distress_stress_enter
        if phase == Phase.DEFENSIVE:
            return (
                state.trust < cfg.defensive_trust_enter
                and state.stress >= cfg.defensive_stress_enter
            )
        if phase == Phase.STABILIZED:
            return (
                state.stress < cfg.stabilized_stress_enter
                and state.agitation < cfg.stabilized_agitation_enter
                and state.trust >= cfg.stabilized_trust_enter
            )
        if phase == Phase.DE_ESCALATING:
            return self._is_de_escalating_entry(state, delta)
        return True

    def _exit_condition(
        self,
        phase: Phase,
        state: EmotionalState,
        delta: EmotionalDelta,
    ) -> bool:
        cfg = self.config
        if phase == Phase.ESCALATING:
            return state.agitation < cfg.escalating_agitation_exit
        if phase == Phase.DISTRESS:
            return state.stress < cfg.distress_stress_exit
        if phase == Phase.DEFENSIVE:
            return (
                state.trust >= cfg.defensive_trust_exit
                or state.stress < cfg.defensive_stress_exit
            )
        if phase == Phase.STABILIZED:
            return (
                state.stress >= cfg.stabilized_stress_exit
                or state.agitation >= cfg.stabilized_agitation_exit
                or state.trust < cfg.stabilized_trust_exit
            )
        if phase == Phase.DE_ESCALATING:
            eps = cfg.epsilon
            return delta.stress >= eps or delta.agitation >= eps
        return False

    def _resolve_phase(
        self,
        new_state: EmotionalState,
        delta: EmotionalDelta,
    ) -> Phase:
        cfg = self.config
        if not cfg.use_hysteresis:
            for candidate in PRIORITY_ORDER:
                if self._entry_condition(candidate, new_state, delta):
                    return candidate
            return Phase.CALM

        for candidate in PRIORITY_ORDER:
            if candidate == self.phase:
                is_active = (
                    not self._exit_condition(candidate, new_state, delta)
                    or self.dwell < cfg.min_dwell_turns
                )
            else:
                is_active = self._entry_condition(candidate, new_state, delta)

            if is_active:
                return candidate

        return Phase.CALM

    def step(self, analysis: InputAnalysis) -> StateStepResult:
        """Advance state and phase by one turn using InputAnalysis and previous LLM delta."""
        cfg = self.config
        state_before = self.state.model_copy(deep=True)
        phase_before = self.phase

        features = {
            "empathy": analysis.empathy_score,
            "directivity": analysis.directivity_score,
            "urgency": analysis.urgency_score,
            "ambiguity": analysis.ambiguity,
        }
        intent_bias = cfg.intent_biases.get(analysis.intent.value, {})
        llm_delta = self._clamp_llm_delta(self.pending_llm_delta)

        raw_deltas: dict[str, float] = {}
        new_values: dict[str, float] = {}
        actual_deltas: dict[str, float] = {}

        for dim in ("stress", "trust", "agitation"):
            weights = cfg.weight_matrix[dim]
            input_term = sum(weights[feat] * features[feat] for feat in features)
            bias_term = intent_bias.get(dim, 0.0)
            prev_val = getattr(state_before, dim)
            base_val = getattr(self.baseline, dim)
            decay_term = cfg.decay_kappa * (base_val - prev_val)
            llm_term = cfg.lambda_llm * getattr(llm_delta, dim)

            delta_val = _clamp(
                input_term + bias_term + decay_term + llm_term,
                -cfg.max_turn_delta,
                cfg.max_turn_delta,
            )
            next_val = _clamp(prev_val + delta_val, 0.0, 1.0)
            raw_deltas[dim] = delta_val
            new_values[dim] = round(next_val, 4)
            actual_deltas[dim] = round(next_val - prev_val, 4)

        state_after = EmotionalState(**new_values)
        delta = EmotionalDelta(**actual_deltas)

        # Resolve phase before appending current delta so de_escalating checks previous turns.
        phase_after = self._resolve_phase(state_after, delta)
        phase_changed = phase_after != phase_before
        new_dwell = 1 if phase_changed else self.dwell + 1

        self.delta_history.append(delta)
        self.state = state_after
        self.phase = phase_after
        self.dwell = new_dwell
        # Reset pending LLM delta so it is never accidentally applied twice.
        self.pending_llm_delta = EmotionalDelta()

        events: list[tuple[EventType, str, float]] = []
        if phase_changed:
            events.append(
                (
                    EventType.PHASE_CHANGE,
                    f"Phase changed from {phase_before.value} to {phase_after.value}",
                    cfg.state_engine_event_saliency,
                )
            )
        if (
            state_after.agitation >= cfg.escalation_event_threshold
            and state_before.agitation < cfg.escalation_event_threshold
        ):
            events.append(
                (
                    EventType.ESCALATION,
                    f"Agitation crossed escalation threshold ({state_after.agitation:.2f})",
                    cfg.escalation_event_saliency,
                )
            )
        if phase_after == Phase.DE_ESCALATING and phase_before != Phase.DE_ESCALATING:
            events.append(
                (
                    EventType.DE_ESCALATION,
                    "Sustained decrease in stress and agitation detected",
                    cfg.de_escalation_event_saliency,
                )
            )
        if delta.trust <= cfg.trust_break_delta_threshold:
            events.append(
                (
                    EventType.TRUST_BREAK,
                    f"Sharp drop in trust detected (delta={delta.trust:+.2f})",
                    cfg.trust_break_event_saliency,
                )
            )

        return StateStepResult(
            state_before=state_before,
            state_after=state_after,
            delta=delta,
            phase_before=phase_before,
            phase_after=phase_after,
            phase_changed=phase_changed,
            dwell=new_dwell,
            events=events,
        )

    def reset(self, initial_state: EmotionalState, baseline_state: EmotionalState) -> None:
        """Reset engine to a clean initial state."""
        self.state = initial_state.model_copy(deep=True)
        self.baseline = baseline_state.model_copy(deep=True)
        self.delta_history.clear()
        self.pending_llm_delta = EmotionalDelta()
        self.phase = self._resolve_initial_phase(self.state)
        self.dwell = 1
