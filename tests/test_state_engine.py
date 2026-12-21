"""Unit tests for the deterministic BehavioralStateEngine."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.schemas import EmotionalDelta, EmotionalState, EventType, InputAnalysis, Intent, Phase
from src.state_engine import BehavioralStateEngine


def _make_analysis(
    intent: Intent = Intent.OTHER,
    empathy: float = 0.0,
    directivity: float = 0.0,
    urgency: float = 0.0,
    ambiguity: float = 0.0,
) -> InputAnalysis:
    return InputAnalysis(
        intent=intent,
        empathy_score=empathy,
        directivity_score=directivity,
        urgency_score=urgency,
        ambiguity=ambiguity,
    )


def test_exact_update_formula_with_lambda_zero() -> None:
    cfg = Settings(lambda_llm=0.0)
    init = EmotionalState(stress=0.50, trust=0.40, agitation=0.30)
    base = EmotionalState(stress=0.40, trust=0.50, agitation=0.20)
    engine = BehavioralStateEngine(cfg, init, base)

    # Set an LLM delta that must be ignored because lambda_llm == 0.0.
    engine.set_pending_llm_delta(EmotionalDelta(stress=0.10, trust=-0.10, agitation=0.10))
    res = engine.step(_make_analysis(intent=Intent.OTHER, empathy=1.0))

    # stress: (-0.15 * 1.0) + 0 + 0.10 * (0.40 - 0.50) = -0.16
    assert res.delta.stress == pytest.approx(-0.16, abs=1e-4)
    # trust: (0.15 * 1.0) + 0 + 0.10 * (0.50 - 0.40) = +0.16
    assert res.delta.trust == pytest.approx(0.16, abs=1e-4)
    # agitation: (-0.12 * 1.0) + 0 + 0.10 * (0.20 - 0.30) = -0.13
    assert res.delta.agitation == pytest.approx(-0.13, abs=1e-4)


def test_pending_llm_delta_is_clamped_and_applied_once() -> None:
    cfg = Settings(lambda_llm=0.30, max_llm_delta=0.10, decay_kappa=0.0)
    init = EmotionalState(stress=0.50, trust=0.50, agitation=0.50)
    engine = BehavioralStateEngine(cfg, init, init)

    # Oversized suggestion must be clamped to +0.10 -> contribution = 0.30 * 0.10 = +0.03.
    engine.set_pending_llm_delta(EmotionalDelta(stress=0.90, trust=-0.90, agitation=0.50))
    res1 = engine.step(_make_analysis())
    assert res1.delta.stress == pytest.approx(0.03, abs=1e-4)
    assert res1.delta.trust == pytest.approx(-0.03, abs=1e-4)
    assert res1.delta.agitation == pytest.approx(0.03, abs=1e-4)

    # Second step with no new suggestion must apply zero LLM delta.
    res2 = engine.step(_make_analysis())
    assert res2.delta.stress == pytest.approx(0.0, abs=1e-4)


def test_bounds_and_turn_delta_clamping() -> None:
    cfg = Settings(lambda_llm=0.0, max_turn_delta=0.25)
    init = EmotionalState(stress=0.95, trust=0.05, agitation=0.90)
    engine = BehavioralStateEngine(cfg, init, init)

    res = engine.step(
        _make_analysis(
            intent=Intent.HOSTILE,
            directivity=1.0,
            urgency=1.0,
            ambiguity=1.0,
        )
    )
    assert 0.0 <= res.state_after.stress <= 1.0
    assert 0.0 <= res.state_after.trust <= 1.0
    assert 0.0 <= res.state_after.agitation <= 1.0
    assert res.state_after.stress == 1.0
    assert res.state_after.trust == 0.0
    assert res.state_after.agitation == 1.0


def test_delta_spike_no_immediate_oscillation_with_min_dwell() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0, min_dwell_turns=2, use_hysteresis=True)
    # Start below escalating threshold so a delta spike enters ESCALATING while agitation < 0.55.
    init = EmotionalState(stress=0.40, trust=0.50, agitation=0.26)
    engine = BehavioralStateEngine(cfg, init, init)
    assert engine.phase == Phase.CALM

    # Spike agitation by +0.25 (to 0.51 >= 0.45 with delta >= 0.15) -> enters ESCALATING.
    engine.set_pending_llm_delta(EmotionalDelta())
    step1 = engine.step(_make_analysis(intent=Intent.HOSTILE, directivity=1.0))
    assert step1.state_after.agitation == pytest.approx(0.51, abs=1e-4)
    assert step1.phase_after == Phase.ESCALATING
    assert step1.dwell == 1

    # Neutral turn keeps agitation < 0.55, but dwell < min_dwell_turns (2) prevents immediate drop.
    step2 = engine.step(_make_analysis())
    assert step2.state_after.agitation < cfg.escalating_agitation_exit
    assert step2.phase_after == Phase.ESCALATING
    assert step2.dwell == 2

    # On turn 3, dwell >= 2 AND exit condition holds -> exits ESCALATING cleanly.
    step3 = engine.step(_make_analysis())
    assert step3.phase_after != Phase.ESCALATING


def test_strict_priority_distress_over_de_escalating() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0, use_hysteresis=True)
    # High stress (0.85) dropping slightly over 2 turns must remain in DISTRESS.
    init = EmotionalState(stress=0.90, trust=0.50, agitation=0.30)
    engine = BehavioralStateEngine(cfg, init, init)
    assert engine.phase == Phase.DISTRESS

    s1 = engine.step(_make_analysis(empathy=0.3))
    s2 = engine.step(_make_analysis(empathy=0.3))
    assert s1.state_after.stress >= 0.65
    assert s2.state_after.stress >= 0.65
    assert s2.phase_after == Phase.DISTRESS


def test_de_escalating_requires_two_consecutive_drops() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0, use_hysteresis=True)
    init = EmotionalState(stress=0.55, trust=0.45, agitation=0.48)
    engine = BehavioralStateEngine(cfg, init, init)
    assert engine.phase == Phase.CALM

    # One drop is not enough to enter DE_ESCALATING.
    s1 = engine.step(_make_analysis(empathy=0.4))
    assert s1.delta.stress <= -cfg.epsilon and s1.delta.agitation <= -cfg.epsilon
    assert s1.phase_after == Phase.CALM

    # Second consecutive drop enters DE_ESCALATING and emits DE_ESCALATION event.
    s2 = engine.step(_make_analysis(empathy=0.4))
    assert s2.phase_after == Phase.DE_ESCALATING
    assert any(ev_type == EventType.DE_ESCALATION for ev_type, _, _ in s2.events)


def test_hysteresis_off_exits_immediately_in_band() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0, use_hysteresis=False)
    init = EmotionalState(stress=0.66, trust=0.50, agitation=0.20)
    engine = BehavioralStateEngine(cfg, init, init)
    assert engine.phase == Phase.DISTRESS

    # Push stress to ~0.61: inside hysteresis band [0.57, 0.65).
    step = engine.step(_make_analysis(empathy=0.33))
    assert 0.57 <= step.state_after.stress < 0.65
    # Without hysteresis, phase drops immediately out of DISTRESS.
    assert step.phase_after != Phase.DISTRESS

    # With hysteresis enabled, phase stays in DISTRESS inside [0.57, 0.65).
    cfg_on = Settings(lambda_llm=0.0, decay_kappa=0.0, use_hysteresis=True)
    engine_on = BehavioralStateEngine(cfg_on, init, init)
    step_on = engine_on.step(_make_analysis(empathy=0.33))
    assert step_on.phase_after == Phase.DISTRESS


def test_stabilized_and_defensive_exit_conditions() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0, min_dwell_turns=1, use_hysteresis=True)

    # Stabilized exits if trust drops below 0.48 even when stress & agitation stay low.
    stab_engine = BehavioralStateEngine(
        cfg,
        EmotionalState(stress=0.20, trust=0.56, agitation=0.15),
        EmotionalState(stress=0.20, trust=0.56, agitation=0.15),
    )
    assert stab_engine.phase == Phase.STABILIZED
    s_drop = stab_engine.step(_make_analysis(intent=Intent.DISMISSIVE))
    assert s_drop.state_after.trust < cfg.stabilized_trust_exit
    assert s_drop.phase_after != Phase.STABILIZED

    # Defensive exits if stress drops below 0.38 even when trust stays low.
    def_engine = BehavioralStateEngine(
        cfg,
        EmotionalState(stress=0.46, trust=0.20, agitation=0.20),
        EmotionalState(stress=0.46, trust=0.20, agitation=0.20),
    )
    assert def_engine.phase == Phase.DEFENSIVE
    s_calm = def_engine.step(_make_analysis(empathy=0.8))
    assert s_calm.state_after.stress < cfg.defensive_stress_exit
    assert s_calm.phase_after != Phase.DEFENSIVE


def test_trust_break_and_escalation_events_emitted() -> None:
    cfg = Settings(lambda_llm=0.0, decay_kappa=0.0)
    engine = BehavioralStateEngine(
        cfg,
        EmotionalState(stress=0.50, trust=0.50, agitation=0.55),
        EmotionalState(stress=0.50, trust=0.50, agitation=0.55),
    )
    res = engine.step(_make_analysis(intent=Intent.HOSTILE, directivity=1.0, urgency=0.5))
    event_types = {ev[0] for ev in res.events}
    assert EventType.ESCALATION in event_types
    assert EventType.TRUST_BREAK in event_types
    assert EventType.PHASE_CHANGE in event_types
