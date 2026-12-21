"""Single-turn orchestration pipeline following the non-circular order in plan section 1.1."""

from __future__ import annotations

import asyncio
import time

from src.config import Settings
from src.guardrails import OutputGuardrails, RoleSafetyGuardrails
from src.input_analyzer import (
    BaseInputAnalyzer,
    create_input_analyzer,
    extract_user_facts,
    fuse_learner_affect,
)
from src.llm_agent import LLMAgent, PromptContext, create_llm_backend
from src.memory import ConversationMemory
from src.scenarios import ScenarioSpec
from src.schemas import (
    AblationMode,
    AgentTurnOutput,
    EmotionalDelta,
    EventType,
    InputAnalysis,
    Intent,
    LearnerAffect,
    TurnTrace,
)
from src.state_engine import BehavioralStateEngine


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


class TurnPipeline:
    """Executes one complete learner -> virtual patient turn without circularity.

    Order of execution (plan section 1.1):
    1. Input Analyzer (deterministic rules in MVP) -> ``InputAnalysis``
    2. State Engine: deterministic update using ``InputAnalysis`` + previous LLM delta (λ)
    3. Phase resolution (strict priority + hysteresis + dwell)
    4. Memory update with established facts (user/scenario) and engine interpretations
    5. LLM Agent (1 call/turn) conditioned on the NEW state, NEW phase, and capped memory
    6. Output Guardrails (schema + coherence) -> Role & Safety Guardrails
    7. Store clamped ``delta_suggestion`` for turn t+1 and append short-term exchange
    """

    def __init__(
        self,
        config: Settings,
        scenario: ScenarioSpec,
        analyzer: BaseInputAnalyzer | None = None,
        llm_agent: LLMAgent | None = None,
    ) -> None:
        self.config = config
        self.scenario = scenario
        self.analyzer = analyzer or create_input_analyzer(
            config,
            force_learned=(config.ablation_mode == AblationMode.FULL_LEARNED),
        )
        self.output_guardrails = OutputGuardrails(config)
        self.role_safety_guardrails = RoleSafetyGuardrails(config)
        self.llm_agent = llm_agent or LLMAgent(
            config=config,
            backend=create_llm_backend(config),
            output_guardrails=self.output_guardrails,
        )
        self.engine = BehavioralStateEngine(
            config=config,
            initial_state=scenario.initial_state,
            baseline_state=scenario.baseline_state,
        )
        self.memory = ConversationMemory(config=config, scenario_facts=scenario.scenario_facts)
        self.turn_count: int = 0

    def reset(self) -> None:
        """Reset pipeline state, memory, and turn counter to scenario initial values."""
        self.engine.reset(self.scenario.initial_state, self.scenario.baseline_state)
        self.memory.reset(self.scenario.scenario_facts)
        self.turn_count = 0

    async def process_turn(
        self,
        learner_text: str,
        learner_affect: LearnerAffect | None = None,
    ) -> TurnTrace:
        """Execute a single conversational turn and return its full diagnostic trace."""
        t_total = time.perf_counter()
        turn = self.turn_count + 1
        self.turn_count = turn
        mode = self.config.ablation_mode

        # 1. Input Analyzer + optional late fusion with webcam LearnerAffect.
        t_analyzer = time.perf_counter()
        if mode == AblationMode.LLM_ONLY:
            analysis = InputAnalysis(
                intent=Intent.OTHER,
                empathy_score=0.0,
                directivity_score=0.0,
                urgency_score=0.0,
                ambiguity=0.0,
                is_mixed=False,
                matched_cues=[],
            )
        else:
            analysis = self.analyzer.analyze(learner_text)
            if learner_affect is not None:
                analysis = fuse_learner_affect(analysis, learner_affect, self.config)
        analyzer_ms = _ms_since(t_analyzer)

        # 2 & 3. State Engine update + phase resolution (bypassed in llm_only mode).
        t_engine = time.perf_counter()
        state_before = self.engine.state.model_copy(deep=True)
        phase_before = self.engine.phase

        if mode == AblationMode.LLM_ONLY:
            state_after = state_before.model_copy(deep=True)
            phase_after = phase_before
            delta = EmotionalDelta()
            phase_changed = False
            engine_events: list[tuple[EventType, str, float]] = []
        else:
            step_result = self.engine.step(analysis)
            state_after = step_result.state_after
            phase_after = step_result.phase_after
            delta = step_result.delta
            phase_changed = step_result.phase_changed
            engine_events = step_result.events

            # 4. Record observed user facts and engine interpretations in episodic memory.
            if mode in {AblationMode.FULL, AblationMode.FULL_LEARNED}:
                for fact_desc, saliency in extract_user_facts(learner_text, analysis, self.config):
                    self.memory.add_event(
                        turn=turn,
                        event_type=EventType.USER_STATEMENT,
                        description=fact_desc,
                        source="user",
                        confidence=1.0,
                        saliency=saliency,
                    )
                for ev_type, ev_desc, ev_sal in engine_events:
                    self.memory.add_event(
                        turn=turn,
                        event_type=ev_type,
                        description=ev_desc,
                        source="state_engine",
                        confidence=1.0,
                        saliency=ev_sal,
                    )
        engine_ms = _ms_since(t_engine)

        # 5. LLM Agent conditioned on the NEW state, NEW phase, and capped memory.
        t_llm = time.perf_counter()
        memory_context = self.memory.format_for_prompt(
            include_episodic=(mode in {AblationMode.FULL, AblationMode.FULL_LEARNED}),
        )
        prompt_ctx = PromptContext(
            scenario=self.scenario,
            state=state_after,
            phase=phase_after,
            memory_context=memory_context,
            learner_text=learner_text,
            ablation_mode=mode,
            turn=turn,
        )
        llm_result = await self.llm_agent.generate(prompt_ctx)
        raw_llm = llm_result.raw_output
        llm_ms = _ms_since(t_llm)

        # Preserve raw outputs before any guardrail correction.
        raw_non_verbal = raw_llm.non_verbal.model_copy(deep=True)
        raw_utterance = raw_llm.utterance

        # 6. Two-layer guardrails.
        t_guardrails = time.perf_counter()
        raw_violations: list[str] = []
        guardrail_flags: list[str] = []

        if mode == AblationMode.LLM_ONLY and raw_llm.self_report is not None:
            reported_state = raw_llm.self_report.state
            reported_phase = raw_llm.self_report.phase
            state_after = reported_state
            phase_after = reported_phase
            delta = EmotionalDelta(
                stress=round(reported_state.stress - state_before.stress, 4),
                trust=round(reported_state.trust - state_before.trust, 4),
                agitation=round(reported_state.agitation - state_before.agitation, 4),
            )
            phase_changed = phase_after != phase_before
            self.engine.state = state_after.model_copy(deep=True)
            self.engine.phase = phase_after

            # In llm_only, log coherence violations without rewriting non-verbal cues.
            nv_violations = self.output_guardrails.check_nonverbal_coherence(
                raw_llm.non_verbal, state_after, phase_after
            )
            raw_violations.extend(nv_violations)
            final_utterance = raw_llm.utterance.strip()
            final_non_verbal = raw_llm.non_verbal
        else:
            out_res = self.output_guardrails.apply(raw_llm, state_after, phase_after)
            raw_violations.extend(out_res.raw_violations)
            guardrail_flags.extend(out_res.flags)

            role_res = self.role_safety_guardrails.apply(
                out_res.output.utterance, self.scenario, phase_after
            )
            raw_violations.extend(role_res.raw_violations)
            guardrail_flags.extend(role_res.flags)

            final_utterance = role_res.utterance
            final_non_verbal = out_res.output.non_verbal

            # 7a. Pass clamped delta_suggestion to turn t+1.
            self.engine.set_pending_llm_delta(out_res.output.delta_suggestion)

            # 7b. Store LLM-extracted facts as lower-confidence interpretations.
            if mode in {AblationMode.FULL, AblationMode.FULL_LEARNED}:
                for fact in out_res.output.extracted_facts:
                    self.memory.add_event(
                        turn=turn,
                        event_type=EventType.LLM_FACT,
                        description=fact,
                        source="llm_extraction",
                        confidence=self.config.llm_extraction_confidence,
                        saliency=self.config.llm_extraction_saliency,
                    )
        guardrails_ms = _ms_since(t_guardrails)

        # 7c. Record completed turn exchange in short-term memory.
        self.memory.add_turn(turn=turn, learner_text=learner_text, agent_utterance=final_utterance)

        total_ms = _ms_since(t_total)
        turn_output = AgentTurnOutput(
            turn=turn,
            utterance=final_utterance,
            non_verbal=final_non_verbal,
            state=state_after,
            phase=phase_after,
            phase_changed=phase_changed,
            guardrail_flags=guardrail_flags,
            fallback_used=llm_result.fallback_used,
            latency_ms={
                "analyzer": analyzer_ms,
                "engine": engine_ms,
                "llm": llm_ms,
                "guardrails": guardrails_ms,
                "total": total_ms,
            },
        )

        return TurnTrace(
            turn_output=turn_output,
            input_analysis=analysis,
            state_before=state_before,
            state_after=state_after,
            delta=delta,
            phase_before=phase_before,
            phase_after=phase_after,
            raw_non_verbal=raw_non_verbal,
            raw_utterance=raw_utterance,
            raw_violations=raw_violations,
            guardrail_flags=guardrail_flags,
            llm_attempts=llm_result.attempts,
            json_valid_first_try=llm_result.json_valid_first_try,
            learner_affect=learner_affect,
        )

    def process_turn_sync(
        self,
        learner_text: str,
        learner_affect: LearnerAffect | None = None,
    ) -> TurnTrace:
        """Synchronous helper wrapping ``process_turn`` for scripts and unit tests."""
        return asyncio.run(self.process_turn(learner_text, learner_affect=learner_affect))
