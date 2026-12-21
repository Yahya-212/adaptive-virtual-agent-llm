"""Unit tests for LLMAgent (MockBackend, retry, fallback) and TurnPipeline orchestration."""

from __future__ import annotations

import json

import httpx
import pytest

from src.config import Settings
from src.llm_agent import (
    BaseLLMBackend,
    LLMAgent,
    MockBackend,
    OllamaBackend,
    OpenAICompatibleBackend,
    PromptContext,
)
from src.pipeline import TurnPipeline
from src.prompts import PHASE_BEHAVIOR, PROMPT_VERSION, build_messages
from src.scenarios import get_scenario
from src.schemas import (
    AblationMode,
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


class _FlakyBackend(BaseLLMBackend):
    """Test backend that returns invalid payloads before optionally succeeding."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[PromptContext] = []

    async def generate_raw(self, context: PromptContext) -> str:
        self.calls.append(context)
        idx = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[idx]


def _valid_json(delta_stress: float = 0.0) -> str:
    payload = LLMRawOutput(
        utterance="Je vous écoute docteur.",
        non_verbal=NonVerbalCues(
            facial_expression=FacialExpression.ANXIOUS,
            gaze=Gaze.DIRECT,
            posture=Posture.CLOSED,
            gesture=Gesture.FIDGETING,
            voice_tone=VoiceTone.HESITANT,
            intensity=0.5,
        ),
        delta_suggestion=EmotionalDelta(stress=delta_stress, trust=0.0, agitation=0.0),
    )
    return json.dumps(payload.model_dump(mode="json"), ensure_ascii=False)


@pytest.mark.asyncio
async def test_mock_backend_is_deterministic_and_includes_self_report_in_llm_only() -> None:
    cfg = Settings(ablation_mode=AblationMode.LLM_ONLY)
    agent = LLMAgent(cfg, MockBackend(cfg))
    scenario = get_scenario("bad_news_diagnosis")
    ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.CALM,
        memory_context={},
        learner_text="Bonjour.",
        ablation_mode=AblationMode.LLM_ONLY,
        turn=1,
    )

    res1 = await agent.generate(ctx)
    res2 = await agent.generate(ctx)
    assert res1.raw_output == res2.raw_output
    assert res1.json_valid_first_try is True
    assert res1.fallback_used is False
    assert res1.raw_output.self_report is not None


@pytest.mark.asyncio
async def test_llm_agent_retries_once_and_passes_validation_error() -> None:
    cfg = Settings(max_retries=1)
    backend = _FlakyBackend(["{bad json", _valid_json()])
    agent = LLMAgent(cfg, backend)
    scenario = get_scenario("er_waiting_relative")
    ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.DEFENSIVE,
        memory_context={},
        learner_text="Bonjour.",
        ablation_mode=AblationMode.FULL,
        turn=1,
    )

    res = await agent.generate(ctx)
    assert res.attempts == 2
    assert res.json_valid_first_try is False
    assert res.fallback_used is False
    assert backend.calls[0].validation_error is None
    assert backend.calls[1].validation_error is not None


@pytest.mark.asyncio
async def test_llm_agent_falls_back_after_exhausting_retries() -> None:
    cfg = Settings(max_retries=1)
    backend = _FlakyBackend(["not json", '{"utterance": "missing fields"}'])
    agent = LLMAgent(cfg, backend)
    scenario = get_scenario("treatment_refusal")
    ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.DEFENSIVE,
        memory_context={},
        learner_text="Il faut accepter.",
        ablation_mode=AblationMode.FULL,
        turn=1,
    )

    res = await agent.generate(ctx)
    assert res.attempts == 2
    assert res.json_valid_first_try is False
    assert res.fallback_used is True
    assert res.raw_output.utterance == scenario.fallback_utterances[Phase.DEFENSIVE]


@pytest.mark.asyncio
async def test_pipeline_non_circular_order_and_next_turn_llm_delta() -> None:
    cfg = Settings(
        ablation_mode=AblationMode.FULL,
        lambda_llm=0.30,
        decay_kappa=0.0,
    )
    backend = _FlakyBackend([_valid_json(delta_stress=0.10), _valid_json(delta_stress=0.0)])
    scenario = get_scenario("bad_news_diagnosis")
    pipeline = TurnPipeline(cfg, scenario, llm_agent=LLMAgent(cfg, backend))

    # Turn 1: LLM must receive the NEW state (already updated from input analysis), NOT initial.
    t1 = await pipeline.process_turn("Je suis désolé, mais dépêchez-vous de vous asseoir.")
    assert backend.calls[0].state == t1.state_after
    assert backend.calls[0].state != t1.state_before
    assert set(t1.turn_output.latency_ms.keys()) == {
        "analyzer",
        "engine",
        "llm",
        "guardrails",
        "total",
    }

    # Turn 2: Neutral input, so delta_stress should reflect the +0.03 contribution (0.30 * 0.10).
    t2 = await pipeline.process_turn("D'accord.")
    assert t2.delta.stress == pytest.approx(0.03, abs=1e-4)
    assert len(pipeline.memory.short_term) == 2


@pytest.mark.asyncio
async def test_pipeline_llm_only_uses_self_report() -> None:
    cfg = Settings(ablation_mode=AblationMode.LLM_ONLY)
    scenario = get_scenario("bad_news_diagnosis")
    reported = LLMRawOutput(
        utterance="Je suis un peu tendue.",
        non_verbal=NonVerbalCues(
            facial_expression=FacialExpression.ANXIOUS,
            gaze=Gaze.AVERTED,
            posture=Posture.CLOSED,
            gesture=Gesture.NONE,
            voice_tone=VoiceTone.HESITANT,
            intensity=0.5,
        ),
        self_report={
            "state": EmotionalState(stress=0.72, trust=0.40, agitation=0.30).model_dump(),
            "phase": Phase.DISTRESS.value,
        },
    )
    backend = _FlakyBackend([json.dumps(reported.model_dump(mode="json"), ensure_ascii=False)])
    pipeline = TurnPipeline(cfg, scenario, llm_agent=LLMAgent(cfg, backend))

    trace = await pipeline.process_turn("Bonjour madame.")
    assert trace.state_after.stress == 0.72
    assert trace.phase_after == Phase.DISTRESS


def test_prompts_version_phase_behavior_and_memory_separation() -> None:
    cfg = Settings()
    scenario = get_scenario("bad_news_diagnosis")
    assert PROMPT_VERSION == "v4.0"
    assert set(PHASE_BEHAVIOR.keys()) == set(Phase)

    mem_ctx = {
        "short_term_history": [
            {"turn": 1, "learner_text": "Bonjour.", "agent_utterance": "Bonjour."}
        ],
        "established_facts": [{"source": "user", "description": "Engagement concret"}],
        "interpretations": [
            {"source": "state_engine", "confidence": 1.0, "description": "Phase change"}
        ],
    }
    full_ctx = PromptContext(
        scenario=scenario,
        state=EmotionalState(stress=0.70, trust=0.40, agitation=0.30),
        phase=Phase.DISTRESS,
        memory_context=mem_ctx,
        learner_text="Je vous écoute.",
        ablation_mode=AblationMode.FULL,
        turn=2,
        validation_error="missing field",
    )
    msgs = build_messages(full_ctx, cfg)
    sys_msg = msgs[0]["content"]
    assert "PROMPT_VERSION=v4.0" in sys_msg
    assert "Faits établis" in sys_msg
    assert "Interprétations" in sys_msg
    assert "phase = distress" in sys_msg
    assert any("missing field" in m["content"] for m in msgs)

    llm_only_ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.CALM,
        memory_context=mem_ctx,
        learner_text="Bonjour.",
        ablation_mode=AblationMode.LLM_ONLY,
        turn=1,
    )
    only_sys = build_messages(llm_only_ctx, cfg)[0]["content"]
    assert "self_report" in only_sys
    assert "État affectif calculé" not in only_sys
    assert "Interprétations" not in only_sys


@pytest.mark.asyncio
async def test_ollama_backend_payload_and_timeout_fallback() -> None:
    cfg = Settings(model_name="qwen2.5:7b-instruct", max_retries=1)
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"message": {"content": _valid_json()}})

    scenario = get_scenario("bad_news_diagnosis")
    ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.CALM,
        memory_context={},
        learner_text="Bonjour.",
        ablation_mode=AblationMode.FULL,
        turn=1,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        agent = LLMAgent(cfg, OllamaBackend(cfg, client=client))
        res = await agent.generate(ctx)

    assert res.json_valid_first_try is True
    assert res.fallback_used is False
    assert captured["url"].endswith("/api/chat")
    assert captured["body"]["model"] == "qwen2.5:7b-instruct"
    assert captured["body"]["stream"] is False
    assert captured["body"]["options"]["repeat_penalty"] == 1.2
    assert captured["body"]["options"]["seed"] == cfg.seed + 1
    assert "properties" in captured["body"]["format"]

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        agent_to = LLMAgent(cfg, OllamaBackend(cfg, client=client))
        res_to = await agent_to.generate(ctx)

    assert res_to.fallback_used is True
    assert res_to.attempts == 2


@pytest.mark.asyncio
async def test_openai_compatible_backend_payload_and_response() -> None:
    cfg = Settings(
        openai_base_url="http://localhost:8000/v1",
        openai_api_key="test-key",
        model_name="qwen2.5:7b-instruct",
    )
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": _valid_json()}}]},
        )

    scenario = get_scenario("treatment_refusal")
    ctx = PromptContext(
        scenario=scenario,
        state=scenario.initial_state,
        phase=Phase.DEFENSIVE,
        memory_context={},
        learner_text="Je respecte votre choix.",
        ablation_mode=AblationMode.FULL,
        turn=1,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        agent = LLMAgent(cfg, OpenAICompatibleBackend(cfg, client=client))
        res = await agent.generate(ctx)

    assert res.json_valid_first_try is True
    assert captured["url"].endswith("/chat/completions")
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["response_format"]["type"] == "json_schema"
