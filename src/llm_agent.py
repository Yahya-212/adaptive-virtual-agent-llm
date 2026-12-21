"""LLM agent backends (Mock, Ollama, OpenAI-compatible) with retry and deterministic fallback."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError

from src.config import Settings
from src.guardrails import OutputGuardrails
from src.prompts import build_messages
from src.scenarios import ScenarioSpec, canonical_non_verbal_for, get_scenario
from src.schemas import (
    AblationMode,
    EmotionalDelta,
    EmotionalState,
    LLMBackendType,
    LLMRawOutput,
    Phase,
    SelfReport,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", flags=re.DOTALL | re.IGNORECASE)


class LLMRawOutputWithSelfReport(LLMRawOutput):
    """Schema variant requiring ``self_report`` (used in ``llm_only`` ablation mode)."""

    self_report: SelfReport


def llm_output_json_schema(require_self_report: bool = False) -> dict[str, Any]:
    """Return the JSON schema for structured LLM outputs."""
    model_cls = LLMRawOutputWithSelfReport if require_self_report else LLMRawOutput
    return model_cls.model_json_schema()


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


@dataclass
class PromptContext:
    """Context passed to an LLM backend to generate a single virtual-agent turn."""

    scenario: ScenarioSpec
    state: EmotionalState
    phase: Phase
    memory_context: dict[str, list[dict[str, Any]]]
    learner_text: str
    ablation_mode: AblationMode
    turn: int
    validation_error: str | None = None


@dataclass
class LLMGenerationResult:
    """Result returned by ``LLMAgent.generate`` including retry and fallback metadata."""

    raw_output: LLMRawOutput
    attempts: int
    json_valid_first_try: bool
    fallback_used: bool


class BaseLLMBackend(ABC):
    """Abstract interface for pluggable LLM backends."""

    @abstractmethod
    async def generate_raw(self, context: PromptContext) -> str:
        """Return a raw JSON string conforming to the ``LLMRawOutput`` schema."""


class MockBackend(BaseLLMBackend):
    """Deterministic backend derived from scenario and phase (for unit tests and CI only)."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    async def generate_raw(self, context: PromptContext) -> str:
        utterance = context.scenario.fallback_utterances[context.phase]
        non_verbal = canonical_non_verbal_for(context.phase, context.state, self.config)

        self_report: SelfReport | None = None
        if context.ablation_mode == AblationMode.LLM_ONLY:
            self_report = SelfReport(state=context.state, phase=context.phase)

        payload = LLMRawOutput(
            utterance=utterance,
            non_verbal=non_verbal,
            delta_suggestion=EmotionalDelta(stress=0.0, trust=0.0, agitation=0.0),
            extracted_facts=[],
            self_report=self_report,
        )
        return json.dumps(payload.model_dump(mode="json"), ensure_ascii=False)


class OllamaBackend(BaseLLMBackend):
    """Asynchronous Ollama chat backend using structured JSON schema ``format``."""

    def __init__(
        self,
        config: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._client = client

    async def generate_raw(self, context: PromptContext) -> str:
        require_self_report = context.ablation_mode == AblationMode.LLM_ONLY
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.config.model_name,
            "messages": build_messages(context, self.config),
            "stream": False,
            "format": llm_output_json_schema(require_self_report=require_self_report),
            "options": {
                "temperature": self.config.temperature,
                "repeat_penalty": self.config.repeat_penalty,
                "seed": self.config.seed + context.turn,
            },
        }

        try:
            if self._client is not None:
                response = await self._client.post(url, json=payload, timeout=self.config.timeout_s)
            else:
                async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
                    response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Ollama request timed out after {self.config.timeout_s}s") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty or malformed response message.")
        return content


class OpenAICompatibleBackend(BaseLLMBackend):
    """Asynchronous OpenAI-compatible ``/chat/completions`` backend with JSON schema output."""

    def __init__(
        self,
        config: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._client = client

    async def generate_raw(self, context: PromptContext) -> str:
        require_self_report = context.ablation_mode == AblationMode.LLM_ONLY
        url = f"{self.config.openai_base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.openai_api_key:
            headers["Authorization"] = f"Bearer {self.config.openai_api_key}"

        payload = {
            "model": self.config.model_name,
            "messages": build_messages(context, self.config),
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_turn_output",
                    "strict": True,
                    "schema": llm_output_json_schema(require_self_report=require_self_report),
                },
            },
        }

        try:
            if self._client is not None:
                response = await self._client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.config.timeout_s,
                )
            else:
                async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
                    response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise TimeoutError(
                f"OpenAI-compatible request timed out after {self.config.timeout_s}s"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(f"OpenAI-compatible request failed: {exc}") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("OpenAI-compatible response contained no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI-compatible response contained empty message content.")
        return content


async def unload_ollama_model(
    model_name: str,
    base_url: str,
    timeout_s: float = 15.0,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Ask Ollama to immediately unload ``model_name`` from GPU VRAM (``keep_alive: 0``).

    Returns ``True`` if Ollama acknowledged the unload request, ``False`` otherwise.
    """
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model_name,
        "messages": [],
        "keep_alive": 0,
    }
    try:
        if client is not None:
            response = await client.post(url, json=payload, timeout=timeout_s)
        else:
            async with httpx.AsyncClient(timeout=timeout_s) as owned_client:
                response = await owned_client.post(url, json=payload)
        response.raise_for_status()
        return True
    except (httpx.HTTPError, TimeoutError, ValueError):
        return False


def create_llm_backend(config: Settings) -> BaseLLMBackend:
    """Instantiate the configured LLM backend."""
    if config.llm_backend == LLMBackendType.MOCK:
        return MockBackend(config)
    if config.llm_backend == LLMBackendType.OLLAMA:
        return OllamaBackend(config)
    if config.llm_backend == LLMBackendType.OPENAI_COMPATIBLE:
        return OpenAICompatibleBackend(config)
    raise ValueError(f"Unsupported llm_backend: {config.llm_backend}")


class LLMAgent:
    """Wraps a ``BaseLLMBackend`` with JSON validation, bounded retry, and safe fallback."""

    def __init__(
        self,
        config: Settings,
        backend: BaseLLMBackend,
        output_guardrails: OutputGuardrails | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.output_guardrails = output_guardrails or OutputGuardrails(config)

    def _build_fallback(self, context: PromptContext) -> LLMRawOutput:
        self_report = (
            SelfReport(state=context.state, phase=context.phase)
            if context.ablation_mode == AblationMode.LLM_ONLY
            else None
        )
        return LLMRawOutput(
            utterance=context.scenario.fallback_utterances[context.phase],
            non_verbal=canonical_non_verbal_for(context.phase, context.state, self.config),
            delta_suggestion=EmotionalDelta(stress=0.0, trust=0.0, agitation=0.0),
            extracted_facts=[],
            self_report=self_report,
        )

    async def generate(self, context: PromptContext) -> LLMGenerationResult:
        """Generate a validated ``LLMRawOutput``, retrying on schema errors before fallback."""
        require_self_report = context.ablation_mode == AblationMode.LLM_ONLY
        max_attempts = 1 + max(0, self.config.max_retries)
        last_error: str | None = None

        for attempt in range(1, max_attempts + 1):
            attempt_ctx = PromptContext(
                scenario=context.scenario,
                state=context.state,
                phase=context.phase,
                memory_context=context.memory_context,
                learner_text=context.learner_text,
                ablation_mode=context.ablation_mode,
                turn=context.turn,
                validation_error=last_error,
            )
            try:
                raw_text = await self.backend.generate_raw(attempt_ctx)
                parsed = self.output_guardrails.validate_json(
                    _strip_code_fences(raw_text),
                    require_self_report=require_self_report,
                )
                return LLMGenerationResult(
                    raw_output=parsed,
                    attempts=attempt,
                    json_valid_first_try=(attempt == 1),
                    fallback_used=False,
                )
            except (ValueError, ValidationError, TimeoutError, RuntimeError) as exc:
                last_error = str(exc)

        return LLMGenerationResult(
            raw_output=self._build_fallback(context),
            attempts=max_attempts,
            json_valid_first_try=False,
            fallback_used=True,
        )


_SMOKE_TEST_TURNS: list[tuple[str, str]] = [
    ("bad_news_diagnosis", "Bonjour madame Martin, installez-vous. Comment vous sentez-vous ?"),
    (
        "bad_news_diagnosis",
        "J'ai malheureusement une mauvaise nouvelle : la biopsie montre une tumeur maligne.",
    ),
    (
        "bad_news_diagnosis",
        "Je comprends que c'est très difficile. Prenez votre temps, je reste avec vous.",
    ),
    (
        "bad_news_diagnosis",
        "Nous allons vous expliquer chaque étape et vous ne serez pas seule.",
    ),
    ("er_waiting_relative", "Bonjour monsieur Durand, pardon pour l'attente. Je vous écoute."),
    ("er_waiting_relative", "Je suis désolé, mais dépêchez-vous de vous asseoir."),
    (
        "er_waiting_relative",
        "Je vais vérifier tout de suite le dossier de votre mère et je reviens dans 5 minutes.",
    ),
    ("treatment_refusal", "Bonjour monsieur Benali, je respecte votre choix d'en discuter."),
    ("treatment_refusal", "Qu'est-ce qui vous inquiète le plus avec ce traitement ?"),
    (
        "treatment_refusal",
        "Il n'y a aucune urgence à décider ce soir, nous allons avancer à votre rythme.",
    ),
]


async def _run_smoke_test(model_name: str | None = None, base_url: str | None = None) -> None:
    from src.pipeline import TurnPipeline

    cfg = Settings(
        llm_backend=LLMBackendType.OLLAMA,
        model_name=model_name or Settings().model_name,
        ollama_base_url=base_url or Settings().ollama_base_url,
    )
    print(f"Running Ollama smoke test (model={cfg.model_name}, url={cfg.ollama_base_url})...")

    pipelines: dict[str, TurnPipeline] = {}
    valid_first_try = 0
    fallbacks = 0
    latencies: list[float] = []

    for idx, (scenario_id, text) in enumerate(_SMOKE_TEST_TURNS, start=1):
        if scenario_id not in pipelines:
            pipelines[scenario_id] = TurnPipeline(config=cfg, scenario=get_scenario(scenario_id))
        t0 = time.perf_counter()
        trace = await pipelines[scenario_id].process_turn(text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        if trace.json_valid_first_try:
            valid_first_try += 1
        if trace.turn_output.fallback_used:
            fallbacks += 1

        print(
            f"  [{idx:02d}/{len(_SMOKE_TEST_TURNS)}] {scenario_id} | "
            f"phase={trace.phase_after.value} | "
            f"valid_1st={trace.json_valid_first_try} | "
            f"fallback={trace.turn_output.fallback_used} | "
            f"flags={trace.guardrail_flags} | "
            f"{elapsed_ms:.0f} ms"
        )

    n = len(_SMOKE_TEST_TURNS)
    sorted_lat = sorted(latencies)
    mean_ms = sum(latencies) / n
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))
    print(
        f"\nSummary: json_valid_first_try={valid_first_try}/{n} ({100 * valid_first_try / n:.1f}%) "
        f"| fallbacks={fallbacks}/{n} | mean={mean_ms:.0f} ms | p95={sorted_lat[p95_idx]:.0f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM backend utilities.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a 10-turn live smoke test against Ollama across all 3 scenarios.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override Ollama model name.")
    parser.add_argument("--url", type=str, default=None, help="Override Ollama base URL.")
    args = parser.parse_args()

    if args.smoke_test:
        asyncio.run(_run_smoke_test(model_name=args.model, base_url=args.url))
    else:
        parser.error("Use --smoke-test to run the Ollama smoke test.")


if __name__ == "__main__":
    main()
