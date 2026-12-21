"""Isolated in-memory session manager with per-session asyncio locks, TTL, and JSONL logs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config import Settings
from src.llm_agent import LLMAgent
from src.pipeline import TurnPipeline
from src.prompts import PROMPT_VERSION
from src.scenarios import canonical_non_verbal_for, get_scenario
from src.schemas import AgentTurnOutput, LearnerAffect, TurnTrace


class SessionNotFoundError(KeyError):
    """Raised when a session_id does not exist or has expired."""


class MaxSessionsReachedError(RuntimeError):
    """Raised when active sessions reach ``config.max_sessions``."""


class UnknownScenarioError(ValueError):
    """Raised when creating a session with an unknown scenario_id."""


@dataclass
class Session:
    """Isolated runtime state for a single virtual patient conversation."""

    session_id: str
    scenario_id: str
    pipeline: TurnPipeline
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    history: list[AgentTurnOutput] = field(default_factory=list)
    latest_learner_affect: LearnerAffect | None = None


class SessionManager:
    """Manages isolated sessions with TTL eviction, concurrency locks, and anonymous JSONL logs."""

    def __init__(
        self,
        config: Settings,
        llm_agent_factory: Callable[[Settings], LLMAgent] | None = None,
    ) -> None:
        self.config = config
        self._llm_agent_factory = llm_agent_factory
        self._config_hash = config.config_hash()
        self.sessions: dict[str, Session] = {}
        self._log_dir = Path(config.log_dir)
        self._cleanup_task: asyncio.Task[None] | None = None

    def _ttl_seconds(self) -> float:
        return self.config.session_ttl_min * 60.0

    def cleanup_expired(self, now: float | None = None) -> int:
        """Remove sessions idle longer than ``session_ttl_min`` and return evicted count."""
        current = time.monotonic() if now is None else now
        ttl = self._ttl_seconds()
        expired_ids = [
            sid for sid, sess in self.sessions.items() if (current - sess.last_activity) > ttl
        ]
        for sid in expired_ids:
            self.sessions.pop(sid, None)
        return len(expired_ids)

    async def _cleanup_loop(self) -> None:
        interval = max(1.0, self.config.session_cleanup_interval_s)
        while True:
            await asyncio.sleep(interval)
            self.cleanup_expired()

    def start_cleanup_loop(self) -> None:
        """Start the periodic TTL cleanup background task if not already running."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop_cleanup_loop(self) -> None:
        """Cancel and await the periodic TTL cleanup background task."""
        if self._cleanup_task is not None and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._cleanup_task
        self._cleanup_task = None

    def create_session(self, scenario_id: str) -> Session:
        """Create a new isolated session for ``scenario_id``."""
        self.cleanup_expired()

        try:
            scenario = get_scenario(scenario_id)
        except KeyError as exc:
            raise UnknownScenarioError(str(exc)) from exc

        if len(self.sessions) >= self.config.max_sessions:
            raise MaxSessionsReachedError(
                f"Maximum active sessions reached ({self.config.max_sessions})."
            )

        session_id = str(uuid4())
        llm_agent = (
            self._llm_agent_factory(self.config) if self._llm_agent_factory is not None else None
        )
        pipeline = TurnPipeline(config=self.config, scenario=scenario, llm_agent=llm_agent)
        now = time.monotonic()
        session = Session(
            session_id=session_id,
            scenario_id=scenario_id,
            pipeline=pipeline,
            created_at=now,
            last_activity=now,
        )
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Session:
        """Return an active session or raise ``SessionNotFoundError``."""
        self.cleanup_expired()
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found or expired.")
        session.last_activity = time.monotonic()
        return session

    def delete_session(self, session_id: str) -> None:
        """Delete an existing session or raise ``SessionNotFoundError``."""
        self.cleanup_expired()
        if session_id not in self.sessions:
            raise SessionNotFoundError(f"Session '{session_id}' not found or expired.")
        del self.sessions[session_id]

    def get_history(self, session_id: str) -> list[AgentTurnOutput]:
        """Return a copy of the session's turn history."""
        session = self.get_session(session_id)
        return list(session.history)

    async def reset_session(self, session_id: str) -> Session:
        """Acquire session lock, reset state engine & memory, and clear history."""
        session = self.get_session(session_id)
        async with session.lock:
            session.pipeline.reset()
            session.history.clear()
            session.latest_learner_affect = None
            session.last_activity = time.monotonic()
        return session

    def update_learner_affect(self, session_id: str, affect: LearnerAffect) -> LearnerAffect:
        """Store the latest structured learner affect (no image bytes ever persisted)."""
        session = self.get_session(session_id)
        session.latest_learner_affect = affect
        session.last_activity = time.monotonic()
        return affect

    async def process_turn(
        self,
        session_id: str,
        learner_text: str,
        learner_affect: LearnerAffect | None = None,
    ) -> TurnTrace:
        """Serialize and execute one turn for ``session_id`` and append an anonymous JSONL log."""
        session = self.get_session(session_id)
        async with session.lock:
            effective_affect = (
                learner_affect if learner_affect is not None else session.latest_learner_affect
            )
            trace = await session.pipeline.process_turn(
                learner_text,
                learner_affect=effective_affect,
            )
            session.history.append(trace.turn_output)
            session.last_activity = time.monotonic()
            self._write_log_entry(session, learner_text, trace)
        return trace

    def _write_log_entry(self, session: Session, learner_text: str, trace: TurnTrace) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._log_dir / f"{session.session_id}.jsonl"
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "session_id": session.session_id,
            "scenario_id": session.scenario_id,
            "turn": trace.turn_output.turn,
            "prompt_version": PROMPT_VERSION,
            "config_hash": self._config_hash,
            "ablation_mode": self.config.ablation_mode.value,
            "learner_text": learner_text,
            "input_analysis": trace.input_analysis.model_dump(mode="json"),
            "learner_affect": (
                trace.learner_affect.model_dump(mode="json")
                if trace.learner_affect is not None
                else None
            ),
            "state_before": trace.state_before.model_dump(mode="json"),
            "state_after": trace.state_after.model_dump(mode="json"),
            "delta": trace.delta.model_dump(mode="json"),
            "phase_before": trace.phase_before.value,
            "phase_after": trace.phase_after.value,
            "phase_changed": trace.turn_output.phase_changed,
            "raw_utterance": trace.raw_utterance,
            "final_utterance": trace.turn_output.utterance,
            "raw_non_verbal": trace.raw_non_verbal.model_dump(mode="json"),
            "final_non_verbal": trace.turn_output.non_verbal.model_dump(mode="json"),
            "raw_violations": trace.raw_violations,
            "guardrail_flags": trace.guardrail_flags,
            "fallback_used": trace.turn_output.fallback_used,
            "llm_attempts": trace.llm_attempts,
            "json_valid_first_try": trace.json_valid_first_try,
            "latency_ms": trace.turn_output.latency_ms,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def session_info_payload(self, session: Session) -> dict[str, Any]:
        """Build a JSON-serializable session metadata payload for REST and WebSocket clients."""
        scenario = session.pipeline.scenario
        state = session.pipeline.engine.state
        phase = session.pipeline.engine.phase
        non_verbal = (
            session.history[-1].non_verbal
            if session.history
            else canonical_non_verbal_for(phase, state, self.config)
        )
        return {
            "session_id": session.session_id,
            "scenario_id": session.scenario_id,
            "title": scenario.title,
            "agent_name": scenario.agent_name,
            "agent_role": scenario.agent_role,
            "learner_role": scenario.learner_role,
            "persona_description": scenario.persona_description,
            "disclaimer": scenario.disclaimer,
            "prompt_version": PROMPT_VERSION,
            "turn": session.pipeline.turn_count,
            "state": state.model_dump(mode="json"),
            "phase": phase.value,
            "non_verbal": non_verbal.model_dump(mode="json"),
        }
