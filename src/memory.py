"""Structured session memory separating established facts from interpretations."""

from __future__ import annotations

from collections import deque

from src.config import Settings
from src.schemas import EventType, MemoryEvent, MemorySource, TurnExchange


class ConversationMemory:
    """Bounded short-term window plus saliency-evicted episodic memory per session."""

    def __init__(self, config: Settings, scenario_facts: list[str] | None = None) -> None:
        self.config = config
        self.short_term: deque[TurnExchange] = deque(maxlen=config.short_term_window)
        self.pinned_facts: list[MemoryEvent] = []
        self.episodic_events: list[MemoryEvent] = []
        self._next_event_id: int = 1

        if scenario_facts:
            for fact in scenario_facts:
                self.add_event(
                    turn=0,
                    event_type=EventType.SCENARIO_FACT,
                    description=fact,
                    source="scenario",
                    confidence=1.0,
                    saliency=1.0,
                )

    def add_turn(self, turn: int, learner_text: str, agent_utterance: str) -> None:
        """Append a completed turn exchange to the bounded short-term window."""
        self.short_term.append(
            TurnExchange(
                turn=turn,
                learner_text=learner_text,
                agent_utterance=agent_utterance,
            )
        )

    def add_event(
        self,
        *,
        turn: int,
        event_type: EventType,
        description: str,
        source: MemorySource,
        confidence: float = 1.0,
        saliency: float | None = None,
    ) -> MemoryEvent:
        """Record a typed memory event.

        Scenario facts are pinned (never evicted and excluded from the episodic cap).
        Other events are stored in ``episodic_events``; when full, the event with the
        lowest saliency is evicted (breaking ties by oldest ``event_id``).
        """
        if saliency is None:
            if source == "llm_extraction":
                resolved_saliency = self.config.llm_extraction_saliency
            elif source == "state_engine":
                resolved_saliency = self.config.state_engine_event_saliency
            elif source == "scenario":
                resolved_saliency = 1.0
            else:
                resolved_saliency = self.config.user_event_saliency_default
        else:
            resolved_saliency = max(0.0, min(1.0, saliency))

        event = MemoryEvent(
            event_id=self._next_event_id,
            turn=turn,
            type=event_type,
            description=description,
            source=source,
            confidence=max(0.0, min(1.0, confidence)),
            saliency=resolved_saliency,
        )
        self._next_event_id += 1

        if source == "scenario":
            self.pinned_facts.append(event)
            return event

        if (
            self.config.max_episodic_events > 0
            and len(self.episodic_events) >= self.config.max_episodic_events
        ):
            evict_idx = min(
                range(len(self.episodic_events)),
                key=lambda i: (self.episodic_events[i].saliency, self.episodic_events[i].event_id),
            )
            self.episodic_events.pop(evict_idx)

        if self.config.max_episodic_events > 0:
            self.episodic_events.append(event)

        return event

    def get_established_facts(self) -> list[MemoryEvent]:
        """Return observed facts (scenario + user sources only)."""
        user_facts = [e for e in self.episodic_events if e.source == "user"]
        return [*self.pinned_facts, *user_facts]

    def get_interpretations(self) -> list[MemoryEvent]:
        """Return derived interpretations (state_engine + llm_extraction sources)."""
        return [e for e in self.episodic_events if e.source in {"state_engine", "llm_extraction"}]

    def format_for_prompt(self, include_episodic: bool = True) -> dict[str, list[dict]]:
        """Serialize memory for LLM prompts, separating facts from interpretations."""
        payload: dict[str, list[dict]] = {
            "short_term_history": [ex.model_dump() for ex in self.short_term],
        }
        if include_episodic:
            payload["established_facts"] = [e.model_dump() for e in self.get_established_facts()]
            payload["interpretations"] = [e.model_dump() for e in self.get_interpretations()]
        else:
            payload["established_facts"] = [e.model_dump() for e in self.pinned_facts]
            payload["interpretations"] = []
        return payload

    def reset(self, scenario_facts: list[str] | None = None) -> None:
        """Clear all short-term and episodic memory, optionally re-seeding scenario facts."""
        self.short_term.clear()
        self.pinned_facts.clear()
        self.episodic_events.clear()
        self._next_event_id = 1
        if scenario_facts:
            for fact in scenario_facts:
                self.add_event(
                    turn=0,
                    event_type=EventType.SCENARIO_FACT,
                    description=fact,
                    source="scenario",
                    confidence=1.0,
                    saliency=1.0,
                )
