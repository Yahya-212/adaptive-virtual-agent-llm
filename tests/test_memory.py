"""Unit tests for ConversationMemory (window cap, pinning, saliency eviction, source typing)."""

from __future__ import annotations

from src.config import Settings
from src.memory import ConversationMemory
from src.schemas import EventType


def test_short_term_window_capped_at_six_turns() -> None:
    cfg = Settings(short_term_window=6)
    mem = ConversationMemory(cfg)

    for i in range(1, 10):
        mem.add_turn(turn=i, learner_text=f"L{i}", agent_utterance=f"A{i}")

    assert len(mem.short_term) == 6
    assert [ex.turn for ex in mem.short_term] == [4, 5, 6, 7, 8, 9]


def test_scenario_facts_pinned_and_excluded_from_cap() -> None:
    cfg = Settings(max_episodic_events=8)
    scenario_facts = ["Fact A", "Fact B", "Fact C"]
    mem = ConversationMemory(cfg, scenario_facts=scenario_facts)

    assert len(mem.pinned_facts) == 3
    assert len(mem.episodic_events) == 0

    for i in range(1, 15):
        mem.add_event(
            turn=i,
            event_type=EventType.LLM_FACT,
            description=f"LLM fact {i}",
            source="llm_extraction",
            confidence=0.6,
            saliency=0.4,
        )

    assert len(mem.episodic_events) == 8
    assert [e.description for e in mem.pinned_facts] == scenario_facts


def test_eviction_removes_lowest_saliency_then_oldest() -> None:
    cfg = Settings(max_episodic_events=3)
    mem = ConversationMemory(cfg)

    e1 = mem.add_event(
        turn=1, event_type=EventType.USER_STATEMENT, description="high-old", source="user",
        saliency=0.9,
    )
    mem.add_event(
        turn=2, event_type=EventType.LLM_FACT, description="low-old", source="llm_extraction",
        confidence=0.6, saliency=0.4,
    )
    e3 = mem.add_event(
        turn=3, event_type=EventType.LLM_FACT, description="low-new", source="llm_extraction",
        confidence=0.6, saliency=0.4,
    )

    # Adding a 4th event must evict "low-old" (saliency 0.4, oldest event_id).
    e4 = mem.add_event(
        turn=4, event_type=EventType.PHASE_CHANGE, description="phase", source="state_engine",
        saliency=0.7,
    )
    remaining_ids = [e.event_id for e in mem.episodic_events]
    assert remaining_ids == [e1.event_id, e3.event_id, e4.event_id]


def test_facts_vs_interpretations_separation() -> None:
    cfg = Settings()
    mem = ConversationMemory(cfg, scenario_facts=["Scenario fact"])

    mem.add_event(
        turn=1, event_type=EventType.USER_STATEMENT, description="User promise", source="user"
    )
    mem.add_event(
        turn=1, event_type=EventType.PHASE_CHANGE, description="Engine phase",
        source="state_engine",
    )
    mem.add_event(
        turn=1, event_type=EventType.LLM_FACT, description="LLM guess", source="llm_extraction",
        confidence=0.6,
    )

    facts = mem.get_established_facts()
    interps = mem.get_interpretations()

    assert {e.source for e in facts} == {"scenario", "user"}
    assert {e.source for e in interps} == {"state_engine", "llm_extraction"}

    prompt_no_ep = mem.format_for_prompt(include_episodic=False)
    assert len(prompt_no_ep["established_facts"]) == 1  # pinned scenario fact only
    assert prompt_no_ep["interpretations"] == []
