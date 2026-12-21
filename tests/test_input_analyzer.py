"""Unit tests for the deterministic French RuleBasedInputAnalyzer."""

from __future__ import annotations

import time

from src.config import Settings
from src.input_analyzer import RuleBasedInputAnalyzer, extract_user_facts
from src.schemas import Intent


def test_lexical_trap_adversative_mixed() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    res = analyzer.analyze("Je suis désolé, mais dépêchez-vous de vous asseoir.")
    assert res.is_mixed is True
    assert res.intent == Intent.DIRECTIVE_COMMAND
    assert res.directivity_score > res.empathy_score
    assert res.urgency_score >= 0.5
    assert "structure:adversative_mixed" in res.matched_cues


def test_negation_suppresses_empathy_and_shifts_dismissive() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    res = analyzer.analyze("Je ne suis pas désolé pour votre attente.")
    assert res.empathy_score == 0.0
    assert res.intent == Intent.DISMISSIVE
    assert any(cue.startswith("negated:empathy:") for cue in res.matched_cues)


def test_negation_does_not_leak_across_comma() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    text = (
        "Votre inquiétude est tout à fait normale. "
        "Vous n'êtes pas seule, nous allons vous accompagner pas à pas."
    )
    res = analyzer.analyze(text)
    assert res.intent in {Intent.EMPATHIC_STATEMENT, Intent.REASSURANCE}
    assert not any(cue.startswith("negated:empathy:") for cue in res.matched_cues)


def test_negated_urgency_does_not_score_as_urgent() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    res = analyzer.analyze("Ne vous inquiétez pas, ne faites pas vite, prenez votre temps.")
    assert res.urgency_score == 0.0
    assert res.empathy_score > 0.0


def test_intensifier_boosts_empathy_score() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    base = analyzer.analyze("Je suis désolé.")
    intensified = analyzer.analyze("Je suis vraiment désolé.")
    assert intensified.empathy_score > base.empathy_score
    assert any("intensified" in cue for cue in intensified.matched_cues)


def test_normalization_accents_punctuation_and_all_caps() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    calm = analyzer.analyze("depechez-vous")
    pressured = analyzer.analyze("DÉPÊCHEZ-VOUS !!")
    assert pressured.directivity_score > calm.directivity_score
    assert "punctuation:repeated_exclamation" in pressured.matched_cues
    assert "casing:all_caps" in pressured.matched_cues


def test_jargon_increases_ambiguity() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    res = analyzer.analyze("L'histologie montre un adénocarcinome métastatique.")
    assert res.ambiguity >= 0.7
    assert res.intent == Intent.BAD_NEWS_DELIVERY


def test_intent_coverage_and_empty_input() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    assert analyzer.analyze("").intent == Intent.OTHER
    assert analyzer.analyze("Bonjour madame, installez-vous.").intent == Intent.GREETING
    assert (
        analyzer.analyze("Comment vous sentez-vous aujourd'hui ?").intent == Intent.OPEN_QUESTION
    )
    assert analyzer.analyze("Avez-vous mal ?").intent == Intent.CLOSED_QUESTION
    assert analyzer.analyze("Vous êtes idiot et incompétent !").intent == Intent.HOSTILE
    assert (
        analyzer.analyze("Vous avez vu le match de foot hier soir ?").intent == Intent.OFF_TOPIC
    )


def test_determinism_and_low_latency() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)
    text = "Je comprends votre inquiétude, mais il faut signer tout de suite."

    first = analyzer.analyze(text)
    second = analyzer.analyze(text)
    assert first == second

    t0 = time.perf_counter()
    for _ in range(50):
        analyzer.analyze(text)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50
    assert avg_ms < 5.0


def test_extract_user_facts() -> None:
    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    promise_text = "Je vais vérifier et je reviens vers vous dans 5 minutes."
    facts = extract_user_facts(promise_text, analyzer.analyze(promise_text), cfg)
    assert len(facts) >= 1
    assert any("Engagement concret" in desc for desc, _ in facts)

    hostile_text = "Vous êtes insupportable !"
    hostile_facts = extract_user_facts(hostile_text, analyzer.analyze(hostile_text), cfg)
    assert len(hostile_facts) == 1
    assert hostile_facts[0][1] == cfg.user_event_saliency_high
