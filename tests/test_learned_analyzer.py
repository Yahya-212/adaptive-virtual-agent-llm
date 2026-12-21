"""CI-safe tests for Phase 2A datasets, leakage audit, and LearnedInputAnalyzer integration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.config import Settings
from src.input_analyzer import (
    LearnedInputAnalyzer,
    RuleBasedInputAnalyzer,
    create_input_analyzer,
    normalize_text,
)
from src.pipeline import TurnPipeline
from src.scenarios import get_scenario
from src.schemas import AblationMode, InputAnalysis, Intent

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = REPO_ROOT / "data" / "analyzer_train.json"
TEST_STD_PATH = REPO_ROOT / "eval" / "analyzer_testset.json"
TEST_HARD_PATH = REPO_ROOT / "eval" / "analyzer_testset_hard.json"
MODEL_WEIGHTS = REPO_ROOT / "models" / "camembert_analyzer" / "weights.pt"


def test_phase2a_datasets_and_zero_leakage() -> None:
    train = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
    hard = json.loads(TEST_HARD_PATH.read_text(encoding="utf-8"))

    assert len(train) >= 550
    assert len(hard) >= 40

    all_intents = {i.value for i in Intent}
    assert {r["expected_intent"] for r in train} == all_intents
    assert {r["expected_intent"] for r in hard} == all_intents
    assert sum(1 for r in train if r["expected_is_mixed"]) >= 20
    assert sum(1 for r in hard if r["expected_is_mixed"]) >= 2

    # Pure-Python exact normalized zero-leakage check (always runs in CI without sklearn).
    train_norms = {normalize_text(r["text"]) for r in train}
    for test_path in (TEST_STD_PATH, TEST_HARD_PATH):
        test_items = json.loads(test_path.read_text(encoding="utf-8"))
        test_norms = {normalize_text(item["text"]) for item in test_items}
        assert not (train_norms & test_norms)

    if importlib.util.find_spec("sklearn") is not None:
        from data.generate_train_dataset import filter_and_verify_no_leakage

        _, audit = filter_and_verify_no_leakage(
            train,
            (TEST_STD_PATH, TEST_HARD_PATH),
            max_cosine=0.72,
        )
        assert audit["exact_removed"] == 0
        assert audit["similarity_removed"] == 0
        assert audit["max_cosine_observed"] < 0.72


def test_learned_input_analyzer_with_stub_and_factory() -> None:
    cfg_rb = Settings(analyzer_type="rule_based")
    assert isinstance(create_input_analyzer(cfg_rb), RuleBasedInputAnalyzer)

    cfg_ln = Settings(analyzer_type="learned")
    assert isinstance(create_input_analyzer(cfg_ln), LearnedInputAnalyzer)
    assert isinstance(create_input_analyzer(cfg_rb, force_learned=True), LearnedInputAnalyzer)

    def stub_predict(text: str) -> InputAnalysis:
        assert "bonjour" in text.lower()
        return InputAnalysis(
            intent=Intent.EMPATHIC_STATEMENT,
            empathy_score=0.82,
            directivity_score=0.05,
            urgency_score=0.0,
            ambiguity=0.1,
            is_mixed=False,
            matched_cues=["stub"],
        )

    analyzer = LearnedInputAnalyzer(cfg_ln, predictor_fn=stub_predict)
    empty = analyzer.analyze("   ")
    assert empty.intent == Intent.OTHER
    assert empty.empathy_score == 0.0

    pred = analyzer.analyze("Bonjour, je mesure votre peine.")
    assert pred.intent == Intent.EMPATHIC_STATEMENT
    assert pred.empathy_score == 0.82


def test_pipeline_supports_full_learned_mode_with_injected_analyzer() -> None:
    cfg = Settings(ablation_mode=AblationMode.FULL_LEARNED)
    stub = LearnedInputAnalyzer(
        cfg,
        predictor_fn=lambda _: InputAnalysis(
            intent=Intent.DIRECTIVE_COMMAND,
            empathy_score=0.2,
            directivity_score=0.85,
            urgency_score=0.7,
            ambiguity=0.0,
            is_mixed=True,
            matched_cues=["stub_mixed"],
        ),
    )
    pipeline = TurnPipeline(cfg, get_scenario("er_waiting_relative"), analyzer=stub)
    trace = pipeline.process_turn_sync("J'entends votre angoisse, toutefois tranchez vite.")
    assert trace.input_analysis.intent == Intent.DIRECTIVE_COMMAND
    assert trace.input_analysis.is_mixed is True
    assert trace.state_after.agitation > trace.state_before.agitation
    assert len(pipeline.memory.episodic_events) >= 1


@pytest.mark.skipif(not MODEL_WEIGHTS.exists(), reason="Local CamemBERT checkpoint not trained yet")
def test_learned_input_analyzer_real_checkpoint_cpu() -> None:
    cfg = Settings(analyzer_type="learned", learned_analyzer_device="cpu")
    analyzer = LearnedInputAnalyzer(cfg)
    res = analyzer.analyze("Je mesure pleinement votre douleur, prenez tout votre temps.")
    assert res.intent in {Intent.EMPATHIC_STATEMENT, Intent.REASSURANCE}
    assert res.empathy_score > 0.4
