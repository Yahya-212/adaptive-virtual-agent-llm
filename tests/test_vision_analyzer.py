"""CI-safe tests for Phase 2B vision perception, late fusion, singleton cache, and notebook."""

from __future__ import annotations

import base64
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from eval.run_benchmark import run_vision_ablation
from src.config import Settings
from src.input_analyzer import (
    LearnedInputAnalyzer,
    clear_learned_model_cache,
    fuse_learner_affect,
)
from src.schemas import InputAnalysis, Intent, LearnerAffect, LearnerExpression, LLMBackendType
from src.server import create_app
from src.vision_analyzer import MediaPipeFERAnalyzer, MockVisionAnalyzer

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_learner_affect_schema_and_missing_weights_fallback(tmp_path: Path) -> None:
    affect = LearnerAffect(
        expression=LearnerExpression.ANGRY,
        gaze_averted=True,
        tension_score=0.82,
        confidence=0.91,
        face_detected=True,
        source="mock",
    )
    assert affect.tension_score == 0.82

    # Missing models/fer_vit/ must fall back cleanly without raising or writing files.
    empty_model_dir = tmp_path / "missing_fer_vit"
    cfg = Settings(vision_model_dir=str(empty_model_dir), vision_backend="auto")
    analyzer = MediaPipeFERAnalyzer(cfg)
    result = analyzer.analyze_base64(base64.b64encode(b"fake-jpeg-bytes").decode("ascii"))
    assert result.source == "fallback"
    assert result.face_detected is False
    assert result.confidence == 0.0
    assert not empty_model_dir.exists()


def test_late_fusion_weight_zero_vs_positive_and_confidence_gate() -> None:
    base = InputAnalysis(
        intent=Intent.EMPATHIC_STATEMENT,
        empathy_score=0.70,
        directivity_score=0.10,
        urgency_score=0.0,
        ambiguity=0.0,
        is_mixed=False,
        matched_cues=["empathy:je comprends"],
    )
    tense_affect = LearnerAffect(
        expression=LearnerExpression.ANGRY,
        gaze_averted=True,
        tension_score=0.85,
        confidence=0.90,
        face_detected=True,
        source="mock",
    )

    # vision_weight = 0.0 -> strictly unchanged.
    cfg_zero = Settings(vision_weight=0.0)
    assert fuse_learner_affect(base, tense_affect, cfg_zero) == base

    # Low confidence -> no-op.
    low_conf = tense_affect.model_copy(update={"confidence": 0.10})
    cfg_pos = Settings(vision_weight=0.25, vision_min_confidence=0.25)
    assert fuse_learner_affect(base, low_conf, cfg_pos) == base

    # No face detected -> no-op.
    no_face = tense_affect.model_copy(update={"face_detected": False})
    assert fuse_learner_affect(base, no_face, cfg_pos) == base

    # Positive weight with high tension & averted gaze -> empathy down, directivity up.
    fused = fuse_learner_affect(base, tense_affect, cfg_pos)
    assert fused.empathy_score < base.empathy_score
    assert fused.directivity_score > base.directivity_score
    assert "vision:gaze_averted" in fused.matched_cues
    assert "vision:tense_angry" in fused.matched_cues

    # Warm attentive expression -> empathy bonus.
    warm = LearnerAffect(
        expression=LearnerExpression.HAPPY,
        gaze_averted=False,
        tension_score=0.05,
        confidence=0.95,
        face_detected=True,
        source="mock",
    )
    fused_warm = fuse_learner_affect(base, warm, cfg_pos)
    assert fused_warm.empathy_score > base.empathy_score
    assert "vision:attentive_happy" in fused_warm.matched_cues


def test_websocket_video_frame_fuses_and_never_persists_images(tmp_path: Path) -> None:
    cfg = Settings(
        llm_backend=LLMBackendType.MOCK,
        vision_backend="mock",
        vision_weight=0.25,
        log_dir=str(tmp_path / "logs"),
    )
    mock_vision = MockVisionAnalyzer(
        LearnerAffect(
            expression=LearnerExpression.ANGRY,
            gaze_averted=True,
            tension_score=0.80,
            confidence=0.90,
            face_detected=True,
            source="mock",
        )
    )
    fake_secret_b64 = base64.b64encode(b"PRIVATE_WEBCAM_PIXELS_12345").decode("ascii")
    app = create_app(cfg, vision_analyzer=mock_vision)

    with TestClient(app) as client:
        sid = client.post("/sessions", json={"scenario_id": "er_waiting_relative"}).json()[
            "session_id"
        ]
        with client.websocket_connect(f"/ws/session/{sid}") as ws:
            _ = ws.receive_json()  # session_info
            ws.send_json(
                {
                    "type": "video_frame",
                    "image_b64": f"data:image/jpeg;base64,{fake_secret_b64}",
                }
            )
            affect_msg = ws.receive_json()
            assert affect_msg["type"] == "learner_affect"
            assert affect_msg["expression"] == "angry"
            assert affect_msg["gaze_averted"] is True

            ws.send_json(
                {
                    "type": "user_message",
                    "text": "Je comprends votre inquiétude, je vous écoute.",
                }
            )
            turn_msg = ws.receive_json()
            assert turn_msg["type"] == "agent_turn"

    # Verify zero raw image bytes or base64 leaked anywhere in logs/.
    log_file = tmp_path / "logs" / f"{sid}.jsonl"
    raw_log = log_file.read_text(encoding="utf-8")
    assert fake_secret_b64 not in raw_log
    assert "image_b64" not in raw_log
    assert "PRIVATE_WEBCAM_PIXELS" not in raw_log
    entry = json.loads(raw_log.splitlines()[0])
    assert entry["learner_affect"]["expression"] == "angry"
    assert "vision:gaze_averted" in entry["input_analysis"]["matched_cues"]


def test_learned_analyzer_singleton_cache_reuses_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_learned_model_cache()
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()
    (model_dir / "weights.pt").write_bytes(b"placeholder")

    fake_bundle = ("model", "tok", {"intent_labels": ["other"], "max_length": 32}, "cpu")
    fake_loader = MagicMock(return_value=fake_bundle)
    fake_module = types.SimpleNamespace(load_multitask_checkpoint=fake_loader)
    monkeypatch.setitem(sys.modules, "src.learned_model", fake_module)

    cfg = Settings(learned_analyzer_model_dir=str(model_dir), learned_analyzer_device="cpu")
    a1 = LearnedInputAnalyzer(cfg)
    a2 = LearnedInputAnalyzer(cfg)
    a1._ensure_loaded()
    a2._ensure_loaded()
    assert fake_loader.call_count == 1
    clear_learned_model_cache()


def test_colab_notebook_structure_and_vision_ablation(tmp_path: Path) -> None:
    nb_path = REPO_ROOT / "notebooks" / "train_fer_vit_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    source_all = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    for token in (
        "vit_tiny_patch16_224",
        "FER2013",
        "fer_vit_tiny.onnx",
        "label_map.json",
        "confusion_matrix",
        "float16",
    ):
        assert token in source_all

    rows = run_vision_ablation(output_dir=tmp_path / "vis_ablation")
    assert len(rows) == 2
    text_only, text_vis = rows
    assert text_only["vision_cues_triggered"] == 0
    assert text_vis["vision_cues_triggered"] > 0
    assert text_vis["mean_empathy_score"] < text_only["mean_empathy_score"]
    assert text_vis["mean_directivity_score"] > text_only["mean_directivity_score"]
    assert (tmp_path / "vis_ablation" / "summary.csv").exists()


@pytest.mark.parametrize("path_str", ["models/fer_vit/fer_vit_tiny.onnx", "models/fer_vit/x.pt"])
def test_gitignore_excludes_fer_vit_models(path_str: str) -> None:
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "models/" in gi
    assert "*.onnx" in gi
    assert path_str.startswith("models/")


def test_opencv_haar_fallback_rejects_blank_frame() -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    cfg = Settings(vision_backend="auto")
    analyzer = MediaPipeFERAnalyzer(cfg)
    analyzer._ensure_initialized()
    assert analyzer._face_mesh is not None or analyzer._cv_face_cascade is not None

    ok, buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok
    result = analyzer.analyze_frame_bytes(buf.tobytes())
    assert result.face_detected is False
    assert result.confidence == 0.0
