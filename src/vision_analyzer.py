"""Local in-memory learner non-verbal perception (MediaPipe Face Mesh + ViT-tiny FER).

All optional heavy dependencies (``cv2``, ``mediapipe``, ``onnxruntime``, ``torch``, ``timm``,
``PIL``) are imported lazily so CI runs without vision wheels or downloaded Colab weights.
No webcam frame or image byte is ever written to disk.
"""

from __future__ import annotations

import base64
import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from src.config import Settings
from src.schemas import LearnerAffect, LearnerExpression

FER2013_LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

EXPRESSION_TENSION_WEIGHTS: dict[str, float] = {
    "angry": 1.00,
    "disgust": 0.90,
    "fear": 0.75,
    "sad": 0.45,
    "surprise": 0.35,
    "neutral": 0.10,
    "happy": 0.00,
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _strip_data_url_prefix(image_b64: str) -> str:
    if "," in image_b64 and image_b64.lstrip().startswith("data:"):
        return image_b64.split(",", 1)[1]
    return image_b64


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _compute_tension(probs: np.ndarray, labels: list[str], gaze_averted: bool) -> float:
    tension = 0.0
    for prob, label in zip(probs.tolist(), labels, strict=True):
        tension += float(prob) * EXPRESSION_TENSION_WEIGHTS.get(label, 0.1)
    if gaze_averted:
        tension = min(1.0, tension + 0.15)
    return round(max(0.0, min(1.0, tension)), 4)


class BaseVisionAnalyzer(ABC):
    """Abstract interface for in-memory learner affect estimation."""

    @abstractmethod
    def analyze_frame_bytes(self, frame_bytes: bytes) -> LearnerAffect:
        """Analyze raw JPEG/PNG image bytes in memory without storing them."""

    def analyze_base64(self, image_b64: str) -> LearnerAffect:
        """Decode a base64 (or data URL) image strictly in memory and analyze it."""
        cleaned = _strip_data_url_prefix(image_b64.strip())
        if not cleaned:
            return LearnerAffect(face_detected=False, confidence=0.0, source="fallback")
        try:
            raw = base64.b64decode(cleaned, validate=False)
        except Exception:  # noqa: BLE001
            return LearnerAffect(face_detected=False, confidence=0.0, source="fallback")
        return self.analyze_frame_bytes(raw)


class MockVisionAnalyzer(BaseVisionAnalyzer):
    """Deterministic vision analyzer for unit tests and CI (zero ML dependencies)."""

    def __init__(self, default_affect: LearnerAffect | None = None) -> None:
        self._default_affect = default_affect or LearnerAffect(
            expression=LearnerExpression.NEUTRAL,
            gaze_averted=False,
            tension_score=0.10,
            confidence=0.90,
            face_detected=True,
            source="mock",
        )

    def analyze_frame_bytes(self, frame_bytes: bytes) -> LearnerAffect:
        if not frame_bytes:
            return LearnerAffect(face_detected=False, confidence=0.0, source="mock")
        return self._default_affect.model_copy(deep=True)


class MediaPipeFERAnalyzer(BaseVisionAnalyzer):
    """MediaPipe Face Mesh (crop + gaze estimation) + ONNX/PyTorch ``vit_tiny_patch16_224``."""

    def __init__(
        self,
        config: Settings,
        model_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.model_dir = model_dir or Path(config.vision_model_dir)
        self._initialized = False
        self._backend: str = "fallback"
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._torch_model: Any = None
        self._torch_device: Any = None
        self._face_mesh: Any = None
        self._cv_face_cascade: Any = None
        self._cv_profile_cascade: Any = None
        self._labels: list[str] = list(FER2013_LABELS)

    def _load_labels(self) -> list[str]:
        label_path = self.model_dir / "label_map.json"
        if not label_path.exists():
            return list(FER2013_LABELS)
        raw = json.loads(label_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(x).lower() for x in raw]
        if isinstance(raw, dict):
            # Supports either {"0": "angry", ...} or {"id2label": {...}}.
            mapping = raw.get("id2label", raw)
            return [str(mapping[str(i)]).lower() for i in range(len(mapping))]
        return list(FER2013_LABELS)

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._labels = self._load_labels()

        # Optional MediaPipe Face Mesh for face cropping and horizontal gaze estimation.
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                )
        except Exception:  # noqa: BLE001
            self._face_mesh = None

        # OpenCV Haar Cascade fallback when MediaPipe Face Mesh is unavailable (e.g., mp >= 1.x).
        if self._face_mesh is None:
            try:
                import cv2  # type: ignore[import-not-found]

                cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
                if cascade_dir:
                    frontal = cv2.CascadeClassifier(
                        f"{cascade_dir}haarcascade_frontalface_default.xml"
                    )
                    if not frontal.empty():
                        self._cv_face_cascade = frontal
                    profile = cv2.CascadeClassifier(
                        f"{cascade_dir}haarcascade_profileface.xml"
                    )
                    if not profile.empty():
                        self._cv_profile_cascade = profile
            except Exception:  # noqa: BLE001
                self._cv_face_cascade = None
                self._cv_profile_cascade = None

        onnx_path = self.model_dir / "fer_vit_tiny.onnx"
        pt_path = self.model_dir / "fer_vit_tiny.pt"
        requested = self.config.vision_backend

        if requested in {"auto", "onnx"} and onnx_path.exists():
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                self._ort_session = ort.InferenceSession(
                    str(onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self._backend = "onnx"
                return
            except Exception:  # noqa: BLE001
                self._ort_session = None

        if requested in {"auto", "pytorch"} and pt_path.exists():
            try:
                import timm  # type: ignore[import-not-found]
                import torch  # type: ignore[import-not-found]

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = timm.create_model(
                    "vit_tiny_patch16_224",
                    pretrained=False,
                    num_classes=len(self._labels),
                )
                state = torch.load(pt_path, map_location=device, weights_only=True)
                model.load_state_dict(state)
                model.to(device).eval()
                self._torch_model = model
                self._torch_device = device
                self._backend = "pytorch"
                return
            except Exception:  # noqa: BLE001
                self._torch_model = None

        self._backend = "fallback"

    @staticmethod
    def _decode_rgb(frame_bytes: bytes) -> np.ndarray | None:
        if not frame_bytes:
            return None
        try:
            import cv2  # type: ignore[import-not-found]

            arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:  # noqa: BLE001
            pass
        try:
            from PIL import Image

            with Image.open(io.BytesIO(frame_bytes)) as img:
                return np.asarray(img.convert("RGB"))
        except Exception:  # noqa: BLE001
            return None

    def _crop_with_padding(
        self,
        rgb: np.ndarray,
        x: int,
        y: int,
        bw: int,
        bh: int,
        pad_ratio: float = 0.10,
    ) -> np.ndarray:
        h, w = rgb.shape[:2]
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        return rgb[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else rgb

    def _detect_crop_and_gaze(self, rgb: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        """Return ``(cropped_rgb, face_detected, gaze_averted)`` using MediaPipe or OpenCV."""
        h, w = rgb.shape[:2]
        if self._face_mesh is not None:
            results = self._face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                return rgb, False, False

            landmarks = results.multi_face_landmarks[0].landmark
            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            pad_x = (max(xs) - min(xs)) * 0.15
            pad_y = (max(ys) - min(ys)) * 0.15
            x0 = max(0, int((min(xs) - pad_x) * w))
            y0 = max(0, int((min(ys) - pad_y) * h))
            x1 = min(w, int((max(xs) + pad_x) * w))
            y1 = min(h, int((max(ys) + pad_y) * h))
            crop = rgb[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else rgb

            # Estimate horizontal head-yaw proxy using nose tip (1) vs cheek edges (234, 454).
            nose_x = landmarks[1].x
            left_x = landmarks[234].x
            right_x = landmarks[454].x
            span = max(1e-4, abs(right_x - left_x))
            center_x = 0.5 * (left_x + right_x)
            yaw_ratio = abs(nose_x - center_x) / span
            gaze_averted = yaw_ratio >= self.config.vision_gaze_yaw_threshold
            return crop, True, gaze_averted

        if self._cv_face_cascade is not None:
            import cv2  # type: ignore[import-not-found]

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            frontal_faces = self._cv_face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )
            if len(frontal_faces) > 0:
                x, y, bw, bh = max(frontal_faces, key=lambda box: int(box[2]) * int(box[3]))
                return self._crop_with_padding(rgb, int(x), int(y), int(bw), int(bh)), True, False

            if self._cv_profile_cascade is not None:
                profile_faces = self._cv_profile_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
                if len(profile_faces) > 0:
                    x, y, bw, bh = max(profile_faces, key=lambda box: int(box[2]) * int(box[3]))
                    return (
                        self._crop_with_padding(rgb, int(x), int(y), int(bw), int(bh)),
                        True,
                        True,
                    )

                flipped_gray = cv2.flip(gray, 1)
                flipped_faces = self._cv_profile_cascade.detectMultiScale(
                    flipped_gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
                if len(flipped_faces) > 0:
                    fx, y, bw, bh = max(flipped_faces, key=lambda box: int(box[2]) * int(box[3]))
                    x = w - int(fx) - int(bw)
                    return (
                        self._crop_with_padding(rgb, x, int(y), int(bw), int(bh)),
                        True,
                        True,
                    )

            return rgb, False, False

        return rgb, False, False

    @staticmethod
    def _preprocess_224(rgb: np.ndarray) -> np.ndarray:
        try:
            import cv2  # type: ignore[import-not-found]

            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        except Exception:  # noqa: BLE001
            from PIL import Image

            resized = np.asarray(Image.fromarray(rgb).resize((224, 224)))

        norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.transpose(norm, (2, 0, 1))[np.newaxis, ...]

    def analyze_frame_bytes(self, frame_bytes: bytes) -> LearnerAffect:
        """Analyze one image frame in memory and discard all intermediate buffers."""
        self._ensure_initialized()
        if self._backend == "fallback":
            return LearnerAffect(face_detected=False, confidence=0.0, source="fallback")

        rgb = self._decode_rgb(frame_bytes)
        if rgb is None:
            return LearnerAffect(face_detected=False, confidence=0.0, source="fallback")

        crop, face_detected, gaze_averted = self._detect_crop_and_gaze(rgb)
        has_detector = self._face_mesh is not None or self._cv_face_cascade is not None
        if not face_detected and has_detector:
            return LearnerAffect(face_detected=False, confidence=0.0, source=self._backend)  # type: ignore[arg-type]

        tensor = self._preprocess_224(crop)
        if self._backend == "onnx" and self._ort_session is not None:
            logits = np.asarray(
                self._ort_session.run(None, {self._ort_input_name: tensor})[0]
            ).squeeze(0)
        elif self._backend == "pytorch" and self._torch_model is not None:
            import torch  # type: ignore[import-not-found]

            with torch.no_grad():
                t_in = torch.from_numpy(tensor).to(self._torch_device)
                logits = self._torch_model(t_in).squeeze(0).cpu().numpy()
        else:
            return LearnerAffect(face_detected=False, confidence=0.0, source="fallback")

        probs = _softmax(logits.astype(np.float64))
        top_idx = int(np.argmax(probs))
        label_str = self._labels[top_idx]
        try:
            expression = LearnerExpression(label_str)
        except ValueError:
            expression = LearnerExpression.NEUTRAL

        confidence = round(float(probs[top_idx]), 4)
        tension = _compute_tension(probs, self._labels, gaze_averted)
        return LearnerAffect(
            expression=expression,
            gaze_averted=gaze_averted,
            tension_score=tension,
            confidence=confidence,
            face_detected=True,
            source=self._backend,  # type: ignore[arg-type]
        )


def create_vision_analyzer(config: Settings) -> BaseVisionAnalyzer:
    """Instantiate the configured vision analyzer (mock or MediaPipe + FER ViT-tiny)."""
    if config.vision_backend == "mock":
        return MockVisionAnalyzer()
    return MediaPipeFERAnalyzer(config)
