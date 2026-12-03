"""Shared InsightFace 68-point 3D facial landmark detection."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_FACE_ANALYZER_CACHE: dict[tuple[str, str, int, float], Any] = {}
_FACE_ANALYZER_LOCK = threading.Lock()


@dataclass
class FaceDetection:
    landmarks: np.ndarray  # (68, 3) in image pixels, iBUG 68-point order
    score: float


def get_face_analyzer(
    model_name: str, model_root: str, det_size: int, det_threshold: float
) -> Any:
    """Load (once per settings) an InsightFace analyzer with 3D 68-point landmarks."""
    root = Path(model_root).resolve()
    key = (model_name, str(root), det_size, det_threshold)
    with _FACE_ANALYZER_LOCK:
        if key not in _FACE_ANALYZER_CACHE:
            from insightface.app import FaceAnalysis

            root.mkdir(parents=True, exist_ok=True)
            analyzer = FaceAnalysis(
                name=model_name,
                root=str(root),
                allowed_modules=["detection", "landmark_3d_68"],
                providers=["CPUExecutionProvider"],
            )
            analyzer.prepare(
                ctx_id=-1, det_thresh=det_threshold, det_size=(det_size, det_size)
            )
            _FACE_ANALYZER_CACHE[key] = analyzer
        return _FACE_ANALYZER_CACHE[key]


def detect_faces(
    analyzer: Any, image_rgb: np.ndarray, *, quarter_turns: int = 0, padding: float = 0.0
) -> list[FaceDetection]:
    """Detect faces, optionally in a padded and turned copy of the image.

    Landmarks are always returned in the coordinates of `image_rgb`.
    """
    height, width = image_rgb.shape[:2]
    pad = int(round(max(height, width) * padding))
    bgr = image_rgb[:, :, ::-1]
    if pad:
        bgr = np.pad(bgr, ((pad, pad), (pad, pad), (0, 0)))
    padded_h, padded_w = bgr.shape[:2]
    turned = np.ascontiguousarray(np.rot90(bgr, quarter_turns))

    faces = []
    for face in analyzer.get(turned):
        raw = getattr(face, "landmark_3d_68", None)
        if raw is None:
            continue
        landmarks = np.array(raw, dtype=np.float64)
        if landmarks.shape != (68, 3) or not np.all(np.isfinite(landmarks)):
            continue
        x, y = landmarks[:, 0].copy(), landmarks[:, 1].copy()
        # Undo np.rot90, which turns the image counterclockwise
        if quarter_turns == 1:
            x, y = padded_w - 1 - y, x
        elif quarter_turns == 2:
            x, y = padded_w - 1 - x, padded_h - 1 - y
        elif quarter_turns == 3:
            x, y = y, padded_h - 1 - x
        landmarks[:, 0], landmarks[:, 1] = x - pad, y - pad
        faces.append(FaceDetection(landmarks, float(getattr(face, "det_score", 1.0))))
    return faces
