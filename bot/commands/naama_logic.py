from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

LOGGER = logging.getLogger(__name__)

Action = Literal["mirror", "sticker"]
Side = Literal["auto", "left", "right", "up", "down"]

_PERSON_CLASS = 0
# COCO Classes: 0: person, 15: cat, 16: dog, 17: horse, 18: sheep,
# 19: cow, 20: elephant, 21: bear, 22: zebra, 23: giraffe
_TARGET_CLASSES = {_PERSON_CLASS, 15, 16, 17, 18, 19, 20, 21, 22, 23}
_KEYPOINT_MIN_CONFIDENCE = 0.4
_MIRROR_SCALE = 1.15
_STICKER_MAX_DIMENSION = 512

# COCO pose keypoint indices
_NOSE, _LEFT_EYE, _RIGHT_EYE, _LEFT_EAR, _RIGHT_EAR = 0, 1, 2, 3, 4
_LEFT_SHOULDER, _RIGHT_SHOULDER, _LEFT_HIP, _RIGHT_HIP = 5, 6, 11, 12

# iBUG 68-point landmark indices: (image-left, image-right) pairs of an upright
# frontal face, and the points that lie on the face's plane of symmetry.
_LANDMARK_PAIRS = np.array(
    [(i, 16 - i) for i in range(8)]
    + [(17 + i, 26 - i) for i in range(5)]
    + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]
    + [(31, 35), (32, 34)]
    + [(48, 54), (49, 53), (50, 52), (58, 56), (59, 55), (60, 64), (61, 63), (67, 65)]
)
_NASION, _NOSE_TIP, _CHIN = 27, 30, 8
_MIDLINE_LANDMARKS = (27, 28, 29, 30, 33, 51, 62, 66, 57, 8)
# Inner eye corner, outer eye corner and ear-side end of the jaw line
_WIDTH_LANDMARKS = {-1: (39, 36, 0), 1: (42, 45, 16)}

# Estimated midline beyond the landmarks, as (along the face axis from the nasion,
# towards the viewer from the nasion) in nasion-chin lengths.
_CROWN_PROFILE = ((-1.0, -0.8), (-0.8, -0.4), (-0.55, -0.12), (-0.3, 0.0))
_NECK_PROFILE = (1.3, -0.35)

# Head turn (degrees) from which the better visible half is always kept
_YAW_PICK_VISIBLE = 12.0
# Width compensation fades in between these head turns (degrees)
_YAW_WARP_START, _YAW_WARP_FULL = 8.0, 22.0
# From this turn (degrees) on, the hidden half is too thin to make a face of
_YAW_HIDDEN_HALF_GONE = 30.0
_MAX_BODY_SLOPE = 0.6
# Head and body get separate axes when they lean apart by more than this (degrees)
_SEPARATE_BODY_ANGLE = 10.0
# Part of the head reaching below the chin, in nasion-chin lengths from the nasion
_HEAD_END_START, _HEAD_END_FULL = 1.02, 1.2
_HEAD_HALF_WIDTH = 1.7

# Photos whose main face is turned at least this much (degrees) are processed upright,
# because segmentation and pose estimation are trained on upright people.
_UPRIGHT_MIN_ROLL = 60.0

# A face is searched for again in turned copies of the image when a person at least
# this large (share of the image) is left without one.
_MIN_FACE_RETRY_AREA = 0.01
_FACE_RETRY_PADDING = 0.25

_MODEL_CACHE: dict[str, Any] = {}
_FACE_ANALYZER_CACHE: dict[tuple[str, str, int, float], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()
# Neither YOLO predictors nor their cached state may be shared by parallel calls
_INFERENCE_LOCK = threading.Lock()


@dataclass
class _FaceDetection:
    landmarks: np.ndarray  # (68, 3) in image pixels
    score: float


@dataclass
class _Instance:
    cls: int
    mask: np.ndarray  # bool, full image size
    area: int
    bounds: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)
    keypoints: np.ndarray | None = None
    face: _FaceDetection | None = None


@dataclass
class MirrorAxis:
    """Straight output axis plus the curved source midline that is folded onto it.

    Positions are expressed as `s` (pixels along `down`) and `d` (pixels along `right`)
    from `origin`. `right` is `down` turned so that an upright face has right = +x.
    """

    origin: np.ndarray
    down: np.ndarray
    fold_s: float = 0.0
    midline: tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (np.array([0.0]), np.array([0.0]))
    )
    yaw_degrees: float = 0.0
    visible_side: int = 0
    # Moves the result along `right`: the midline of a turned head is off its center
    shift: float = 0.0
    face_length: float = 0.0
    # Per side: output distance from the axis -> source distance from the midline
    width_maps: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def right(self) -> np.ndarray:
        return np.array([self.down[1], -self.down[0]])

    def to_axis(self, x: Any, y: Any) -> tuple[Any, Any]:
        dx, dy = x - self.origin[0], y - self.origin[1]
        right = self.right
        return dx * self.down[0] + dy * self.down[1], dx * right[0] + dy * right[1]

    def midline_at(self, s: Any) -> Any:
        return np.interp(s, *self.midline)

    def source_distance(self, s: np.ndarray, distance: np.ndarray, side: int) -> np.ndarray:
        """Source distance from the midline for an output distance from the axis."""
        width_map = self.width_maps.get(side)
        strength = _smoothstep(self.yaw_degrees, _YAW_WARP_START, _YAW_WARP_FULL)
        if width_map is None or strength <= 0 or self.face_length <= 0:
            return distance
        knots_out, knots_src = width_map
        warped = np.interp(distance, knots_out, knots_src)
        warped = warped + np.maximum(distance - knots_out[-1], 0.0)
        # Full strength on the head, fading out above it and down the neck
        rel = s / self.face_length
        weight = strength * np.interp(rel, (-1.6, -0.5, 1.2, 1.9), (0.0, 1.0, 1.0, 0.0))
        return distance + (warped - distance) * weight


def _smoothstep(value: float, low: float, high: float) -> float:
    t = min(1.0, max(0.0, (value - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    return vector / norm


# --- Models -----------------------------------------------------------------


def _get_model(model_name: str, model_loader: Any = None) -> Any:
    if model_loader is not None:
        return model_loader(model_name)
    with _MODEL_CACHE_LOCK:
        if model_name not in _MODEL_CACHE:
            from ultralytics import YOLO
            _MODEL_CACHE[model_name] = YOLO(model_name)
        return _MODEL_CACHE[model_name]


def _get_face_analyzer(
    model_name: str, model_root: str, det_size: int, det_threshold: float
) -> Any:
    root = Path(model_root).resolve()
    key = (model_name, str(root), det_size, det_threshold)
    with _MODEL_CACHE_LOCK:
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


# --- Detection --------------------------------------------------------------


def _detect_faces(
    analyzer: Any, image_rgb: np.ndarray, *, quarter_turns: int = 0, padding: float = 0.0
) -> list[_FaceDetection]:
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
        faces.append(_FaceDetection(landmarks, float(getattr(face, "det_score", 1.0))))
    return faces


def _points_inside(mask: np.ndarray, points: np.ndarray) -> float:
    """Share of the points that hit the mask."""
    if len(points) == 0:
        return 0.0
    height, width = mask.shape
    xy = np.round(points[:, :2]).astype(int)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    return float(np.count_nonzero(mask[xy[valid, 1], xy[valid, 0]])) / len(points)


def _match_to_instances(
    instances: list[_Instance], point_sets: list[np.ndarray], weights: list[float]
) -> dict[int, int]:
    """Pair point sets with instance masks one-to-one: {instance index: set index}."""
    candidates = []
    for set_idx, points in enumerate(point_sets):
        for inst_idx, inst in enumerate(instances):
            inside = _points_inside(inst.mask, points)
            if inst.cls == _PERSON_CLASS and inside >= 0.5:
                candidates.append((inside * weights[set_idx], set_idx, inst_idx))
    matches: dict[int, int] = {}
    used: set[int] = set()
    for _, set_idx, inst_idx in sorted(candidates, reverse=True):
        if inst_idx not in matches and set_idx not in used:
            matches[inst_idx] = set_idx
            used.add(set_idx)
    return matches


def _assign_keypoints(instances: list[_Instance], pose_results: Any) -> None:
    if not pose_results or getattr(pose_results[0], "keypoints", None) is None:
        return
    people = np.asarray(pose_results[0].keypoints.data.cpu().numpy(), dtype=np.float64)
    if people.ndim != 3 or people.shape[0] == 0 or people.shape[1] < 17 or people.shape[2] < 3:
        return
    visible = [person[person[:, 2] >= _KEYPOINT_MIN_CONFIDENCE] for person in people]
    # Prefer the skeleton with more visible joints when several fit the same mask
    matches = _match_to_instances(instances, visible, [1 + len(v) / 17 for v in visible])
    for inst_idx, person_idx in matches.items():
        instances[inst_idx].keypoints = people[person_idx]


def _assign_faces(instances: list[_Instance], analyzer: Any, image_rgb: np.ndarray) -> None:
    image_area = image_rgb.shape[0] * image_rgb.shape[1]
    # The detector misses faces turned sideways or upside down, and ones that fill the frame
    attempts = [(0, 0.0)] + [(turns, _FACE_RETRY_PADDING) for turns in (0, 1, 3, 2)]
    best: dict[int, _FaceDetection] = {}
    for attempt, (quarter_turns, padding) in enumerate(attempts):
        missing = [
            inst
            for inst in instances
            if inst.cls == _PERSON_CLASS
            and inst.face is None
            and (attempt == 0 or inst.area >= _MIN_FACE_RETRY_AREA * image_area)
        ]
        if not missing:
            break
        faces = _detect_faces(
            analyzer, image_rgb, quarter_turns=quarter_turns, padding=padding
        )
        matches = _match_to_instances(
            missing, [face.landmarks for face in faces], [face.score for face in faces]
        )
        for inst_idx, face_idx in matches.items():
            inst = missing[inst_idx]
            if attempt == 0:
                inst.face = faces[face_idx]
            elif id(inst) not in best or faces[face_idx].score > best[id(inst)].score:
                best[id(inst)] = faces[face_idx]
    for inst in instances:
        if inst.face is None:
            inst.face = best.get(id(inst))


def _collect_instances(
    seg_result: Any, size: tuple[int, int], mask_threshold: float
) -> list[_Instance]:
    masks = seg_result.masks.data.cpu().numpy()
    classes = seg_result.boxes.cls.cpu().numpy()
    width, height = size
    instances = []
    for raw_mask, cls in zip(masks, classes):
        if int(cls) not in _TARGET_CLASSES:
            continue
        mask = raw_mask > mask_threshold
        if mask.shape != (height, width):
            mask = np.asarray(
                Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
            )
        ys, xs = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        if len(ys) == 0:
            continue
        bounds = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        instances.append(_Instance(int(cls), mask, int(mask.sum()), bounds))
    # Smaller/background targets are drawn first
    instances.sort(key=lambda inst: inst.area)
    return instances


# --- Mirror axis ------------------------------------------------------------


def _keypoint(keypoints: np.ndarray | None, *indices: int) -> np.ndarray | None:
    """Mean position of the keypoints, or None unless all of them are confident."""
    if keypoints is None:
        return None
    points = keypoints[list(indices)]
    if np.any(points[:, 2] < _KEYPOINT_MIN_CONFIDENCE):
        return None
    return points[:, :2].mean(axis=0)


def _build_midline(
    axis: MirrorAxis, points: list[np.ndarray], body: list[np.ndarray], spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth single-valued midline through face points, continued along the body."""
    knots: list[tuple[float, float]] = []
    for point in sorted(points, key=lambda p: axis.to_axis(p[0], p[1])[0]):
        s, d = axis.to_axis(point[0], point[1])
        if not knots or s - knots[-1][0] >= spacing:
            knots.append((float(s), float(d)))
    for point in body:
        s, d = axis.to_axis(point[0], point[1])
        last_s, last_d = knots[-1]
        step = float(s) - last_s
        if step >= spacing * 4:
            limit = step * _MAX_BODY_SLOPE
            knots.append((float(s), last_d + float(np.clip(d - last_d, -limit, limit))))
    knot_s, knot_d = np.array(knots).T
    samples = np.arange(knot_s[0] - 8 * spacing, knot_s[-1] + 8 * spacing, spacing / 2)
    values = np.interp(samples, knot_s, knot_d)
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.6) ** 2)
    padded = np.pad(values, 4, mode="edge")
    return samples, np.convolve(padded, kernel / kernel.sum(), mode="valid")


def _axis_from_face(
    landmarks: np.ndarray, keypoints: np.ndarray | None = None
) -> MirrorAxis | None:
    """Axis from 3D landmarks, using the face's own plane of symmetry."""
    lateral = _unit(
        (landmarks[_LANDMARK_PAIRS[:, 1]] - landmarks[_LANDMARK_PAIRS[:, 0]]).sum(axis=0)
    )
    if lateral is None:
        return None
    nasion, chin = landmarks[_NASION], landmarks[_CHIN]
    length = float(np.linalg.norm(chin - nasion))
    down3 = chin - nasion
    down3 = _unit(down3 - (down3 @ lateral) * lateral)
    if down3 is None:
        return None
    forward = landmarks[_NOSE_TIP] - (landmarks[0] + landmarks[16]) / 2
    forward = forward - (forward @ lateral) * lateral - (forward @ down3) * down3
    forward = _unit(forward)
    down = _unit(down3[:2])
    if forward is None or down is None:
        return None

    axis = MirrorAxis(origin=nasion[:2].copy(), down=down, face_length=length)
    axis.fold_s = float(axis.to_axis(*landmarks[_NOSE_TIP, :2])[0])

    def estimated(along: float, towards: float) -> np.ndarray:
        return (nasion + (along * down3 + towards * forward) * length)[:2]

    points = [landmarks[i, :2] for i in _MIDLINE_LANDMARKS]
    points += [estimated(*offset) for offset in _CROWN_PROFILE]
    body = [estimated(*_NECK_PROFILE)]
    for pair in ((_LEFT_SHOULDER, _RIGHT_SHOULDER), (_LEFT_HIP, _RIGHT_HIP)):
        center = _keypoint(keypoints, *pair)
        if center is not None:
            body.append(center)
    axis.midline = _build_midline(axis, points, body, spacing=max(length * 0.04, 0.5))

    seen: dict[int, float] = {}  # visible width of each half
    for side, indices in _WIDTH_LANDMARKS.items():
        out, src = [0.0], [0.0]
        for index in indices:
            point = landmarks[index]
            s, d = axis.to_axis(point[0], point[1])
            true_distance = abs(float((point - nasion) @ lateral))
            step = true_distance - out[-1]
            if step < length * 0.05:
                continue
            observed = side * (float(d) - float(axis.midline_at(s)))
            out.append(true_distance)
            src.append(src[-1] + float(np.clip(observed - src[-1], 0.25 * step, 2.0 * step)))
        axis.width_maps[side] = (np.array(out), np.array(src))
        seen[side] = src[-1]
    axis.visible_side = 1 if seen[1] >= seen[-1] else -1
    axis.shift = (seen[1] - seen[-1]) / 2
    axis.yaw_degrees = math.degrees(math.asin(min(1.0, abs(float(lateral[2])))))
    return axis


def _axis_from_keypoints(keypoints: np.ndarray | None) -> MirrorAxis | None:
    """Axis from the YOLO skeleton, for heads without usable face landmarks."""
    shoulders = _keypoint(keypoints, _LEFT_SHOULDER, _RIGHT_SHOULDER)
    hips = _keypoint(keypoints, _LEFT_HIP, _RIGHT_HIP)
    eyes = _keypoint(keypoints, _LEFT_EYE, _RIGHT_EYE)
    ears = _keypoint(keypoints, _LEFT_EAR, _RIGHT_EAR)
    head = _keypoint(keypoints, _NOSE)
    if head is None:
        head = eyes if eyes is not None else ears
    if head is None:
        if shoulders is None:
            return None
        torso = _unit(hips - shoulders) if hips is not None else None
        return MirrorAxis(shoulders, torso if torso is not None else np.array([0.0, 1.0]))

    neck = _unit(shoulders - head) if shoulders is not None else None
    down = None
    for left, right, center in ((_LEFT_EYE, _RIGHT_EYE, eyes), (_LEFT_EAR, _RIGHT_EAR, ears)):
        if center is None or keypoints is None:
            continue
        across = _unit(keypoints[left, :2] - keypoints[right, :2])
        if across is None:
            continue
        candidate = np.array([-across[1], across[0]])
        if neck is None or abs(float(candidate @ neck)) >= 0.5:
            # Seen from behind, left and right swap places
            down = candidate if neck is None or candidate @ neck > 0 else -candidate
            break
    if down is None:
        down = neck if neck is not None else np.array([0.0, 1.0])
    return MirrorAxis(head, down)


def _resolve_axis(inst: _Instance) -> MirrorAxis:
    axis = None
    if inst.face is not None:
        axis = _axis_from_face(inst.face.landmarks, inst.keypoints)
    if axis is None:
        axis = _axis_from_keypoints(inst.keypoints)
    if axis is None:
        x0, y0, x1, y1 = inst.bounds
        axis = MirrorAxis(np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([0.0, 1.0]))
    return axis


def _pick_half(axis: MirrorAxis, mask: np.ndarray, side: Side) -> int:
    """Which half survives: +1/-1 along `axis.right` (or `axis.down` for up/down)."""
    if side in ("left", "right"):
        towards_right = 1 if axis.right[0] >= 0 else -1
        return towards_right if side == "right" else -towards_right
    if side in ("up", "down"):
        towards_bottom = 1 if axis.down[1] >= 0 else -1
        return towards_bottom if side == "down" else -towards_bottom
    if axis.visible_side and axis.yaw_degrees >= _YAW_PICK_VISIBLE:
        return axis.visible_side
    ys, xs = np.nonzero(mask)
    s, d = axis.to_axis(xs, ys)
    on_right = int(np.count_nonzero(d >= axis.midline_at(s)))
    return 1 if on_right * 2 > len(xs) else -1


def _fit_midline(axis: MirrorAxis, mask: np.ndarray, keep: int) -> None:
    """Adapt the fold line to what is actually visible of the kept half."""
    if keep == -axis.visible_side and axis.yaw_degrees >= _YAW_HIDDEN_HALF_GONE:
        # Fold across the middle of the visible head instead of its far edge
        axis.midline = (np.array([0.0]), np.array([axis.shift]))
        axis.width_maps = {}
    else:
        _snap_to_silhouette(axis, mask, keep)


def _snap_to_silhouette(axis: MirrorAxis, mask: np.ndarray, side: int) -> None:
    """Move the head's midline onto the target where it runs outside its outline.

    Happens on near-profile heads, whose midline is the outline itself.
    """
    if axis.face_length <= 0:
        return
    s, d = axis.midline
    reach = np.linspace(0.0, 0.8 * axis.face_length, 60)
    distance = d[:, None] + side * reach[None, :]
    points = (
        axis.origin
        + s[:, None, None] * axis.down
        + distance[..., None] * axis.right
    )
    height, width = mask.shape
    xs, ys = np.round(points[..., 0]).astype(int), np.round(points[..., 1]).astype(int)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    inside = np.zeros(valid.shape, dtype=bool)
    inside[valid] = mask[ys[valid], xs[valid]]

    rel = s / axis.face_length
    known = inside.any(axis=1) & (rel > -1.5) & (rel < 1.6)
    if not known.any():
        return
    shift = np.where(known, reach[inside.argmax(axis=1)], 0.0)
    # Cover the slightly transparent rim too, and hold the value above the head
    shift = np.where(shift > 0, shift + 0.03 * axis.face_length, 0.0)
    first = int(np.argmax(known))
    shift[:first] = shift[first]
    padded = np.pad(shift, 3, mode="edge")
    widest = np.lib.stride_tricks.sliding_window_view(padded, 7).max(axis=1)
    smooth = np.convolve(np.pad(widest, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    axis.midline = (s, d + side * smooth)


def _body_axis(keypoints: np.ndarray | None, face_axis: MirrorAxis) -> MirrorAxis | None:
    """Torso axis, if the body leans differently enough from the head to need its own."""
    shoulders = _keypoint(keypoints, _LEFT_SHOULDER, _RIGHT_SHOULDER)
    if shoulders is None or keypoints is None or face_axis.face_length <= 0:
        return None
    hips = _keypoint(keypoints, _LEFT_HIP, _RIGHT_HIP)
    if hips is not None and np.linalg.norm(hips - shoulders) > face_axis.face_length:
        down = _unit(hips - shoulders)
    else:
        across = keypoints[_LEFT_SHOULDER, :2] - keypoints[_RIGHT_SHOULDER, :2]
        if np.linalg.norm(across) < face_axis.face_length:
            return None
        down = _unit(np.array([-across[1], across[0]]))
        if down is not None and down @ face_axis.down < 0:
            down = -down
    if down is None:
        return None
    angle = math.degrees(math.acos(float(np.clip(down @ face_axis.down, -1.0, 1.0))))
    if angle < _SEPARATE_BODY_ANGLE:
        return None
    return MirrorAxis(shoulders, down)


def _head_weight(axis: MirrorAxis, shape: tuple[int, ...]) -> np.ndarray:
    """1 on the head, 0 on the body, soft in between."""
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]]
    s, d = axis.to_axis(xs, ys)
    below = (s / axis.face_length - _HEAD_END_START) / (_HEAD_END_FULL - _HEAD_END_START)
    beside = (np.abs(d - axis.midline_at(s)) / axis.face_length - _HEAD_HALF_WIDTH) / 0.2
    return (1.0 - np.clip(np.maximum(below, beside), 0.0, 1.0)).astype(np.float32)


# --- Rendering --------------------------------------------------------------


def _soft_alpha(mask: np.ndarray) -> np.ndarray:
    """Anti-aliased 0..1 alpha; pulled slightly inwards to avoid a background fringe."""
    import cv2

    sigma = max(0.8, max(mask.shape) / 900)
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return np.clip((blurred - 0.35) / 0.5, 0.0, 1.0)


def _cut_out(source_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Premultiplied float RGBA layer of the masked target."""
    alpha = _soft_alpha(mask)[..., None]
    return np.concatenate([source_rgb.astype(np.float32) * alpha, alpha * 255.0], axis=2)


def _mirror_layer(
    layer: np.ndarray,
    axis: MirrorAxis,
    side: Side,
    keep: int,
    center: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Fold a premultiplied RGBA layer along the axis, enlarged around `center`."""
    import cv2

    height, width = layer.shape[:2]
    down, right = axis.down, axis.right
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    s, d = axis.to_axis(
        center[0] + (xs - center[0]) / scale, center[1] + (ys - center[1]) / scale
    )
    if side in ("up", "down"):
        s = axis.fold_s + keep * np.abs(s - axis.fold_s)
    else:
        distance = np.abs(d - axis.shift)
        d = axis.midline_at(s) + keep * axis.source_distance(s, distance, keep)
    map_x = axis.origin[0] + s * down[0] + d * right[0]
    map_y = axis.origin[1] + s * down[1] + d * right[1]
    return cv2.remap(
        layer,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _mirror_target(layer: np.ndarray, inst: _Instance, side: Side, scale: float) -> np.ndarray:
    axis = _resolve_axis(inst)
    body = None if side in ("up", "down") else _body_axis(inst.keypoints, axis)

    # Grow around the point of the axis that is level with the middle of the target
    main = body if body is not None else axis
    x0, y0, x1, y1 = inst.bounds
    center = main.origin + main.to_axis((x0 + x1) / 2, (y0 + y1) / 2)[0] * main.down

    if body is None:
        keep = _pick_half(axis, inst.mask, side)
        if side not in ("up", "down"):
            _fit_midline(axis, inst.mask, keep)
        return _mirror_layer(layer, axis, side, keep, center, scale)

    weight = _head_weight(axis, inst.mask.shape)
    head_keep = _pick_half(axis, inst.mask & (weight > 0.5), side)
    _fit_midline(axis, inst.mask, head_keep)
    head = _mirror_layer(layer * weight[..., None], axis, side, head_keep, center, scale)
    # The body keeps everything the head does not fully cover, so the neck overlaps
    body_layer = layer * (1.0 - np.clip(weight * 4.0 - 3.0, 0.0, 1.0))[..., None]
    body_keep = _pick_half(body, inst.mask & (weight < 0.5), side)
    body_layer = _mirror_layer(body_layer, body, side, body_keep, center, scale)
    return head + body_layer * (1.0 - head[..., 3:] / 255.0)


def _erase_targets(source_rgb: np.ndarray, instances: list[_Instance]) -> np.ndarray:
    """Fill the targets with their surroundings so the dropped halves do not show."""
    import cv2

    height, width = source_rgb.shape[:2]
    union = np.any([inst.mask for inst in instances], axis=0).astype(np.uint8)
    if union.all():
        return source_rgb
    factor = min(1.0, 320 / max(height, width))
    small_size = (max(1, round(width * factor)), max(1, round(height * factor)))
    small = cv2.resize(source_rgb, small_size, interpolation=cv2.INTER_AREA)
    small_mask = (cv2.resize(union.astype(np.float32), small_size, interpolation=cv2.INTER_AREA) > 0)
    small_mask = cv2.dilate(small_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    if small_mask.all():
        return source_rgb
    filled = cv2.inpaint(small, small_mask, 4, cv2.INPAINT_TELEA)
    smooth = cv2.GaussianBlur(filled, (0, 0), 3)
    filled = np.where(small_mask[..., None] > 0, smooth, filled)
    filled = cv2.resize(filled, (width, height), interpolation=cv2.INTER_CUBIC)

    sigma = max(1.0, max(height, width) / 400)
    reach = 2 * int(round(2 * sigma)) + 1
    grown = cv2.dilate(union, np.ones((reach, reach), np.uint8)).astype(np.float32)
    weight = cv2.GaussianBlur(grown, (0, 0), sigma)[..., None]
    return (source_rgb * (1 - weight) + filled * weight).round().astype(np.uint8)


def _encode_png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _encode_sticker(canvas: np.ndarray) -> bytes | None:
    alpha = canvas[..., 3]
    visible = alpha > 1.0
    if not visible.any():
        return None
    ys, xs = np.where(visible.any(axis=1))[0], np.where(visible.any(axis=0))[0]
    canvas = canvas[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    alpha = canvas[..., 3:]
    color = canvas[..., :3] * 255.0 / np.maximum(alpha, 1e-3)
    rgba = np.concatenate([color, alpha], axis=2).clip(0, 255).round().astype(np.uint8)
    image = Image.fromarray(rgba)
    longest = max(image.size)
    if longest > _STICKER_MAX_DIMENSION:
        ratio = _STICKER_MAX_DIMENSION / longest
        image = image.resize(
            (max(1, int(image.width * ratio)), max(1, int(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    return _encode_png(image)


def _upright_quarter_turns(instances: list[_Instance]) -> int:
    """Counterclockwise quarter turns that bring the most prominent face upright."""
    for inst in reversed(instances):
        if inst.face is None:
            continue
        axis = _axis_from_face(inst.face.landmarks)
        if axis is None:
            continue
        # 0 = upright, 90 = chin points left, -90 = chin points right
        roll = math.degrees(math.atan2(-axis.down[0], axis.down[1]))
        return round(roll / 90) % 4 if abs(roll) >= _UPRIGHT_MIN_ROLL else 0
    return 0


def compose_naama_image(
    image_bytes: bytes,
    *,
    model_name: str,
    confidence_threshold: float = 0.25,
    mask_threshold: float = 0.35,
    face_model_name: str = "",
    face_model_root: str = "",
    face_det_size: int = 640,
    face_det_threshold: float = 0.5,
    action: Action = "mirror",
    side: Side = "auto",
    model_loader: Any = None,
    face_analyzer_loader: Callable[[], Any] | None = None,
) -> bytes | None:
    """Mirror (or cut out) every person and animal in the image.

    Faces are folded along their own midline, so tilted and turned heads stay whole.
    Without `face_model_name` the axis comes from the YOLO pose skeleton only.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as source_image:
            source_rgb = np.asarray(ImageOps.exif_transpose(source_image).convert("RGB"))
    except OSError:
        return None

    needs_axis = action == "mirror" or side != "auto"

    def detect(image_rgb: np.ndarray) -> list[_Instance]:
        # Ultralytics expects BGR arrays. Retina masks come back in image resolution,
        # free of the letterbox padding of the network input.
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        seg_results = _get_model(model_name, model_loader).predict(
            source=image_bgr,
            task="segment",
            conf=confidence_threshold,
            device="cpu",
            retina_masks=True,
            verbose=False,
        )
        if not seg_results or seg_results[0].masks is None:
            return []
        size = (image_rgb.shape[1], image_rgb.shape[0])
        instances = _collect_instances(seg_results[0], size, mask_threshold)
        if not needs_axis or not any(inst.cls == _PERSON_CLASS for inst in instances):
            return instances

        pose_model_name = model_name.replace("-seg", "-pose")
        pose_results = _get_model(pose_model_name, model_loader).predict(
            source=image_bgr,
            task="pose",
            conf=confidence_threshold,
            device="cpu",
            verbose=False,
        )
        _assign_keypoints(instances, pose_results)
        if face_analyzer_loader is None and not face_model_name:
            return instances
        try:
            analyzer = (
                face_analyzer_loader()
                if face_analyzer_loader is not None
                else _get_face_analyzer(
                    face_model_name, face_model_root, face_det_size, face_det_threshold
                )
            )
            _assign_faces(instances, analyzer, image_rgb)
        except Exception:
            LOGGER.exception("!naama: face landmarks unavailable, using pose only")
        return instances

    with _INFERENCE_LOCK:
        instances = detect(source_rgb)
        upright = _upright_quarter_turns(instances)
        # People in sideways or upside-down photos may go entirely unnoticed
        attempts = (upright,) if instances else (2, 1, 3)
        quarter_turns = 0
        for turns in attempts:
            if turns == 0:
                break
            turned_rgb = np.ascontiguousarray(np.rot90(source_rgb, turns))
            turned_instances = detect(turned_rgb)
            if turned_instances:
                source_rgb, instances, quarter_turns = turned_rgb, turned_instances, turns
                break
    if not instances:
        return None

    if action == "sticker":
        canvas = np.zeros((*source_rgb.shape[:2], 4), dtype=np.float32)
    else:
        # Top/bottom folds cover too little of the target for a believable fill
        erase = side not in ("up", "down")
        background = _erase_targets(source_rgb, instances) if erase else source_rgb
        background = background.astype(np.float32)
        canvas = np.concatenate(
            [background, np.full((*source_rgb.shape[:2], 1), 255.0, np.float32)], axis=2
        )

    for inst in instances:
        layer = _cut_out(source_rgb, inst.mask)
        if needs_axis:
            scale = _MIRROR_SCALE if action == "mirror" else 1.0
            layer = _mirror_target(layer, inst, side, scale)
        canvas = layer + canvas * (1.0 - layer[..., 3:] / 255.0)

    canvas = np.rot90(canvas, -quarter_turns)
    if action == "sticker":
        return _encode_sticker(canvas)
    return _encode_png(Image.fromarray(canvas[..., :3].clip(0, 255).round().astype(np.uint8)))
