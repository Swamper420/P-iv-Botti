"""Talking photo: warp a still face so that it speaks the given audio.

The mouth follows the speech: the loudness of each video frame sets how far the jaw
drops, and the spectral balance of the voice sets whether the lips round (o, u) or
spread (i, e, s). Blinks, eyebrow lifts on stressed syllables and a slight head sway
keep the face alive. Every movement is a backward warp in the face's own coordinate
frame (built from InsightFace's 68 landmarks), so tilted heads open their mouths
along their own chin direction.
"""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from bot.faces import FaceDetection, detect_faces

LOGGER = logging.getLogger(__name__)

_ANALYSIS_SAMPLE_RATE = 16_000
# The mouth shapes a sound slightly before it is heard
_MOUTH_LEAD_SECONDS = 0.04
# Closed-mouth frames after the speech, so the video does not end mid-word
_TAIL_SECONDS = 0.4
_SPECTRUM_BAND_HZ = (150.0, 4000.0)
# Loudness range (dB below the loudest syllables) mapped onto the mouth opening
_DYNAMIC_RANGE_DB = 32.0
_MIN_RANGE_DB = 12.0
_SILENCE_DB = -55.0

# Movement sizes in nasion-chin lengths (the face length)
_JAW_DROP = 0.17
_UPPER_LIP_LIFT = 0.03
_UPPER_LIP_REACH = 0.22
_NECK_FADE = 0.45
_PUCKER = 0.16
_SPREAD = 0.09
_BROW_LIFT = 0.03
_BROW_REACH = 0.35
_NOD = 0.012
_TEETH_HEIGHT = 0.05
_TONGUE_MIN_GAP = 0.05
_SWAY_DEGREES = 1.2
# Head motion is full inside this many face lengths from the head center, none outside
_HEAD_FADE = (1.05, 1.65)

_BLINK_SHAPE = ((0.0, 0.0), (0.05, 1.0), (0.09, 1.0), (0.18, 0.0))
_BLINK_INTERVAL_SECONDS = (2.2, 5.0)
_FIRST_BLINK_SECONDS = (0.5, 1.5)

# Face detection retries: (quarter turns, padding) until any face is found
_DETECTION_ATTEMPTS = ((0, 0.0), (0, 0.25), (1, 0.25), (3, 0.25), (2, 0.25))
_DETECT_LOCK = threading.Lock()

# iBUG 68-point indices
_NASION, _CHIN = 27, 8
_OUTER_LIPS = tuple(range(48, 60))
_INNER_LIPS = tuple(range(60, 68))
_MOUTH_CORNERS = (48, 54)
_SEAM_PAIRS = ((61, 67), (62, 66), (63, 65))
_JAW_SIDES = ((3, 4, 5), (11, 12, 13))
_SKIN_POINTS = (1, 2, 3, 13, 14, 15, 29, 31, 35)
# (corners, upper lid, lower lid, brow) for both eyes
_EYES = (
    ((36, 39), (37, 38), (41, 40), tuple(range(17, 22))),
    ((42, 45), (43, 44), (47, 46), tuple(range(22, 27))),
)


@dataclass(frozen=True)
class SpeechTrack:
    """Per video frame speech features."""

    openness: np.ndarray  # 0 = closed .. 1 = loudest syllables
    rounding: np.ndarray  # -1 = spread (i, e, s) .. +1 = rounded (o, u)
    emphasis: np.ndarray  # 0 .. 1, peaks on stressed syllable onsets
    duration_seconds: float


@dataclass(frozen=True)
class FramePose:
    jaw: float = 0.0  # jaw drop, pixels
    lip_lift: float = 0.0  # upper lip lift, pixels
    pucker: float = 0.0  # lip width change: > 0 narrows, < 0 widens
    brow: float = 0.0  # eyebrow lift, pixels
    blink: float = 0.0  # 0 = open .. 1 = closed
    angle: float = 0.0  # head sway, radians
    nod: float = 0.0  # head drop along the face axis, pixels

    def key(self) -> tuple[float, ...]:
        return tuple(round(value, 2) for value in (
            self.jaw, self.lip_lift, self.pucker * 100, self.brow,
            self.blink * 100, math.degrees(self.angle) * 20, self.nod,
        ))


@dataclass(frozen=True)
class _EyeRig:
    top: tuple[np.ndarray, np.ndarray]  # (d knots, s knots) of the upper lid
    bottom: tuple[np.ndarray, np.ndarray]  # (d knots, s knots) of the lower lid
    lid_height: float  # skin above the lid that stretches over a closing eye


@dataclass(frozen=True)
class FaceRig:
    """Face geometry in `s` (pixels along `down`) and `d` (pixels along `right`)."""

    origin: np.ndarray
    down: np.ndarray
    right: np.ndarray
    length: float
    seam: tuple[np.ndarray, np.ndarray]  # (d knots, s knots) where the lips meet
    mouth_center: float  # d
    mouth_half_width: float
    chin_below_seam: float
    jaw_left: float  # d of the jaw edges at mouth height
    jaw_right: float
    brow_s: float
    brow_d: tuple[float, float]
    eye_top_s: float
    eyes: tuple[_EyeRig, ...]
    head_center: np.ndarray
    pivot: np.ndarray
    interior_rgb: np.ndarray
    teeth_rgb: np.ndarray
    tongue_rgb: np.ndarray

    def to_face(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = x - self.origin[0], y - self.origin[1]
        return dx * self.down[0] + dy * self.down[1], dx * self.right[0] + dy * self.right[1]

    def to_image(self, s: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.origin[0] + s * self.down[0] + d * self.right[0]
        y = self.origin[1] + s * self.down[1] + d * self.right[1]
        return x, y


@dataclass(frozen=True)
class TalkingFaceVideo:
    data: bytes
    width: int
    height: int
    duration_seconds: float


# --- Speech analysis --------------------------------------------------------------


def _smoothstep(value: Any, low: float, high: float) -> Any:
    t = np.clip((value - low) / max(high - low, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _follow(values: np.ndarray, attack: float, release: float, fps: float) -> np.ndarray:
    """Exponential follower with separate rise and fall rates (given at 25 fps)."""
    attack = 1.0 - (1.0 - attack) ** (25.0 / fps)
    release = 1.0 - (1.0 - release) ** (25.0 / fps)
    out = np.empty_like(values)
    level = 0.0
    for i, value in enumerate(values):
        level += (value - level) * (attack if value > level else release)
        out[i] = level
    return out


def analyze_speech(
    samples: np.ndarray,
    sample_rate: int,
    fps: int,
    *,
    lead_seconds: float = _MOUTH_LEAD_SECONDS,
) -> SpeechTrack:
    """Mouth opening, lip rounding and emphasis for each video frame of the audio."""
    samples = np.asarray(samples, dtype=np.float64).ravel()
    duration = len(samples) / sample_rate
    count = max(1, math.ceil(duration * fps))
    window = max(16, int(round(sample_rate * 2.0 / fps)))
    nfft = 1 << (window - 1).bit_length()

    centers = (np.arange(count) + 0.5) / fps + lead_seconds
    starts = np.round(centers * sample_rate).astype(np.int64) - window // 2 + window
    padded = np.pad(samples, (window, window))
    index = np.clip(starts[:, None] + np.arange(window)[None, :], 0, len(padded) - 1)
    hann = np.hanning(window)
    frames = padded[index] * hann
    rms = np.sqrt(np.mean(frames**2, axis=1) / np.mean(hann**2))

    level_db = 20.0 * np.log10(rms + 1e-7)
    peak = float(np.percentile(level_db, 97))
    if peak < _SILENCE_DB:
        zeros = np.zeros(count)
        return SpeechTrack(zeros, zeros.copy(), zeros.copy(), duration)
    # Pauses set the closed level, but even pauseless audio keeps some range
    quiet = float(np.percentile(level_db, 10))
    low = min(max(quiet, peak - _DYNAMIC_RANGE_DB), peak - _MIN_RANGE_DB)
    raw_open = _smoothstep(level_db, low, peak - 2.0)
    openness = np.clip(_follow(raw_open, attack=0.7, release=0.5, fps=fps), 0.0, 1.0)

    spectrum = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    band = (freqs >= _SPECTRUM_BAND_HZ[0]) & (freqs <= _SPECTRUM_BAND_HZ[1])
    power = spectrum[:, band]
    centroid = (power * freqs[band]).sum(axis=1) / (power.sum(axis=1) + 1e-12)
    log_centroid = np.log(centroid + 1.0)
    voiced = raw_open > 0.25
    rounding = np.zeros(count)
    if np.count_nonzero(voiced) >= 3:
        # Relative to this voice: its own darkest and brightest vowels
        dark, bright = np.percentile(log_centroid[voiced], (20, 80))
        center = float(dark + bright) / 2
        spread = float(bright - dark) / 2 + 0.05
        rounding = np.clip(-(log_centroid - center) / spread * 0.7, -1.0, 1.0)
        rounding *= np.clip(raw_open * 2.0, 0.0, 1.0)
        rounding = _follow(rounding, attack=0.5, release=0.5, fps=fps)

    # Stressed syllables: the mouth opens clearly wider than it just was
    baseline = _follow(openness, attack=0.12, release=0.12, fps=fps)
    rise = np.clip(openness - baseline, 0.0, None)
    scale = max(float(np.percentile(rise, 98)), 0.15)
    emphasis = _follow(np.clip(rise / scale, 0.0, 1.0), attack=0.6, release=0.15, fps=fps)

    return SpeechTrack(openness, rounding, np.clip(emphasis, 0.0, 1.0), duration)


def _blink_curve(count: int, fps: int, rng: np.random.Generator) -> np.ndarray:
    blink = np.zeros(count)
    times = np.arange(count) / fps
    shape_t, shape_v = zip(*_BLINK_SHAPE)
    start = rng.uniform(*_FIRST_BLINK_SECONDS)
    while start < times[-1]:
        blink = np.maximum(
            blink, np.interp(times - start, shape_t, shape_v, left=0.0, right=0.0)
        )
        start += rng.uniform(*_BLINK_INTERVAL_SECONDS)
    return blink


def plan_poses(
    track: SpeechTrack,
    face_length: float,
    fps: int,
    *,
    mouth_scale: float = 1.0,
    tail_seconds: float = _TAIL_SECONDS,
    seed: int = 0,
) -> list[FramePose]:
    """Face pose of every video frame: the speech plus a closed-mouth tail."""
    tail = int(round(tail_seconds * fps))
    openness = np.concatenate([track.openness, np.zeros(tail)])
    rounding = np.concatenate([track.rounding, np.zeros(tail)])
    emphasis = np.concatenate([track.emphasis, np.zeros(tail)])
    # The tail starts from wherever the mouth was and closes smoothly
    openness = _follow(openness, attack=1.0, release=0.5, fps=fps)
    emphasis = _follow(emphasis, attack=1.0, release=0.3, fps=fps)
    count = len(openness)

    rng = np.random.default_rng(seed)
    blink = _blink_curve(count, fps, rng)
    times = np.arange(count) / fps
    phases = rng.uniform(0.0, 2.0 * math.pi, 2)
    activity = _follow(openness, attack=0.08, release=0.04, fps=fps)
    sway = 0.6 * np.sin(2 * math.pi * 0.21 * times + phases[0]) + 0.4 * np.sin(
        2 * math.pi * 0.47 * times + phases[1]
    )
    angle = np.radians(_SWAY_DEGREES) * sway * (0.35 + 0.65 * np.clip(activity * 2, 0, 1))

    spread = np.clip(-rounding, 0.0, 1.0)
    jaw = openness * (1.0 - 0.3 * spread) * _JAW_DROP * face_length * mouth_scale
    lip_lift = openness * _UPPER_LIP_LIFT * face_length * mouth_scale
    pucker = (
        np.clip(rounding, 0, 1) * _PUCKER - spread * _SPREAD
    ) * np.sqrt(openness) * min(mouth_scale, 1.5)
    brow = emphasis * _BROW_LIFT * face_length
    nod = emphasis * _NOD * face_length

    return [
        FramePose(
            jaw=float(jaw[i]), lip_lift=float(lip_lift[i]), pucker=float(pucker[i]),
            brow=float(brow[i]), blink=float(blink[i]), angle=float(angle[i]),
            nod=float(nod[i]),
        )
        for i in range(count)
    ]


# --- Face rig -----------------------------------------------------------------------


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    return vector / norm


def _knots(d: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(d, kind="stable")
    return d[order], s[order]


def _sample_rgb(image_rgb: np.ndarray, points: np.ndarray, radius: int) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    samples = []
    for x, y in np.round(points).astype(int):
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        if x0 < x1 and y0 < y1:
            samples.append(image_rgb[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return np.array([150.0, 110.0, 100.0])
    return np.median(np.concatenate(samples).astype(np.float64), axis=0)


def build_face_rig(landmarks: np.ndarray, image_rgb: np.ndarray) -> FaceRig | None:
    """Face geometry and mouth colors for animating one face, None if degenerate."""
    points = np.asarray(landmarks, dtype=np.float64)[:, :2]
    down = _unit(points[_CHIN] - points[_NASION])
    if down is None:
        return None
    right = np.array([down[1], -down[0]])
    length = float(np.linalg.norm(points[_CHIN] - points[_NASION]))
    origin = points[list(_INNER_LIPS)].mean(axis=0)
    rel = points - origin
    s_all, d_all = rel @ down, rel @ right

    corners = list(_MOUTH_CORNERS)
    mouth_center = float(d_all[corners].mean())
    half_width = float(abs(d_all[corners[1]] - d_all[corners[0]]) / 2)
    if length < 8.0 or half_width < 1.5:
        return None

    seam_d = np.array([d_all[corners[0]], *(
        (d_all[a] + d_all[b]) / 2 for a, b in _SEAM_PAIRS
    ), d_all[corners[1]]])
    seam_s = np.array([s_all[corners[0]], *(
        (s_all[a] + s_all[b]) / 2 for a, b in _SEAM_PAIRS
    ), s_all[corners[1]]])
    seam = _knots(seam_d, seam_s)
    seam_center = float(np.interp(mouth_center, *seam))
    chin_below_seam = max(float(s_all[_CHIN]) - seam_center, 0.15 * length)

    jaw_a = float(d_all[list(_JAW_SIDES[0])].mean())
    jaw_b = float(d_all[list(_JAW_SIDES[1])].mean())
    jaw_left = min(min(jaw_a, jaw_b), mouth_center - 1.2 * half_width)
    jaw_right = max(max(jaw_a, jaw_b), mouth_center + 1.2 * half_width)

    eyes = []
    brow_points = []
    eye_tops = []
    for (c0, c1), (u0, u1), (l0, l1), brow in _EYES:
        top = _knots(d_all[[c0, u0, u1, c1]], s_all[[c0, u0, u1, c1]])
        bottom = _knots(d_all[[c0, l0, l1, c1]], s_all[[c0, l0, l1, c1]])
        brow_s = float(s_all[list(brow)].mean())
        lid_top = float(s_all[[u0, u1]].mean())
        lid_height = max(2.0, (lid_top - brow_s) * 0.75)
        eyes.append(_EyeRig(top, bottom, lid_height))
        brow_points.extend(brow)
        eye_tops.append(lid_top)

    brow_d = d_all[brow_points]
    head_center = points.mean(axis=0) - 0.15 * length * down
    pivot = points[_CHIN] + 0.35 * length * down

    lips = _sample_rgb(image_rgb, points[list(_OUTER_LIPS)], radius=1)
    skin = _sample_rgb(image_rgb, points[list(_SKIN_POINTS)], radius=2)
    skin_luma = float(skin @ np.array([0.299, 0.587, 0.114]))
    teeth_level = float(np.clip(0.8 * skin_luma + 70.0, 120.0, 240.0))

    return FaceRig(
        origin=origin,
        down=down,
        right=right,
        length=length,
        seam=seam,
        mouth_center=mouth_center,
        mouth_half_width=half_width,
        chin_below_seam=chin_below_seam,
        jaw_left=jaw_left,
        jaw_right=jaw_right,
        brow_s=float(s_all[brow_points].mean()),
        brow_d=(float(brow_d.min()), float(brow_d.max())),
        eye_top_s=float(np.mean(eye_tops)),
        eyes=tuple(eyes),
        head_center=head_center,
        pivot=pivot,
        interior_rgb=np.clip(lips * np.array([0.42, 0.22, 0.22]) + [18, 4, 6], 0, 255),
        teeth_rgb=teeth_level * np.array([1.0, 0.97, 0.9]),
        tongue_rgb=np.clip(lips * np.array([0.85, 0.5, 0.5]) + [30, 6, 8], 0, 255),
    )


def _pick_face(faces: list[FaceDetection]) -> FaceDetection | None:
    def size(face: FaceDetection) -> float:
        xy = face.landmarks[:, :2]
        extent = xy.max(axis=0) - xy.min(axis=0)
        return float(extent[0] * extent[1]) * face.score

    return max(faces, key=size, default=None)


def find_main_face(analyzer: Any, image_rgb: np.ndarray) -> FaceDetection | None:
    """Largest face, searched again in padded and turned copies when none is found."""
    with _DETECT_LOCK:
        for quarter_turns, padding in _DETECTION_ATTEMPTS:
            faces = detect_faces(
                analyzer, image_rgb, quarter_turns=quarter_turns, padding=padding
            )
            if faces:
                return _pick_face(faces)
    return None


# --- Frame rendering ----------------------------------------------------------------


class FaceAnimator:
    """Renders posed frames of one face by warping only the region around the head."""

    def __init__(self, image_rgb: np.ndarray, rig: FaceRig) -> None:
        import cv2

        self._cv2 = cv2
        self.image = np.ascontiguousarray(image_rgb)
        self.rig = rig
        height, width = image_rgb.shape[:2]
        reach = _HEAD_FADE[1] * rig.length + 2
        cx, cy = rig.head_center
        self.x0, self.x1 = max(0, int(cx - reach)), min(width, int(math.ceil(cx + reach)) + 1)
        self.y0, self.y1 = max(0, int(cy - reach)), min(height, int(math.ceil(cy + reach)) + 1)
        ys, xs = np.mgrid[self.y0:self.y1, self.x0:self.x1]
        self._xs = xs.astype(np.float64)
        self._ys = ys.astype(np.float64)
        dist = np.hypot(self._xs - cx, self._ys - cy) / rig.length
        self._head_weight = 1.0 - _smoothstep(dist, *_HEAD_FADE)

    def render(self, pose: FramePose) -> np.ndarray:
        rig = self.rig
        xs, ys = self._xs, self._ys

        if pose.angle or pose.nod:
            # Undo the head sway: rotate about the neck, then move along the face axis
            cos_a, sin_a = math.cos(-pose.angle), math.sin(-pose.angle)
            px = xs - rig.pivot[0] - pose.nod * rig.down[0]
            py = ys - rig.pivot[1] - pose.nod * rig.down[1]
            rx = rig.pivot[0] + cos_a * px - sin_a * py
            ry = rig.pivot[1] + sin_a * px + cos_a * py
            xs = xs + self._head_weight * (rx - xs)
            ys = ys + self._head_weight * (ry - ys)

        s, d = rig.to_face(xs, ys)
        s_src, d_src, mouth = self._undo_mouth(s, d, pose)
        if pose.brow:
            s_src = self._undo_brows(s_src, d_src, pose.brow)
        if pose.blink > 0.01:
            for eye in rig.eyes:
                s_src = self._undo_blink(s_src, d_src, eye, pose.blink)
        map_x, map_y = rig.to_image(s_src, d_src)

        roi = self._cv2.remap(
            self.image,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=self._cv2.INTER_LINEAR,
            borderMode=self._cv2.BORDER_REPLICATE,
        )
        if mouth is not None:
            roi = self._paint_mouth(roi, *mouth)

        frame = self.image.copy()
        frame[self.y0:self.y1, self.x0:self.x1] = roi
        return frame

    def _lens(self, d: np.ndarray, half_width: float, power: float = 0.6) -> np.ndarray:
        x = (d - self.rig.mouth_center) / max(half_width, 1e-6)
        return np.clip(1.0 - x * x, 0.0, 1.0) ** power

    def _jaw_profile(self, d: np.ndarray) -> np.ndarray:
        rig = self.rig
        inner = 0.6 * rig.mouth_half_width
        left = _smoothstep(d, rig.jaw_left, rig.mouth_center - inner)
        right = 1.0 - _smoothstep(d, rig.mouth_center + inner, rig.jaw_right)
        return np.minimum(left, right)

    def _undo_mouth(
        self, s: np.ndarray, d: np.ndarray, pose: FramePose
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...] | None]:
        rig = self.rig
        if pose.jaw <= 0.05 and abs(pose.pucker) < 1e-3:
            return s, d, None

        seam = np.interp(d, *rig.seam)
        rel = s - seam
        half_width = rig.mouth_half_width * (1.0 - pose.pucker)
        lens = self._lens(d, half_width)
        lens_up = self._lens(d, half_width * 1.05, power=0.8)
        jaw_profile = self._jaw_profile(d)
        chin = rig.chin_below_seam
        neck = _NECK_FADE * rig.length
        reach = _UPPER_LIP_REACH * rig.length

        def lower_shift(r: np.ndarray) -> np.ndarray:
            t = _smoothstep(r, 0.0, chin)
            fade = 1.0 - _smoothstep(r, chin, chin + neck)
            return pose.jaw * (lens * (1.0 - t) + jaw_profile * t) * fade

        def upper_shift(r: np.ndarray) -> np.ndarray:
            return -pose.lip_lift * lens_up * (1.0 - _smoothstep(-r, 0.0, reach))

        top = -pose.lip_lift * lens_up
        bottom = pose.jaw * lens

        # Fixed-point inverse of the (monotonic) shifts on either side of the seam
        below = rel - lower_shift(rel)
        above = rel - upper_shift(rel)
        for _ in range(4):
            below = rel - lower_shift(np.maximum(below, 0.0))
            above = rel - upper_shift(np.minimum(above, 0.0))
        rel_src = np.where(rel >= bottom, np.maximum(below, 0.0), np.minimum(above, 0.0))
        rel_src = np.where((rel > top) & (rel < bottom), 0.0, rel_src)

        # Rounded lips draw in towards the mouth center, spread lips pull out
        weight = np.exp(-((rel / (0.2 * rig.length)) ** 2)) * (
            1.0 - _smoothstep(np.abs(d - rig.mouth_center),
                              rig.mouth_half_width, 2.4 * rig.mouth_half_width)
        )
        d_src = rig.mouth_center + (d - rig.mouth_center) / (1.0 - pose.pucker * weight)

        gap = bottom - top
        if float(gap.max(initial=0.0)) < 0.5:
            return rel_src + seam, d_src, None
        return rel_src + seam, d_src, (rel, top, bottom, d, half_width)

    def _undo_brows(self, s: np.ndarray, d: np.ndarray, lift: float) -> np.ndarray:
        rig = self.rig
        margin = 0.12 * rig.length
        lateral = _smoothstep(d, rig.brow_d[0] - 2 * margin, rig.brow_d[0] - margin / 2) * (
            1.0 - _smoothstep(d, rig.brow_d[1] + margin / 2, rig.brow_d[1] + 2 * margin)
        )
        rise = _smoothstep(s, rig.brow_s - _BROW_REACH * rig.length, rig.brow_s)
        middle = (rig.brow_s + rig.eye_top_s) / 2
        fall = 1.0 - _smoothstep(s, middle, rig.eye_top_s)
        return s + lift * lateral * rise * fall

    @staticmethod
    def _undo_blink(s: np.ndarray, d: np.ndarray, eye: _EyeRig, blink: float) -> np.ndarray:
        top = np.interp(d, *eye.top)
        bottom = np.interp(d, *eye.bottom)
        edge = top + blink * np.maximum(bottom - top, 0.0)
        start = top - eye.lid_height
        # The skin above the lid stretches down to the closing lid edge
        stretched = start + (s - start) * eye.lid_height / (edge - start)
        covering = (s >= start) & (s < edge)
        return np.where(covering, stretched, s)

    def _paint_mouth(
        self,
        roi: np.ndarray,
        rel: np.ndarray,
        top: np.ndarray,
        bottom: np.ndarray,
        d: np.ndarray,
        half_width: float,
    ) -> np.ndarray:
        rig = self.rig
        # Antialiased coverage; a gap thinner than a pixel only partly covers it
        alpha = np.clip(np.minimum(rel - top, bottom - rel) + 0.5, 0.0, 1.0)
        alpha *= np.clip(bottom - top, 0.0, 1.0)
        inside = alpha > 0
        if not np.any(inside):
            return roi

        rel_i, top_i, bottom_i, d_i = rel[inside], top[inside], bottom[inside], d[inside]
        gap = np.maximum(bottom_i - top_i, 1e-6)
        depth_top = rel_i - top_i
        depth_bottom = bottom_i - rel_i
        lens = self._lens(d_i, half_width)

        # Dark mouth, deepest in the middle
        v = depth_top / gap
        shade = 0.55 + 0.45 * (2.0 * np.abs(v - 0.5)) ** 2
        color = rig.interior_rgb[None, :] * shade[:, None]

        tongue_h = 0.35 * gap * np.clip(gap / (_TONGUE_MIN_GAP * rig.length) - 0.5, 0, 1)
        tongue_shape = np.sqrt(np.clip(
            1.0 - ((d_i - rig.mouth_center) / (0.8 * half_width)) ** 2, 0, 1
        ))
        tongue = np.clip((tongue_h * tongue_shape - depth_bottom) + 0.5, 0, 1)
        tongue_rgb = rig.tongue_rgb[None, :] * (0.8 + 0.2 * (depth_bottom / gap))[:, None]
        color = color + (tongue_rgb - color) * tongue[:, None]

        tooth_width = max(0.27 * rig.mouth_half_width, 1.5)
        tooth_phase = np.abs(((d_i - rig.mouth_center) / tooth_width) % 1.0 - 0.5) * 2
        tooth_line = 1.0 - 0.18 * _smoothstep(tooth_phase, 0.75, 1.0)
        teeth_h = np.minimum(_TEETH_HEIGHT * rig.length, 0.45 * gap) * np.clip(lens * 1.6, 0, 1)
        teeth = np.clip(teeth_h - depth_top + 0.5, 0, 1)
        lip_shadow = 0.7 + 0.3 * np.clip(depth_top / (0.4 * teeth_h + 1e-6), 0, 1)
        teeth_rgb = rig.teeth_rgb[None, :] * (lip_shadow * tooth_line)[:, None]
        color = color + (teeth_rgb - color) * teeth[:, None]

        lower_h = 0.35 * teeth_h
        lower = np.clip(lower_h - depth_bottom + 0.5, 0, 1) * (gap > 0.04 * rig.length)
        lower_rgb = rig.teeth_rgb[None, :] * 0.8 * tooth_line[:, None]
        color = color + (lower_rgb - color) * lower[:, None]

        out = roi.astype(np.float64)
        a = alpha[inside][:, None]
        out[inside] = out[inside] * (1.0 - a) + color * a
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --- Media --------------------------------------------------------------------------


def _load_image(image_bytes: bytes, max_dimension: int) -> np.ndarray | None:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError):
        return None
    scale = max_dimension / max(image.size)
    if scale < 1.0:
        size = (max(2, round(image.width * scale)), max(2, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.uint8)
    # H.264 with 4:2:0 chroma needs even dimensions
    height, width = pixels.shape[0] // 2 * 2, pixels.shape[1] // 2 * 2
    if height < 2 or width < 2:
        return None
    return np.ascontiguousarray(pixels[:height, :width])


def decode_audio(
    audio_path: Path, ffmpeg_path: str, sample_rate: int, timeout_seconds: float
) -> np.ndarray:
    result = subprocess.run(
        [
            ffmpeg_path, "-v", "error", "-i", str(audio_path),
            "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
        ],
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio decode failed: {message}")
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float64)


def _encode_video(
    frames: Callable[[], Any],
    *,
    width: int,
    height: int,
    fps: int,
    audio_path: Path,
    output_path: Path,
    duration_seconds: float,
    ffmpeg_path: str,
    crf: int,
    audio_bitrate: str,
    deadline: float,
) -> None:
    command = [
        ffmpeg_path, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0",
        "-i", str(audio_path),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", audio_bitrate,
        "-t", f"{duration_seconds:.3f}",
        "-movflags", "+faststart",
        str(output_path),
    ]
    with tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file
        )
        assert process.stdin is not None
        try:
            for frame in frames():
                if time.monotonic() > deadline:
                    raise TimeoutError("talking face rendering timed out")
                process.stdin.write(frame)
            process.stdin.close()
            process.wait(timeout=max(1.0, deadline - time.monotonic()))
        except BaseException:
            process.kill()
            process.wait()
            raise
        if process.returncode != 0:
            stderr_file.seek(0)
            message = stderr_file.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg encode failed (exit {process.returncode}): {message}")


def render_talking_face(
    image_bytes: bytes,
    audio_bytes: bytes,
    *,
    face_analyzer_loader: Callable[[], Any],
    fps: int = 25,
    max_output_dimension: int = 720,
    max_duration_seconds: float = 60.0,
    mouth_scale: float = 1.0,
    ffmpeg_path: str = "ffmpeg",
    video_crf: int = 23,
    audio_bitrate: str = "96k",
    timeout_seconds: float = 180.0,
    seed: int | None = None,
) -> TalkingFaceVideo | None:
    """Lip-synced MP4 of the photo's main face speaking the audio.

    Returns None when the image cannot be read or has no face. Raises on audio or
    encoding failures.
    """
    deadline = time.monotonic() + timeout_seconds
    image_rgb = _load_image(image_bytes, max_output_dimension)
    if image_rgb is None:
        return None
    face = find_main_face(face_analyzer_loader(), image_rgb)
    rig = build_face_rig(face.landmarks, image_rgb) if face is not None else None
    if rig is None:
        return None

    with tempfile.TemporaryDirectory(prefix="puhekuva_") as tmpdir:
        audio_path = Path(tmpdir) / "speech.audio"
        audio_path.write_bytes(audio_bytes)
        samples = decode_audio(
            audio_path, ffmpeg_path, _ANALYSIS_SAMPLE_RATE,
            max(1.0, deadline - time.monotonic()),
        )
        samples = samples[: int(max_duration_seconds * _ANALYSIS_SAMPLE_RATE)]
        if samples.size == 0:
            raise RuntimeError("speech audio is empty")
        track = analyze_speech(samples, _ANALYSIS_SAMPLE_RATE, fps)
        poses = plan_poses(
            track, rig.length, fps, mouth_scale=mouth_scale,
            seed=seed if seed is not None else len(samples),
        )
        animator = FaceAnimator(image_rgb, rig)
        height, width = image_rgb.shape[:2]

        def frames() -> Any:
            last_key: tuple[float, ...] | None = None
            last_frame = b""
            for pose in poses:
                key = pose.key()
                if key != last_key:
                    last_frame = animator.render(pose).tobytes()
                    last_key = key
                yield last_frame

        duration = len(poses) / fps
        output_path = Path(tmpdir) / "puhe.mp4"
        _encode_video(
            frames,
            width=width,
            height=height,
            fps=fps,
            audio_path=audio_path,
            output_path=output_path,
            duration_seconds=duration,
            ffmpeg_path=ffmpeg_path,
            crf=video_crf,
            audio_bitrate=audio_bitrate,
            deadline=deadline,
        )
        return TalkingFaceVideo(output_path.read_bytes(), width, height, duration)
