"""Talking photo: warp a still face so that it speaks the given audio.

The mouth follows the speech: the loudness of each video frame sets how far the jaw
drops, and the spectral balance of the voice sets whether the lips round (o, u) or
spread (i, e, s). Blinks, eyebrow lifts on stressed syllables and a slight head sway
keep the face alive. Every movement is a backward warp in the face's own coordinate
frame (built from InsightFace's 68 landmarks), so tilted heads open their mouths
along their own chin direction.

The body moves too: the chest breathes (with an intake of breath before each
phrase), a shoulder lifts on some stressed words, both shoulders shrug at the end
of a question, and the upper body sways and leans in on emphasis. Shoulders and
hips come from a YOLO pose skeleton, or are estimated from the face without one.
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
# A moving body first draws breath: the speech starts this much into the video
_LEAD_IN_SECONDS = 0.36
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

# Body movements, in shoulder widths
_BREATH_LIFT = 0.012
_BREATH_EXPAND = 0.012
_SHRUG_LIFT = 0.07
_EMPHASIS_SHRUG = 0.35
_BODY_SWAY_DEGREES = 0.9
_LEAN_SCALE = 0.018
_QUESTION_TILT_DEGREES = 3.0
_IDLE_BREATH_SECONDS = 4.2
_INHALE_SECONDS = 0.45
_EXHALE_SECONDS = 1.8
_PHRASE_PAUSE_SECONDS = 0.3
_SHRUG_SPACING_SECONDS = 2.5
_SHRUG_SHAPE = ((0.0, 0.0), (0.25, 1.0), (0.55, 1.0), (0.95, 0.0))
_EMPHASIS_SHRUG_SHAPE = ((0.0, 0.0), (0.15, 1.0), (0.6, 0.0))
# Body geometry estimated from the face, in face lengths
_EST_NECK_BELOW_CHIN = 0.6
_EST_SHOULDER_WIDTH = 2.6
_EST_HIPS_BELOW_NECK = 2.3
# Body fields are smooth, so they are computed on a coarse grid of this many pixels
_FIELD_STEP = 4

# COCO pose keypoints
_COCO_FACE = (0, 1, 2)
_COCO_SHOULDERS = (5, 6)
_COCO_HIPS = (11, 12)
_POSE_MODEL_CACHE: dict[str, Any] = {}
_POSE_LOCK = threading.Lock()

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
    breath: float = 0.0  # chest rise: 1 = full breath in
    shrug_left: float = 0.0  # image-left shoulder lift, 1 = full shrug
    shrug_right: float = 0.0
    body_sway: float = 0.0  # upper body rotation about the hips, radians
    lean: float = 0.0  # upper body growth towards the viewer, 1 = full lean

    @property
    def moves_body(self) -> bool:
        return any(abs(value) > 1e-4 for value in (
            self.breath, self.shrug_left, self.shrug_right, self.body_sway, self.lean
        ))

    def key(self) -> tuple[float, ...]:
        return tuple(round(value, 2) for value in (
            self.jaw, self.lip_lift, self.pucker * 100, self.brow,
            self.blink * 100, math.degrees(self.angle) * 20, self.nod,
            self.breath * 100, self.shrug_left * 100, self.shrug_right * 100,
            math.degrees(self.body_sway) * 20, self.lean * 100,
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
    chin: np.ndarray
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


def speech_cues(text: str) -> tuple[bool, bool]:
    """(is a question, is an exclamation) of the spoken text."""
    stripped = text.strip().rstrip(".…\"'”» ")
    return stripped.endswith("?"), "!" in text


def _phrase_starts(openness: np.ndarray, fps: int) -> list[int]:
    """Frames where speech starts after a pause (or at the very beginning)."""
    pause = max(1, int(round(_PHRASE_PAUSE_SECONDS * fps)))
    starts, silent = [], pause
    for index, voiced in enumerate(openness > 0.2):
        if voiced:
            if silent >= pause:
                starts.append(index)
            silent = 0
        else:
            silent += 1
    return starts


def _shape(times: np.ndarray, start: float, shape: tuple[tuple[float, float], ...]) -> np.ndarray:
    shape_t, shape_v = zip(*shape)
    return np.interp(times - start, shape_t, shape_v, left=0.0, right=0.0)


def _body_curves(
    openness: np.ndarray,
    emphasis: np.ndarray,
    activity: np.ndarray,
    speech_frames: int,
    fps: int,
    rng: np.random.Generator,
    *,
    question: bool,
    exclaim: bool,
) -> dict[str, np.ndarray]:
    count = len(openness)
    times = np.arange(count) / fps
    phases = rng.uniform(0.0, 2.0 * math.pi, 3)

    # Lungs fill just before each phrase and empty while it is spoken
    breath = np.zeros(count)
    for start in _phrase_starts(openness[:speech_frames], fps):
        tau = times - start / fps
        inhale = _smoothstep(tau, -_INHALE_SECONDS, 0.0)
        breath = np.maximum(breath, inhale * np.exp(-np.clip(tau, 0.0, None) / _EXHALE_SECONDS))
    idle = 0.5 * np.sin(2 * math.pi * times / _IDLE_BREATH_SECONDS + phases[0])
    breath = breath + idle * (1.0 - np.clip(activity * 3.0, 0.0, 1.0))

    # Now and then one shoulder rises with a stressed word
    shrugs = [np.zeros(count), np.zeros(count)]
    last = -math.inf
    for i in range(1, count - 1):
        peak = emphasis[i] > 0.75 and emphasis[i] >= emphasis[i - 1] and emphasis[i] >= emphasis[i + 1]
        if peak and times[i] - last >= _SHRUG_SPACING_SECONDS and rng.random() < 0.5:
            side = int(rng.integers(2))
            shrugs[side] = np.maximum(
                shrugs[side], _EMPHASIS_SHRUG * _shape(times, times[i], _EMPHASIS_SHRUG_SHAPE)
            )
            last = times[i]

    # A question ends in a shrug of both shoulders and a tilted head
    tilt = np.zeros(count)
    if question:
        voiced = np.nonzero(openness[:speech_frames] > 0.2)[0]
        end = (voiced[-1] if len(voiced) else speech_frames - 1) / fps
        shrug = _shape(times, end, _SHRUG_SHAPE)
        shrugs = [np.maximum(shrugs[0], shrug), np.maximum(shrugs[1], shrug)]
        tilt = np.radians(_QUESTION_TILT_DEGREES) * rng.choice((-1.0, 1.0)) * shrug

    sway = 0.6 * np.sin(2 * math.pi * 0.11 * times + phases[1]) + 0.4 * np.sin(
        2 * math.pi * 0.29 * times + phases[2]
    )
    body_sway = np.radians(_BODY_SWAY_DEGREES) * sway * (0.4 + 0.6 * np.clip(activity * 2, 0, 1))
    lean = _follow(emphasis, attack=0.15, release=0.08, fps=fps) * (1.0 if exclaim else 0.5)
    lean = np.clip(lean, 0.0, 1.0)

    return {
        "breath": breath, "shrug_left": shrugs[0], "shrug_right": shrugs[1],
        "body_sway": body_sway, "lean": lean, "tilt": tilt,
    }


def plan_poses(
    track: SpeechTrack,
    face_length: float,
    fps: int,
    *,
    mouth_scale: float = 1.0,
    body_scale: float = 1.0,
    question: bool = False,
    exclaim: bool = False,
    tail_seconds: float = _TAIL_SECONDS,
    seed: int = 0,
) -> list[FramePose]:
    """Pose of every video frame: the speech plus a tail where the mouth closes."""
    speech_frames = len(track.openness)
    if question and body_scale > 0:
        # Room for the closing shrug
        tail_seconds = max(tail_seconds, _SHRUG_SHAPE[-1][0] + 0.1)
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

    zeros = np.zeros(count)
    body = dict.fromkeys(("breath", "shrug_left", "shrug_right", "body_sway", "lean", "tilt"), zeros)
    if body_scale > 0:
        # A separate stream keeps the face moving the same with or without the body
        body_rng = np.random.default_rng(seed + 1)
        body = {
            name: curve * body_scale
            for name, curve in _body_curves(
                openness, emphasis, activity, speech_frames, fps, body_rng,
                question=question, exclaim=exclaim,
            ).items()
        }
    angle = angle + body["tilt"]

    return [
        FramePose(
            jaw=float(jaw[i]), lip_lift=float(lip_lift[i]), pucker=float(pucker[i]),
            brow=float(brow[i]), blink=float(blink[i]), angle=float(angle[i]),
            nod=float(nod[i]), breath=float(body["breath"][i]),
            shrug_left=float(body["shrug_left"][i]), shrug_right=float(body["shrug_right"][i]),
            body_sway=float(body["body_sway"][i]), lean=float(body["lean"][i]),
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
        chin=points[_CHIN].copy(),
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


# --- Body rig -----------------------------------------------------------------------


@dataclass(frozen=True)
class BodyRig:
    """Upper body geometry: the shoulder line and the hips it sways about."""

    neck: np.ndarray  # middle of the shoulder line
    down: np.ndarray  # along the spine
    right: np.ndarray  # along the shoulder line, image-left to image-right
    shoulders: tuple[np.ndarray, np.ndarray]  # image-left, image-right
    width: float  # shoulder width
    pivot: np.ndarray  # hips
    from_pose: bool


def get_pose_model(model_name: str) -> Any:
    with _POSE_LOCK:
        if model_name not in _POSE_MODEL_CACHE:
            from ultralytics import YOLO

            _POSE_MODEL_CACHE[model_name] = YOLO(model_name)
        return _POSE_MODEL_CACHE[model_name]


def find_body_keypoints(
    model: Any, image_rgb: np.ndarray, rig: FaceRig, confidence: float
) -> np.ndarray | None:
    """COCO keypoints (17, 3) of the skeleton whose head is the rigged face."""
    with _POSE_LOCK:
        results = model.predict(
            source=np.ascontiguousarray(image_rgb[:, :, ::-1]),
            task="pose",
            conf=confidence,
            device="cpu",
            verbose=False,
        )
    if not results or getattr(results[0], "keypoints", None) is None:
        return None
    people = np.asarray(results[0].keypoints.data.cpu().numpy(), dtype=np.float64)
    if people.ndim != 3 or people.shape[1] < 17 or people.shape[2] < 3:
        return None
    best, best_distance = None, 0.8 * rig.length
    for person in people:
        face = person[list(_COCO_FACE)]
        face = face[face[:, 2] >= confidence]
        if len(face) == 0:
            continue
        distance = float(np.linalg.norm(face[:, :2].mean(axis=0) - rig.head_center))
        if distance < best_distance:
            best, best_distance = person, distance
    return best


def build_body_rig(
    rig: FaceRig, keypoints: np.ndarray | None = None, confidence: float = 0.25
) -> BodyRig:
    """Body from the pose skeleton when its shoulders are believable, else from the face."""
    length = rig.length
    if keypoints is not None and np.all(keypoints[list(_COCO_SHOULDERS), 2] >= confidence):
        a, b = keypoints[list(_COCO_SHOULDERS), :2]
        if (b - a) @ rig.right < 0:
            a, b = b, a
        width = float(np.linalg.norm(b - a))
        right = _unit(b - a)
        neck = (a + b) / 2
        below_chin = float((neck - rig.chin) @ rig.down)
        if right is not None and 0.5 * length <= width <= 6 * length and (
            -0.2 * length <= below_chin <= 2.0 * length
        ):
            down = np.array([-right[1], right[0]])
            if np.all(keypoints[list(_COCO_HIPS), 2] >= confidence):
                pivot = keypoints[list(_COCO_HIPS), :2].mean(axis=0)
            else:
                pivot = neck + 0.9 * width * down
            return BodyRig(neck, down, right, (a, b), width, pivot, True)

    neck = rig.chin + _EST_NECK_BELOW_CHIN * length * rig.down
    width = _EST_SHOULDER_WIDTH * length
    shoulders = (neck - width / 2 * rig.right, neck + width / 2 * rig.right)
    pivot = neck + _EST_HIPS_BELOW_NECK * length * rig.down
    return BodyRig(neck, rig.down, rig.right, shoulders, width, pivot, False)


# --- Frame rendering ----------------------------------------------------------------


class FaceAnimator:
    """Renders posed frames: body fields over the whole photo, face warps around the head."""

    def __init__(
        self, image_rgb: np.ndarray, rig: FaceRig, body: BodyRig | None = None
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.image = np.ascontiguousarray(image_rgb)
        self.rig = rig
        self.body = body
        height, width = image_rgb.shape[:2]
        # Margin for the head riding on the moving body
        reach = (_HEAD_FADE[1] + (0.4 if body is not None else 0.0)) * rig.length + 2
        cx, cy = rig.head_center
        self.x0, self.x1 = max(0, int(cx - reach)), min(width, int(math.ceil(cx + reach)) + 1)
        self.y0, self.y1 = max(0, int(cy - reach)), min(height, int(math.ceil(cy + reach)) + 1)
        ys, xs = np.mgrid[self.y0:self.y1, self.x0:self.x1]
        self._xs = xs.astype(np.float64)
        self._ys = ys.astype(np.float64)
        dist = np.hypot(self._xs - cx, self._ys - cy) / rig.length
        self._head_weight = 1.0 - _smoothstep(dist, *_HEAD_FADE)
        self._fields: dict[str, np.ndarray] = {}
        if body is not None:
            grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
            self._grid = (grid_x, grid_y)
            self._fields = self._body_fields(body, height, width)

    def _body_fields(self, body: BodyRig, height: int, width: int) -> dict[str, np.ndarray]:
        """Displacement (H, W, 2) of each body movement at unit strength."""
        step = _FIELD_STEP
        rows, cols = height // step + 2, width // step + 2
        ys, xs = np.mgrid[0:rows, 0:cols].astype(np.float64) * step
        rel_x, rel_y = xs - body.neck[0], ys - body.neck[1]
        t = rel_x * body.down[0] + rel_y * body.down[1]
        u = rel_x * body.right[0] + rel_y * body.right[1]
        w, length = body.width, self.rig.length

        head_dist = np.hypot(xs - self.rig.head_center[0], ys - self.rig.head_center[1]) / length
        head = 1.0 - _smoothstep(head_dist, *_HEAD_FADE)
        pivot_t = float((body.pivot - body.neck) @ body.down)
        torso = (
            (1.0 - _smoothstep(np.abs(u), 0.62 * w, 1.0 * w))
            * _smoothstep(t, -0.5 * length, 0.0)
            * (1.0 - _smoothstep(t, pivot_t, pivot_t + 0.5 * w))
        )
        person = np.maximum(head, torso)

        def along(amount: np.ndarray, across: np.ndarray | float = 0.0) -> np.ndarray:
            dx = amount * body.down[0] + across * body.right[0]
            dy = amount * body.down[1] + across * body.right[1]
            return np.stack([dx, dy], axis=2)

        chest = (
            _smoothstep(t, -0.4 * length, 0.05 * w)
            * (1.0 - _smoothstep(t, 0.45 * w, 1.4 * w))
            * (1.0 - _smoothstep(np.abs(u), 0.7 * w, 1.05 * w))
        )
        fields = {"breath": along(-_BREATH_LIFT * w * chest, _BREATH_EXPAND * u * chest)}
        for name, shoulder in zip(("shrug_left", "shrug_right"), body.shoulders):
            st = float((shoulder - body.neck) @ body.down)
            su = float((shoulder - body.neck) @ body.right)
            lift = (
                _smoothstep(t, st - min(0.3 * w, 0.45 * length), st)
                * (1.0 - _smoothstep(t, st + 0.3 * w, st + 0.9 * w))
                * (1.0 - _smoothstep(np.abs(u - su), 0.2 * w, 0.5 * w))
            )
            fields[name] = along(-_SHRUG_LIFT * w * lift)
        # Per radian of rotation and per unit of growth about the hips
        px, py = xs - body.pivot[0], ys - body.pivot[1]
        fields["body_sway"] = np.stack([-py * person, px * person], axis=2)
        fields["lean"] = np.stack([px, py], axis=2) * (_LEAN_SCALE * person)[..., None]

        return {
            name: self._cv2.resize(
                field.astype(np.float32), (cols * step, rows * step),
                interpolation=self._cv2.INTER_LINEAR,
            )[:height, :width]
            for name, field in fields.items()
        }

    def _body_map(self, pose: FramePose) -> tuple[np.ndarray, np.ndarray] | None:
        if not self._fields or not pose.moves_body:
            return None
        shift = (
            pose.breath * self._fields["breath"]
            + pose.shrug_left * self._fields["shrug_left"]
            + pose.shrug_right * self._fields["shrug_right"]
            + pose.body_sway * self._fields["body_sway"]
            + pose.lean * self._fields["lean"]
        )
        # Movements are small and smooth: the source sits one displacement back.
        # remap() takes float32 maps only, whatever type the pose values have.
        return (
            (self._grid[0] - shift[..., 0]).astype(np.float32, copy=False),
            (self._grid[1] - shift[..., 1]).astype(np.float32, copy=False),
        )

    def render(self, pose: FramePose) -> np.ndarray:
        rig = self.rig
        body_map = self._body_map(pose)
        roi_slice = (slice(self.y0, self.y1), slice(self.x0, self.x1))
        if body_map is None:
            xs, ys = self._xs, self._ys
        else:
            xs = body_map[0][roi_slice].astype(np.float64)
            ys = body_map[1][roi_slice].astype(np.float64)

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
        roi_x, roi_y = rig.to_image(s_src, d_src)

        if body_map is None:
            map_x, map_y = roi_x.astype(np.float32), roi_y.astype(np.float32)
        else:
            map_x, map_y = body_map
            map_x[roi_slice] = roi_x
            map_y[roi_slice] = roi_y
        warped = self._cv2.remap(
            self.image,
            map_x,
            map_y,
            interpolation=self._cv2.INTER_LINEAR,
            borderMode=self._cv2.BORDER_REPLICATE,
        )
        if body_map is None:
            frame = self.image.copy()
            frame[roi_slice] = warped
        else:
            frame = warped
        if mouth is not None:
            frame[roi_slice] = self._paint_mouth(frame[roi_slice], *mouth)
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
    audio_delay_seconds: float = 0.0,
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
        "-af", f"adelay={audio_delay_seconds * 1000:.0f}:all=1",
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
    pose_model_loader: Callable[[], Any] | None = None,
    pose_confidence: float = 0.25,
    text: str = "",
    fps: int = 25,
    max_output_dimension: int = 720,
    max_duration_seconds: float = 60.0,
    mouth_scale: float = 1.0,
    body_scale: float = 1.0,
    ffmpeg_path: str = "ffmpeg",
    video_crf: int = 23,
    audio_bitrate: str = "96k",
    timeout_seconds: float = 180.0,
    seed: int | None = None,
) -> TalkingFaceVideo | None:
    """Lip-synced MP4 of the photo's main face speaking the audio.

    `text` (what is said) lets questions end in a shrug. Without `pose_model_loader`
    (or a skeleton for the face) the body is estimated from the face; `body_scale` 0
    keeps the body still. Returns None when the image cannot be read or has no face.
    Raises on audio or encoding failures.
    """
    deadline = time.monotonic() + timeout_seconds
    image_rgb = _load_image(image_bytes, max_output_dimension)
    if image_rgb is None:
        return None
    face = find_main_face(face_analyzer_loader(), image_rgb)
    rig = build_face_rig(face.landmarks, image_rgb) if face is not None else None
    if rig is None:
        return None
    body = None
    if body_scale > 0:
        keypoints = None
        if pose_model_loader is not None:
            try:
                keypoints = find_body_keypoints(
                    pose_model_loader(), image_rgb, rig, pose_confidence
                )
            except Exception:
                LOGGER.exception("puhekuva: pose skeleton unavailable, estimating the body")
        body = build_body_rig(rig, keypoints, pose_confidence)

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
        # Whole frames of silence before the speech, matched by delaying the audio
        lead_in = round(_LEAD_IN_SECONDS * fps) / fps if body_scale > 0 else 0.0
        silence = np.zeros(int(round(lead_in * _ANALYSIS_SAMPLE_RATE)))
        track = analyze_speech(
            np.concatenate([silence, samples]), _ANALYSIS_SAMPLE_RATE, fps
        )
        question, exclaim = speech_cues(text)
        poses = plan_poses(
            track, rig.length, fps, mouth_scale=mouth_scale, body_scale=body_scale,
            question=question, exclaim=exclaim,
            seed=seed if seed is not None else len(samples),
        )
        animator = FaceAnimator(image_rgb, rig, body)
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
            audio_delay_seconds=lead_in,
        )
        return TalkingFaceVideo(output_path.read_bytes(), width, height, duration)
