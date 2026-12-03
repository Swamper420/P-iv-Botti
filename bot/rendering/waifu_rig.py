"""Full-body cut-out rig for the desktop assistant.

The hand-drawn sprites are used as *source art* only: head, torso and skirt become one
texture that is bent by a smooth deformation mesh, the hands are cut out of the individual
poses, and arms and legs are drawn every frame from joint positions. ``RigPose`` fully
describes one drawn frame; ``bot.rendering.waifu_actor`` decides how it changes over time.

All rig coordinates are pixels of ``walk.png`` (she faces left, +y is down).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import functools
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

WAIFU_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "waifu"

Point = tuple[float, float]

# --- Rig space -------------------------------------------------------------------------
CANVAS_X0, CANVAS_X1 = -70.0, 205.0
CANVAS_Y0, CANVAS_Y1 = -26.0, 328.0
CENTER_X = 75.0  # mirror axis and the x the actor calls "her position"
GROUND_Y = 318.0
BODY_HEIGHT = GROUND_Y
WAIST_Y = 151.0
SKIRT_STRETCH = 1.0  # preserve the sprite's pleated mini-skirt length so thighs show
NECK: Point = (72.0, 88.0)
FACE_CENTER: Point = (62.0, 56.0)

# Screen-left ("far") and screen-right ("near") joints
SHOULDERS: tuple[Point, Point] = ((48.5, 109.0), (106.0, 106.0))
HIPS: tuple[Point, Point] = (((64.5, 176.0)), ((85.5, 176.0)))
UPPER_ARM, FOREARM = 41.0, 31.0
THIGH, SHIN = 66.0, 66.0
ANKLE_H = 11.0
LEG_REACH = THIGH + SHIN - 0.6
HIP_HEIGHT = GROUND_Y - ANKLE_H - HIPS[0][1]

_INK = (6, 14, 50, 255)
_HAIR = (27, 52, 103, 255)
_SKIN = (253, 188, 122, 255)
_SKIN_FAR = (242, 168, 102, 255)
_SKIN_SHADE = (247, 146, 88, 255)
_SKIN_SHADE_FAR = (228, 128, 76, 255)
_SKIN_HIGHLIGHT = (255, 214, 158, 255)
_LEGGING = ((38, 43, 66, 255), (54, 60, 90, 255))  # far, near (knee-high socks)
_LEGGING_LIGHT = ((47, 53, 79, 255), (72, 80, 116, 255))
_SHOE = ((45, 140, 52, 255), (66, 186, 72, 255))
_SOLE = (240, 243, 250, 255)

EXPRESSIONS: tuple[str, ...] = ("smile", "focus", "joy", "surprised", "sad", "calm")
HANDS: tuple[str, ...] = ("relaxed", "open", "point", "peace", "mouse")


@dataclass
class ArmPose:
    """Joint angles in degrees from hanging straight down; positive swings toward her front."""

    upper: float = 0.0
    fore: float = 0.0
    hand: str = "relaxed"


@dataclass
class FootPose:
    """Ankle target relative to the rig: x offset from CENTER_X, lift above ground, pitch."""

    x: float = 0.0
    lift: float = 0.0
    pitch: float = 0.0  # positive = toes up


@dataclass
class RigPose:
    """Everything needed to draw one frame of her."""

    far_arm: ArmPose = field(default_factory=ArmPose)
    near_arm: ArmPose = field(default_factory=ArmPose)
    far_foot: FootPose = field(default_factory=lambda: FootPose(x=-9.0))
    near_foot: FootPose = field(default_factory=lambda: FootPose(x=9.0))
    body_drop: float = 0.0  # pelvis lowered by this much (negative while airborne)
    lean: float = 0.0  # torso lean in degrees, positive = toward her front
    head_tilt: float = 0.0  # degrees, positive = toward her front
    head_drop: float = 0.0
    look_x: float = 0.0  # -1 front .. +1 back
    look_y: float = 0.0
    breath: float = 0.0  # 0..1
    hair: float = 0.0  # hair tip offset in px
    skirt: float = 0.0  # hem offset in px
    eyes: float = 1.0  # 1 open .. 0 closed
    mouth: float = 0.0  # 0 resting .. 1 wide open (talking)
    expression: str = "smile"
    turn: float = 1.0  # +1 faces left, -1 faces right, in between = turning
    stretch: float = 1.0  # squash & stretch around her feet
    body_rot: float = 0.0  # whole-body rotation in degrees (+ = forward/CCW, - = backflip/CW)
    bust_x: float = 0.0  # localized breast jiggle horizontal offset in rig px
    bust_y: float = 0.0  # far breast vertical jiggle offset in rig px (+ = down)
    bust_y_r: float | None = None  # near breast vertical jiggle offset (defaults to bust_y)
    thigh_jiggle: float = 0.0  # soft thigh fullness/sway oscillation on impact
    skirt_flare: float = 0.0  # skirt hem flare/lift (-0.12 .. 0.30) during jumps & flips


def _smooth(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --- Source art ------------------------------------------------------------------------
_ART_SCALE = 4
ART_TOP = 6  # rows of head room added above the sprite
_FAR_ARM_CUT = [(-2, 120), (33, 121), (47.0, 126.2), (48.0, 136), (42.5, 158), (29, 197), (-2, 206)]
_NEAR_ARM_CUT = [(103.2, 130.4), (112, 128.0), (123.6, 123.0), (162, 160), (162, 206), (143, 200), (133, 179), (118, 156)]
_HEM = [(-2, 195), (32, 194.5), (40.5, 201.5), (53, 207), (69, 209), (90, 207), (110, 200.5), (125, 190), (131, 180), (162, 180)]
_NEAR_SLEEVE = [(96, 92), (108, 86), (121, 100), (125, 122), (112, 129.5), (102.2, 130.6), (97.5, 122)]


@functools.lru_cache(maxsize=8)
def _load_art(name: str) -> Image.Image:
    with Image.open(WAIFU_ASSETS_DIR / f"{name}.png") as im:
        rgba = im.convert("RGBA")
    return rgba.resize((rgba.width * _ART_SCALE, rgba.height * _ART_SCALE), Image.LANCZOS)


def rig_available() -> bool:
    """Return True when every sprite the rig is cut from is present and readable."""
    try:
        for name in ("walk", "point", "happy", "work"):
            _load_art(name)
    except (OSError, ValueError):
        return False
    return True


def _polygon_mask(size: tuple[int, int], points: Sequence[Point], scale: float) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([(x * scale, y * scale) for x, y in points], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(scale * 0.16))


@functools.lru_cache(maxsize=1)
def _body_art() -> Image.Image:
    """Head, torso and skirt of the walking sprite with the original limbs removed."""
    art = _load_art("walk").copy()
    cut = _polygon_mask(art.size, _FAR_ARM_CUT, _ART_SCALE)
    cut = ImageChops.lighter(cut, _polygon_mask(art.size, _NEAR_ARM_CUT, _ART_SCALE))
    below_hem = list(_HEM) + [(162, 262), (-2, 262)]
    cut = ImageChops.lighter(cut, _polygon_mask(art.size, below_hem, _ART_SCALE))
    # Drop slivers of the old skin that survive next to the cuffs and the hem
    rgb = np.asarray(art.convert("RGB"), dtype=np.int16)
    skin = (rgb[..., 0] > 150) & (rgb[..., 0] - rgb[..., 2] > 70) & (rgb[..., 1] < 225)
    skin[: 121 * _ART_SCALE] = False
    skin[: 190 * _ART_SCALE, 50 * _ART_SCALE : 100 * _ART_SCALE] = False
    sliver = Image.fromarray(skin.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))
    cut = ImageChops.lighter(cut, sliver)
    art.putalpha(ImageChops.multiply(art.getchannel("A"), ImageChops.invert(cut)))
    # The source sprite is cropped flat across the crown; round it off above the old edge
    padded = Image.new("RGBA", (art.width, art.height + ART_TOP * _ART_SCALE), _INK[:3] + (0,))
    top = ART_TOP * _ART_SCALE
    ImageDraw.Draw(padded).ellipse([216, top - 6, 374, top + 60], fill=_INK)
    ImageDraw.Draw(padded).ellipse([222, top - 1, 368, top + 60], fill=_HAIR)
    padded.alpha_composite(art, (0, top))
    crown = Image.new("L", padded.size, 0)
    ImageDraw.Draw(crown).ellipse([232, top - 3, 358, top + 24], fill=255)
    padded.paste(Image.new("RGBA", padded.size, _HAIR), (0, 0), crown.filter(ImageFilter.GaussianBlur(1.5)))
    return padded


# --- Face ------------------------------------------------------------------------------
# (center x, center y, radius x, radius y) in art pixels (4x)
_EYES = ((211, 207, 30, 36), (324, 204, 36, 36))
_MOUTH = (267, 276)


def _stroke(draw: ImageDraw.ImageDraw, pts: Sequence[Point], width: int, fill: tuple[int, ...] = _INK) -> None:
    draw.line(list(pts), fill=fill, width=width, joint="curve")
    r = width / 2.0
    for x, y in (pts[0], pts[-1]):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def _arc(cx: float, cy: float, half_w: float, height: float, tilt: float = 0.0, n: int = 14) -> list[Point]:
    """Parabolic arc; positive height bulges upward."""
    out: list[Point] = []
    for i in range(n + 1):
        u = -1.0 + 2.0 * i / n
        out.append((cx + u * half_w, cy - height * (1.0 - u * u) + tilt * u))
    return out


def _paint_eyes(art: Image.Image, openness: float, expression: str) -> None:
    if openness > 0.93:
        return
    draw = ImageDraw.Draw(art)
    for idx, (cx, cy, rx, ry) in enumerate(_EYES):
        box = (cx - rx, cy - ry, cx + rx, cy + ry)
        patch = art.crop(box)
        mask = Image.new("L", patch.size, 0)
        ImageDraw.Draw(mask).ellipse([1, 1, patch.width - 2, patch.height - 2], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.6))
        skin = Image.new("RGBA", patch.size, _SKIN)
        art.paste(skin, box[:2], mask)
        lid_y = cy + ry * 0.42
        if openness >= 0.25:
            h = max(4, int(round(patch.height * openness)))
            squashed = patch.resize((patch.width, h), Image.LANCZOS)
            sq_mask = mask.resize((patch.width, h), Image.LANCZOS)
            top = int(round(cy + ry - 3 - h * 0.97))
            art.paste(squashed, (box[0], top), sq_mask)
        elif expression == "joy":
            _stroke(draw, _arc(cx, lid_y - 2, rx * 0.74, 19), 6)
        else:
            _stroke(draw, _arc(cx, lid_y - 8, rx * 0.78, -11), 6)
            side = -1 if idx == 0 else 1
            _stroke(draw, [(cx + side * rx * 0.62, lid_y - 4), (cx + side * rx * 0.95, lid_y + 1)], 4)


def _paint_mouth(art: Image.Image, opening: float, expression: str) -> None:
    if expression == "smile" and opening >= 0.9:
        return  # the original drawing is already a wide smile
    mx, my = _MOUTH
    cover = Image.new("L", art.size, 0)
    ImageDraw.Draw(cover).ellipse([mx - 33, my - 21, mx + 33, my + 21], fill=255)
    cover = cover.filter(ImageFilter.GaussianBlur(1.6))
    art.paste(Image.new("RGBA", art.size, _SKIN), (0, 0), cover)
    draw = ImageDraw.Draw(art)
    if expression == "surprised" and opening < 0.25:
        opening = 0.35
    if opening < 0.12:
        if expression in ("smile", "joy"):
            _stroke(draw, _arc(mx, my - 5, 20, -10), 5)
        elif expression == "sad":
            _stroke(draw, _arc(mx, my + 4, 14, 8), 5)
        elif expression == "focus":
            _stroke(draw, _arc(mx, my + 1, 11, 3), 5)
        else:
            _stroke(draw, _arc(mx, my - 1, 13, -5), 5)
        return
    tongue, inside = (255, 146, 128, 255), (176, 52, 58, 255)
    if expression in ("smile", "joy"):
        w, h = 14 + 8 * opening, 8 + 20 * opening
        top = my - 9
        shape = [(mx - w, top), (mx + w, top - 2)]
        shape += [(mx + w * math.cos(a), top + h * math.sin(a)) for a in np.linspace(0.12, math.pi - 0.05, 16)]
    else:
        w, h = 8 + 5 * opening, 6 + 10 * opening
        shape = [(mx + w * math.cos(a), my + h * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 22)]
        top = my - h
    layer = Image.new("RGBA", art.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.polygon(shape, fill=inside)
    ld.ellipse([mx - w * 0.7, top + h * 0.5, mx + w * 0.7, top + h * 1.7], fill=tongue)
    m = Image.new("L", art.size, 0)
    ImageDraw.Draw(m).polygon(shape, fill=255)
    art.paste(layer, (0, 0), m)
    _stroke(draw, [*shape, shape[0]], 5)


def _paint_brows(art: Image.Image, expression: str) -> None:
    draw = ImageDraw.Draw(art)
    if expression == "focus":
        _stroke(draw, [(192, 160), (228, 172)], 5)
        _stroke(draw, [(298, 170), (334, 158)], 5)
    elif expression == "sad":
        _stroke(draw, [(194, 172), (226, 160)], 5)
        _stroke(draw, [(300, 160), (334, 171)], 5)


def _cover_brow(art: Image.Image) -> None:
    """Remove the one brow drawn on bare skin so expressions can redraw it."""
    mask = Image.new("L", art.size, 0)
    ImageDraw.Draw(mask).polygon([(191, 148), (226, 146), (227, 160), (190, 168)], fill=255)
    art.paste(Image.new("RGBA", art.size, _SKIN), (0, 0), mask.filter(ImageFilter.GaussianBlur(1.2)))


@functools.lru_cache(maxsize=96)
def _body_texture(scale: float, expression: str, eyes: int, mouth: int) -> Image.Image:
    """Body art with a painted face, at ``scale`` px per rig unit (eyes/mouth are 0..4 steps)."""
    art = _body_art().copy()
    face_box = (0, ART_TOP * _ART_SCALE, art.width, (ART_TOP + 90) * _ART_SCALE)
    face = art.crop(face_box)
    if expression in ("focus", "sad"):
        _cover_brow(face)
        _paint_brows(face, expression)
    _paint_eyes(face, eyes / 4.0, expression)
    _paint_mouth(face, mouth / 4.0, expression)
    art.paste(face, face_box[:2])
    w, h = art.width / _ART_SCALE, art.height / _ART_SCALE
    return art.resize((int(round(w * scale)), int(round(h * scale))), Image.LANCZOS)


# --- Hands -----------------------------------------------------------------------------
# sprite, polygon (1x sprite px), wrist, point the hand extends toward, size relative to walk.png
_HAND_CUTS: dict[str, tuple[str, list[Point], Point, Point, float]] = {
    "relaxed": ("walk", [(-1, 160), (14, 160.0), (24, 170.5), (23, 178), (19, 197), (-1, 199)], (19.0, 169.5), (9.0, 186.0), 1.0),
    "open": ("walk", [(134, 172.5), (146, 163.0), (162, 170), (162, 197), (139, 194)], (140.0, 169.0), (152.0, 184.0), 1.0),
    "point": ("point", [(-1, 100), (34, 102), (33.5, 130), (24, 141), (3, 133)], (27.0, 135.0), (15.0, 115.0), 0.78),
    "peace": ("happy", [(-1, 84), (20.5, 84), (21.8, 103), (25.6, 109), (24.8, 122), (12, 127.5), (-1, 118)], (18.0, 124.0), (13.0, 103.0), 0.78),
    "mouse": ("work", [(42, 176), (84, 176), (86.5, 184), (78, 200), (66, 210), (42, 208)], (80.0, 188.0), (60.0, 194.0), 0.80),
}


@functools.lru_cache(maxsize=24)
def _hand_sprite(name: str, scale: float) -> tuple[Image.Image, Point, float]:
    """Return (sprite, wrist px in sprite, direction angle) at ``scale`` px per rig unit."""
    src, polygon, wrist, toward, size = _HAND_CUTS[name]
    art = _load_art(src)
    mask = _polygon_mask(art.size, polygon, _ART_SCALE)
    cut = art.copy()
    cut.putalpha(ImageChops.multiply(art.getchannel("A"), mask))
    # A square around the wrist keeps rotation about the wrist trivial
    r = 46
    box = [int(round(v * _ART_SCALE)) for v in (wrist[0] - r, wrist[1] - r, wrist[0] + r, wrist[1] + r)]
    cut = cut.crop(tuple(box))
    side = max(8, int(round(2 * r * size * scale)))
    cut = cut.resize((side, side), Image.LANCZOS)
    angle = math.degrees(math.atan2(-(toward[0] - wrist[0]), toward[1] - wrist[1]))
    return cut, (side / 2.0, side / 2.0), angle


# --- Geometry --------------------------------------------------------------------------
def _limb_point(origin: Point, length: float, angle_deg: float) -> Point:
    a = math.radians(angle_deg)
    return origin[0] - math.sin(a) * length, origin[1] + math.cos(a) * length


def solve_leg(hip: Point, ankle: Point) -> tuple[Point, Point]:
    """Two-bone IK. Returns (knee, reachable ankle); the knee always bends toward her front."""
    dx, dy = ankle[0] - hip[0], ankle[1] - hip[1]
    dist = math.hypot(dx, dy) or 1e-6
    reach = min(dist, THIGH + SHIN - 0.01)
    ux, uy = dx / dist, dy / dist
    ankle = (hip[0] + ux * reach, hip[1] + uy * reach)
    along = (THIGH * THIGH - SHIN * SHIN + reach * reach) / (2.0 * reach)
    off = math.sqrt(max(0.0, THIGH * THIGH - along * along))
    # Perpendicular pointing to screen-left (her front)
    px, py = (-uy, ux) if -uy < 0 else (uy, -ux)
    return (hip[0] + ux * along + px * off, hip[1] + uy * along + py * off), ankle


def _forward(pose: RigPose, x: float, y: float) -> Point:
    """Where a torso point ends up after breathing, lean and pelvis drop."""
    y = y - pose.breath * 1.1 * float(_smooth(WAIST_Y, 98.0, np.array(y)))
    a = -math.radians(pose.lean) * float(_smooth(WAIST_Y + 16, WAIST_Y - 12, np.array(y)))
    rx, ry = x - CENTER_X, y - WAIST_Y
    return (
        CENTER_X + rx * math.cos(a) - ry * math.sin(a),
        WAIST_Y + rx * math.sin(a) + ry * math.cos(a) + pose.body_drop,
    )


def _source_grid(pose: RigPose, gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map output rig coordinates back to body-art coordinates (inverse deformation)."""
    x, y = gx, gy - pose.body_drop
    # Torso lean about the waist
    a = math.radians(pose.lean) * _smooth(WAIST_Y + 16, WAIST_Y - 12, y)
    rx, ry = x - CENTER_X, y - WAIST_Y
    x, y = CENTER_X + rx * np.cos(a) - ry * np.sin(a), WAIST_Y + rx * np.sin(a) + ry * np.cos(a)
    # Breathing lifts the shoulders a touch
    y = y + pose.breath * 1.1 * _smooth(WAIST_Y, 98.0, y)
    # Head turn/tilt/nod about the neck; hair beside the face follows it
    side = _smooth(30.0, 48.0, np.abs(x - 74.0))
    head = np.maximum(_smooth(95.0, 78.0, y), side * _smooth(112.0, 84.0, y))
    a = math.radians(pose.head_tilt) * head
    rx, ry = x - NECK[0], y - NECK[1] - pose.head_drop * head
    x, y = NECK[0] + rx * np.cos(a) - ry * np.sin(a), NECK[1] + rx * np.sin(a) + ry * np.cos(a)
    # Looking around slides the facial features over the head (cheap 3D parallax)
    face = np.exp(-(((x - FACE_CENTER[0]) / 24.0) ** 2 + ((y - FACE_CENTER[1]) / 22.0) ** 2))
    x = x - pose.look_x * 3.4 * face
    y = y - pose.look_y * 2.4 * face
    # Hair tips lag behind the head
    tips = _smooth(28.0, 44.0, np.abs(x - 76.0)) * _smooth(48.0, 98.0, y) * _smooth(116.0, 100.0, y)
    x = x - pose.hair * tips
    # Dual-lobe breast jiggle warp (far breast ~(56.5, 122), near breast ~(78.5, 122.5))
    by_l = pose.bust_y
    by_r = pose.bust_y if pose.bust_y_r is None else pose.bust_y_r
    chest_mask = _smooth(98.0, 108.0, y) * _smooth(149.0, 138.0, y)
    lobe_l = np.exp(-(((x - 56.5) / 13.5) ** 2 + ((y - 122.0) / 12.5) ** 2)) * chest_mask
    lobe_r = np.exp(-(((x - 78.5) / 15.5) ** 2 + ((y - 122.5) / 13.5) ** 2)) * chest_mask
    # Soft rounded bust fullness + lively independent vertical/horizontal bounce
    x = x + 1.6 * lobe_l - 1.4 * lobe_r - pose.bust_x * (lobe_l + lobe_r)
    y = y - (by_l * lobe_l + by_r * lobe_r)
    # Subtle squash-and-stretch volume preservation on strong vertical bounce
    if abs(by_l) > 0.2 or abs(by_r) > 0.2:
        x = x - (x - 56.5) * (by_l * 0.022) * lobe_l - (x - 78.5) * (by_r * 0.022) * lobe_r
    # Skirt: natural mini-skirt length, with hem trail & dynamic jump/flip flare
    below = np.maximum(0.0, y - WAIST_Y)
    flare = pose.skirt_flare
    if abs(flare) > 1e-3:
        u_below = np.clip(below / 58.0, 0.0, 1.4)
        x = CENTER_X + (x - CENTER_X) / (1.0 + flare * 0.55 * u_below)
    x = x - pose.skirt * (below / 72.0) ** 1.4 * (below > 0)
    eff_stretch = max(0.72, SKIRT_STRETCH * (1.0 - flare * 0.25))
    y = np.where(below > 0, WAIST_Y + below / eff_stretch, y)
    return x, y


# Quad mesh over the part of the canvas her head, torso and skirt can reach
_GRID_X = np.linspace(-22.0, 182.0, 17)
_GRID_Y = np.linspace(-24.0, 252.0, 22)
_ART_BOX = (0.0, float(-ART_TOP), 160.0, 212.0)
_SLEEVE_BOX = (94.0, 84.0, 127.0, 133.0)

MeshQuads = list[tuple[tuple[int, int, int, int], tuple[float, ...]]]


def _build_mesh(pose: RigPose, scale: float) -> tuple[MeshQuads, MeshQuads]:
    """Deformation quads for (whole body, near sleeve), in texture and canvas pixels."""
    px = np.rint((_GRID_X - CANVAS_X0) * scale).astype(int)
    py = np.rint((_GRID_Y - CANVAS_Y0) * scale).astype(int)
    sx, sy = _source_grid(pose, *np.meshgrid(px / scale + CANVAS_X0, py / scale + CANVAS_Y0))
    # Corner order expected by Pillow: top-left, bottom-left, bottom-right, top-right
    qx = np.stack([sx[:-1, :-1], sx[1:, :-1], sx[1:, 1:], sx[:-1, 1:]], axis=-1)
    qy = np.stack([sy[:-1, :-1], sy[1:, :-1], sy[1:, 1:], sy[:-1, 1:]], axis=-1)
    quads = np.stack([qx * scale, (qy + ART_TOP) * scale], axis=-1).reshape(*qx.shape[:2], 8).tolist()
    x_lo, x_hi, y_lo, y_hi = qx.min(-1), qx.max(-1), qy.min(-1), qy.max(-1)

    def select(box: tuple[float, float, float, float]) -> MeshQuads:
        hit = (x_hi > box[0]) & (x_lo < box[2]) & (y_hi > box[1]) & (y_lo < box[3])
        return [
            ((int(px[c]), int(py[r]), int(px[c + 1]), int(py[r + 1])), tuple(quads[r][c]))
            for r, c in np.argwhere(hit).tolist()
        ]

    return select(_ART_BOX), select(_SLEEVE_BOX)


def _warp(texture: Image.Image, mesh: MeshQuads, size: tuple[int, int]) -> Image.Image:
    return texture.transform(size, Image.Transform.MESH, mesh, resample=Image.Resampling.BILINEAR)


@functools.lru_cache(maxsize=4)
def _sleeve_texture(scale: float) -> Image.Image:
    art = _body_art().copy()
    mask = _polygon_mask(art.size, [(x, y + ART_TOP) for x, y in _NEAR_SLEEVE], _ART_SCALE)
    art.putalpha(ImageChops.multiply(art.getchannel("A"), mask))
    return art.resize(
        (int(round(art.width / _ART_SCALE * scale)), int(round(art.height / _ART_SCALE * scale))), Image.LANCZOS
    )


# --- Drawing ---------------------------------------------------------------------------
class _Pen:
    """Draws outlined limbs in rig coordinates onto a supersampled canvas."""

    def __init__(self, img: Image.Image, scale: float) -> None:
        self.img = img
        self.scale = scale
        self.draw = ImageDraw.Draw(img)

    def px(self, p: Point) -> Point:
        return (p[0] - CANVAS_X0) * self.scale, (p[1] - CANVAS_Y0) * self.scale

    def tapered(self, joints: Sequence[tuple[Point, float]], fill: tuple[int, ...], grow: float = 0.0,
                shift: Point = (0.0, 0.0), cap_start: bool = True) -> None:
        """Fill a rounded tube through ``joints`` ((x, y), diameter)."""
        pts = [(self.px((p[0] + shift[0], p[1] + shift[1])), (d / 2.0 + grow) * self.scale) for p, d in joints]
        for idx, (p, r) in enumerate(pts):
            if idx == 0 and not cap_start:
                continue
            self.draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=fill)
        for (p, r0), (q, r1) in zip(pts, pts[1:]):
            dx, dy = q[0] - p[0], q[1] - p[1]
            d = math.hypot(dx, dy)
            if d < 1e-3:
                continue
            nx, ny = -dy / d, dx / d
            self.draw.polygon(
                [(p[0] + nx * r0, p[1] + ny * r0), (q[0] + nx * r1, q[1] + ny * r1),
                 (q[0] - nx * r1, q[1] - ny * r1), (p[0] - nx * r0, p[1] - ny * r0)],
                fill=fill,
            )

    def polygon(self, pts: Sequence[Point], fill: tuple[int, ...], outline: float = 0.0) -> None:
        px = [self.px(p) for p in pts]
        self.draw.polygon(px, fill=fill)
        if outline:
            self.draw.line([*px, px[0], px[1]], fill=_INK, width=max(1, int(round(outline * self.scale))), joint="curve")


def _bend(a: Point, b: Point, c: Point, t: float) -> Point:
    """Point on the quadratic curve a-b-c, used to round elbows and knees."""
    u = 1.0 - t
    return (u * u * a[0] + 2 * u * t * b[0] + t * t * c[0], u * u * a[1] + 2 * u * t * b[1] + t * t * c[1])


def _soft_chain(a: Point, joint: Point, c: Point, widths: tuple[float, float, float]) -> list[tuple[Point, float]]:
    k = 0.22
    before = (joint[0] + (a[0] - joint[0]) * k, joint[1] + (a[1] - joint[1]) * k)
    after = (joint[0] + (c[0] - joint[0]) * k, joint[1] + (c[1] - joint[1]) * k)
    w0, w1, w2 = widths
    chain: list[tuple[Point, float]] = [(a, w0)]
    chain += [(_bend(before, joint, after, t), w1) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    chain.append((c, w2))
    return chain


def _lerp_pt(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _segment_back_normal(a: Point, b: Point) -> Point:
    """Unit normal perpendicular to segment a->b pointing toward screen-right (her back)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) or 1e-6
    nx, ny = dy / d, -dx / d
    return (nx, ny) if nx >= 0.0 else (-nx, -ny)


def _thick_leg_chains(
    hip: Point, knee: Point, ankle: Point, thigh_jiggle: float = 0.0
) -> tuple[list[tuple[Point, float]], list[tuple[Point, float]], tuple[Point, Point]]:
    """Build smooth full-leg and knee-high-sock chains with plush anime thighs and sculpted calves."""
    t_nx, t_ny = _segment_back_normal(hip, knee)
    s_nx, s_ny = _segment_back_normal(knee, ankle)

    def thigh_pt(t: float, back_bulge: float) -> Point:
        p = _lerp_pt(hip, knee, t)
        return (p[0] + t_nx * back_bulge, p[1] + t_ny * back_bulge)

    def shin_pt(t: float, back_bulge: float) -> Point:
        p = _lerp_pt(knee, ankle, t)
        return (p[0] + s_nx * back_bulge, p[1] + s_ny * back_bulge)

    # Smoothly sampled plush thigh profile (hip -> pre-knee) with soft jiggle wobble
    full: list[tuple[Point, float]] = []
    for t in (0.00, 0.14, 0.28, 0.42, 0.56, 0.68, 0.78):
        # Smooth bell fullness peaking in the upper-mid thigh, tapering cleanly into the knee
        j_bell = math.sin(math.pi * min(1.0, t / 0.80))
        bulge = 2.6 * math.sin(math.pi * min(1.0, t / 0.85)) + thigh_jiggle * 0.65 * j_bell
        width = (
            35.0
            + 4.5 * math.sin(math.pi * (t / 0.72) ** 0.8)
            - 14.5 * (t / 0.78) ** 2.1
            + thigh_jiggle * 1.15 * j_bell
        )
        full.append((thigh_pt(t, bulge), width))

    # Smooth rounded knee bend
    k = 0.22
    before = thigh_pt(1.0 - k, 0.4)
    after = shin_pt(k, 0.7)
    for u, w in ((0.0, 21.0), (0.33, 19.6), (0.67, 19.3), (1.0, 19.8)):
        full.append((_bend(before, knee, after, u), w))

    # Smoothly sampled calf -> slender ankle
    shin_samples = (
        (0.24, 1.3, 20.6),
        (0.36, 2.1, 21.2),
        (0.50, 1.6, 18.8),
        (0.66, 0.8, 15.2),
        (0.84, 0.2, 12.0),
        (1.00, 0.0, 10.4),
    )
    for t, bulge, w in shin_samples:
        full.append((shin_pt(t, bulge), w))

    # Knee-high socks start right below the knee with a clean straight cuff band
    cuff_center = shin_pt(0.18, 0.9)
    cuff_w = 20.0
    sock: list[tuple[Point, float]] = [(cuff_center, cuff_w)]
    for t, bulge, w in shin_samples:
        sock.append((shin_pt(t, bulge), w))

    cuff_half = cuff_w / 2.0 + 0.9
    cuff_line = (
        (cuff_center[0] - s_nx * cuff_half, cuff_center[1] - s_ny * cuff_half),
        (cuff_center[0] + s_nx * cuff_half, cuff_center[1] + s_ny * cuff_half),
    )
    return full, sock, cuff_line


def _draw_leg(pen: _Pen, pose: RigPose, idx: int) -> None:
    foot = pose.near_foot if idx else pose.far_foot
    hip = (HIPS[idx][0], HIPS[idx][1] + pose.body_drop)
    knee, ankle = solve_leg(hip, (CENTER_X + foot.x, GROUND_Y - ANKLE_H - foot.lift))
    full_chain, sock_chain, cuff_line = _thick_leg_chains(hip, knee, ankle, pose.thigh_jiggle)

    # Outer dark ink silhouette for the entire leg
    pen.tapered(full_chain, _INK, grow=1.35)

    # Bare warm skin thighs & knees with cel-shading matching her arms/face
    skin_shade = _SKIN_SHADE if idx else _SKIN_SHADE_FAR
    skin_base = _SKIN if idx else _SKIN_FAR
    pen.tapered(full_chain, skin_shade)
    pen.tapered([(p, d * 0.82) for p, d in full_chain], skin_base, shift=(-1.8, -0.4))
    if idx:
        # Soft front-thigh highlight on the near leg
        thigh_hi = [(p, d * 0.28) for p, d in full_chain[:7]]
        pen.tapered(thigh_hi, _SKIN_HIGHLIGHT, shift=(-5.0, -0.4))

    # Dark navy knee-high socks (matching her sailor skirt) with clean cuff line
    pen.tapered(sock_chain, _INK, grow=1.25, cap_start=False)
    pen.tapered(sock_chain, _LEGGING[idx], cap_start=False)
    sock_light = [(p, d * 0.45) for p, d in sock_chain]
    pen.tapered(sock_light, _LEGGING_LIGHT[idx], shift=(-2.0, 0.0), cap_start=False)
    pen.draw.line(
        [pen.px(cuff_line[0]), pen.px(cuff_line[1])],
        fill=_INK,
        width=max(2, int(round(1.6 * pen.scale))),
    )

    # Sneaker, rotated by the foot pitch around the ankle
    a = math.radians(foot.pitch)

    def local(x: float, y: float) -> Point:
        return ankle[0] + x * math.cos(a) - y * math.sin(a), ankle[1] + x * math.sin(a) + y * math.cos(a)

    upper = [(6.8, -5), (7.6, 2), (7.6, 8), (-16, 8), (-17.5, 5), (-15.5, 2), (-9, -0.5), (-6.4, -5)]
    sole = [(8.4, 6.8), (8.0, 10.6), (-16.5, 10.6), (-18.4, 8.4), (-17.6, 6.4)]
    pen.polygon([local(*p) for p in upper], _SHOE[idx], outline=1.3)
    pen.polygon([local(*p) for p in sole], _SOLE, outline=1.1)
    lace = [local(-6.2, 0.8), local(-9.6, 4.0)]
    pen.draw.line([pen.px(p) for p in lace], fill=_SOLE, width=max(1, int(round(1.5 * pen.scale))))


def _draw_arm(canvas: Image.Image, pen: _Pen, pose: RigPose, idx: int) -> None:
    arm = pose.near_arm if idx else pose.far_arm
    shoulder = _forward(pose, *SHOULDERS[idx])
    elbow = _limb_point(shoulder, UPPER_ARM, arm.upper - (pose.lean * 0.4))
    wrist = _limb_point(elbow, FOREARM, arm.fore)
    chain = _soft_chain(shoulder, elbow, wrist, (11.5, 12.0, 8.2))

    sprite, (wx, wy), base_angle = _hand_sprite(arm.hand, pen.scale)
    natural = {"mouse": 15.0}.get(arm.hand, 0.0)
    spin = -(arm.fore + natural - base_angle)
    rotated = sprite.rotate(spin, resample=Image.Resampling.BICUBIC)
    if arm.hand == "mouse":
        _draw_mouse_cord(pen, wrist, arm.fore + natural)
    pen.tapered(chain, _INK, grow=1.15)
    hx, hy = pen.px(wrist)
    pos = (int(round(hx - wx)), int(round(hy - wy)))
    _composite(canvas, rotated, pos)
    pen.draw = ImageDraw.Draw(canvas)
    pen.tapered(chain, _SKIN_SHADE)
    pen.tapered([(p, d * 0.74) for p, d in chain], _SKIN, shift=(-1.2, -0.7))


def _draw_mouse_cord(pen: _Pen, wrist: Point, angle: float) -> None:
    start = _limb_point(wrist, 26.0, angle)
    end = (start[0] - 34.0, GROUND_Y - 1.0)
    c1 = (start[0] - 14.0, start[1] + 34.0)
    c2 = (start[0] + 14.0, GROUND_Y - 4.0)
    pts = []
    for i in range(25):
        t = i / 24.0
        u = 1.0 - t
        pts.append(pen.px(tuple(
            u**3 * start[k] + 3 * u * u * t * c1[k] + 3 * u * t * t * c2[k] + t**3 * end[k] for k in (0, 1)
        )))
    pen.draw.line(pts, fill=_INK, width=max(2, int(round(2.6 * pen.scale))), joint="curve")
    pen.draw.line(pts, fill=(150, 148, 140, 255), width=max(1, int(round(1.2 * pen.scale))), joint="curve")


def _composite(dest: Image.Image, src: Image.Image, pos: tuple[int, int]) -> None:
    x, y = pos
    sx, sy = max(0, -x), max(0, -y)
    if sx >= src.width or sy >= src.height or x >= dest.width or y >= dest.height:
        return
    dest.alpha_composite(src, (max(0, x), max(0, y)), (sx, sy))


_SUPERSAMPLE = 2.0


def _draw_bust_shading(pen: _Pen, pose: RigPose) -> None:
    """Subtle cel-shaded blouse under-bust shadow that moves with the dual-lobe breast springs."""
    by_l = pose.bust_y
    by_r = pose.bust_y if pose.bust_y_r is None else pose.bust_y_r
    shadow_col = (166, 188, 224, 135)
    w = max(2, int(round(2.4 * pen.scale)))
    # Two gentle curved under-bust blouse folds moving with each breast's spring offset
    for cx, cy, hw, by in ((57.5, 130.5, 9.0, by_l), (78.5, 131.5, 10.5, by_r)):
        p_c = _forward(pose, cx + pose.bust_x * 0.85, cy + by * 0.85)
        pts = [pen.px(pt) for pt in _arc(p_c[0], p_c[1], hw, -3.2 - by * 0.18, n=8)]
        pen.draw.line(pts, fill=shadow_col, width=w, joint="curve")


def draw_rig(pose: RigPose, height: int) -> tuple[Image.Image, Point]:
    """Draw her ``height`` px tall. Returns (RGBA image, foot anchor px inside that image)."""
    out_scale = height / BODY_HEIGHT
    scale = out_scale * _SUPERSAMPLE
    out_size = (
        int(math.ceil((CANVAS_X1 - CANVAS_X0) * out_scale)),
        int(math.ceil((CANVAS_Y1 - CANVAS_Y0) * out_scale)),
    )
    size = (int(out_size[0] * _SUPERSAMPLE), int(out_size[1] * _SUPERSAMPLE))

    # Keep high airborne jumps centered in the canvas so her head never clips the top edge
    air_shift = max(0.0, -pose.body_drop - 16.0)
    if air_shift > 0.0:
        local_pose = replace(
            pose,
            body_drop=pose.body_drop + air_shift,
            far_foot=replace(pose.far_foot, lift=pose.far_foot.lift - air_shift),
            near_foot=replace(pose.near_foot, lift=pose.near_foot.lift - air_shift),
        )
    else:
        local_pose = pose

    canvas = Image.new("RGBA", size, _INK[:3] + (0,))
    pen = _Pen(canvas, scale)
    key = (round(scale, 4), local_pose.expression, int(round(local_pose.eyes * 4)), int(round(local_pose.mouth * 4)))

    body_mesh, sleeve_mesh = _build_mesh(local_pose, scale)

    _draw_arm(canvas, pen, local_pose, 0)
    _draw_leg(pen, local_pose, 0)
    _draw_leg(pen, local_pose, 1)
    canvas.alpha_composite(_warp(_body_texture(*key), body_mesh, size))
    pen.draw = ImageDraw.Draw(canvas)
    _draw_bust_shading(pen, local_pose)
    _draw_arm(canvas, pen, local_pose, 1)
    canvas.alpha_composite(_warp(_sleeve_texture(key[0]), sleeve_mesh, size))

    ax_s = (CENTER_X - CANVAS_X0) * scale
    ay_s = (GROUND_Y - CANVAS_Y0) * scale

    # Whole-body acrobatic rotation around her center of mass (zero clipping via expand=True)
    rot_deg = local_pose.body_rot % 360.0
    if rot_deg > 180.0:
        rot_deg -= 360.0
    if abs(rot_deg) > 0.05:
        com_x = ax_s
        com_y = (168.0 + local_pose.body_drop - CANVAS_Y0) * scale
        old_w, old_h = canvas.size
        canvas = canvas.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)
        rad = math.radians(rot_deg)
        dx, dy = com_x - old_w / 2.0, com_y - old_h / 2.0
        com_rot_x = canvas.width / 2.0 + dx * math.cos(rad) + dy * math.sin(rad)
        com_rot_y = canvas.height / 2.0 - dx * math.sin(rad) + dy * math.cos(rad)
        ax_s = com_rot_x
        ay_s = com_rot_y + (ay_s - com_y)
        out_size = (
            max(2, int(round(canvas.width / _SUPERSAMPLE))),
            max(2, int(round(canvas.height / _SUPERSAMPLE))),
        )

    # Turning squashes her horizontally through a narrower profile; stretch keeps her feet planted
    squash = 0.58 + 0.42 * min(1.0, abs(local_pose.turn))
    w = max(2, int(round(out_size[0] * squash)))
    h = max(2, int(round(out_size[1] * local_pose.stretch)))
    img = canvas.resize(
        (w, h),
        Image.Resampling.BOX if squash == 1.0 and local_pose.stretch == 1.0 and abs(rot_deg) <= 0.05 else Image.Resampling.LANCZOS,
    )
    ax = (ax_s / _SUPERSAMPLE) * squash
    ay = (ay_s / _SUPERSAMPLE + air_shift * out_scale) * local_pose.stretch
    if local_pose.turn < 0:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ax = w - ax
    return img, (ax, ay)
