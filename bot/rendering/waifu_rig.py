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
HIPS: tuple[Point, Point] = ((61.5, 176.0), (88.5, 176.0))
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
_BLOUSE = (255, 255, 255, 255)
_BLOUSE_SHADE = (182, 206, 242, 255)
_BLOUSE_SHADE_DEEP = (146, 174, 222, 235)
_BLOUSE_CAST = (164, 190, 232, 190)
_LEGGING = ((38, 43, 66, 255), (54, 60, 90, 255))  # far, near (knee-high socks)
_LEGGING_LIGHT = ((47, 53, 79, 255), (72, 80, 116, 255))
_SKIRT_INNER_SHADE = (11, 16, 38, 255)
PUBIC_HAIR_PINK = (219, 79, 137)
_PUBIC_HAIR_LIGHT = (249, 137, 180, 255)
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
    far_foot: FootPose = field(default_factory=lambda: FootPose(x=-10.5))
    near_foot: FootPose = field(default_factory=lambda: FootPose(x=10.5))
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
    skirt_flare: float = 0.0  # skirt hem flare/lift (-0.12 .. 0.42) during jumps & flips
    skirt_gravity: float = 0.0  # 0 upright .. 1 inverted gravity drape on the pleated skirt
    skirt_wave: float = 0.0  # subtle hem pleat ripple in rig px during flips & sway
    palm_support: float = 0.0  # handstand weight transfer from free rotation to the palms
    head_support: float = 0.0  # headstand weight transfer from free rotation to the crown
    palm_targets: tuple[Point, Point] | None = None  # hand-walk wrist x and lift above the floor
    fatness: float = 0.0  # 0.0 normal .. 6.0 maximum chonk from !syötä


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


@functools.lru_cache(maxsize=1)
def _bow_mask_art() -> Image.Image:
    """Alpha mask of the green sailor bow (including its dark outline) in _body_art() coords."""
    art = _body_art()
    arr = np.asarray(art, dtype=np.int16)
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    green = (a > 128) & (g > r + 18) & (g > b + 16)
    mask_arr = np.zeros(green.shape, dtype=np.uint8)
    y0 = (96 + ART_TOP) * _ART_SCALE
    y1 = (138 + ART_TOP) * _ART_SCALE
    x0 = 42 * _ART_SCALE
    x1 = 86 * _ART_SCALE
    mask_arr[y0:y1, x0:x1] = green[y0:y1, x0:x1].astype(np.uint8) * 255
    # Dilate slightly so the dark ink outline around the green bow comes along cleanly
    dilated = Image.fromarray(mask_arr, mode="L").filter(ImageFilter.MaxFilter(9))
    dark_outline = (a > 128) & (r < 75) & (g < 85) & (b < 115)
    keep = (mask_arr > 0) | ((np.asarray(dilated) > 0) & dark_outline)
    return Image.fromarray(keep.astype(np.uint8) * 255, mode="L").filter(ImageFilter.GaussianBlur(0.8))


@functools.lru_cache(maxsize=1)
def _body_art_clean_chest() -> Image.Image:
    """Body art with the static chest bow painted cleanly to white blouse so the live bust + bow can bounce freely."""
    art = _body_art().copy()
    bow_m = np.asarray(_bow_mask_art()) > 32
    # Keep the upper bow knot anchored under the collar (y < 110); clear the hanging tails over the chest
    clear = bow_m.copy()
    clear[: (108 + ART_TOP) * _ART_SCALE, :] = False
    arr = np.asarray(art).copy()
    # Replace cleared chest bow pixels with clean white sailor blouse
    arr[clear] = _BLOUSE
    return Image.fromarray(arr, mode="RGBA")


@functools.lru_cache(maxsize=4)
def _bow_sprite(scale: float) -> tuple[Image.Image, Point]:
    """Cut-out green sailor bow sprite + anchor point (collar knot) in sprite px."""
    art = _body_art().copy()
    mask = _bow_mask_art()
    art.putalpha(ImageChops.multiply(art.getchannel("A"), mask))
    # Crop tightly around the bow with padding
    bx0, by0, bx1, by1 = 40, 94 + ART_TOP, 88, 140 + ART_TOP
    crop = art.crop((bx0 * _ART_SCALE, by0 * _ART_SCALE, bx1 * _ART_SCALE, by1 * _ART_SCALE))
    w = max(8, int(round((bx1 - bx0) * scale)))
    h = max(8, int(round((by1 - by0) * scale)))
    knot_x = (62.5 - bx0) * scale
    knot_y = (105.0 + ART_TOP - by0) * scale
    return crop.resize((w, h), Image.LANCZOS), (knot_x, knot_y)


@functools.lru_cache(maxsize=96)
def _body_texture(scale: float, expression: str, eyes: int, mouth: int) -> Image.Image:
    """Body art with a painted face, at ``scale`` px per rig unit (eyes/mouth are 0..4 steps)."""
    art = _body_art_clean_chest().copy()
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
    return _solve_limb(hip, ankle, THIGH, SHIN, bend=1.0)


def _solve_limb(root: Point, target: Point, upper: float, lower: float, *, bend: float) -> tuple[Point, Point]:
    dx, dy = target[0] - root[0], target[1] - root[1]
    dist = math.hypot(dx, dy) or 1e-6
    reach = min(dist, upper + lower - 0.01)
    ux, uy = dx / dist, dy / dist
    end = (root[0] + ux * reach, root[1] + uy * reach)
    along = (upper * upper - lower * lower + reach * reach) / (2.0 * reach)
    off = math.sqrt(max(0.0, upper * upper - along * along)) * bend
    # Perpendicular pointing to screen-left (her front)
    px, py = (-uy, ux) if -uy < 0 else (uy, -ux)
    return (root[0] + ux * along + px * off, root[1] + uy * along + py * off), end


def _forward(pose: RigPose, x: float, y: float) -> Point:
    """Where a torso point ends up after breathing, lean and pelvis drop."""
    y = y - pose.breath * 1.1 * float(_smooth(WAIST_Y, 98.0, np.array(y)))
    a = -math.radians(pose.lean) * float(_smooth(WAIST_Y + 16, WAIST_Y - 12, np.array(y)))
    rx, ry = x - CENTER_X, y - WAIST_Y
    return (
        CENTER_X + rx * math.cos(a) - ry * math.sin(a),
        WAIST_Y + rx * math.sin(a) + ry * math.cos(a) + pose.body_drop,
    )


def _skirt_hem_scale(pose: RigPose) -> float:
    """Project the pleats onto the body as they fold back toward the waistband."""
    fold = min(1.0, max(0.0, (pose.skirt_gravity - 0.55) / 0.34))
    fold = fold * fold * (3.0 - 2.0 * fold)
    return SKIRT_STRETCH * (1.0 - pose.skirt_flare * 0.20 - pose.skirt_gravity * 0.09 - fold * 0.38)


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
    # Subtle torso blouse follow-through with chest bounce + gentle waist cinch
    # (The full cel-shaded 3/4 bust volume itself is drawn crisply at 2x supersampling in _draw_bust.)
    by_avg = 0.5 * (pose.bust_y + (pose.bust_y if pose.bust_y_r is None else pose.bust_y_r))
    chest_follow = _smooth(102.0, 114.0, y) * _smooth(148.0, 136.0, y) * _smooth(96.0, 86.0, x)
    x = x - pose.bust_x * 0.25 * chest_follow
    y = y - by_avg * 0.22 * chest_follow
    fat = max(0.0, min(6.0, float(pose.fatness)))
    cinch = 0.08 * max(0.0, 1.0 - fat * 0.8)
    if cinch > 1e-4:
        waist_band = _smooth(135.0, 143.0, y) * _smooth(153.0, 146.0, y) * _smooth(42.0, 50.0, x) * _smooth(102.0, 92.0, x)
        x = x + (x - 73.0) * cinch * waist_band
    if fat > 1e-3:
        # Smooth torso, belly, hip, and skirt expansion plus cute chubby cheeks
        belly_v = _smooth(96.0, 128.0, y) * _smooth(218.0, 182.0, y)
        tummy_v = _smooth(118.0, 148.0, y) * _smooth(194.0, 168.0, y)
        widen = fat * (0.125 * belly_v + 0.095 * tummy_v)
        x = CENTER_X + (x - CENTER_X) / (1.0 + widen)
        x = x + fat * 2.2 * tummy_v
        y = y - fat * 1.1 * tummy_v
        cheek_v = _smooth(48.0, 64.0, y) * _smooth(88.0, 74.0, y)
        cheek_widen = min(0.32, fat * 0.055) * cheek_v
        x = FACE_CENTER[0] + (x - FACE_CENTER[0]) / (1.0 + cheek_widen)
    # Skirt: natural mini-skirt length, with gravity-reactive hem drape, flare & pleat flutter
    below = np.maximum(0.0, y - WAIST_Y)
    hem_scale = _skirt_hem_scale(pose)
    u_below = np.clip(below / (56.0 * hem_scale), 0.0, 1.35)
    flare = pose.skirt_flare
    grav = max(0.0, min(1.0, pose.skirt_gravity))
    if abs(flare) > 1e-3 or grav > 1e-3:
        bell = (flare * 0.52 + grav * 0.16) * (u_below**1.12)
        x = CENTER_X + (x - CENTER_X) / (1.0 + bell)
    sway_curve = (u_below * (56.0 / 64.0)) ** 1.35
    x = x - pose.skirt * sway_curve
    y = np.where(below > 0, WAIST_Y + below / hem_scale, y)
    if (grav > 1e-3 or abs(pose.skirt_wave) > 1e-3) and np.any(below > 0):
        # Gravity gently arches the outer pleated hem toward the waist when inverted,
        # and pleat flutter ripples organically across the hem during spins and flips.
        edge = np.clip(((x - CENTER_X) / 42.0) ** 2, 0.0, 1.4)
        arch = grav * 4.2 * (u_below**1.45) * (0.35 + 0.65 * edge)
        ripple = pose.skirt_wave * (u_below**1.55) * np.sin((x - CENTER_X) * 0.15)
        y = np.where(below > 0, y + arch + ripple, y)
    return x, y


# Quad mesh over the part of the canvas her head, torso and skirt can reach
_GRID_X = np.linspace(-42.0, 202.0, 23)
_GRID_Y = np.linspace(-24.0, 252.0, 24)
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
    hip: Point, knee: Point, ankle: Point, thigh_jiggle: float = 0.0, fatness: float = 0.0
) -> tuple[list[tuple[Point, float]], list[tuple[Point, float]], tuple[Point, Point]]:
    """Build smooth full-leg and knee-high-sock chains with plush anime thighs and sculpted calves."""
    t_nx, t_ny = _segment_back_normal(hip, knee)
    s_nx, s_ny = _segment_back_normal(knee, ankle)
    fat = max(0.0, min(6.0, float(fatness)))
    thigh_scale = 1.0 + fat * 0.085
    calf_scale = 1.0 + fat * 0.055

    def thigh_pt(t: float, back_bulge: float) -> Point:
        p = _lerp_pt(hip, knee, t)
        return (p[0] + t_nx * back_bulge, p[1] + t_ny * back_bulge)

    def shin_pt(t: float, back_bulge: float) -> Point:
        p = _lerp_pt(knee, ankle, t)
        return (p[0] + s_nx * back_bulge, p[1] + s_ny * back_bulge)

    # Smoothly sampled extra-plush anime thigh profile (hip -> pre-knee) with juicy jiggle wobble.
    # Upper root stays tucked neatly inside the skirt; fullness blooms right below the skirt hem.
    thigh_profile = (
        (0.00, 0.2, 32.0, 0.00),
        (0.14, 1.4, 39.5, 0.30),
        (0.26, 2.8, 45.8, 0.72),
        (0.38, 3.6, 47.4, 1.00),
        (0.50, 3.4, 44.6, 0.95),
        (0.62, 2.5, 38.4, 0.72),
        (0.72, 1.4, 31.6, 0.42),
        (0.80, 0.7, 26.4, 0.18),
    )
    full: list[tuple[Point, float]] = []
    for t, base_bulge, base_w, j_bell in thigh_profile:
        bulge = base_bulge + thigh_jiggle * 0.22 * j_bell + fat * 0.55 * j_bell
        width = base_w * thigh_scale + thigh_jiggle * 1.15 * j_bell
        full.append((thigh_pt(t, bulge), width))

    # Smooth rounded knee bend with plush lower-thigh contour above the knee-high sock cuff
    k = 0.22
    before = thigh_pt(1.0 - k, 0.6)
    after = shin_pt(k, 0.8)
    for u, w in ((0.0, 24.4), (0.33, 22.4), (0.67, 21.8), (1.0, 22.0)):
        full.append((_bend(before, knee, after, u), w * calf_scale))

    # Smoothly sampled sculpted calf -> slender ankle
    shin_samples = (
        (0.24, 1.5, 22.8),
        (0.36, 2.5, 23.6),
        (0.50, 1.9, 20.6),
        (0.66, 0.9, 16.2),
        (0.84, 0.2, 12.4),
        (1.00, 0.0, 10.6),
    )
    for t, bulge, w in shin_samples:
        full.append((shin_pt(t, bulge), w * calf_scale))

    # Knee-high socks start right below the knee with a snug skindentation cuff band
    cuff_center = shin_pt(0.18, 0.9)
    cuff_w = 21.4 * calf_scale
    sock: list[tuple[Point, float]] = [(cuff_center, cuff_w)]
    for t, bulge, w in shin_samples:
        sock.append((shin_pt(t, bulge), w * calf_scale))

    cuff_half = cuff_w / 2.0 + 0.9
    cuff_line = (
        (cuff_center[0] - s_nx * cuff_half, cuff_center[1] - s_ny * cuff_half),
        (cuff_center[0] + s_nx * cuff_half, cuff_center[1] + s_ny * cuff_half),
    )
    return full, sock, cuff_line


def _draw_skirt_underside(pen: _Pen, pose: RigPose) -> None:
    """Draw the dark-navy inside shadow of the pleated skirt bell behind the legs during flare/inversion."""
    flare = max(0.0, pose.skirt_flare)
    grav = max(0.0, min(1.0, pose.skirt_gravity))
    if flare <= 0.14 and grav <= 0.10:
        return
    bell = 1.0 + (flare * 0.52 + grav * 0.16) * 0.88
    hem_scale = _skirt_hem_scale(pose)
    waist_y = WAIST_Y + pose.body_drop + 16.0 * hem_scale
    hem_y = WAIST_Y + 41.0 * hem_scale - grav * 2.5 + pose.body_drop
    sway = pose.skirt * 0.82
    left_x = CENTER_X - 36.0 * bell + sway
    right_x = CENTER_X + 39.0 * bell + sway
    pts: list[Point] = [
        (CENTER_X - 24.0, waist_y),
        (left_x, hem_y - 2.0),
    ]
    for i in range(1, 8):
        u = i / 8.0
        px = left_x + (right_x - left_x) * u
        arch = math.sin(u * math.pi) * (4.0 + grav * 3.0) * hem_scale
        pts.append((px, hem_y + arch))
    pts.extend([
        (right_x, hem_y - 3.0),
        (CENTER_X + 25.0, waist_y),
    ])
    pen.polygon(pts, _SKIRT_INNER_SHADE, outline=1.0)


def _draw_hips(pen: _Pen, pose: RigPose) -> None:
    """Paint the skin and pink tuft beneath the skirt's foreground pleats."""
    if pose.skirt_gravity < 0.55:
        return
    y = HIPS[0][1] + pose.body_drop
    pen.tapered([((HIPS[0][0] + 5.0, y), 22.0), ((HIPS[1][0] - 6.0, y), 23.0)], _SKIN)
    x = CENTER_X - 4.0
    pen.polygon(
        [(x + dx, y + dy) for dx, dy in (
            (-10, 0), (-8, -3), (-4, -2), (-2, -4), (2, -2), (6, -3), (10, 0),
            (6, 4), (3, 5), (1, 8), (-3, 5), (-6, 4),
        )],
        (*PUBIC_HAIR_PINK, 255),
        outline=0.8,
    )
    pen.draw.line(
        [pen.px((x - 6.0, y)), pen.px((x - 2.0, y + 1.0)), pen.px((x + 1.0, y))],
        fill=_PUBIC_HAIR_LIGHT, width=max(1, round(1.5 * pen.scale)),
    )


def _draw_leg(pen: _Pen, pose: RigPose, idx: int) -> None:
    foot = pose.near_foot if idx else pose.far_foot
    fat = max(0.0, min(6.0, float(pose.fatness)))
    hip_spread = (-1.0 if idx == 0 else 1.0) * fat * 1.8
    hip = (HIPS[idx][0] + hip_spread, HIPS[idx][1] + pose.body_drop)
    knee, ankle = solve_leg(hip, (CENTER_X + foot.x + hip_spread * 0.45, GROUND_Y - ANKLE_H - foot.lift))
    full_chain, sock_chain, cuff_line = _thick_leg_chains(hip, knee, ankle, pose.thigh_jiggle, fatness=fat)

    # Outer dark ink silhouette for the entire leg
    pen.tapered(full_chain, _INK, grow=1.35)

    # Bare warm skin thighs & knees with cel-shading matching her arms/face
    skin_shade = _SKIN_SHADE if idx else _SKIN_SHADE_FAR
    skin_base = _SKIN if idx else _SKIN_FAR
    pen.tapered(full_chain, skin_shade)
    pen.tapered([(p, d * 0.82) for p, d in full_chain], skin_base, shift=(-1.8, -0.4))
    if idx:
        # Soft glossy front-thigh highlight on the near leg
        thigh_hi = [(p, d * 0.30) for p, d in full_chain[:8]]
        pen.tapered(thigh_hi, _SKIN_HIGHLIGHT, shift=(-6.4, -0.4))
    else:
        # Subtle warm rim highlight on the far thigh too so both thighs read plush & round
        thigh_hi_far = [(p, d * 0.22) for p, d in full_chain[:7]]
        pen.tapered(thigh_hi_far, _SKIN, shift=(-5.0, -0.4))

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
    fat = max(0.0, min(6.0, float(pose.fatness)))
    sh_x, sh_y = SHOULDERS[idx]
    sh_x += (-1.0 if idx == 0 else 1.0) * fat * 1.4
    sh_y += fat * 0.6
    shoulder = _forward(pose, sh_x, sh_y)
    # Reach through the shoulders and elbows to put the palms below the head in a handstand.
    elbow = _limb_point(shoulder, UPPER_ARM + 8.0 * pose.palm_support, arm.upper - (pose.lean * 0.4))
    shoulder_x, shoulder_y = SHOULDERS[idx]
    palm_balance = shoulder_y - 107.5 + (shoulder_x - CENTER_X) * math.sin(math.radians(pose.body_rot))
    wrist = _limb_point(elbow, FOREARM + (13.0 + palm_balance) * pose.palm_support, arm.fore)
    hand_angle = arm.fore
    if pose.palm_targets is not None and pose.palm_support > 0.0:
        palm_x, lift = pose.palm_targets[idx]
        target = _lerp_pt(wrist, (palm_x, pose.body_drop + 16.0 + lift), pose.palm_support)
        elbow, wrist = _solve_limb(shoulder, target, 50.0, 49.0, bend=-1.0 if idx else 1.0)
        upright_angle = math.copysign(180.0, arm.fore)
        hand_angle += (upright_angle - hand_angle) * pose.palm_support
    arm_scale = 1.0 + fat * 0.075
    chain = _soft_chain(shoulder, elbow, wrist, (11.5 * arm_scale, 12.0 * arm_scale, 8.2 * arm_scale))

    sprite, (wx, wy), base_angle = _hand_sprite(arm.hand, pen.scale)
    natural = {"mouse": 15.0}.get(arm.hand, 0.0)
    spin = -(hand_angle + natural - base_angle)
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


def _teardrop_pts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    *,
    bottom_full: float = 0.16,
    front_pull: float = 0.0,
    n: int = 28,
) -> list[Point]:
    """Smooth organic anime breast curve (rounder/fuller along the lower hemisphere)."""
    pts: list[Point] = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        ca, sa = math.cos(a), math.sin(a)
        # Slightly fuller width on the lower half (sa > 0) for natural gravity/weight
        w_mod = 1.0 + bottom_full * max(0.0, sa) - 0.12 * max(0.0, -sa)
        x = cx + ca * rx * w_mod + front_pull * max(0.0, sa)
        y = cy + sa * ry * (1.0 + 0.06 * max(0.0, sa))
        pts.append((x, y))
    return pts


def _arc_section(pts: Sequence[Point], start_frac: float, end_frac: float) -> list[Point]:
    """Slice a closed polygon loop between angular fractions [0..1] (0=right, 0.25=bottom, 0.5=left)."""
    n = len(pts)
    i0 = int(round(start_frac * n))
    i1 = int(round(end_frac * n))
    return [pts[i % n] for i in range(i0, i1 + 1)]


def _draw_belly(pen: _Pen, pose: RigPose) -> None:
    """Draw a cel-shaded round sailor-blouse tummy when she has been fed with !syötä."""
    fat = max(0.0, min(6.0, float(pose.fatness)))
    if fat <= 0.25:
        return
    t = min(1.0, (fat - 0.25) / 0.75)
    by_avg = 0.5 * (pose.bust_y + (pose.bust_y if pose.bust_y_r is None else pose.bust_y_r))
    cx = 66.0 - fat * 1.7 + pose.bust_x * 0.45
    cy = 152.5 + fat * 1.3 + by_avg * 0.35
    rx = (16.0 + fat * 5.6) * (0.72 + 0.28 * t)
    ry = (12.0 + fat * 3.9) * (0.72 + 0.28 * t)
    center = _forward(pose, cx, cy)
    pts = _teardrop_pts(center[0], center[1], rx, ry, bottom_full=0.22, front_pull=-1.8)
    pen.draw.polygon([pen.px(p) for p in pts], fill=_BLOUSE)
    shade_w = max(2, int(round(3.6 * pen.scale)))
    ink_w = max(2, int(round(1.45 * pen.scale)))
    sh = _arc_section(pts, 0.08, 0.55)
    sh_in = [(p[0] + 0.6, p[1] - 2.2) for p in sh]
    pen.draw.line([pen.px(p) for p in sh_in], fill=_BLOUSE_SHADE, width=shade_w, joint="curve")
    ink = _arc_section(pts, 0.08, 0.58)
    pen.draw.line([pen.px(p) for p in ink], fill=_INK, width=ink_w, joint="curve")


def _draw_bust(canvas: Image.Image, pen: _Pen, pose: RigPose) -> None:
    """Draw a full, cel-shaded anime sailor-blouse bust + bouncing green bow matching walk.png."""
    by_l = pose.bust_y
    by_r = pose.bust_y if pose.bust_y_r is None else pose.bust_y_r
    bx = pose.bust_x
    by_avg = 0.5 * (by_l + by_r)
    fat = max(0.0, min(6.0, float(pose.fatness)))
    bust_fat = 1.0 + min(fat, 5.0) * 0.055

    # Soft cast shadow strictly on the white blouse waist below the overhanging bust (never outside blouse or onto skirt)
    cast_y = min(145.5, 141.5 + by_avg * 0.50)
    if cast_y < 145.2:
        p_sh = _forward(pose, 71.0 + bx * 0.30, cast_y)
        cast_pts = [pen.px(pt) for pt in _arc(p_sh[0], p_sh[1], 19.0, -2.6, n=10)]
        pen.draw.line(cast_pts, fill=_BLOUSE_CAST, width=max(2, int(round(3.8 * pen.scale))), joint="curve")

    ink_w = max(2, int(round(1.45 * pen.scale)))
    shade_w = max(2, int(round(3.4 * pen.scale)))
    deep_w = max(1, int(round(1.6 * pen.scale)))

    # Smooth upper-chest fabric bridge so the sailor blouse drapes naturally from collar to bust
    bridge = [
        _forward(pose, 46.5, 113.0),
        _forward(pose, 88.5, 112.0),
        _forward(pose, 89.5 + bx * 0.5, 128.0 + by_r * 0.5),
        _forward(pose, 45.0 + bx * 0.5, 127.0 + by_l * 0.5),
    ]
    pen.draw.polygon([pen.px(p) for p in bridge], fill=_BLOUSE)

    # 1) Far breast (her right, screen-left — curves boldly out from the front blouse silhouette)
    sq_l = 1.0 + by_l * 0.016
    st_l = 1.0 - by_l * 0.015
    fl_c = _forward(pose, 52.0 - fat * 1.2 + bx * 0.90, 125.0 + by_l * 0.95)
    fl_rx, fl_ry = 16.0 * sq_l * bust_fat, 14.8 * st_l * bust_fat
    fl_pts = _teardrop_pts(fl_c[0], fl_c[1], fl_rx, fl_ry, bottom_full=0.14, front_pull=-1.3)
    pen.draw.polygon([pen.px(p) for p in fl_pts], fill=_BLOUSE)
    # Cel-shaded under-curve on far breast
    fl_sh = _arc_section(fl_pts, 0.14, 0.54)
    fl_sh_in = [(p[0] + 1.4, p[1] - 2.0) for p in fl_sh]
    pen.draw.line([pen.px(p) for p in fl_sh_in], fill=_BLOUSE_SHADE, width=shade_w, joint="curve")
    # Crisp anime ink outline along the front & underside silhouette (blends cleanly into upper sleeve)
    fl_ink = _arc_section(fl_pts, 0.16, 0.62)
    pen.draw.line([pen.px(p) for p in fl_ink], fill=_INK, width=ink_w, joint="curve")

    # 2) Near breast (her left, screen-center-right — big, round 3/4 view with plush cel shading)
    sq_r = 1.0 + by_r * 0.016
    st_r = 1.0 - by_r * 0.015
    nr_c = _forward(pose, 74.5 + fat * 1.0 + bx * 1.00, 126.0 + by_r * 1.00)
    nr_rx, nr_ry = 18.0 * sq_r * bust_fat, 16.0 * st_r * bust_fat
    nr_pts = _teardrop_pts(nr_c[0], nr_c[1], nr_rx, nr_ry, bottom_full=0.16, front_pull=-0.7)
    pen.draw.polygon([pen.px(p) for p in nr_pts], fill=_BLOUSE)
    # Cool periwinkle under-bust & cleavage crescent shadow matching walk.png's blouse shading
    nr_sh = _arc_section(nr_pts, 0.05, 0.49)
    nr_sh_in = [(p[0] - 0.5, p[1] - 2.3) for p in nr_sh]
    pen.draw.line([pen.px(p) for p in nr_sh_in], fill=_BLOUSE_SHADE, width=int(round(shade_w * 1.15)), joint="curve")
    nr_deep = _arc_section(nr_pts, 0.14, 0.42)
    nr_deep_in = [(p[0] - 0.2, p[1] - 1.1) for p in nr_deep]
    pen.draw.line([pen.px(p) for p in nr_deep_in], fill=_BLOUSE_SHADE_DEEP, width=deep_w, joint="curve")
    # Crisp dark anime ink contour along underbust & outer curve (open smoothly across upper chest)
    nr_ink = _arc_section(nr_pts, 0.05, 0.47)
    pen.draw.line([pen.px(p) for p in nr_ink], fill=_INK, width=ink_w, joint="curve")
    # Soft upper blouse sheen highlight
    hi_pts = [pen.px(p) for p in _arc(nr_c[0] + 1.5, nr_c[1] - 6.8, 7.5, 2.2, tilt=1.0, n=8)]
    pen.draw.line(hi_pts, fill=(255, 255, 255, 180), width=max(1, int(round(2.0 * pen.scale))), joint="curve")

    # 3) Composite the green sailor bow cleanly on top, riding & bouncing with the bust!
    bow_img, (kx, ky) = _bow_sprite(pen.scale)
    bow_tilt = -pose.lean * 0.85 - bx * 1.15
    if abs(bow_tilt) > 0.3:
        bow_img = bow_img.rotate(bow_tilt, resample=Image.Resampling.BICUBIC, center=(kx, ky))
    knot_rig = _forward(pose, 62.5 + bx * 0.45, 105.0 + by_avg * 0.45)
    px_k, py_k = pen.px(knot_rig)
    _composite(canvas, bow_img, (int(round(px_k - kx)), int(round(py_k - ky))))
    pen.draw = ImageDraw.Draw(canvas)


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
    _draw_skirt_underside(pen, local_pose)
    _draw_leg(pen, local_pose, 0)
    _draw_leg(pen, local_pose, 1)
    _draw_hips(pen, local_pose)
    canvas.alpha_composite(_warp(_body_texture(*key), body_mesh, size))
    pen.draw = ImageDraw.Draw(canvas)
    _draw_belly(pen, local_pose)
    _draw_bust(canvas, pen, local_pose)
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
    floor_support = max(local_pose.palm_support, local_pose.head_support)
    if floor_support > 0.0:
        contact = img.getchannel("A").point(lambda alpha: 255 if alpha >= 128 else 0).getbbox()
        if contact:
            ay += (contact[3] - ay) * floor_support
    if local_pose.turn < 0:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ax = w - ax
    return img, (ax, ay)
