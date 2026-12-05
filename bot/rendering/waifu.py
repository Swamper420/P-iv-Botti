"""Desktop assistant compositing: rigged character, contact shadow and speech balloon.

The character itself is drawn by ``waifu_rig`` (one frame) and animated by ``waifu_actor``
(motion over time). Installations without readable sprite art simply render no character.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.rendering.icons import sanitize_for_pil
from bot.rendering.waifu_actor import static_rig_pose
from bot.rendering.waifu_rig import WAIFU_ASSETS_DIR, RigPose, draw_rig, rig_available

__all__ = [
    "VALID_WAIFU_POSES",
    "WAIFU_ASSETS_DIR",
    "draw_desktop_waifu",
    "draw_waifu_frame",
    "draw_waifu_speech_balloon",
]

# Poses that have hand-drawn source art
VALID_WAIFU_POSES: tuple[str, ...] = ("idle", "point", "work", "happy", "shy", "walk", "ara")

Box = tuple[int, int, int, int]


def _draw_rounded_balloon_mask(width: int, height: int, radius: int) -> Image.Image:
    r = max(2, min(radius, width // 2, height // 2))
    s = 2
    sw, sh, sr = width * s, height * s, r * s
    mask = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([(sr, 0), (sw - sr - 1, sh - 1)], fill=255)
    d.rectangle([(0, sr), (sw - 1, sh - sr - 1)], fill=255)
    d.pieslice([(0, 0), (sr * 2, sr * 2)], 180, 270, fill=255)
    d.pieslice([(sw - sr * 2 - 1, 0), (sw - 1, sr * 2)], 270, 360, fill=255)
    d.pieslice([(0, sh - sr * 2 - 1), (sr * 2, sh - 1)], 90, 180, fill=255)
    d.pieslice([(sw - sr * 2 - 1, sh - sr * 2 - 1), (sw - 1, sh - 1)], 0, 90, fill=255)
    return mask.resize((width, height), Image.LANCZOS)


def draw_waifu_speech_balloon(
    img: Image.Image,
    anchor_x: int,
    head_top_y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int = 148,
) -> Box | None:
    """Draw a classic Windows XP pale-yellow Microsoft Agent speech balloon above the waifu.

    Returns the touched rectangle, or None when there was nothing to say.
    """
    clean = sanitize_for_pil(text).strip()
    if not clean:
        return None

    probe = ImageDraw.Draw(img)
    pad_x = 9
    pad_y = 6
    inner_max = max(56, max_w - pad_x * 2)

    # Simple word-wrap to 1–2 short lines
    words = clean.split()
    lines: list[str] = []
    curr = ""
    for word in words:
        cand = f"{curr} {word}".strip() if curr else word
        if probe.textbbox((0, 0), cand, font=font)[2] <= inner_max or not curr:
            curr = cand
        else:
            lines.append(curr)
            curr = word
    if curr:
        lines.append(curr)
    lines = lines[:2]

    line_adv = max(13, (probe.textbbox((0, 0), "Äg", font=font)[3] - probe.textbbox((0, 0), "Äg", font=font)[1]) + 3)
    text_w = max(probe.textbbox((0, 0), ln, font=font)[2] for ln in lines)
    text_h = len(lines) * line_adv - 3

    bw = min(max_w, max(64, text_w + pad_x * 2))
    bh = max(24, text_h + pad_y * 2)
    tail_h = 9

    sw, _sh = img.size
    bx = max(8, min(sw - bw - 8, int(anchor_x - bw // 2)))
    by = max(12, int(head_top_y - bh - tail_h - 4))
    tail_tip_x = max(bx + 14, min(bx + bw - 14, int(anchor_x)))

    # Work on a small overlay around the balloon only
    region = (bx - 2, by - 2, bx + bw + 6, by + bh + tail_h + 4)
    bx, by, tail_tip_x = 2, 2, tail_tip_x - region[0]

    # Soft drop shadow + crisp pale-yellow #ffffe1 XP speech balloon
    overlay = Image.new("RGBA", (region[2] - region[0], region[3] - region[1]), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Shadow
    mask = _draw_rounded_balloon_mask(bw, bh, 7)
    sh_fill = Image.new("RGBA", (bw, bh), (0, 0, 0, 72))
    sh_a = (np.asarray(mask, dtype=np.float32) * (72.0 / 255.0)).astype(np.uint8)
    sh_fill.putalpha(Image.fromarray(sh_a, mode="L"))
    overlay.alpha_composite(sh_fill, (bx + 2, by + 3))

    # Balloon border (1px crisp dark outline via outer mask + inset cream fill)
    border_fill = Image.new("RGBA", (bw, bh), (26, 26, 26, 255))
    border_fill.putalpha(mask)
    overlay.alpha_composite(border_fill, (bx, by))

    inner_mask = _draw_rounded_balloon_mask(max(2, bw - 2), max(2, bh - 2), 6)
    cream_fill = Image.new("RGBA", (max(2, bw - 2), max(2, bh - 2)), (255, 255, 225, 255))
    cream_fill.putalpha(inner_mask)
    overlay.alpha_composite(cream_fill, (bx + 1, by + 1))

    # Speech tail pointing down at the waifu
    tail_pts = [
        (tail_tip_x - 6, by + bh - 2),
        (tail_tip_x + 5, by + bh - 2),
        (tail_tip_x - 1, by + bh + tail_h),
    ]
    od.polygon(tail_pts, fill=(255, 255, 225, 255))
    od.line([tail_pts[0], tail_pts[2]], fill=(26, 26, 26, 255), width=1)
    od.line([tail_pts[1], tail_pts[2]], fill=(26, 26, 26, 255), width=1)
    # Cover seam where tail joins bottom border
    od.line([(tail_tip_x - 5, by + bh - 1), (tail_tip_x + 4, by + bh - 1)], fill=(255, 255, 225, 255), width=2)

    # Crisp text inside balloon
    ty = by + (bh - text_h) // 2
    for ln in lines:
        lb = od.textbbox((0, 0), ln, font=font)
        lw = lb[2] - lb[0]
        tx = bx + (bw - lw) // 2 - lb[0]
        od.text((tx, ty - lb[1]), ln, font=font, fill=(20, 20, 20, 255))
        ty += line_adv

    _paste_rgba_clipped(img, overlay, region[0], region[1])
    return region


def _draw_contact_shadow(img: Image.Image, x: float, bottom_y: float, height: int, rig: RigPose) -> Box:
    """Soft ellipse on the floor; shrinks and fades while she is in the air."""
    floor_support = max(rig.palm_support, rig.head_support)
    lift = max(0.0, min(rig.far_foot.lift, rig.near_foot.lift)) * (1.0 - floor_support)
    fade = 1.0 / (1.0 + lift * 0.09)
    spread = abs(rig.far_foot.x - rig.near_foot.x) * height / 318.0
    fat_w = 1.0 + min(6.0, max(0.0, rig.fatness)) * 0.14
    half_w = max(8, int((height * 0.10 + spread * 0.45) * fat_w * (0.65 + 0.35 * fade)))
    half_h = max(3, int(height * 0.017))
    u = np.linspace(-1.0, 1.0, half_w * 2, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, half_h * 2, dtype=np.float32)[:, None]
    alpha = np.clip(1.0 - (u * u + v * v), 0.0, 1.0) ** 0.8 * 120.0 * fade
    shadow = Image.new("RGBA", (half_w * 2, half_h * 2), (6, 12, 30, 255))
    shadow.putalpha(Image.fromarray(alpha.astype(np.uint8), mode="L"))
    pos = (int(round(x)) - half_w, int(round(bottom_y)) - half_h)
    _paste_rgba_clipped(img, shadow, *pos)
    return pos[0], pos[1], pos[0] + half_w * 2, pos[1] + half_h * 2


def draw_waifu_frame(
    img: Image.Image,
    rig: RigPose,
    *,
    x: float,
    bottom_y: float,
    height: int,
    speech: str | None = None,
    font_speech: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> Box | None:
    """Composite one animated frame standing on ``bottom_y``. Returns the touched rectangle."""
    if not rig_available():
        return None
    sprite, (ax, ay) = draw_rig(rig, height)
    box = _draw_contact_shadow(img, x, bottom_y, height, rig)
    dx, dy = int(round(x - ax)), int(round(bottom_y - ay))
    _paste_rgba_clipped(img, sprite, dx, dy)
    box = _union(box, (dx, dy, dx + sprite.width, dy + sprite.height))
    if speech and font_speech is not None:
        head_offset = -10.0 * height / 318.0 * rig.turn
        head_top = bottom_y - height * rig.stretch + rig.body_drop * height / 318.0
        # Off-screen entrances keep the balloon quiet until her head is visible
        if -20 <= x <= img.width + 20:
            balloon = draw_waifu_speech_balloon(
                img, anchor_x=int(round(x + head_offset)), head_top_y=int(round(head_top)),
                text=speech, font=font_speech,
            )
            box = _union(box, balloon) if balloon is not None else box
    return box


def _union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def draw_desktop_waifu(
    img: Image.Image,
    *,
    pose: str = "idle",
    anchor_x: int,
    bottom_y: int,
    target_h: int = 270,
    bob_y: int = 0,
    lean_x: int = 0,
    facing: str = "left",
    tilt_deg: float = 0.0,
    speech: str | None = None,
    font_speech: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    fatness: float = 0.0,
) -> bool:
    """Composite a settled (non-animated) pose, e.g. for static PNG cards.

    Returns True if she was rendered, False if the art is missing.
    """
    rig = static_rig_pose(pose, facing=facing, fatness=fatness)
    rig = replace(rig, lean=rig.lean + max(-8.0, min(8.0, float(tilt_deg))))
    box = draw_waifu_frame(
        img,
        rig,
        x=anchor_x + lean_x,
        bottom_y=bottom_y + bob_y,
        height=max(60, int(target_h)),
        speech=speech,
        font_speech=font_speech,
    )
    return box is not None


def _paste_rgba_clipped(dest: Image.Image, src_rgba: Image.Image, dx: int, dy: int) -> None:
    """Alpha-composite src_rgba onto dest RGB/RGBA image, clipping cleanly at bounds."""
    w, h = dest.size
    sw, sh = src_rgba.size
    if dx >= w or dy >= h or dx + sw <= 0 or dy + sh <= 0:
        return
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    sx1 = min(sw, w - dx)
    sy1 = min(sh, h - dy)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    sub = src_rgba.crop((sx0, sy0, sx1, sy1))
    px0, py0 = max(0, dx), max(0, dy)
    region = dest.crop((px0, py0, px0 + (sx1 - sx0), py0 + (sy1 - sy0))).convert("RGBA")
    blended = Image.alpha_composite(region, sub).convert(dest.mode)
    dest.paste(blended, (px0, py0))
