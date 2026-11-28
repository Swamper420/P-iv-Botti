"""Retro 2000s Windows XP OS-tan anime desktop assistant sprite & speech balloon renderer."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from bot.rendering.icons import sanitize_for_pil

WAIFU_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "waifu"

# Horizontal torso/head center fraction per pose so switching poses keeps her head steady!
_POSE_ANCHOR_X: dict[str, float] = {
    "idle": 0.50,
    "point": 0.62,
    "work": 0.64,
    "happy": 0.55,
    "shy": 0.52,
    "walk": 0.50,
    "ara": 0.53,
}

VALID_WAIFU_POSES: tuple[str, ...] = ("idle", "point", "work", "happy", "shy", "walk", "ara")


@functools.lru_cache(maxsize=32)
def _load_pose_sprite(pose: str, target_h: int, facing: str = "left") -> Image.Image | None:
    """Load and resize a crisp RGBA waifu sprite pose (cached)."""
    key = pose if pose in _POSE_ANCHOR_X else "idle"
    path = WAIFU_ASSETS_DIR / f"{key}.png"
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            h = max(60, int(target_h))
            w = max(1, int(round(rgba.width * (h / max(1, rgba.height)))))
            if (rgba.width, rgba.height) != (w, h):
                rgba = rgba.resize((w, h), Image.LANCZOS)
            if facing == "right":
                rgba = ImageOps.mirror(rgba)
            return rgba
    except Exception:
        return None


@functools.lru_cache(maxsize=32)
def _make_drop_shadow(pose: str, target_h: int, facing: str = "left") -> Image.Image | None:
    """Precompute a subtle translucent dark silhouette shadow for the given pose."""
    sprite = _load_pose_sprite(pose, target_h, facing=facing)
    if sprite is None:
        return None
    alpha = np.asarray(sprite.split()[-1], dtype=np.float32)
    sh_a = np.clip(alpha * 0.28, 0, 255).astype(np.uint8)
    shadow = Image.new("RGBA", sprite.size, (10, 18, 36, 255))
    shadow.putalpha(Image.fromarray(sh_a, mode="L"))
    return shadow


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
) -> None:
    """Draw a classic Windows XP pale-yellow Microsoft Agent speech balloon above the waifu."""
    clean = sanitize_for_pil(text).strip()
    if not clean:
        return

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

    # Soft drop shadow + crisp pale-yellow #ffffe1 XP speech balloon
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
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

    blended = Image.alpha_composite(img.convert("RGBA"), overlay).convert(img.mode)
    img.paste(blended)


def draw_desktop_waifu(
    img: Image.Image,
    *,
    pose: str = "idle",
    anchor_x: int,
    bottom_y: int,
    target_h: int = 212,
    bob_y: int = 0,
    lean_x: int = 0,
    facing: str = "left",
    tilt_deg: float = 0.0,
    speech: str | None = None,
    font_speech: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> bool:
    """Composite the animated Windows XP anime desktop waifu + optional speech balloon.

    Supports horizontal movement across the desktop, left/right facing, subtle stride
    tilt, and a grounded drop shadow that responds to vertical hop height.
    Returns True if the sprite was rendered cleanly, False if assets were missing.
    """
    key = pose if pose in _POSE_ANCHOR_X else "idle"
    face = "right" if facing == "right" else "left"
    sprite = _load_pose_sprite(key, target_h, facing=face)
    if sprite is None:
        return False

    shadow = _make_drop_shadow(key, target_h, facing=face)
    if abs(tilt_deg) >= 0.25:
        clamped_tilt = max(-8.0, min(8.0, float(tilt_deg)))
        sprite = sprite.rotate(clamped_tilt, resample=Image.BICUBIC, expand=True)
        if shadow is not None:
            shadow = shadow.rotate(clamped_tilt, resample=Image.BICUBIC, expand=True)

    sw, sh = sprite.size
    base_frac = _POSE_ANCHOR_X.get(key, 0.50)
    anchor_frac = (1.0 - base_frac) if face == "right" else base_frac
    dx = int(round(anchor_x - sw * anchor_frac + lean_x))
    dy = int(round(bottom_y - sh + bob_y))

    # Clamp horizontally so she can walk anywhere on screen without clipping off either CRT edge
    max_x = max(2, img.width - sw - 2)
    dx = max(2, min(dx, max_x))

    # Grounded contact shadow: stays closer to bottom_y when she hops up
    if shadow is not None:
        sh_dy = int(round(bottom_y - sh + max(-1, bob_y // 3)))
        sh_dx = dx + (3 if face == "left" else -3)
        _paste_rgba_clipped(img, shadow, sh_dx, sh_dy + 2)

    _paste_rgba_clipped(img, sprite, dx, dy)

    if speech and font_speech is not None:
        head_cx = int(round(dx + sw * anchor_frac))
        draw_waifu_speech_balloon(
            img,
            anchor_x=head_cx,
            head_top_y=dy,
            text=speech,
            font=font_speech,
        )
    return True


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
