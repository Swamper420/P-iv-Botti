"""Authentic Windows XP Luna desktop, window chrome, taskbar, and 3D widget helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import functools
from typing import Sequence
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.rendering.icons import sanitize_for_pil
from bot.rendering.models import Badge

HELSINKI_TZ = ZoneInfo("Europe/Helsinki")


@dataclass(frozen=True)
class XPPalette:
    """Color stops for a Windows XP Luna visual style."""

    name: str
    # Title bar vertical gradient stops: list of (pos_0_to_1, (r, g, b))
    title_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    title_shadow: tuple[int, int, int]
    title_text: tuple[int, int, int]
    border_outer: tuple[int, int, int]
    border_mid: tuple[int, int, int]
    border_inner: tuple[int, int, int]
    # Taskbar gradient stops
    taskbar_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    taskbar_active_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    systray_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    # Start button green stops
    start_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    # Caption button blue stops
    btn_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    close_stops: tuple[tuple[float, tuple[int, int, int]], ...]
    # Client surfaces
    client_bg: str
    surface_white: str
    panel_soft: str
    border_steel: str
    groove_dark: str
    groove_light: str
    section_title: str
    accent_blue: str
    progress_green: str


LUNA_BLUE = XPPalette(
    name="luna_blue",
    title_stops=(
        (0.00, (0, 48, 156)),
        (0.06, (61, 149, 255)),
        (0.16, (38, 128, 252)),
        (0.42, (0, 88, 230)),
        (0.82, (0, 70, 208)),
        (0.94, (14, 102, 240)),
        (1.00, (0, 45, 165)),
    ),
    title_shadow=(10, 24, 106),
    title_text=(255, 255, 255),
    border_outer=(0, 30, 118),
    border_mid=(0, 84, 227),
    border_inner=(48, 134, 255),
    taskbar_stops=(
        (0.00, (56, 134, 238)),
        (0.10, (44, 107, 222)),
        (0.45, (34, 91, 215)),
        (0.88, (25, 65, 165)),
        (1.00, (20, 52, 142)),
    ),
    taskbar_active_stops=(
        (0.00, (22, 58, 142)),
        (0.18, (28, 76, 178)),
        (0.85, (26, 70, 168)),
        (1.00, (34, 86, 194)),
    ),
    systray_stops=(
        (0.00, (24, 164, 245)),
        (0.14, (18, 144, 232)),
        (0.85, (14, 118, 212)),
        (1.00, (11, 96, 186)),
    ),
    start_stops=(
        (0.00, (124, 208, 96)),
        (0.14, (74, 174, 62)),
        (0.55, (56, 152, 48)),
        (0.90, (40, 126, 34)),
        (1.00, (30, 96, 26)),
    ),
    btn_stops=(
        (0.00, (118, 176, 255)),
        (0.18, (54, 132, 248)),
        (0.75, (16, 86, 216)),
        (1.00, (10, 62, 180)),
    ),
    close_stops=(
        (0.00, (244, 146, 126)),
        (0.18, (226, 78, 52)),
        (0.76, (198, 42, 20)),
        (1.00, (154, 24, 10)),
    ),
    client_bg="#ece9d8",
    surface_white="#ffffff",
    panel_soft="#f7f5ee",
    border_steel="#7f9db9",
    groove_dark="#aca899",
    groove_light="#ffffff",
    section_title="#0046d5",
    accent_blue="#0054e3",
    progress_green="#28b828",
)

LUNA_OLIVE = XPPalette(
    name="olive",
    title_stops=(
        (0.00, (104, 124, 72)),
        (0.08, (182, 200, 144)),
        (0.20, (158, 178, 118)),
        (0.55, (132, 152, 94)),
        (0.90, (116, 136, 80)),
        (1.00, (92, 110, 62)),
    ),
    title_shadow=(58, 74, 34),
    title_text=(255, 255, 255),
    border_outer=(96, 112, 68),
    border_mid=(138, 156, 102),
    border_inner=(180, 198, 146),
    taskbar_stops=(
        (0.00, (176, 192, 138)),
        (0.15, (150, 168, 112)),
        (0.85, (124, 142, 88)),
        (1.00, (102, 118, 70)),
    ),
    taskbar_active_stops=(
        (0.00, (104, 120, 72)),
        (0.25, (118, 136, 84)),
        (1.00, (130, 148, 94)),
    ),
    systray_stops=(
        (0.00, (196, 208, 162)),
        (0.20, (172, 188, 136)),
        (1.00, (148, 166, 112)),
    ),
    start_stops=(
        (0.00, (242, 164, 96)),
        (0.16, (226, 126, 48)),
        (0.75, (200, 98, 28)),
        (1.00, (164, 76, 18)),
    ),
    btn_stops=(
        (0.00, (196, 212, 162)),
        (0.20, (156, 178, 116)),
        (0.80, (124, 146, 88)),
        (1.00, (104, 126, 70)),
    ),
    close_stops=LUNA_BLUE.close_stops,
    client_bg="#ece9d8",
    surface_white="#ffffff",
    panel_soft="#f7f5ee",
    border_steel="#93a070",
    groove_dark="#aca899",
    groove_light="#ffffff",
    section_title="#4c6b22",
    accent_blue="#6f8b3c",
    progress_green="#6ea832",
)

LUNA_SILVER = XPPalette(
    name="silver",
    title_stops=(
        (0.00, (122, 128, 148)),
        (0.08, (238, 240, 248)),
        (0.22, (206, 210, 224)),
        (0.55, (174, 178, 196)),
        (0.90, (152, 156, 176)),
        (1.00, (118, 122, 142)),
    ),
    title_shadow=(236, 238, 246),
    title_text=(28, 32, 46),
    border_outer=(104, 108, 126),
    border_mid=(166, 170, 188),
    border_inner=(226, 228, 238),
    taskbar_stops=(
        (0.00, (232, 234, 242)),
        (0.18, (198, 202, 216)),
        (0.85, (164, 168, 184)),
        (1.00, (132, 136, 152)),
    ),
    taskbar_active_stops=(
        (0.00, (134, 140, 158)),
        (0.25, (152, 158, 176)),
        (1.00, (168, 174, 192)),
    ),
    systray_stops=(
        (0.00, (218, 222, 234)),
        (0.25, (190, 196, 212)),
        (1.00, (166, 172, 190)),
    ),
    start_stops=LUNA_BLUE.start_stops,
    btn_stops=(
        (0.00, (242, 244, 250)),
        (0.22, (210, 214, 226)),
        (0.80, (172, 176, 192)),
        (1.00, (142, 146, 164)),
    ),
    close_stops=LUNA_BLUE.close_stops,
    client_bg="#ece9d8",
    surface_white="#ffffff",
    panel_soft="#f7f5ee",
    border_steel="#8a8fa3",
    groove_dark="#aca899",
    groove_light="#ffffff",
    section_title="#314266",
    accent_blue="#4e6292",
    progress_green="#28b828",
)


def get_xp_palette(style_name: str | None) -> XPPalette:
    key = (style_name or "luna_blue").strip().lower()
    if key in ("olive", "luna_olive", "green"):
        return LUNA_OLIVE
    if key in ("silver", "luna_silver", "metallic"):
        return LUNA_SILVER
    return LUNA_BLUE


def _hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    cleaned = str(hex_color or "").strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return (0, 84, 227)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (0, 84, 227)


def _clamp_rgb(r: float, g: float, b: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
    )


def _tint_rgb(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    if factor >= 0:
        return _clamp_rgb(
            rgb[0] + (255 - rgb[0]) * factor,
            rgb[1] + (255 - rgb[1]) * factor,
            rgb[2] + (255 - rgb[2]) * factor,
        )
    scale = 1.0 + factor
    return _clamp_rgb(rgb[0] * scale, rgb[1] * scale, rgb[2] * scale)


def make_vertical_gradient_image(
    width: int,
    height: int,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
) -> Image.Image:
    """Create a fast NumPy vertical gradient RGB image."""
    w = max(1, int(width))
    h = max(1, int(height))
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    stop_pos = np.array([s[0] for s in stops], dtype=np.float32)
    r = np.interp(ys, stop_pos, [s[1][0] for s in stops])
    g = np.interp(ys, stop_pos, [s[1][1] for s in stops])
    b = np.interp(ys, stop_pos, [s[1][2] for s in stops])
    col = np.stack([r, g, b], axis=1).astype(np.uint8)  # (h, 3)
    arr = np.broadcast_to(col[:, None, :], (h, w, 3)).copy()
    return Image.fromarray(arr, mode="RGB")


def paste_vertical_gradient(
    img: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
    mask: Image.Image | None = None,
) -> None:
    """Paste a vertical gradient strip at (x, y, w, h) with optional alpha mask."""
    if w <= 0 or h <= 0:
        return
    grad = make_vertical_gradient_image(w, h, stops)
    if mask is not None:
        img.paste(grad, (x, y), mask=mask)
    else:
        img.paste(grad, (x, y))


@functools.lru_cache(maxsize=48)
def _top_rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Anti-aliased 2x supersampled mask with rounded top corners and sharp bottom corners."""
    r = max(0, min(radius, width // 2, height))
    if r == 0:
        return Image.new("L", (width, height), 255)
    s = 2
    sw, sh, sr = width * s, height * s, r * s
    mask = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([(sr, 0), (sw - sr - 1, sh - 1)], fill=255)
    d.rectangle([(0, sr), (sw - 1, sh - 1)], fill=255)
    d.pieslice([(0, 0), (sr * 2, sr * 2)], 180, 270, fill=255)
    d.pieslice([(sw - sr * 2 - 1, 0), (sw - 1, sr * 2)], 270, 360, fill=255)
    return mask.resize((width, height), Image.LANCZOS)


@functools.lru_cache(maxsize=48)
def _all_rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Anti-aliased 2x supersampled rounded rectangle mask (all 4 corners)."""
    r = max(0, min(radius, width // 2, height // 2))
    if r == 0:
        return Image.new("L", (width, height), 255)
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


@functools.lru_cache(maxsize=16)
def _start_button_mask(width: int, height: int) -> Image.Image:
    """Classic Windows XP curved-right Start button mask (2x supersampled)."""
    s = 2
    sw, sh = width * s, height * s
    mask = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(mask)
    cap_w = int(sh * 0.72)
    d.rectangle([(0, 0), (sw - cap_w // 2, sh - 1)], fill=255)
    d.ellipse([(sw - cap_w, -4), (sw - 1, sh + 3)], fill=255)
    return mask.resize((width, height), Image.LANCZOS)


def draw_bliss_desktop(width: int, height: int) -> Image.Image:
    """Render an iconic Windows XP Bliss-inspired desktop wallpaper (blue sky, clouds, green hills)."""
    w, h = max(1, width), max(1, height)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Classic Bliss sky gradient: deep cerulean top -> bright sky -> hazy horizon
    sky_r = np.interp(yy, [0.0, 0.36, 0.62, 0.78, 1.0], [28, 68, 126, 174, 198])
    sky_g = np.interp(yy, [0.0, 0.36, 0.62, 0.78, 1.0], [96, 148, 194, 218, 232])
    sky_b = np.interp(yy, [0.0, 0.36, 0.62, 0.78, 1.0], [208, 232, 246, 251, 254])

    r = np.broadcast_to(sky_r, (h, w)).copy()
    g = np.broadcast_to(sky_g, (h, w)).copy()
    b = np.broadcast_to(sky_b, (h, w)).copy()

    # Sculpted fluffy cumulus cloud banks across upper/mid sky
    clouds = (
        (0.14, 0.24, 0.19, 0.075, 0.62),
        (0.22, 0.21, 0.14, 0.065, 0.56),
        (0.42, 0.16, 0.24, 0.085, 0.52),
        (0.52, 0.19, 0.18, 0.070, 0.46),
        (0.76, 0.23, 0.23, 0.080, 0.58),
        (0.86, 0.27, 0.16, 0.065, 0.48),
        (0.62, 0.40, 0.30, 0.065, 0.34),
        (0.12, 0.46, 0.22, 0.065, 0.36),
        (0.32, 0.50, 0.25, 0.055, 0.24),
    )
    for cx, cy, rx, ry, strength in clouds:
        dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        alpha = np.clip(1.0 - dist2, 0.0, 1.0) ** 1.65 * strength
        # Slight warm-white cloud tops & cool-soft undersides
        shade = np.clip((yy - (cy - ry)) / max(0.01, 2.0 * ry), 0.0, 1.0)
        cr = 252.0 - 16.0 * shade
        cg = 254.0 - 12.0 * shade
        cb = 255.0 - 4.0 * shade
        r = r * (1.0 - alpha) + cr * alpha
        g = g * (1.0 - alpha) + cg * alpha
        b = b * (1.0 - alpha) + cb * alpha

    # Distant soft rolling hill (left-to-right gentle rise)
    hill_back_y = 0.63 + 0.035 * np.sin(xx * 4.8 + 0.6) - 0.03 * xx
    back_mask = yy >= hill_back_y
    back_depth = np.clip((yy - hill_back_y) / 0.22, 0.0, 1.0)
    r = np.where(back_mask, 82.0 - 20.0 * back_depth, r)
    g = np.where(back_mask, 152.0 - 30.0 * back_depth, g)
    b = np.where(back_mask, 54.0 - 16.0 * back_depth, b)

    # Iconic sunlit foreground Bliss green grass hill with bright sunlit crest
    hill_front_y = 0.72 - 0.055 * np.sin(xx * 3.9 - 0.4) + 0.035 * (xx - 0.32) ** 2
    front_mask = yy >= hill_front_y
    front_depth = np.clip((yy - hill_front_y) / 0.26, 0.0, 1.0)
    sunlit = np.exp(-((front_depth - 0.08) / 0.14) ** 2) * 26.0
    r = np.where(front_mask, 108.0 + sunlit * 0.9 - 38.0 * front_depth, r)
    g = np.where(front_mask, 188.0 + sunlit * 0.7 - 56.0 * front_depth, g)
    b = np.where(front_mask, 48.0 - 18.0 * front_depth, b)

    arr = np.stack([r, g, b], axis=2)
    np.clip(arr, 0.0, 255.0, out=arr)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _draw_shortcut_arrow(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    """Draw the classic tiny Windows XP white square shortcut arrow badge."""
    draw.rectangle([(x, y), (x + 8, y + 8)], fill="#ffffff", outline="#555555", width=1)
    draw.line([(x + 2, y + 6), (x + 6, y + 2)], fill="#000000", width=1)
    draw.line([(x + 3, y + 2), (x + 6, y + 2)], fill="#000000", width=1)
    draw.line([(x + 6, y + 2), (x + 6, y + 5)], fill="#000000", width=1)


def _draw_desktop_icon_glyph(draw: ImageDraw.ImageDraw, kind: str, cx: int, top_y: int) -> None:
    """Draw crisp 28x28 retro Windows XP desktop icons."""
    x = cx - 14
    y = top_y

    if kind == "computer":
        # Classic beige CRT monitor + blue XP screen + desktop case
        draw.rectangle([(x + 4, y + 2), (x + 23, y + 17)], fill="#dcd6c4", outline="#4a463c", width=1)
        draw.rectangle([(x + 6, y + 4), (x + 21, y + 15)], fill="#2b7be4", outline="#1d4ed8", width=1)
        draw.line([(x + 7, y + 5), (x + 15, y + 5)], fill="#93c5fd", width=1)
        # Stand + horizontal desktop tower
        draw.rectangle([(x + 11, y + 17), (x + 16, y + 19)], fill="#a8a18e")
        draw.rectangle([(x + 2, y + 19), (x + 25, y + 25)], fill="#e6e1d1", outline="#5c574b", width=1)
        draw.rectangle([(x + 19, y + 21), (x + 23, y + 23)], fill="#22c55e")
        draw.line([(x + 5, y + 22), (x + 14, y + 22)], fill="#8a8474", width=1)
        return

    if kind == "documents":
        # Classic golden-yellow Windows XP open folder with white paper inside
        draw.polygon(
            [(x + 2, y + 7), (x + 10, y + 7), (x + 12, y + 10), (x + 24, y + 10), (x + 24, y + 24), (x + 2, y + 24)],
            fill="#d9a12b",
            outline="#7c5210",
        )
        # White papers peeking out
        draw.rectangle([(x + 5, y + 5), (x + 21, y + 16)], fill="#ffffff", outline="#94a3b8", width=1)
        draw.line([(x + 8, y + 8), (x + 18, y + 8)], fill="#94a3b8", width=1)
        draw.line([(x + 8, y + 11), (x + 16, y + 11)], fill="#cbd5e1", width=1)
        # Front golden folder flap
        draw.polygon(
            [(x + 2, y + 12), (x + 25, y + 12), (x + 23, y + 24), (x + 3, y + 24)],
            fill="#f7cf57",
            outline="#9a6912",
        )
        draw.line([(x + 4, y + 13), (x + 23, y + 13)], fill="#fef08a", width=1)
        return

    if kind == "ie":
        # Classic glossy blue Windows XP Internet Explorer 'e' + gold orbital ring
        draw.ellipse([(x + 4, y + 3), (x + 24, y + 23)], fill="#1c86ee", outline="#0d4f9e", width=1)
        draw.ellipse([(x + 8, y + 7), (x + 20, y + 16)], fill="#ffffff")
        draw.rectangle([(x + 7, y + 12), (x + 23, y + 15)], fill="#1c86ee")
        draw.rectangle([(x + 14, y + 15), (x + 24, y + 19)], fill="#7ebbf4")
        draw.arc([(x + 1, y + 6), (x + 27, y + 22)], start=140, end=330, fill="#facc15", width=2)
        draw.arc([(x + 2, y + 7), (x + 26, y + 21)], start=20, end=155, fill="#f59e0b", width=2)
        return

    if kind == "recycle":
        # Classic XP translucent blue-gray mesh Recycle Bin
        draw.polygon(
            [(x + 5, y + 6), (x + 23, y + 6), (x + 20, y + 25), (x + 8, y + 25)],
            fill="#c7d8ea",
            outline="#476382",
        )
        draw.ellipse([(x + 5, y + 4), (x + 23, y + 9)], fill="#e2edf8", outline="#476382", width=1)
        # Crumpled paper peeking out
        draw.polygon([(x + 9, y + 6), (x + 13, y + 3), (x + 17, y + 5), (x + 15, y + 8)], fill="#ffffff", outline="#94a3b8")
        # Vertical bin ribs + tiny green recycle arrow mark
        for rx in (10, 14, 18):
            draw.line([(x + rx, y + 9), (x + rx, y + 23)], fill="#7b96b3", width=1)
        draw.rectangle([(x + 11, y + 14), (x + 17, y + 19)], outline="#16a34a", width=2)
        return

    if kind == "weather":
        # Sunny-cloud XP weather station app icon
        draw.ellipse([(x + 11, y + 3), (x + 25, y + 17)], fill="#facc15", outline="#b45309", width=1)
        draw.ellipse([(x + 3, y + 11), (x + 15, y + 22)], fill="#ffffff", outline="#64748b", width=1)
        draw.ellipse([(x + 9, y + 9), (x + 21, y + 21)], fill="#ffffff", outline="#64748b", width=1)
        draw.rectangle([(x + 6, y + 15), (x + 19, y + 22)], fill="#ffffff")
        draw.line([(x + 5, y + 22), (x + 20, y + 22)], fill="#64748b", width=1)
        _draw_shortcut_arrow(draw, x + 2, y + 17)
        return

    if kind == "mine":
        # Minecraft grass/dirt cube XP desktop shortcut
        draw.rectangle([(x + 4, y + 4), (x + 24, y + 24)], fill="#8b5a2b", outline="#2e1d0d", width=1)
        draw.rectangle([(x + 5, y + 5), (x + 23, y + 11)], fill="#4caf50")
        draw.rectangle([(x + 8, y + 11), (x + 12, y + 15)], fill="#4caf50")
        draw.rectangle([(x + 16, y + 11), (x + 19, y + 14)], fill="#4caf50")
        draw.line([(x + 5, y + 5), (x + 23, y + 5)], fill="#86efac", width=1)
        _draw_shortcut_arrow(draw, x + 2, y + 17)
        return

    if kind == "mumble":
        # Mumble blue/silver voice speaker & headset icon
        draw.ellipse([(x + 4, y + 4), (x + 24, y + 24)], fill="#1d4ed8", outline="#0f172a", width=1)
        draw.polygon(
            [(x + 7, y + 11), (x + 11, y + 11), (x + 16, y + 7), (x + 16, y + 20), (x + 11, y + 16), (x + 7, y + 16)],
            fill="#f8fafc",
            outline="#0f172a",
        )
        draw.arc([(x + 15, y + 9), (x + 21, y + 18)], start=290, end=70, fill="#fde047", width=2)
        _draw_shortcut_arrow(draw, x + 2, y + 17)
        return

    if kind == "tv":
        # Retro CRT Telkkari icon with rabbit-ear antennas
        draw.line([(x + 11, y + 8), (x + 7, y + 2)], fill="#e2e8f0", width=2)
        draw.line([(x + 17, y + 8), (x + 21, y + 2)], fill="#e2e8f0", width=2)
        draw.rectangle([(x + 3, y + 8), (x + 25, y + 24)], fill="#334155", outline="#0f172a", width=1)
        draw.rectangle([(x + 5, y + 10), (x + 19, y + 21)], fill="#38bdf8", outline="#0284c7", width=1)
        draw.rectangle([(x + 21, y + 11), (x + 23, y + 13)], fill="#facc15")
        draw.rectangle([(x + 21, y + 15), (x + 23, y + 17)], fill="#94a3b8")
        _draw_shortcut_arrow(draw, x + 2, y + 17)
        return

    # "bot" / "app": P-iv-Botti XP desktop shortcut icon
    draw.rectangle([(x + 3, y + 3), (x + 24, y + 22)], fill="#0f172a", outline="#38bdf8", width=1)
    draw.rectangle([(x + 4, y + 4), (x + 23, y + 8)], fill="#0054e3")
    draw.rectangle([(x + 7, y + 12), (x + 10, y + 15)], fill="#4ade80")
    draw.rectangle([(x + 16, y + 12), (x + 19, y + 15)], fill="#4ade80")
    draw.line([(x + 8, y + 18), (x + 18, y + 18)], fill="#38bdf8", width=1)
    _draw_shortcut_arrow(draw, x + 2, y + 17)


def draw_xp_desktop_icons(
    draw: ImageDraw.ImageDraw,
    screen_h: int,
    taskbar_h: int,
    font_label: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    col_cx: int = 36,
    selected_id: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Draw a column of Windows XP system & command-app icons along the left side of Bliss.

    Returns a mapping ``icon_id -> (x0, y0, x1, y1)`` for clickable targeting.
    """
    icons = (
        ("computer", ("Oma", "tietokone")),
        ("recycle", ("Roskakori",)),
        ("weather", ("Sääasema",)),
        ("mine", ("Minecraft",)),
        ("mumble", ("Mumble",)),
        ("tv", ("Telkkari",)),
        ("app", ("P-iv-Botti",)),
    )
    avail_h = screen_h - taskbar_h - 10
    slot_h = 64 if avail_h >= 460 else 58
    y = 12
    rects: dict[str, tuple[int, int, int, int]] = {}
    for kind, label_lines in icons:
        if y + 50 > avail_h:
            break
        is_sel = selected_id == kind
        if is_sel:
            draw.rectangle(
                [(col_cx - 17, y - 2), (col_cx + 17, y + 29)],
                fill="#316ac5",
                outline="#7aa7e8",
                width=1,
            )
        _draw_desktop_icon_glyph(draw, kind, col_cx, y)
        ly = y + 31
        max_w = 28
        for line in label_lines:
            tb = draw.textbbox((0, 0), line, font=font_label)
            tw = tb[2] - tb[0]
            max_w = max(max_w, tw + 8)
            tx = col_cx - tw // 2 - tb[0]
            ty = ly - tb[1]
            if is_sel:
                draw.rectangle(
                    [(col_cx - tw // 2 - 3, ly - 1), (col_cx + tw // 2 + 3, ly + 11)],
                    fill="#316ac5",
                    outline="#b5c9eb",
                    width=1,
                )
            else:
                draw.text((tx + 1, ty + 1), line, font=font_label, fill="#0b1f44")
            draw.text((tx, ty), line, font=font_label, fill="#ffffff")
            ly += 12
        rects[kind] = (col_cx - max_w // 2, y, col_cx + max_w // 2, ly)
        y += slot_h
    return rects


def _draw_windows_flag(draw: ImageDraw.ImageDraw, x: int, y: int, size: int = 14) -> None:
    """Draw a crisp miniature 4-color wavy Windows XP flag icon."""
    half = max(3, (size - 2) // 2)
    gap = 2
    # Slight wave tilt via 4-point quads
    # Top-left: Red
    draw.polygon(
        [(x, y + 1), (x + half, y), (x + half - 1, y + half), (x - 1, y + half + 1)],
        fill="#f25022",
    )
    # Top-right: Green
    draw.polygon(
        [
            (x + half + gap, y + 1),
            (x + half * 2 + gap, y + 2),
            (x + half * 2 + gap - 1, y + half + 2),
            (x + half + gap - 1, y + half + 1),
        ],
        fill="#7fba00",
    )
    # Bottom-left: Blue
    draw.polygon(
        [
            (x - 1, y + half + gap + 1),
            (x + half - 1, y + half + gap),
            (x + half - 2, y + half * 2 + gap),
            (x - 2, y + half * 2 + gap + 1),
        ],
        fill="#00a4ef",
    )
    # Bottom-right: Yellow
    draw.polygon(
        [
            (x + half + gap - 1, y + half + gap + 1),
            (x + half * 2 + gap - 1, y + half + gap + 2),
            (x + half * 2 + gap - 2, y + half * 2 + gap + 2),
            (x + half + gap - 2, y + half * 2 + gap + 1),
        ],
        fill="#ffb900",
    )


def draw_xp_program_icon(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    kind: str = "app",
    size: int = 16,
) -> None:
    """Draw a crisp 16x16 classic Windows XP program icon for title bar & taskbar."""
    s = size
    k = (kind or "app").lower()

    if k == "error":
        draw.ellipse([(x + 1, y + 1), (x + s - 2, y + s - 2)], fill="#dc2626", outline="#ffffff", width=1)
        draw.line([(x + 5, y + 5), (x + s - 6, y + s - 6)], fill="#ffffff", width=2)
        draw.line([(x + s - 6, y + 5), (x + 5, y + s - 6)], fill="#ffffff", width=2)
        return

    if k == "weather":
        # Mini sunny-cloud XP icon
        draw.ellipse([(x + 6, y + 1), (x + 14, y + 9)], fill="#facc15", outline="#b45309", width=1)
        draw.rectangle([(x + 2, y + 8), (x + 12, y + 13)], fill="#ffffff", outline="#64748b", width=1)
        draw.rectangle([(x + 4, y + 6), (x + 10, y + 10)], fill="#ffffff")
        return

    if k == "mine":
        # Mini pixel grass-dirt cube!
        draw.rectangle([(x + 2, y + 2), (x + s - 3, y + s - 3)], fill="#8b5a2b", outline="#2e1d0d", width=1)
        draw.rectangle([(x + 3, y + 3), (x + s - 4, y + 6)], fill="#4caf50")
        draw.rectangle([(x + 5, y + 7), (x + 7, y + 9)], fill="#4caf50")
        draw.rectangle([(x + 10, y + 7), (x + 11, y + 8)], fill="#4caf50")
        return

    if k == "mumble":
        # Mini XP blue speaker / voice icon
        draw.polygon([(x + 2, y + 6), (x + 6, y + 6), (x + 10, y + 2), (x + 10, y + 13), (x + 6, y + 9), (x + 2, y + 9)], fill="#e2e8f0", outline="#1e293b")
        draw.line([(x + 12, y + 5), (x + 13, y + 7), (x + 12, y + 10)], fill="#fef08a", width=1)
        return

    if k == "tv":
        # Mini retro CRT TV icon
        draw.rectangle([(x + 2, y + 4), (x + s - 3, y + s - 3)], fill="#334155", outline="#cbd5e1", width=1)
        draw.rectangle([(x + 4, y + 6), (x + s - 6, y + s - 5)], fill="#38bdf8")
        draw.line([(x + 6, y + 4), (x + 4, y + 1)], fill="#e2e8f0", width=1)
        draw.line([(x + 9, y + 4), (x + 11, y + 1)], fill="#e2e8f0", width=1)
        return

    # Default: classic Windows XP application window icon
    draw.rectangle([(x + 1, y + 2), (x + s - 2, y + s - 2)], fill="#ffffff", outline="#1e3a8a", width=1)
    draw.rectangle([(x + 2, y + 3), (x + s - 3, y + 6)], fill="#2563eb")
    draw.rectangle([(x + s - 5, y + 4), (x + s - 4, y + 5)], fill="#ef4444")
    draw.line([(x + 4, y + 9), (x + s - 5, y + 9)], fill="#94a3b8", width=1)
    draw.line([(x + 4, y + 11), (x + s - 7, y + 11)], fill="#94a3b8", width=1)


def infer_program_icon_kind(title: str, badge_text: str | None = None) -> str:
    """Pick an authentic miniature XP title-bar icon based on card title/badge."""
    t = (title or "").lower()
    b = (badge_text or "").lower()
    if "virhe" in b or "error" in b:
        return "error"
    if any(k in t for k in ("sää", "weather", "helsinki", "tampere", "oulu", "turku", "ruka")):
        if "maraton" not in t:
            return "weather"
    if any(k in t for k in ("minecraft", "bedrock", "allowlist", "crafty")):
        return "mine"
    if "mumble" in t:
        return "mumble"
    if any(k in t for k in ("tv-", "yle", "mtv", "nelonen", "kanava", "telkkari")):
        return "tv"
    return "app"


def draw_xp_taskbar(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: XPPalette,
    window_title: str,
    icon_kind: str,
    font_start: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_tab: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_clock: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    taskbar_h: int = 28,
    net_rx: bool = True,
    net_tx: bool = True,
    windows: Sequence[tuple[str, str, bool]] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Draw the iconic Windows XP Luna Taskbar with Quick Launch and System Tray.

    Returns the clickable rectangle of every drawn window button, in ``windows`` order.
    """
    tab_rects: list[tuple[int, int, int, int]] = []
    sw, sh = img.size
    ty = sh - taskbar_h

    # Main glossy Luna taskbar bar
    paste_vertical_gradient(img, 0, ty, sw, taskbar_h, palette.taskbar_stops)
    draw.line([(0, ty), (sw - 1, ty)], fill="#6ca9ff" if palette.name == "luna_blue" else "#ffffff", width=1)

    # === ICONIC GREEN START BUTTON ===
    start_w = min(92, max(72, int(sw * 0.13)))
    start_mask = _start_button_mask(start_w, taskbar_h)
    paste_vertical_gradient(img, 0, ty, start_w, taskbar_h, palette.start_stops, mask=start_mask)
    draw.line([(0, ty + 1), (start_w - 10, ty + 1)], fill="#a9e892", width=1)

    flag_x = 10
    flag_y = ty + (taskbar_h - 14) // 2
    _draw_windows_flag(draw, flag_x, flag_y, size=13)

    start_txt = "start"
    sb = draw.textbbox((0, 0), start_txt, font=font_start)
    sh_ink = sb[3] - sb[1]
    sx = flag_x + 19
    sy = ty + (taskbar_h - sh_ink) // 2 - sb[1] - 1
    draw.text((sx + 1, sy + 1), start_txt, font=font_start, fill="#164a12")
    draw.text((sx, sy), start_txt, font=font_start, fill="#ffffff")

    # === QUICK LAUNCH MINI ICONS (Show Desktop + IE) ===
    ql_x = start_w + 6
    if sw >= 440:
        # Subtle dotted drag handle
        for dy in range(5, taskbar_h - 5, 3):
            draw.point((ql_x, ty + dy), fill="#13388a")
            draw.point((ql_x + 1, ty + dy + 1), fill="#6ca9ff")
        # Mini "Show Desktop" blotter icon
        sd_x = ql_x + 6
        sd_y = ty + (taskbar_h - 12) // 2
        draw.rectangle([(sd_x, sd_y + 2), (sd_x + 11, sd_y + 11)], fill="#f8fafc", outline="#1e3a8a", width=1)
        draw.rectangle([(sd_x + 1, sd_y + 3), (sd_x + 10, sd_y + 5)], fill="#3b82f6")
        draw.line([(sd_x + 6, sd_y + 1), (sd_x + 11, sd_y + 7)], fill="#f59e0b", width=2)
        # Mini IE 'e' icon
        ie_x = sd_x + 16
        ie_y = ty + (taskbar_h - 12) // 2
        draw.ellipse([(ie_x, ie_y), (ie_x + 11, ie_y + 11)], fill="#38bdf8", outline="#0f3d8a", width=1)
        draw.line([(ie_x + 2, ie_y + 6), (ie_x + 9, ie_y + 6)], fill="#ffffff", width=1)
        draw.arc([(ie_x - 1, ie_y + 2), (ie_x + 12, ie_y + 10)], start=145, end=330, fill="#fde047", width=1)
        # Separator after Quick Launch
        sep_x = ie_x + 16
        for dy in range(5, taskbar_h - 5, 3):
            draw.point((sep_x, ty + dy), fill="#13388a")
            draw.point((sep_x + 1, ty + dy + 1), fill="#6ca9ff")
        tab_x = sep_x + 6
    else:
        tab_x = start_w + 8

    # === SYSTEM TRAY (NOTIFICATION AREA) ON RIGHT ===
    try:
        clock_txt = datetime.now(HELSINKI_TZ).strftime("%H:%M")
    except Exception:
        clock_txt = "13:37"
    cb = draw.textbbox((0, 0), clock_txt, font=font_clock)
    clock_w = cb[2] - cb[0]
    clock_h = cb[3] - cb[1]

    tray_w = max(86, clock_w + 54)
    tray_x = sw - tray_w
    paste_vertical_gradient(img, tray_x, ty, tray_w, taskbar_h, palette.systray_stops)
    draw.line([(tray_x, ty), (tray_x, sh - 1)], fill="#0d4288" if palette.name == "luna_blue" else "#7f8496", width=1)
    draw.line([(tray_x + 1, ty + 1), (tray_x + 1, sh - 1)], fill="#4bc0ff" if palette.name == "luna_blue" else "#e2e6f2", width=1)

    # Classic XP volume speaker icon
    sp_x = tray_x + 7
    sp_y = ty + (taskbar_h - 10) // 2
    draw.polygon(
        [(sp_x, sp_y + 3), (sp_x + 3, sp_y + 3), (sp_x + 6, sp_y), (sp_x + 6, sp_y + 9), (sp_x + 3, sp_y + 6), (sp_x, sp_y + 6)],
        fill="#e2e8f0",
        outline="#1e3a8a",
    )
    draw.line([(sp_x + 8, sp_y + 3), (sp_x + 8, sp_y + 6)], fill="#e0f2fe", width=1)

    # Twin glowing network activity monitors (blink dynamically across GIF frames!)
    nx = sp_x + 13
    ny = ty + (taskbar_h - 11) // 2
    rx_color = "#38e8ff" if net_rx else "#14486b"
    tx_color = "#4ade80" if net_tx else "#14532d"
    draw.rectangle([(nx, ny + 3), (nx + 6, ny + 8)], fill="#1e293b", outline="#e2e8f0", width=1)
    draw.rectangle([(nx + 1, ny + 4), (nx + 5, ny + 7)], fill=rx_color)
    draw.rectangle([(nx + 5, ny), (nx + 11, ny + 5)], fill="#1e293b", outline="#e2e8f0", width=1)
    draw.rectangle([(nx + 6, ny + 1), (nx + 10, ny + 4)], fill=tx_color)

    # System tray clock
    clock_x = sw - clock_w - 9 - cb[0]
    clock_y = ty + (taskbar_h - clock_h) // 2 - cb[1]
    clock_fg = "#1e2436" if palette.name == "silver" else "#ffffff"
    draw.text((clock_x, clock_y), clock_txt, font=font_clock, fill=clock_fg)

    # === WINDOW TASKBAR TABS (SUPPORTING MULTIPLE OPEN PROGRAMS) ===
    if windows is None:
        tab_items: list[tuple[str, str, bool]] = [(window_title, icon_kind, True)]
    else:
        tab_items = list(windows)

    avail_tabs_w = tray_x - tab_x - 10
    if tab_items and avail_tabs_w >= 64:
        gap = 4
        n_tabs = len(tab_items)
        per_tab_w = max(64, min(196, (avail_tabs_w - gap * (n_tabs - 1)) // n_tabs))
        tab_y = ty + 3
        tab_h = taskbar_h - 6
        cur_x = tab_x
        for w_title, w_icon, is_active in tab_items:
            if cur_x + 48 > tray_x - 6:
                break
            tw = min(per_tab_w, tray_x - 6 - cur_x)
            tab_mask = _all_rounded_mask(tw, tab_h, 3)
            stops = palette.taskbar_active_stops if is_active else palette.taskbar_stops
            paste_vertical_gradient(img, cur_x, tab_y, tw, tab_h, stops, mask=tab_mask)
            if is_active:
                draw.line([(cur_x + 2, tab_y), (cur_x + tw - 3, tab_y)], fill="#10327a", width=1)
                draw.line([(cur_x + 2, tab_y + tab_h - 1), (cur_x + tw - 3, tab_y + tab_h - 1)], fill="#4d88f0", width=1)
            else:
                draw.line([(cur_x + 2, tab_y), (cur_x + tw - 3, tab_y)], fill="#8ab8ff", width=1)
                draw.line([(cur_x + 2, tab_y + tab_h - 1), (cur_x + tw - 3, tab_y + tab_h - 1)], fill="#133d96", width=1)

            draw_xp_program_icon(draw, cur_x + 5, tab_y + (tab_h - 14) // 2, kind=w_icon, size=14)

            clean_title = sanitize_for_pil(w_title).strip() or "P-iv-Botti"
            avail_txt_w = max(12, tw - 26)
            shown = clean_title
            while shown and (draw.textbbox((0, 0), shown, font=font_tab)[2] > avail_txt_w):
                shown = shown[:-1]
            if shown != clean_title and len(shown) > 2:
                shown = shown[:-1].rstrip() + "…"
            tb = draw.textbbox((0, 0), shown or " ", font=font_tab)
            th_ink = tb[3] - tb[1]
            if palette.name == "silver":
                tab_fg = "#1e2436"
            elif is_active:
                tab_fg = "#ffffff"
            else:
                tab_fg = "#e6efff"
            draw.text(
                (cur_x + 22 - tb[0], tab_y + (tab_h - th_ink) // 2 - tb[1]),
                shown,
                font=font_tab,
                fill=tab_fg,
            )
            tab_rects.append((cur_x, tab_y, cur_x + tw, tab_y + tab_h))
            cur_x += tw + gap
    return tab_rects


def draw_xp_scrollbar(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: XPPalette,
    x: int,
    y: int,
    height: int,
    scroll_frac: float = 0.0,
    visible_ratio: float = 0.5,
    hovered: bool = False,
    pressed: bool = False,
    bar_w: int = 16,
) -> tuple[int, int, int, int]:
    """Draw an authentic Windows XP Luna vertical scrollbar.

    Returns the thumb bounding box ``(thumb_x, thumb_y, thumb_w, thumb_h)``.
    """
    h = max(48, int(height))
    btn_h = bar_w

    # Classic cream-silver vertical scrollbar track
    draw.rectangle([(x, y), (x + bar_w - 1, y + h - 1)], fill="#f4f2eb")
    draw.line([(x, y), (x, y + h - 1)], fill="#d9d5c8", width=1)
    draw.line([(x + 1, y), (x + 1, y + h - 1)], fill="#ece9df", width=1)

    if palette.name == "olive":
        btn_stops = ((0.0, (226, 232, 206)), (0.55, (198, 210, 168)), (1.0, (176, 190, 144)))
        thumb_stops = (
            ((0.0, (214, 224, 188)), (0.55, (182, 198, 146)), (1.0, (158, 176, 122)))
            if not (hovered or pressed)
            else ((0.0, (200, 214, 168)), (0.55, (162, 184, 122)), (1.0, (140, 162, 102)))
        )
        border_col = "#93a070"
        arrow_col = "#3e5220"
    elif palette.name == "silver":
        btn_stops = ((0.0, (242, 244, 248)), (0.55, (216, 220, 230)), (1.0, (194, 198, 212)))
        thumb_stops = (
            ((0.0, (238, 240, 246)), (0.55, (206, 210, 222)), (1.0, (182, 186, 202)))
            if not (hovered or pressed)
            else ((0.0, (218, 224, 236)), (0.55, (186, 192, 210)), (1.0, (162, 168, 188)))
        )
        border_col = "#8e93a6"
        arrow_col = "#363c50"
    else:
        # Iconic Luna Blue periwinkle-sky scrollbar buttons & thumb
        btn_stops = ((0.0, (226, 236, 253)), (0.55, (194, 214, 250)), (1.0, (170, 198, 246)))
        if pressed:
            thumb_stops = ((0.0, (168, 198, 248)), (0.55, (132, 174, 244)), (1.0, (108, 154, 236)))
        elif hovered:
            thumb_stops = ((0.0, (206, 224, 254)), (0.55, (168, 199, 250)), (1.0, (144, 182, 246)))
        else:
            thumb_stops = ((0.0, (224, 236, 254)), (0.55, (192, 213, 250)), (1.0, (168, 196, 246)))
        border_col = "#87a4cc"
        arrow_col = "#2b4d82"

    # Top Up-Arrow button
    paste_vertical_gradient(img, x + 1, y + 1, bar_w - 2, btn_h - 2, btn_stops)
    draw.rectangle([(x, y), (x + bar_w - 1, y + btn_h - 1)], outline=border_col, width=1)
    draw.line([(x + 1, y + 1), (x + bar_w - 2, y + 1)], fill="#ffffff", width=1)
    cx = x + bar_w // 2
    draw.polygon([(cx, y + 5), (cx - 4, y + 10), (cx + 4, y + 10)], fill=arrow_col)

    # Bottom Down-Arrow button
    by = y + h - btn_h
    paste_vertical_gradient(img, x + 1, by + 1, bar_w - 2, btn_h - 2, btn_stops)
    draw.rectangle([(x, by), (x + bar_w - 1, by + btn_h - 1)], outline=border_col, width=1)
    draw.line([(x + 1, by + 1), (x + bar_w - 2, by + 1)], fill="#ffffff", width=1)
    draw.polygon([(cx, by + btn_h - 6), (cx - 4, by + btn_h - 11), (cx + 4, by + btn_h - 11)], fill=arrow_col)

    # Movable Scrollbar Thumb
    track_top = y + btn_h + 1
    track_bot = by - 1
    track_h = max(20, track_bot - track_top)
    vis = max(0.14, min(1.0, float(visible_ratio)))
    thumb_h = max(28, min(track_h, int(round(track_h * vis))))
    frac = max(0.0, min(1.0, float(scroll_frac)))
    thumb_y = track_top + int(round((track_h - thumb_h) * frac))
    thumb_x = x + 1
    thumb_w = bar_w - 2

    paste_vertical_gradient(img, thumb_x + 1, thumb_y + 1, max(1, thumb_w - 2), max(1, thumb_h - 2), thumb_stops)
    draw.rectangle(
        [(thumb_x, thumb_y), (thumb_x + thumb_w - 1, thumb_y + thumb_h - 1)],
        outline=border_col,
        width=1,
    )
    draw.line([(thumb_x + 1, thumb_y + 1), (thumb_x + thumb_w - 2, thumb_y + 1)], fill="#ffffff", width=1)

    # Iconic 3 horizontal grip ridges in center of XP scrollbar thumb
    mid_y = thumb_y + thumb_h // 2
    for dy in (-3, 0, 3):
        draw.line([(thumb_x + 3, mid_y + dy), (thumb_x + thumb_w - 4, mid_y + dy)], fill="#ffffff", width=1)
        draw.line([(thumb_x + 4, mid_y + dy + 1), (thumb_x + thumb_w - 3, mid_y + dy + 1)], fill="#6c8fc4", width=1)

    return thumb_x, thumb_y, thumb_w, thumb_h


def draw_xp_photo_viewer_toolbar(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    active_index: int,
    total_count: int,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_bold: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    hover_target: str | None = None,
    pressed_target: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Draw a Windows Picture and Fax Viewer navigation bar below a gallery image.

    Returns interactive button rects ``{"prev": ..., "next": ..., "tab_0": ...}``
    relative to the drawing canvas coordinates.
    """
    paste_vertical_gradient(
        img,
        x,
        y,
        w,
        h,
        ((0.0, (248, 247, 242)), (0.55, (236, 233, 218)), (1.0, (223, 219, 202))),
    )
    draw.rectangle([(x, y), (x + w - 1, y + h - 1)], outline="#7f9db9", width=1)
    draw.line([(x + 1, y + 1), (x + w - 2, y + 1)], fill="#ffffff", width=1)

    def _draw_tool_btn(bx: int, by: int, bw: int, bh: int, label: str, key: str, active: bool = False) -> tuple[int, int, int, int]:
        is_pressed = pressed_target == key
        is_hover = hover_target == key
        if is_pressed:
            bg_stops = ((0.0, (196, 210, 234)), (1.0, (218, 228, 244)))
            border = "#316ac5"
        elif active:
            bg_stops = ((0.0, (212, 228, 252)), (1.0, (180, 206, 246)))
            border = "#316ac5"
        elif is_hover:
            bg_stops = ((0.0, (255, 248, 224)), (1.0, (252, 224, 152)))
            border = "#e5a038"
        else:
            bg_stops = ((0.0, (254, 254, 252)), (0.65, (239, 236, 226)), (1.0, (218, 214, 198)))
            border = "#7f9db9"

        paste_vertical_gradient(img, bx + 1, by + 1, max(1, bw - 2), max(1, bh - 2), bg_stops)
        draw.rectangle([(bx, by), (bx + bw - 1, by + bh - 1)], outline=border, width=1)
        if not is_pressed:
            draw.line([(bx + 1, by + 1), (bx + bw - 2, by + 1)], fill="#ffffff", width=1)
        off = 1 if is_pressed else 0

        if label == "<":
            cx, cy = bx + bw // 2 + off, by + bh // 2 + off
            draw.polygon([(cx - 4, cy), (cx + 3, cy - 4), (cx + 3, cy + 4)], fill="#1e40af")
        elif label == ">":
            cx, cy = bx + bw // 2 + off, by + bh // 2 + off
            draw.polygon([(cx + 4, cy), (cx - 3, cy - 4), (cx - 3, cy + 4)], fill="#1e40af")
        else:
            tb = draw.textbbox((0, 0), label, font=font_bold)
            tw, th_ink = tb[2] - tb[0], tb[3] - tb[1]
            fg = "#0a246a" if active else "#2c2b26"
            draw.text(
                (bx + (bw - tw) // 2 - tb[0] + off, by + (bh - th_ink) // 2 - tb[1] + off),
                label,
                font=font_bold,
                fill=fg,
            )
        return bx, by, bw, bh

    rects: dict[str, tuple[int, int, int, int]] = {}
    btn_h = max(18, h - 6)
    btn_y = y + (h - btn_h) // 2
    cx = x + 6

    rects["prev"] = _draw_tool_btn(cx, btn_y, 26, btn_h, "<", "prev")
    cx += 30
    rects["next"] = _draw_tool_btn(cx, btn_y, 26, btn_h, ">", "next")
    cx += 34

    # Etched vertical toolbar separator
    draw.line([(cx - 3, y + 4), (cx - 3, y + h - 5)], fill="#aca899", width=1)
    draw.line([(cx - 2, y + 4), (cx - 2, y + h - 5)], fill="#ffffff", width=1)
    cx += 4

    for idx in range(total_count):
        key = f"tab_{idx}"
        rects[key] = _draw_tool_btn(cx, btn_y, 22, btn_h, str(idx + 1), key, active=(idx == active_index))
        cx += 25

    # Right counter label: "Kuva 1 / 4"
    counter = f"Kuva {active_index + 1} / {total_count}"
    cb = draw.textbbox((0, 0), counter, font=font_small)
    cw, ch_ink = cb[2] - cb[0], cb[3] - cb[1]
    draw.text(
        (x + w - cw - 8 - cb[0], y + (h - ch_ink) // 2 - cb[1]),
        counter,
        font=font_small,
        fill="#3a3832",
    )
    return rects


# Authentic pixel-art Windows XP classic white arrow & pointing hand cursors
_XP_ARROW_PIXELS: tuple[str, ...] = (
    "B............",
    "BB...........",
    "BWB..........",
    "BWWB.........",
    "BWWWB........",
    "BWWWWB.......",
    "BWWWWWB......",
    "BWWWWWWB.....",
    "BWWWWWWWB....",
    "BWWWWWWWWB...",
    "BWWWWWWWWWB..",
    "BWWWWWWBBBBB.",
    "BWWWBWWB.....",
    "BWWB.BWWB....",
    "BWB..BWWB....",
    "BB....BWWB...",
    "......BWWB...",
    ".......BB....",
)

_XP_HAND_PIXELS: tuple[str, ...] = (
    ".....BB........",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWBBB.....",
    "....BWWBWWBB...",
    "....BWWBWWBWWB.",
    ".BB.BWWBWWBWWBB",
    "BWWBBWWWWWWBWWB",
    "BWWWBWWWWWWWWWB",
    ".BWWWWWWWWWWWWB",
    "..BWWWWWWWWWWWB",
    "..BWWWWWWWWWWB.",
    "...BWWWWWWWWWB.",
    "...BWWWWWWWWB..",
    "....BWWWWWWB...",
    "....BBBBBBBB...",
)


@functools.lru_cache(maxsize=4)
def _build_cursor_sprite(kind: str) -> tuple[Image.Image, tuple[int, int]]:
    """Build crisp RGBA Windows XP cursor sprite with authentic subtle drop shadow.

    Returns ``(sprite_rgba, (hotspot_x, hotspot_y))``.
    """
    grid = _XP_HAND_PIXELS if kind == "hand" else _XP_ARROW_PIXELS
    hotspot = (5, 0) if kind == "hand" else (0, 0)
    gh = len(grid)
    gw = len(grid[0])
    pad_x, pad_y = 3, 3
    sprite = Image.new("RGBA", (gw + pad_x, gh + pad_y), (0, 0, 0, 0))
    px = sprite.load()
    assert px is not None

    # Soft classic XP drop shadow shifted (+2, +2)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch != ".":
                px[c + 2, r + 2] = (0, 0, 0, 72)

    # Crisp black outline & pure white fill on top
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "B":
                px[c, r] = (0, 0, 0, 255)
            elif ch == "W":
                px[c, r] = (255, 255, 255, 255)

    return sprite, hotspot


def draw_xp_cursor(img: Image.Image, x: int, y: int, kind: str = "arrow") -> None:
    """Composite an authentic Windows XP mouse cursor with drop shadow onto RGB/RGBA image."""
    sprite, (hx, hy) = _build_cursor_sprite(kind)
    dx = int(x) - hx
    dy = int(y) - hy
    w, h = img.size
    sw, sh = sprite.size
    if dx >= w or dy >= h or dx + sw <= 0 or dy + sh <= 0:
        return

    # Crop sprite if partially outside screen bounds
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    sx1 = min(sw, w - dx)
    sy1 = min(sh, h - dy)
    if sx1 <= sx0 or sy1 <= sy0:
        return

    sub_sprite = sprite.crop((sx0, sy0, sx1, sy1))
    px0, py0 = max(0, dx), max(0, dy)
    region = img.crop((px0, py0, px0 + (sx1 - sx0), py0 + (sy1 - sy0))).convert("RGBA")
    blended = Image.alpha_composite(region, sub_sprite).convert(img.mode)
    img.paste(blended, (px0, py0))


def _inactive_stops(
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
    blend_rgb: tuple[int, int, int] = (146, 168, 214),
    weight: float = 0.52,
) -> tuple[tuple[float, tuple[int, int, int]], ...]:
    """Desaturate/lighten Luna titlebar or caption button stops for an inactive window."""
    out: list[tuple[float, tuple[int, int, int]]] = []
    w = max(0.0, min(1.0, weight))
    for pos, (r, g, b) in stops:
        nr = int(round(r * (1.0 - w) + blend_rgb[0] * w))
        ng = int(round(g * (1.0 - w) + blend_rgb[1] * w))
        nb = int(round(b * (1.0 - w) + blend_rgb[2] * w))
        out.append((pos, (nr, ng, nb)))
    return tuple(out)


def _tint_stops(
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
    factor: float,
) -> tuple[tuple[float, tuple[int, int, int]], ...]:
    return tuple((pos, _tint_rgb(rgb, factor)) for pos, rgb in stops)


def get_xp_window_close_rect(
    win_x: int,
    win_y: int,
    win_w: int,
    titlebar_h: int = 30,
    border_w: int = 3,
) -> tuple[int, int, int, int]:
    """Return exact (x0, y0, x1, y1) screen rect of the window's Close [X] caption button."""
    btn_size = 20
    btn_y = win_y + (titlebar_h - btn_size) // 2 + 1
    close_x = win_x + win_w - border_w - 4 - btn_size
    return close_x, btn_y, close_x + btn_size, btn_y + btn_size


def draw_xp_window_zoom_outline(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    *,
    titlebar_h: int = 24,
) -> None:
    """Draw a classic Windows XP wireframe outline during window open/close zoom animation."""
    x0, y0, x1, y1 = rect
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return
    draw.rectangle([(x0, y0), (x1, y1)], outline="#0b2f7a", width=2)
    draw.rectangle([(x0 + 1, y0 + 1), (x1 - 1, y1 - 1)], outline="#dce8ff", width=1)
    bar_bot = min(y1 - 2, y0 + titlebar_h)
    if bar_bot > y0 + 4:
        draw.rectangle([(x0 + 2, y0 + 2), (x1 - 2, bar_bot)], fill="#2b74e8")


def _draw_caption_button(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
    glyph: str,
    is_silver: bool = False,
    hovered: bool = False,
    pressed: bool = False,
    active: bool = True,
) -> None:
    """Draw a glossy Windows XP Luna Minimize / Maximize / Close caption button."""
    eff_stops = stops
    if not active:
        eff_stops = _inactive_stops(eff_stops, weight=0.45)
    elif pressed:
        eff_stops = _tint_stops(eff_stops, 0.78)
    elif hovered:
        eff_stops = _tint_stops(eff_stops, 1.18)

    mask = _all_rounded_mask(size, size, 3)
    ring_col = (212, 224, 244) if not active else (255, 255, 255)
    ring_img = Image.new("RGB", (size, size), ring_col)
    img.paste(ring_img, (x, y), mask=mask)

    inner = max(4, size - 2)
    inner_mask = _all_rounded_mask(inner, inner, 2)
    paste_vertical_gradient(img, x + 1, y + 1, inner, inner, eff_stops, mask=inner_mask)

    if not pressed and active:
        draw.line([(x + 3, y + 2), (x + size - 4, y + 2)], fill="#ffffff", width=1)

    fg = "#242838" if (is_silver and glyph != "close") else ("#e2ebff" if not active else "#ffffff")
    off = 1 if pressed else 0
    if glyph == "min":
        draw.rectangle([(x + 5 + off, y + size - 7 + off), (x + size - 6 + off, y + size - 5 + off)], fill=fg)
    elif glyph == "max":
        draw.rectangle([(x + 5 + off, y + 5 + off), (x + size - 6 + off, y + size - 6 + off)], outline=fg, width=1)
        draw.rectangle([(x + 5 + off, y + 5 + off), (x + size - 6 + off, y + 7 + off)], fill=fg)
    elif glyph == "close":
        p1 = (x + 6 + off, y + 6 + off)
        p2 = (x + size - 7 + off, y + size - 7 + off)
        p3 = (x + size - 7 + off, y + 6 + off)
        p4 = (x + 6 + off, y + size - 7 + off)
        draw.line([p1, p2], fill=fg, width=2)
        draw.line([p3, p4], fill=fg, width=2)


def draw_xp_window_frame(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: XPPalette,
    win_x: int,
    win_y: int,
    win_w: int,
    win_h: int,
    title: str,
    icon_kind: str,
    font_title: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_menu: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    titlebar_h: int = 30,
    menubar_h: int = 20,
    border_w: int = 3,
    show_menubar: bool = True,
    active: bool = True,
    close_hovered: bool = False,
    close_pressed: bool = False,
) -> tuple[int, int, int, int]:
    """Draw the Windows XP Luna outer frame, title bar, caption buttons, and menu bar.

    Supports ``active=False`` for unfocused background windows and ``close_hovered`` /
    ``close_pressed`` for realistic Close [X] button interaction.
    Returns the inner client body rect (client_x, client_y, client_w, client_h).
    """
    # 1. Soft dark drop shadow behind XP window on Bliss desktop
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sh_alpha1 = 92 if active else 62
    sh_alpha2 = 65 if active else 42
    sd.rectangle(
        [(win_x + 4, win_y + 5), (win_x + win_w + 4, win_y + win_h + 4)],
        fill=(0, 0, 0, sh_alpha1),
    )
    sd.rectangle(
        [(win_x + 2, win_y + 3), (win_x + win_w + 2, win_y + win_h + 2)],
        fill=(0, 0, 0, sh_alpha2),
    )
    blended = Image.alpha_composite(img.convert("RGBA"), shadow_layer).convert("RGB")
    img.paste(blended)

    # 2. Outer Luna window shell (muted for inactive background windows)
    b_outer = palette.border_outer if active else (112, 130, 168)
    b_mid = palette.border_mid if active else (138, 158, 200)
    b_inner = palette.border_inner if active else (178, 196, 230)

    win_mask = _top_rounded_mask(win_w, win_h, 8)
    outer_fill = Image.new("RGB", (win_w, win_h), b_outer)
    img.paste(outer_fill, (win_x, win_y), mask=win_mask)

    inner_shell_mask = _top_rounded_mask(win_w - 2, win_h - 2, 7)
    mid_fill = Image.new("RGB", (win_w - 2, win_h - 2), b_mid)
    img.paste(mid_fill, (win_x + 1, win_y + 1), mask=inner_shell_mask)

    draw.line(
        [(win_x + 2, win_y + titlebar_h), (win_x + 2, win_y + win_h - 3)],
        fill=b_inner,
        width=1,
    )
    draw.line(
        [(win_x + win_w - 3, win_y + titlebar_h), (win_x + win_w - 3, win_y + win_h - 3)],
        fill=b_inner,
        width=1,
    )

    # 3. Glossy Luna Title Bar (vibrant when active, desaturated pale blue when inactive)
    tb_mask = _top_rounded_mask(win_w - 2, titlebar_h, 7)
    title_stops = palette.title_stops if active else _inactive_stops(palette.title_stops, weight=0.58)
    paste_vertical_gradient(
        img, win_x + 1, win_y + 1, win_w - 2, titlebar_h, title_stops, mask=tb_mask
    )

    # Caption buttons on right: Minimize, Maximize, Close
    btn_size = 20
    btn_gap = 2
    btn_y = win_y + (titlebar_h - btn_size) // 2 + 1
    close_x = win_x + win_w - border_w - 4 - btn_size
    max_x = close_x - btn_gap - btn_size
    min_x = max_x - btn_gap - btn_size

    is_silver = palette.name == "silver"
    _draw_caption_button(img, draw, min_x, btn_y, btn_size, palette.btn_stops, "min", is_silver=is_silver, active=active)
    _draw_caption_button(img, draw, max_x, btn_y, btn_size, palette.btn_stops, "max", is_silver=is_silver, active=active)
    _draw_caption_button(
        img,
        draw,
        close_x,
        btn_y,
        btn_size,
        palette.close_stops,
        "close",
        is_silver=is_silver,
        hovered=close_hovered,
        pressed=close_pressed,
        active=active,
    )

    # Title bar program icon on left
    icon_x = win_x + 8
    icon_y = win_y + (titlebar_h - 16) // 2 + 1
    draw_xp_program_icon(draw, icon_x, icon_y, kind=icon_kind, size=16)

    # Title text (white bold with authentic XP drop shadow)
    clean_title = sanitize_for_pil(title).strip() or "P-iv-Botti"
    title_x = icon_x + 21
    max_title_w = max(40, min_x - title_x - 10)
    shown_title = clean_title
    while shown_title and (draw.textbbox((0, 0), shown_title, font=font_title)[2] > max_title_w):
        shown_title = shown_title[:-1]
    if shown_title != clean_title and len(shown_title) > 2:
        shown_title = shown_title[:-1].rstrip() + "…"

    tb = draw.textbbox((0, 0), shown_title or " ", font=font_title)
    ink_h = tb[3] - tb[1]
    tx = title_x - tb[0]
    ty = win_y + 1 + (titlebar_h - ink_h) // 2 - tb[1]
    if active:
        draw.text((tx + 1, ty + 1), shown_title, font=font_title, fill=palette.title_shadow)
        draw.text((tx, ty), shown_title, font=font_title, fill=palette.title_text)
    else:
        inactive_fg = (76, 84, 104) if is_silver else (222, 232, 250)
        draw.text((tx, ty), shown_title, font=font_title, fill=inactive_fg)

    # 4. Classic XP beige client interior
    client_x = win_x + border_w
    client_y = win_y + titlebar_h + 1
    client_w = win_w - 2 * border_w
    client_h = max(20, win_h - titlebar_h - 1 - border_w)

    draw.rectangle(
        [(client_x, client_y), (client_x + client_w - 1, client_y + client_h - 1)],
        fill=palette.client_bg,
    )

    # 5. Classic XP Menu Bar (Tiedosto / Näytä / Työkalut / Ohje)
    body_y = client_y
    if show_menubar and client_h > menubar_h + 24:
        menu_items = ("Tiedosto", "Näytä", "Työkalut", "Ohje")
        mx = client_x + 8
        for item in menu_items:
            mb = draw.textbbox((0, 0), item, font=font_menu)
            mh_ink = mb[3] - mb[1]
            my = client_y + (menubar_h - 2 - mh_ink) // 2 - mb[1]
            draw.text((mx - mb[0], my), item, font=font_menu, fill="#1a1a1a")
            # Classic mnemonic underline on first letter
            first_w = draw.textbbox((0, 0), item[0], font=font_menu)[2]
            draw.line(
                [(mx, client_y + menubar_h - 5), (mx + max(4, first_w - 1), client_y + menubar_h - 5)],
                fill="#1a1a1a",
                width=1,
            )
            mx += (mb[2] - mb[0]) + 14

        # Classic 3D etched groove below menu bar
        draw_xp_groove(draw, client_x, client_y + menubar_h - 2, client_x + client_w - 1)
        body_y = client_y + menubar_h

    return client_x, body_y, client_w, (client_y + client_h) - body_y


def draw_xp_status_bar(
    draw: ImageDraw.ImageDraw,
    palette: XPPalette,
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Draw a classic Windows XP recessed status bar with 3x3 diagonal resize grip."""
    draw.rectangle([(x, y), (x + w - 1, y + h - 1)], fill=palette.client_bg)
    # Top groove border
    draw_xp_groove(draw, x, y, x + w - 1)

    # Sunken main pane
    pane_x1 = x + 3
    pane_y1 = y + 3
    pane_x2 = x + w - 22
    pane_y2 = y + h - 3
    if pane_x2 > pane_x1 + 20:
        draw.line([(pane_x1, pane_y1), (pane_x2, pane_y1)], fill=palette.groove_dark, width=1)
        draw.line([(pane_x1, pane_y1), (pane_x1, pane_y2)], fill=palette.groove_dark, width=1)
        draw.line([(pane_x1, pane_y2), (pane_x2, pane_y2)], fill=palette.groove_light, width=1)
        draw.line([(pane_x2, pane_y1), (pane_x2, pane_y2)], fill=palette.groove_light, width=1)

        clean = sanitize_for_pil(text).replace("\n", " • ").strip()
        avail = max(20, (pane_x2 - pane_x1) - 12)
        shown = clean
        while shown and draw.textbbox((0, 0), shown, font=font)[2] > avail:
            shown = shown[:-1]
        if shown != clean and len(shown) > 2:
            shown = shown[:-1].rstrip() + "…"
        if shown:
            tb = draw.textbbox((0, 0), shown, font=font)
            ink_h = tb[3] - tb[1]
            draw.text(
                (pane_x1 + 6 - tb[0], pane_y1 + (pane_y2 - pane_y1 - ink_h) // 2 - tb[1]),
                shown,
                font=font,
                fill="#403e38",
            )

    # Iconic 3x3 diagonal dotted resize grip in bottom-right corner
    gx = x + w - 5
    gy = y + h - 5
    for row in range(3):
        for col in range(row + 1):
            dx = gx - col * 4
            dy = gy - (2 - row) * 4
            draw.rectangle([(dx - 1, dy - 1), (dx, dy)], fill="#8f8b7d")
            draw.rectangle([(dx, dy), (dx + 1, dy + 1)], fill="#ffffff")


def draw_xp_groove(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int) -> None:
    """Draw a classic 2px Win32 3D etched horizontal divider."""
    draw.line([(x1, y), (x2, y)], fill="#aca899", width=1)
    draw.line([(x1, y + 1), (x2, y + 1)], fill="#ffffff", width=1)


def draw_xp_sunken_panel(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    fill: str = "#ffffff",
    border: str = "#7f9db9",
) -> None:
    """Draw a crisp Windows XP Luna sunken control frame."""
    draw.rectangle([(x, y), (x + w, y + h)], fill=fill, outline=border, width=1)
    # Subtle top-left inner shadow
    if w > 3 and h > 3:
        draw.line([(x + 1, y + 1), (x + w - 1, y + 1)], fill="#e3e8ee", width=1)


def draw_xp_column_header(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
) -> None:
    """Draw the classic Windows XP Explorer ListView cream-beige column header strip."""
    stops = (
        (0.0, (254, 254, 252)),
        (0.50, (240, 237, 226)),
        (0.88, (226, 222, 206)),
        (1.0, (206, 200, 182)),
    )
    paste_vertical_gradient(img, x, y, w, h, stops)
    draw.line([(x, y + h - 1), (x + w - 1, y + h - 1)], fill="#d6cfb9", width=1)
    draw.line([(x, y + h), (x + w - 1, y + h)], fill="#b2ab96", width=1)


def draw_xp_segmented_bar(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    fraction: float,
    bar_color: str = "#28b828",
) -> None:
    """Draw the iconic Windows XP Luna glossy segmented progress bar!"""
    frac = max(0.0, min(1.0, fraction))
    # Sunken white track with classic XP 3D border
    draw.rectangle([(x, y), (x + w, y + h)], fill="#ffffff", outline="#686868", width=1)
    draw.line([(x + 1, y + 1), (x + w - 1, y + 1)], fill="#bebebe", width=1)
    draw.line([(x + 1, y + 1), (x + 1, y + h - 1)], fill="#bebebe", width=1)
    draw.line([(x + 1, y + h), (x + w, y + h)], fill="#ffffff", width=1)

    inner_x = x + 3
    inner_y = y + 3
    inner_w = max(0, w - 6)
    inner_h = max(4, h - 5)

    fill_px = int(round(inner_w * frac))
    if fill_px <= 0:
        return

    base_rgb = _hex_to_rgb_tuple(bar_color)
    # Build authentic glossy XP segment gradient (bright top sheen, vibrant body, deep bottom)
    seg_stops = (
        (0.00, _tint_rgb(base_rgb, 0.52)),
        (0.28, _tint_rgb(base_rgb, 0.14)),
        (0.65, base_rgb),
        (1.00, _tint_rgb(base_rgb, -0.22)),
    )

    seg_w = 8
    seg_gap = 2
    cursor = inner_x
    end_x = inner_x + fill_px
    while cursor < end_x:
        chunk_w = min(seg_w, end_x - cursor)
        if chunk_w >= 4 or (cursor == inner_x and chunk_w >= 2):
            paste_vertical_gradient(img, cursor, inner_y, chunk_w, inner_h, seg_stops)
        cursor += seg_w + seg_gap


def draw_xp_dialog_icon(
    draw: ImageDraw.ImageDraw,
    tone: str,
    cx: int,
    cy: int,
    size: int = 20,
) -> None:
    """Draw a classic Windows XP message-box / balloon notification icon (i, !, X, check)."""
    r = max(6, size // 2)
    t = (tone or "info").lower()

    if t == "error":
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill="#dc2626", outline="#7f1d1d", width=1)
        d = max(3, r // 2)
        draw.line([(cx - d, cy - d), (cx + d, cy + d)], fill="#ffffff", width=2)
        draw.line([(cx + d, cy - d), (cx - d, cy + d)], fill="#ffffff", width=2)
        return

    if t == "warning":
        tri = [(cx, cy - r), (cx + r, cy + r - 1), (cx - r, cy + r - 1)]
        draw.polygon(tri, fill="#facc15", outline="#854d0e")
        draw.line([(cx, cy - r + 5), (cx, cy + 2)], fill="#1a1a1a", width=2)
        draw.rectangle([(cx - 1, cy + 4), (cx + 1, cy + 6)], fill="#1a1a1a")
        return

    if t in ("success", "live"):
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill="#16a34a", outline="#14532d", width=1)
        draw.line(
            [(cx - r // 2, cy), (cx - 1, cy + r // 2 - 1), (cx + r // 2, cy - r // 2 + 1)],
            fill="#ffffff",
            width=2,
        )
        return

    # Classic XP Blue Information "i" circle
    draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill="#2563eb", outline="#1e3a8a", width=1)
    draw.rectangle([(cx - 1, cy - r + 4), (cx + 1, cy - r + 6)], fill="#ffffff")
    draw.rectangle([(cx - 1, cy - 1), (cx + 1, cy + r - 4)], fill="#ffffff")


def draw_xp_badge(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    badge: Badge,
    x: int,
    y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    """Draw a crisp Windows XP Luna status pill/badge with subtle gradient and 3D rim."""
    style = badge.get_style()
    text = sanitize_for_pil(badge.text).strip().upper()
    pad_h = 8
    pad_v = 4
    tb = draw.textbbox((0, 0), text or " ", font=font)
    text_w = tb[2] - tb[0] if text else 0
    ref_b = draw.textbbox((0, 0), "ÄG", font=font)
    ref_h = ref_b[3] - ref_b[1]
    bw = text_w + pad_h * 2
    bh = ref_h + pad_v * 2

    bg_rgb = _hex_to_rgb_tuple(style.bg_color)
    stops = (
        (0.0, _tint_rgb(bg_rgb, 0.30)),
        (0.5, bg_rgb),
        (1.0, _tint_rgb(bg_rgb, -0.08)),
    )
    paste_vertical_gradient(img, x + 1, y + 1, max(1, bw - 2), max(1, bh - 2), stops)
    draw.rectangle([(x, y), (x + bw, y + bh)], outline=style.border_color, width=1)
    draw.line([(x + 1, y + 1), (x + bw - 1, y + 1)], fill="#ffffff", width=1)

    if text:
        ink_h = tb[3] - tb[1]
        ty = y + (bh - ink_h) // 2 - tb[1]
        draw.text((x + pad_h - tb[0], ty), text, font=font, fill=style.fg_color)
    return bw, bh
