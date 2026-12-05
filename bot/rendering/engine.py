"""Windows XP Luna on Vintage CRT Monitor rendering engine."""

from __future__ import annotations

from dataclasses import dataclass
import functools
from io import BytesIO
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from bot.rendering.crt_monitor import (
    CRTCompositor,
    CRTGeometry,
    composite_into_crt,
    compute_crt_4_3_geometry,
)
from bot.rendering.desktop_state import (
    DesktopState,
    DesktopWindowState,
    build_window_state_from_card,
    compute_waifu_action_outcome,
    plan_desktop_transition,
    resolve_app_id,
)
from bot.rendering.icons import draw_icon, sanitize_for_pil
from bot.rendering.models import (
    XP_THEME,
    Badge,
    BarListElement,
    CalloutElement,
    Card,
    CardElement,
    CodeBlockElement,
    DividerElement,
    HeroElement,
    ImageElement,
    ImageGridElement,
    KeyValuesElement,
    ProgressBarElement,
    RangeBarElement,
    SectionHeaderElement,
    StatGridElement,
    TableElement,
    TextElement,
    Theme,
    TimelineElement,
)
from bot.rendering.waifu import draw_desktop_waifu
from bot.rendering.waifu_props import (
    draw_food_prop,
    draw_piss_stream,
    draw_poop_pile,
    poop_pile_anchor,
    resolve_food_kind,
)
from bot.rendering.xp_chrome import (
    draw_bliss_desktop,
    draw_xp_badge,
    draw_xp_column_header,
    draw_xp_cursor,
    draw_xp_desktop_icons,
    draw_xp_dialog_icon,
    draw_xp_groove,
    draw_xp_photo_viewer_toolbar,
    draw_xp_scrollbar,
    draw_xp_segmented_bar,
    draw_xp_status_bar,
    draw_xp_sunken_panel,
    draw_xp_taskbar,
    draw_xp_window_frame,
    draw_xp_window_zoom_outline,
    get_xp_palette,
    get_xp_window_close_rect,
    infer_program_icon_kind,
    paste_vertical_gradient,
)

# Clean Tahoma-like Sans & Console Mono search candidates on Linux
DISPLAY_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/gsfonts/NimbusSans-Bold.otf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
)

SANS_REGULAR_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
)

SANS_BOLD_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
)

SANS_BOLD_ITALIC_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
    "/usr/share/fonts/noto/NotoSans-BoldItalic.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
    "/usr/share/fonts/gsfonts/NimbusSans-BoldItalic.otf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
)

MONO_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/TTF/Hack-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
)

MONO_BOLD_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/TTF/Hack-Bold.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
)


LOGGER = logging.getLogger(__name__)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = str(hex_color or "").strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return (0, 84, 227)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (0, 84, 227)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{max(0, min(255, rgb[0])):02x}{max(0, min(255, rgb[1])):02x}{max(0, min(255, rgb[2])):02x}"


def _blend_hex(base_hex: str, overlay_hex: str, alpha: float) -> str:
    a = max(0.0, min(1.0, alpha))
    b = _hex_to_rgb(base_hex)
    o = _hex_to_rgb(overlay_hex)
    r = int(b[0] * (1.0 - a) + o[0] * a)
    g = int(b[1] * (1.0 - a) + o[1] * a)
    bl = int(b[2] * (1.0 - a) + o[2] * a)
    return f"#{r:02x}{g:02x}{bl:02x}"


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _contrast_ratio(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(c1)
    l2 = _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _ensure_readable_on_light(
    fg_hex: str,
    bg_hex: str = "#ece9d8",
    fallback_hex: str = "#111111",
    min_ratio: float = 4.2,
) -> str:
    """Adapt dark-mode text/accent colors so they remain crisp and legible on light XP surfaces."""
    fg = _hex_to_rgb(fg_hex)
    bg = _hex_to_rgb(bg_hex)
    if _contrast_ratio(fg, bg) >= min_ratio:
        return _rgb_to_hex(fg)

    # Near-white / neutral low-saturation light text (e.g. #f4f4f5) -> crisp dark primary text
    sat = max(fg) - min(fg)
    if _relative_luminance(fg) > 0.65 and sat < 32:
        return fallback_hex

    # Darken chromatic accents while preserving their hue until contrast passes
    r, g, b = float(fg[0]), float(fg[1]), float(fg[2])
    for _ in range(18):
        r *= 0.86
        g *= 0.86
        b *= 0.86
        cand = (int(r), int(g), int(b))
        if _contrast_ratio(cand, bg) >= min_ratio:
            return _rgb_to_hex(cand)
    return fallback_hex


def _enrich_accent_for_xp(color_hex: str) -> str:
    """Deepen overly pale neon colors slightly so bars & icons look rich on white/beige XP UI."""
    rgb = _hex_to_rgb(color_hex)
    lum = _relative_luminance(rgb)
    if lum <= 0.42:
        return _rgb_to_hex(rgb)
    # Darken pale yellows / pale sky blues into rich XP-era tones
    scale = 0.72 if lum > 0.62 else 0.84
    return _rgb_to_hex((int(rgb[0] * scale), int(rgb[1] * scale), int(rgb[2] * scale)))


@functools.lru_cache(maxsize=32)
def _find_font_path(candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=128)
def _load_font(font_type: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates_map = {
        "display": DISPLAY_CANDIDATES,
        "bold": SANS_BOLD_CANDIDATES,
        "bold_italic": SANS_BOLD_ITALIC_CANDIDATES,
        "mono": MONO_CANDIDATES,
        "mono_bold": MONO_BOLD_CANDIDATES,
        "regular": SANS_REGULAR_CANDIDATES,
    }
    path = _find_font_path(candidates_map.get(font_type, SANS_REGULAR_CANDIDATES))
    if path:
        try:
            f = ImageFont.truetype(path, size)
            if font_type in ("display", "bold") and "AdwaitaSans-Regular" in path:
                try:
                    f.set_variation_by_name("Black" if font_type == "display" else "Bold")
                except Exception:
                    pass
            return f
        except Exception:
            pass
    return ImageFont.load_default()


def _get_text_bbox(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text or " ", font=font)


def _get_text_width(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> int:
    if not text:
        return 0
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _get_text_height(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> int:
    bbox = _get_text_bbox(draw, text, font)
    return bbox[3] - bbox[1]


def _line_advance(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    extra: int = 5,
) -> int:
    bbox = draw.textbbox((0, 0), "Äg", font=font)
    return max((bbox[3] - bbox[1]) + extra, 13)


def _draw_text_ink(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
) -> tuple[int, int]:
    """Draw text with top-left ink edge anchored exactly at (x, y)."""
    if not text:
        return 0, 0
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text((x - bbox[0], y - bbox[1]), text, fill=fill, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_text_vcenter(
    draw: ImageDraw.ImageDraw,
    x: int,
    box_y: int,
    box_h: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
) -> tuple[int, int]:
    """Draw text vertically centered by ink bounding box inside [box_y, box_y + box_h]."""
    if not text:
        return 0, 0
    bbox = draw.textbbox((0, 0), text, font=font)
    ink_h = bbox[3] - bbox[1]
    y = box_y + (box_h - ink_h) // 2
    draw.text((x - bbox[0], y - bbox[1]), text, fill=fill, font=font)
    return bbox[2] - bbox[0], ink_h


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    clean = sanitize_for_pil(text)
    if max_width <= 8:
        return clean.splitlines() or [""]
    lines: list[str] = []
    for raw_line in clean.splitlines():
        if not raw_line:
            lines.append("")
            continue

        words = raw_line.split(" ")
        current_line = ""

        for word in words:
            candidate = f"{current_line} {word}".strip() if current_line else word
            if _get_text_width(draw, candidate, font) <= max_width:
                current_line = candidate
            else:
                if current_line:
                    lines.append(current_line)
                    current_line = word
                else:
                    chunk = ""
                    for char in word:
                        if _get_text_width(draw, chunk + char, font) <= max_width:
                            chunk += char
                        else:
                            if chunk:
                                lines.append(chunk)
                            chunk = char
                    current_line = chunk

        if current_line:
            lines.append(current_line)

    return lines or [""]


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    overflow: str = "ellipsis",
) -> str:
    """Ensure text fits within max_width using specified overflow strategy ('ellipsis', 'clip', 'none')."""
    clean = sanitize_for_pil(text)
    if max_width <= 0:
        return ""
    if _get_text_width(draw, clean, font) <= max_width:
        return clean

    if overflow == "none":
        return clean

    if overflow == "clip":
        lo, hi = 0, len(clean)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _get_text_width(draw, clean[:mid], font) <= max_width:
                lo = mid
            else:
                hi = mid - 1
        return clean[:lo]

    ellipsis = "…"
    ell_w = _get_text_width(draw, ellipsis, font)
    if ell_w > max_width:
        ellipsis = "."
        ell_w = _get_text_width(draw, ellipsis, font)
        if ell_w > max_width:
            return ""

    avail_w = max_width - ell_w
    lo, hi = 0, len(clean)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _get_text_width(draw, clean[:mid], font) <= avail_w:
            lo = mid
        else:
            hi = mid - 1

    return clean[:lo].rstrip() + ellipsis


def _calculate_col_widths(
    content_width: int,
    cols: int,
    col_widths: Sequence[int | float] | None = None,
) -> list[int]:
    """Calculate pixel column widths from proportional or explicit weights."""
    if cols <= 0:
        return []
    if not col_widths or len(col_widths) != cols:
        base_w = content_width // cols
        remainder = content_width - (base_w * cols)
        widths = [base_w] * cols
        for i in range(remainder):
            widths[i] += 1
        return widths

    total_spec = sum(col_widths)
    if total_spec <= 0:
        return _calculate_col_widths(content_width, cols, None)

    widths = [max(24, int(content_width * (w / total_spec))) for w in col_widths]
    diff = content_width - sum(widths)
    if diff != 0:
        widths[-1] = max(24, widths[-1] + diff)
    return widths


def _measure_badge(
    draw: ImageDraw.ImageDraw,
    badge: Badge,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    text = sanitize_for_pil(badge.text).strip().upper()
    pad_h = 8
    pad_v = 4
    text_w = _get_text_width(draw, text, font)
    ref_h = _get_text_height(draw, "ÄG", font)
    return text_w + pad_h * 2, ref_h + pad_v * 2


def _probe_image_size(image_bytes: bytes) -> tuple[int, int] | None:
    """Return (width, height) of image bytes without fully loading, or None on failure."""
    if not image_bytes:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            return w, h
    except Exception:
        return None


def _compute_image_display_size(
    orig_w: int,
    orig_h: int,
    content_width: int,
    max_height: int | None,
) -> tuple[int, int]:
    """Compute aspect-fit display size for content width with optional max height."""
    if orig_w <= 0 or orig_h <= 0 or content_width <= 0:
        return content_width, 180
    scaled_h = int(round(orig_h * (content_width / orig_w)))
    if max_height is not None and max_height > 0 and scaled_h > max_height:
        disp_h = max_height
        disp_w = max(1, int(round(orig_w * (disp_h / orig_h))))
        disp_w = min(disp_w, content_width)
        return disp_w, disp_h
    return content_width, max(1, scaled_h)


def _compute_grid_cell_display_size(
    orig_w: int,
    orig_h: int,
    cell_width: int,
    max_cell_height: int | None,
) -> tuple[int, int]:
    """Aspect-fit a single grid cell, capping height to keep 2x2 compact."""
    if orig_w <= 0 or orig_h <= 0 or cell_width <= 0:
        return max(1, cell_width), 120
    scaled_h = int(round(orig_h * (cell_width / orig_w)))
    if max_cell_height is not None and max_cell_height > 0 and scaled_h > max_cell_height:
        disp_h = max_cell_height
        disp_w = max(1, int(round(orig_w * (disp_h / orig_h))))
        return min(disp_w, cell_width), disp_h
    return cell_width, max(1, scaled_h)


def _compute_image_grid_layout(
    sizes: list[tuple[int, int] | None],
    content_width: int,
    gap: int,
    max_cell_height: int | None,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Compute 2-column grid layout in content-relative coordinates."""
    n = len(sizes)
    if n == 0 or content_width <= 0:
        return [], 0
    cols = 1 if n == 1 else 2
    rows = (n + cols - 1) // cols
    gap = max(0, gap)
    cell_width = (content_width - gap * (cols - 1)) // cols if cols > 1 else content_width
    cell_width = max(1, cell_width)

    disps: list[tuple[int, int]] = []
    for size in sizes:
        if size is None:
            disps.append((cell_width, 120))
        else:
            disps.append(_compute_grid_cell_display_size(size[0], size[1], cell_width, max_cell_height))

    row_heights: list[int] = []
    for r in range(rows):
        heights = [disps[r * cols + c][1] for c in range(cols) if r * cols + c < n]
        row_heights.append(max(heights) if heights else 0)

    total_h = sum(row_heights) + gap * (rows - 1) if rows else 0

    cells: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * n
    y_cursor = 0
    for r in range(rows):
        row_h = row_heights[r]
        for c in range(cols):
            idx = r * cols + c
            if idx >= n:
                break
            disp_w, disp_h = disps[idx]
            x_cell = c * (cell_width + gap) if cols > 1 else 0
            x_rel = x_cell + (cell_width - disp_w) // 2
            y_rel = y_cursor + (row_h - disp_h) // 2
            cells[idx] = (disp_w, disp_h, x_rel, y_rel)
        y_cursor += row_h + gap

    return cells, total_h


def _tone_xp_colors(tone: str) -> tuple[str, str, str]:
    """Return (bg_hex, border_hex, title_hex) for authentic Windows XP notification callouts."""
    t = (tone or "info").lower()
    if t == "error":
        return "#fff2f2", "#c84040", "#991b1b"
    if t == "warning":
        return "#ffffe1", "#b59624", "#7c5800"
    if t in ("live", "success"):
        return "#eefbf0", "#2c9e47", "#14532d"
    # Classic XP pale-yellow tooltip / information balloon tint
    return "#ffffe1", "#7f9db9", "#003c9e"


@dataclass
class DesktopScene:
    """Precomputed 4:3 Windows XP desktop layout and static base layer for fast rendering."""

    geo: CRTGeometry
    crt_enabled: bool
    screen_w: int
    screen_h: int
    win_x: int
    win_y: int
    win_w: int
    win_h: int
    client_x: int
    body_y: int
    client_w: int
    viewport_w: int
    viewport_h: int
    scrollable: bool
    scrollbar_x: int
    scrollbar_w: int
    full_content_h: int
    max_scroll: int
    visible_ratio: float
    gallery_count: int
    has_code_block: bool
    icon_kind: str
    taskbar_h: int
    show_waifu: bool
    waifu_anchor_x: int
    waifu_height: int
    base_desktop_img: Image.Image
    empty_desktop_img: Image.Image
    app_id: str
    icon_rects: dict[str, tuple[int, int, int, int]]
    background_windows: tuple[DesktopWindowState, ...]
    window_to_close: DesktopWindowState | None
    initial_waifu_x: int
    active_close_rect: tuple[int, int, int, int]
    client_h: int
    initial_windows: tuple[DesktopWindowState, ...]
    closing_tab_rect: tuple[int, int, int, int] | None
    initial_waifu_fatness: float = 0.0
    final_waifu_fatness: float = 0.0
    initial_poop_pile: float = 0.0
    final_poop_pile: float = 0.0
    waifu_action: str | None = None
    waifu_action_arg: str | None = None


class CardRenderer:
    """Renders a Card as a real 4:3 Windows XP Luna desktop inside a CRT monitor."""

    def __init__(
        self,
        card: Card,
        theme: Theme = XP_THEME,
        *,
        desktop_state: DesktopState | None = None,
    ) -> None:
        self.card = card
        self.theme = theme
        self.desktop_state = desktop_state
        self.palette = get_xp_palette(theme.xp_style)

        # Strict 4:3 CRT monitor geometry always!
        self.card_width = max(300, int(theme.card_width))
        self.crt_enabled = bool(getattr(theme, "crt_enabled", True))
        self.geo = compute_crt_4_3_geometry(self.card_width, max_total_h=self.card.max_height)

        if self.crt_enabled:
            self.screen_w = self.geo.screen_w
            self.screen_h = self.geo.screen_h
        else:
            self.screen_w = self.card_width
            self.screen_h = max(200, int(round(self.card_width * 3.0 / 4.0)))
            if self.card.max_height is not None:
                self.screen_h = min(self.screen_h, max(160, self.card.max_height))

        # Scale XP UI typography & chrome crisply for HD 960px+ CRT screens
        is_hd = self.screen_w >= 780
        self.font_hero = _load_font("display", 36 if is_hd else 32)
        self.font_title = _load_font("bold", 15 if is_hd else 14)
        self.font_subtitle = _load_font("bold", 14 if is_hd else 13)
        self.font_menu = _load_font("regular", 12 if is_hd else 11)
        self.font_section = _load_font("bold", 12 if is_hd else 11)
        self.font_body = _load_font("regular", 14 if is_hd else 13)
        self.font_body_bold = _load_font("bold", 14 if is_hd else 13)
        self.font_primary_item = _load_font("bold", 14 if is_hd else 13)
        self.font_stat_value = _load_font("bold", 19 if is_hd else 17)
        self.font_table_header = _load_font("bold", 12 if is_hd else 11)
        self.font_label = _load_font("regular", 13 if is_hd else 12)
        self.font_mono = _load_font("mono", 13 if is_hd else 12)
        self.font_mono_bold = _load_font("mono_bold", 13 if is_hd else 12)
        self.font_small = _load_font("regular", 12 if is_hd else 11)
        self.font_small_bold = _load_font("bold", 12 if is_hd else 11)
        self.font_desktop_icon = _load_font("regular", 11 if is_hd else 10)
        self.font_start = _load_font("bold_italic", 15 if is_hd else 14)
        self.font_taskbar = _load_font("regular", 12 if is_hd else 11)

        self.taskbar_h = 30 if is_hd else 28
        self.win_border = 3
        self.titlebar_h = 30 if is_hd else 28
        self.menubar_h = 21 if is_hd else 19
        self.statusbar_h = 24 if is_hd else 22
        self.scrollbar_w = 17 if is_hd else 16
        self.gallery_stage_max_h = 268 if is_hd else 212

        # Leave authentic left desktop icon column + right anime waifu assistant lane on 4:3 screens
        self.show_desktop_icons = self.screen_w >= 520
        self.waifu_enabled = bool(getattr(theme, "waifu_enabled", True))
        self.show_waifu = self.waifu_enabled and self.screen_w >= 680 and self.screen_h >= 400
        self.desktop_icon_cx = 37 if is_hd else 34
        self.desktop_pad_left = (74 if is_hd else 70) if self.show_desktop_icons else max(6, int(self.screen_w * 0.02))
        if self.show_waifu:
            self.waifu_lane_w = 144 if is_hd else 124
            self.desktop_pad_right = self.waifu_lane_w
            self.waifu_anchor_x = self.screen_w - (self.waifu_lane_w // 2)
            self.waifu_height = min(290, max(170, int(round(self.screen_h * 0.42))))
        else:
            self.waifu_lane_w = 0
            self.desktop_pad_right = (16 if is_hd else 14) if self.show_desktop_icons else max(6, int(self.screen_w * 0.02))
            self.waifu_anchor_x = self.screen_w - 64
            self.waifu_height = 170
        self.desktop_pad_top = (14 if is_hd else 12) if self.screen_h >= 360 else 6
        self.desktop_pad_bot = (12 if is_hd else 10) if self.screen_h >= 360 else 6

        badge_text = self.card.badge.text if self.card.badge else None
        self._icon_kind = infer_program_icon_kind(self.card.title, badge_text)
        self.app_id = resolve_app_id(self._icon_kind)
        bg_wins, win_to_close, should_cascade = plan_desktop_transition(
            self.desktop_state, self.app_id
        )
        self.background_windows: tuple[DesktopWindowState, ...] = tuple(bg_wins)
        self.window_to_close: DesktopWindowState | None = win_to_close
        self.should_cascade: bool = should_cascade

        base_win_w = max(200, self.screen_w - self.desktop_pad_left - self.desktop_pad_right)
        if self.should_cascade and base_win_w >= 260:
            self.cascade_dx = 22
            self.cascade_dy = 20
            self.win_w = max(200, base_win_w - 18)
        else:
            self.cascade_dx = 0
            self.cascade_dy = 0
            self.win_w = base_win_w

        self.client_w = self.win_w - 2 * self.win_border
        self.padding = max(10, min(16, theme.padding))
        self.content_width = max(120, self.client_w - 2 * self.padding)

        # Per-render dynamic state for animated gallery & cmd cursor
        self._active_photo_index: int = 0
        self._gallery_hover_target: str | None = None
        self._gallery_pressed_target: str | None = None
        self._gallery_toolbar_rects: dict[str, tuple[int, int, int, int]] = {}
        self._cmd_cursor_on: bool = False
        self._snapshot_cache: dict[bytes, Image.Image | None] = {}

    def _detect_gallery_count(self) -> int:
        for el in self.card.elements:
            if isinstance(el, ImageGridElement):
                imgs = list(el.images or [])[:4]
                if len(imgs) >= 2:
                    return len(imgs)
        return 0

    def _detect_has_code_block(self) -> bool:
        return any(isinstance(el, CodeBlockElement) for el in self.card.elements)

    def build_scene(self) -> DesktopScene:
        """Measure card content, determine floating vs scrollable window size, and draw static desktop base."""
        dummy_img = Image.new("RGB", (self.screen_w, 100), color=self.palette.client_bg)
        measure_draw = ImageDraw.Draw(dummy_img)

        has_footer = bool(self.card.footer)
        status_h = self.statusbar_h if has_footer else 0
        avail_desktop_h = max(80, self.screen_h - self.taskbar_h - self.desktop_pad_top - self.desktop_pad_bot)
        max_win_h = avail_desktop_h

        show_menubar = max_win_h >= 140
        chrome_v = self.titlebar_h + 1 + (self.menubar_h if show_menubar else 0) + status_h + self.win_border
        max_viewport_h = max(48, max_win_h - chrome_v)

        # Pass 1: Measure full content without scrollbar
        self.content_width = max(120, self.client_w - 2 * self.padding)
        body_h_no_scroll = self._measure_client_body(measure_draw)

        scrollable = body_h_no_scroll > max_viewport_h
        if scrollable:
            viewport_w = max(140, self.client_w - self.scrollbar_w)
            self.content_width = max(120, viewport_w - 2 * self.padding)
            full_content_h = self._measure_client_body(measure_draw)
            win_h = max(120, max_win_h - self.cascade_dy)
            viewport_h = max(48, win_h - chrome_v)
            win_y = self.desktop_pad_top + self.cascade_dy
        else:
            viewport_w = self.client_w
            full_content_h = body_h_no_scroll
            desired_win_h = chrome_v + full_content_h
            # Floating natural XP window size for compact cards so Bliss desktop breathes around it
            min_floating_h = min(max_win_h, 220)
            win_h = min(max(120, max_win_h - self.cascade_dy), max(desired_win_h, min_floating_h))
            viewport_h = max(48, win_h - chrome_v)
            # Gently float in upper-middle of Bliss desktop (cascaded if a background window is open)
            extra_space = max(0, avail_desktop_h - win_h - self.cascade_dy)
            win_y = self.desktop_pad_top + self.cascade_dy + min(56, extra_space // 3)

        win_x = self.desktop_pad_left + self.cascade_dx
        max_scroll = max(0, full_content_h - viewport_h)
        visible_ratio = min(1.0, viewport_h / max(1, full_content_h))

        # Pre-render empty Bliss desktop + desktop icons ONCE (used during close/launch transitions)
        empty_img = draw_bliss_desktop(self.screen_w, self.screen_h)
        empty_draw = ImageDraw.Draw(empty_img)
        icon_rects: dict[str, tuple[int, int, int, int]] = {}
        if self.show_desktop_icons:
            icon_rects = draw_xp_desktop_icons(
                empty_draw,
                screen_h=self.screen_h,
                taskbar_h=self.taskbar_h,
                font_label=self.font_desktop_icon,
                col_cx=self.desktop_icon_cx,
            )

        base_img = empty_img.copy()
        draw = ImageDraw.Draw(base_img)

        # Render any persistent background windows underneath the active window (inactive Luna chrome)
        for bg_win in self.background_windows:
            self._draw_snapshot_window(base_img, draw, bg_win, active=False)

        icon_kind = self._icon_kind

        client_x, body_y, client_w, avail_body_h = draw_xp_window_frame(
            base_img,
            draw,
            self.palette,
            win_x=win_x,
            win_y=win_y,
            win_w=self.win_w,
            win_h=win_h,
            title=self.card.title,
            icon_kind=icon_kind,
            font_title=self.font_title,
            font_menu=self.font_menu,
            titlebar_h=self.titlebar_h,
            menubar_h=self.menubar_h,
            border_w=self.win_border,
            show_menubar=show_menubar,
            active=True,
        )

        # Draw static XP Status Bar at bottom of window
        if has_footer and avail_body_h >= status_h + 12:
            sb_y = win_y + win_h - self.win_border - status_h
            draw_xp_status_bar(
                draw,
                self.palette,
                client_x,
                sb_y,
                client_w,
                status_h,
                self.card.footer or "",
                self.font_small,
            )
            viewport_h = max(40, sb_y - body_y)
        else:
            viewport_h = max(40, avail_body_h)

        max_scroll = max(0, full_content_h - viewport_h)
        scrollable = max_scroll > 0
        visible_ratio = min(1.0, viewport_h / max(1, full_content_h))
        scrollbar_x = client_x + viewport_w

        init_wx = self.waifu_anchor_x
        if self.desktop_state is not None and self.desktop_state.waifu_x is not None:
            init_wx = max(48, min(self.screen_w - 48, int(self.desktop_state.waifu_x)))

        initial_windows = tuple(self.desktop_state.open_windows) if self.desktop_state else ()

        active_close_rect = get_xp_window_close_rect(
            win_x, win_y, self.win_w, titlebar_h=self.titlebar_h, border_w=self.win_border
        )

        init_fat = self.desktop_state.waifu_fatness if self.desktop_state is not None else 0.0
        init_pile = self.desktop_state.poop_pile if self.desktop_state is not None else 0.0
        final_fat, final_pile = compute_waifu_action_outcome(
            self.card.waifu_action, fatness=init_fat, poop_pile=init_pile
        )

        return DesktopScene(
            geo=self.geo,
            crt_enabled=self.crt_enabled,
            screen_w=self.screen_w,
            screen_h=self.screen_h,
            win_x=win_x,
            win_y=win_y,
            win_w=self.win_w,
            win_h=win_h,
            client_x=client_x,
            body_y=body_y,
            client_w=client_w,
            viewport_w=viewport_w,
            viewport_h=viewport_h,
            scrollable=scrollable,
            scrollbar_x=scrollbar_x,
            scrollbar_w=self.scrollbar_w if scrollable else 0,
            full_content_h=full_content_h,
            max_scroll=max_scroll,
            visible_ratio=visible_ratio,
            gallery_count=self._detect_gallery_count(),
            has_code_block=self._detect_has_code_block(),
            icon_kind=icon_kind,
            taskbar_h=self.taskbar_h,
            show_waifu=self.show_waifu,
            waifu_anchor_x=self.waifu_anchor_x,
            waifu_height=self.waifu_height,
            base_desktop_img=base_img,
            empty_desktop_img=empty_img,
            app_id=self.app_id,
            icon_rects=icon_rects,
            background_windows=self.background_windows,
            window_to_close=self.window_to_close,
            initial_waifu_x=init_wx,
            active_close_rect=active_close_rect,
            client_h=avail_body_h,
            initial_windows=initial_windows,
            closing_tab_rect=self._closing_tab_rect(initial_windows),
            initial_waifu_fatness=init_fat,
            final_waifu_fatness=final_fat,
            initial_poop_pile=init_pile,
            final_poop_pile=final_pile,
            waifu_action=self.card.waifu_action,
            waifu_action_arg=self.card.waifu_action_arg,
        )

    def _closing_tab_rect(
        self, windows: tuple[DesktopWindowState, ...]
    ) -> tuple[int, int, int, int] | None:
        """Taskbar button of the window to close when other windows cover it, else None."""
        if self.window_to_close is None or windows[-1] is self.window_to_close:
            return None
        probe = Image.new("RGB", (self.screen_w, self.screen_h))
        rects = self._draw_taskbar(probe, [(w.title, w.icon_kind, False) for w in windows])
        index = next(i for i, w in enumerate(windows) if w is self.window_to_close)
        return rects[index] if index < len(rects) else None

    def _draw_taskbar(
        self,
        img: Image.Image,
        windows: list[tuple[str, str, bool]],
        *,
        net_rx: bool = True,
        net_tx: bool = True,
    ) -> list[tuple[int, int, int, int]]:
        return draw_xp_taskbar(
            img,
            ImageDraw.Draw(img),
            self.palette,
            window_title=self.card.title,
            icon_kind=self._icon_kind,
            font_start=self.font_start,
            font_tab=self.font_taskbar,
            font_clock=self.font_small,
            taskbar_h=self.taskbar_h,
            net_rx=net_rx,
            net_tx=net_tx,
            windows=windows,
        )

    def _decode_snapshot(self, png: bytes | None) -> Image.Image | None:
        """Decode persisted window pixels once; damaged files count as missing."""
        if not png:
            return None
        if png not in self._snapshot_cache:
            try:
                with Image.open(BytesIO(png)) as im:
                    self._snapshot_cache[png] = im.convert("RGB")
            except Exception as exc:
                LOGGER.warning("Ignoring unreadable desktop window snapshot: %s", exc)
                self._snapshot_cache[png] = None
        return self._snapshot_cache[png]

    def _draw_snapshot_window(
        self,
        img: Image.Image,
        draw: ImageDraw.ImageDraw,
        win_state: DesktopWindowState,
        *,
        active: bool = False,
        close_hovered: bool = False,
        close_pressed: bool = False,
    ) -> None:
        """Render a persisted window with its stored pixels (or a text summary without them)."""
        max_w = max(180, self.screen_w - 20)
        wx = max(6, min(self.screen_w - 180, int(win_state.win_x)))
        wy = max(6, min(self.screen_h - self.taskbar_h - 80, int(win_state.win_y)))
        ww = min(max_w, max(180, int(win_state.win_w)))
        wh = min(self.screen_h - self.taskbar_h - wy - 4, max(90, int(win_state.win_h)))

        show_menubar = wh >= 140
        client_x, body_y, client_w, avail_h = draw_xp_window_frame(
            img,
            draw,
            self.palette,
            win_x=wx,
            win_y=wy,
            win_w=ww,
            win_h=wh,
            title=win_state.title,
            icon_kind=win_state.icon_kind,
            font_title=self.font_title,
            font_menu=self.font_menu,
            titlebar_h=self.titlebar_h,
            menubar_h=self.menubar_h,
            border_w=self.win_border,
            show_menubar=show_menubar,
            active=active,
            close_hovered=close_hovered,
            close_pressed=close_pressed,
        )

        snapshot = self._decode_snapshot(win_state.snapshot_png)
        if snapshot is not None and snapshot.size == (client_w, avail_h):
            img.paste(snapshot, (client_x, body_y))
            return

        body_limit_y = body_y + avail_h
        if win_state.footer and avail_h >= self.statusbar_h + 12:
            sb_y = wy + wh - self.win_border - self.statusbar_h
            draw_xp_status_bar(
                draw,
                self.palette,
                client_x,
                sb_y,
                client_w,
                self.statusbar_h,
                win_state.footer,
                self.font_small,
            )
            body_limit_y = sb_y

        # Draw compact summary snapshot inside client area
        pad = 12
        cy = body_y + 10
        cx = client_x + pad
        cw = max(60, client_w - pad * 2)

        if win_state.subtitle and cy + 20 < body_limit_y:
            sub_txt = _fit_text(draw, win_state.subtitle, self.font_subtitle, cw)
            _draw_text_ink(draw, cx, cy, sub_txt, self.font_subtitle, self.palette.section_title)
            cy += 20

        if win_state.summary_lines and cy + 24 < body_limit_y:
            box_h = min(body_limit_y - cy - 8, len(win_state.summary_lines) * 18 + 14)
            if box_h >= 24:
                draw_xp_sunken_panel(
                    draw, cx, cy, cw, box_h, fill=self.palette.surface_white
                )
                ly = cy + 7
                for raw_line in win_state.summary_lines:
                    if ly + 14 > cy + box_h - 4:
                        break
                    shown = _fit_text(draw, raw_line, self.font_small, cw - 16)
                    _draw_text_ink(draw, cx + 8, ly, shown, self.font_small, self.theme.text_primary)
                    ly += 17

    def render_body_canvas(
        self,
        scene: DesktopScene,
        *,
        photo_index: int = 0,
        hover_target: str | None = None,
        pressed_target: str | None = None,
        cmd_cursor_on: bool = False,
    ) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
        """Render the full scrollable interior content canvas for the given gallery/cursor state."""
        self.content_width = max(120, scene.viewport_w - 2 * self.padding)
        self._active_photo_index = max(0, int(photo_index))
        self._gallery_hover_target = hover_target
        self._gallery_pressed_target = pressed_target
        self._gallery_toolbar_rects = {}
        self._cmd_cursor_on = cmd_cursor_on

        canvas_h = max(scene.viewport_h, scene.full_content_h)
        body_canvas = Image.new("RGB", (scene.viewport_w, canvas_h), color=self.palette.client_bg)
        body_draw = ImageDraw.Draw(body_canvas)
        self._draw_client_body(body_draw, body_canvas, scene.viewport_w)
        return body_canvas, dict(self._gallery_toolbar_rects)

    def capture_window_pixels(
        self, scene: DesktopScene, body_canvas: Image.Image, *, scroll_y: int = 0
    ) -> bytes:
        """PNG of the active window's client area exactly as it is currently shown."""
        layer, _ = self.compose_desktop_layer(scene, body_canvas, scroll_y=scroll_y)
        x, y = scene.client_x, scene.body_y
        out = BytesIO()
        layer.crop((x, y, x + scene.client_w, y + scene.client_h)).save(out, format="PNG")
        return out.getvalue()

    def build_next_desktop_state(
        self,
        scene: DesktopScene,
        final_waifu_x: int | None = None,
        *,
        window_png: bytes | None = None,
        waifu_facing: str = "left",
        cursor_pos: tuple[int, int] | None = None,
    ) -> DesktopState:
        """Build the updated persistent DesktopState after this command's window is open."""
        new_win = build_window_state_from_card(
            self.card,
            app_id=scene.app_id,
            icon_kind=scene.icon_kind,
            win_x=scene.win_x,
            win_y=scene.win_y,
            win_w=scene.win_w,
            win_h=scene.win_h,
            snapshot_png=window_png,
        )
        next_wins = list(scene.background_windows) + [new_win]
        prev_counter = self.desktop_state.action_counter if self.desktop_state else 0
        return DesktopState(
            open_windows=next_wins,
            waifu_x=int(round(final_waifu_x)) if final_waifu_x is not None else scene.waifu_anchor_x,
            action_counter=prev_counter + 1,
            waifu_facing=waifu_facing,
            cursor_x=cursor_pos[0] if cursor_pos else None,
            cursor_y=cursor_pos[1] if cursor_pos else None,
            last_active=time.time(),
            waifu_fatness=scene.final_waifu_fatness,
            poop_pile=scene.final_poop_pile,
        )

    def compose_desktop_layer(
        self,
        scene: DesktopScene,
        body_canvas: Image.Image,
        *,
        scroll_y: int = 0,
        scrollbar_hover: bool = False,
        scrollbar_pressed: bool = False,
        net_rx: bool = True,
        net_tx: bool = True,
        show_active_window: bool = True,
        closing_window_visible: bool = False,
        closing_window_raised: bool = True,
        close_hovered: bool = False,
        close_pressed: bool = False,
        selected_icon_id: str | None = None,
        zoom_rect: tuple[int, int, int, int] | None = None,
    ) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
        """Compose the desktop, windows and taskbar without the assistant or mouse cursor."""
        thumb_rect: tuple[int, int, int, int] | None = None
        screen_img = (scene.base_desktop_img if show_active_window else scene.empty_desktop_img).copy()
        draw = ImageDraw.Draw(screen_img)

        closing = scene.window_to_close
        open_wins = [
            w for w in scene.initial_windows if w is not closing or (closing_window_visible and not show_active_window)
        ]
        active_win: DesktopWindowState | None = None

        if show_active_window:
            clamped_scroll = max(0, min(scene.max_scroll, int(scroll_y)))
            view_crop = body_canvas.crop(
                (0, clamped_scroll, scene.viewport_w, clamped_scroll + scene.viewport_h)
            )
            screen_img.paste(view_crop, (scene.client_x, scene.body_y))

            if scene.scrollable:
                scroll_frac = clamped_scroll / max(1, scene.max_scroll)
                thumb_rect = draw_xp_scrollbar(
                    screen_img,
                    draw,
                    self.palette,
                    x=scene.scrollbar_x,
                    y=scene.body_y,
                    height=scene.viewport_h,
                    scroll_frac=scroll_frac,
                    visible_ratio=scene.visible_ratio,
                    hovered=scrollbar_hover,
                    pressed=scrollbar_pressed,
                    bar_w=self.scrollbar_w,
                )
        else:
            if selected_icon_id and self.show_desktop_icons:
                draw_xp_desktop_icons(
                    draw,
                    screen_h=scene.screen_h,
                    taskbar_h=scene.taskbar_h,
                    font_label=self.font_desktop_icon,
                    col_cx=self.desktop_icon_cx,
                    selected_id=selected_icon_id,
                )

            z_order = list(open_wins)
            if closing_window_visible and closing_window_raised and closing is not None:
                z_order = [w for w in z_order if w is not closing] + [closing]
            # Clicking a desktop icon takes the focus away from every window
            if z_order and zoom_rect is None and not selected_icon_id:
                active_win = z_order[-1]
            for win in z_order:
                is_closing = win is closing
                self._draw_snapshot_window(
                    screen_img,
                    draw,
                    win,
                    active=win is active_win,
                    close_hovered=close_hovered and is_closing,
                    close_pressed=close_pressed and is_closing,
                )

            if zoom_rect is not None:
                draw_xp_window_zoom_outline(draw, zoom_rect, titlebar_h=min(24, self.titlebar_h))

        tabs = [(w.title, w.icon_kind, w is active_win) for w in open_wins]
        if show_active_window:
            tabs.append((self.card.title, scene.icon_kind, True))
        self._draw_taskbar(screen_img, tabs, net_rx=net_rx, net_tx=net_tx)
        return screen_img, thumb_rect

    def compose_desktop_frame(
        self,
        scene: DesktopScene,
        body_canvas: Image.Image,
        *,
        cursor_pos: tuple[int, int] | None = None,
        cursor_kind: str = "arrow",
        waifu_pose: str = "idle",
        waifu_speech: str | None = None,
        waifu_x: int | None = None,
        waifu_facing: str = "left",
        waifu_fatness: float | None = None,
        poop_pile: float | None = None,
        **layer_options: Any,
    ) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
        """Compose one complete still frame (before the CRT bezel) with a settled waifu pose."""
        screen_img, thumb_rect = self.compose_desktop_layer(scene, body_canvas, **layer_options)
        eff_pile = scene.final_poop_pile if poop_pile is None else poop_pile
        eff_fat = scene.final_waifu_fatness if waifu_fatness is None else waifu_fatness
        is_peeing = scene.waifu_action == "pee" and waifu_pose == "pee"
        if eff_pile > 0.0 or is_peeing:
            draw_poop_pile(
                screen_img,
                eff_pile,
                screen_w=scene.screen_w,
                screen_h=scene.screen_h,
                taskbar_h=scene.taskbar_h,
                splashing=is_peeing,
            )
        if scene.show_waifu:
            eff_wx = waifu_x if waifu_x is not None else scene.waifu_anchor_x
            bottom_y = scene.screen_h - scene.taskbar_h
            draw_desktop_waifu(
                screen_img,
                pose=waifu_pose,
                anchor_x=eff_wx,
                bottom_y=bottom_y,
                target_h=scene.waifu_height,
                facing=waifu_facing,
                speech=waifu_speech,
                font_speech=self.font_small_bold,
                fatness=eff_fat,
            )
            if is_peeing:
                pile_cx, pile_floor = poop_pile_anchor(scene.screen_w, scene.screen_h, scene.taskbar_h)
                draw_piss_stream(
                    screen_img,
                    waifu_x=eff_wx,
                    bottom_y=bottom_y,
                    waifu_height=scene.waifu_height,
                    facing=waifu_facing,
                    target_x=pile_cx,
                    target_y=pile_floor - 10,
                )
            elif scene.waifu_action == "feed" and waifu_pose == "eat":
                draw_food_prop(
                    screen_img,
                    waifu_x=eff_wx,
                    bottom_y=bottom_y,
                    waifu_height=scene.waifu_height,
                    facing=waifu_facing,
                    food_kind=resolve_food_kind(scene.waifu_action_arg),
                    bite_progress=0.35,
                )
        if cursor_pos is not None:
            draw_xp_cursor(screen_img, cursor_pos[0], cursor_pos[1], kind=cursor_kind)
        return screen_img, thumb_rect

    def render_with_state(self) -> tuple[bytes, DesktopState]:
        """Render the static PNG plus the desktop state it leaves behind."""
        png, scene, body_canvas, cursor = self._render_static()
        next_state = self.build_next_desktop_state(
            scene,
            window_png=self.capture_window_pixels(scene, body_canvas),
            cursor_pos=cursor,
        )
        return png, next_state

    def render(self) -> bytes:
        """Render a static crisp 4:3 Windows XP CRT desktop PNG (first frame)."""
        return self._render_static()[0]

    def _render_static(self) -> tuple[bytes, DesktopScene, Image.Image, tuple[int, int]]:
        scene = self.build_scene()
        body_canvas, _ = self.render_body_canvas(scene, photo_index=0, cmd_cursor_on=True)

        # Place classic XP mouse cursor naturally on the window
        rest_cursor = (
            scene.win_x + int(scene.win_w * 0.78),
            scene.win_y + min(scene.win_h - 32, max(64, int(scene.win_h * 0.34))),
        )
        default_pose = "sad" if scene.icon_kind == "error" else "point"
        default_speech = "Uuu... Virhe!" if scene.icon_kind == "error" else "Ole hyvä! UwU~"
        static_wx: int | None = None
        static_facing = "left"
        if scene.waifu_action == "feed":
            default_pose = "eat"
            default_speech = "Nam nam! UwU~"
        elif scene.waifu_action == "poop":
            pile_cx, _ = poop_pile_anchor(scene.screen_w, scene.screen_h, scene.taskbar_h)
            static_wx = pile_cx + 6
            static_facing = "right"
            default_pose = "poop"
            default_speech = "Aah~ Helpotus!"
        elif scene.waifu_action == "pee":
            pile_cx, _ = poop_pile_anchor(scene.screen_w, scene.screen_h, scene.taskbar_h)
            static_wx = pile_cx + 66
            static_facing = "left"
            default_pose = "pee"
            default_speech = "Tsss~ Kasa pienenee!" if scene.initial_poop_pile > 0 else "Tsss~ Puhdasta!"
        screen_img, _ = self.compose_desktop_frame(
            scene,
            body_canvas,
            scroll_y=0,
            cursor_pos=rest_cursor,
            cursor_kind="arrow",
            waifu_pose=default_pose,
            waifu_speech=default_speech,
            waifu_x=static_wx,
            waifu_facing=static_facing,
            waifu_fatness=scene.final_waifu_fatness,
            poop_pile=scene.final_poop_pile,
        )

        final_img = composite_into_crt(screen_img, scene.geo) if scene.crt_enabled else screen_img

        output = BytesIO()
        final_img.save(output, format="PNG", optimize=True)
        return output.getvalue(), scene, body_canvas, rest_cursor

    def _has_subheader(self) -> bool:
        return bool(self.card.subtitle or self.card.badge)

    def _measure_subheader(self, draw: ImageDraw.ImageDraw) -> int:
        if not self._has_subheader():
            return 0
        badge_w = 0
        badge_h = 0
        if self.card.badge:
            badge_w, badge_h = _measure_badge(draw, self.card.badge, self.font_small_bold)
        sub_h = 0
        if self.card.subtitle:
            avail_w = max(80, self.content_width - (badge_w + 12 if badge_w else 0))
            sub_lines = _wrap_text(draw, self.card.subtitle, self.font_subtitle, avail_w)
            sub_h = len(sub_lines) * _line_advance(draw, self.font_subtitle, extra=3)
        return max(sub_h, badge_h, 20) + 14

    def _measure_client_body(self, draw: ImageDraw.ImageDraw) -> int:
        y = 0
        sub_h = self._measure_subheader(draw)
        if sub_h > 0:
            y += sub_h + 10
        else:
            y += self.padding

        for idx, el in enumerate(self.card.elements):
            y += self._measure_element(draw, el)
            if idx < len(self.card.elements) - 1:
                y += self.theme.element_spacing

        y += self.padding
        return max(y, 36)

    def _draw_client_body(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, client_w: int
    ) -> None:
        y = 0
        sub_h = self._measure_subheader(draw)
        if sub_h > 0:
            # Classic XP Luna soft silver-cream toolbar/subheader band
            paste_vertical_gradient(
                img,
                0,
                0,
                client_w,
                sub_h - 2,
                (
                    (0.0, (252, 251, 247)),
                    (0.65, (242, 239, 228)),
                    (1.0, (231, 227, 212)),
                ),
            )
            draw_xp_groove(draw, 0, sub_h - 2, client_w - 1)

            badge_w = 0
            if self.card.badge:
                badge_w, badge_h = _measure_badge(draw, self.card.badge, self.font_small_bold)
                bx = client_w - self.padding - badge_w
                by = (sub_h - 2 - badge_h) // 2
                draw_xp_badge(img, draw, self.card.badge, bx, by, self.font_small_bold)

            if self.card.subtitle:
                avail_w = max(80, self.content_width - (badge_w + 12 if badge_w else 0))
                sub_lines = _wrap_text(draw, self.card.subtitle, self.font_subtitle, avail_w)
                adv = _line_advance(draw, self.font_subtitle, extra=3)
                total_txt_h = len(sub_lines) * adv - 3
                curr_y = max(5, (sub_h - 2 - total_txt_h) // 2)
                for line in sub_lines:
                    _draw_text_ink(draw, self.padding, curr_y, line, self.font_subtitle, "#1f3056")
                    curr_y += adv

            y = sub_h + 10
        else:
            y = self.padding

        x = self.padding
        for idx, el in enumerate(self.card.elements):
            y = self._draw_element(draw, img, el, x, y)
            if idx < len(self.card.elements) - 1:
                y += self.theme.element_spacing

    def _measure_element(self, draw: ImageDraw.ImageDraw, element: CardElement) -> int:
        if isinstance(element, TextElement):
            font = (
                self.font_mono
                if element.is_code
                else (self.font_body_bold if element.bold else self.font_body)
            )
            lines = _wrap_text(draw, element.text, font, self.content_width)
            if element.max_lines is not None and len(lines) > element.max_lines:
                lines = lines[: element.max_lines]
            line_h = _line_advance(draw, font, extra=5)
            return max(len(lines) * line_h, line_h)

        if isinstance(element, KeyValuesElement):
            cols = max(1, min(element.columns, 4))
            rows_count = max(1, (len(element.items) + cols - 1) // cols)
            return 14 + (rows_count * 28)

        if isinstance(element, TableElement):
            cols = len(element.headers)
            if cols == 0:
                return 0
            header_h = 26
            row_h = 28
            has_overflow_row = bool(
                element.max_rows is not None and len(element.rows) > element.max_rows
            )
            rendered_rows = (
                min(len(element.rows), element.max_rows)
                if element.max_rows is not None
                else len(element.rows)
            )
            total_rows = rendered_rows + (1 if has_overflow_row else 0)
            return header_h + 2 + (total_rows * row_h) + 2

        if isinstance(element, DividerElement):
            return element.margin_top + (2 if element.line else 0) + element.margin_bottom

        if isinstance(element, ProgressBarElement):
            return 38

        if isinstance(element, CodeBlockElement):
            clean_code = sanitize_for_pil(element.code)
            lines = clean_code.splitlines() or [""]
            hidden_lines = 0
            if element.max_lines is not None and len(lines) > element.max_lines:
                hidden_lines = len(lines) - element.max_lines
                lines = lines[: element.max_lines]
            total_lines_count = len(lines) + (1 if hidden_lines > 0 else 0)
            line_h = _line_advance(draw, self.font_mono, extra=4)
            return (total_lines_count * line_h) + 18

        if isinstance(element, ImageElement):
            return self._measure_image_element(draw, element)

        if isinstance(element, ImageGridElement):
            return self._measure_image_grid_element(draw, element)

        if isinstance(element, SectionHeaderElement):
            return 20

        if isinstance(element, HeroElement):
            return self._measure_hero_element(draw, element)

        if isinstance(element, StatGridElement):
            return self._measure_stat_grid_element(draw, element)

        if isinstance(element, TimelineElement):
            return self._measure_timeline_element(draw, element)

        if isinstance(element, BarListElement):
            return self._measure_bar_list_element(draw, element)

        if isinstance(element, RangeBarElement):
            return 54

        if isinstance(element, CalloutElement):
            return self._measure_callout_element(draw, element)

        return 18

    def _measure_hero_element(self, draw: ImageDraw.ImageDraw, element: HeroElement) -> int:
        val_h = _get_text_height(draw, sanitize_for_pil(element.value) or "0", self.font_hero)
        lbl_h = _line_advance(draw, self.font_body_bold, extra=4)
        sub_h = _line_advance(draw, self.font_small, extra=3) if element.subtext else 0
        text_stack_h = max(val_h + 4, lbl_h + sub_h + 6)
        icon_h = 48 if element.icon else 0
        return max(text_stack_h, icon_h, 54) + 24

    def _measure_stat_grid_element(self, draw: ImageDraw.ImageDraw, element: StatGridElement) -> int:
        if not element.items:
            return 0
        cols = max(1, min(element.columns, 4))
        rows = (len(element.items) + cols - 1) // cols
        has_sub = any(t.subtext for t in element.items)
        tile_h = 68 if has_sub else 54
        gap = 8
        return (rows * tile_h) + max(0, rows - 1) * gap

    def _measure_timeline_element(self, draw: ImageDraw.ImageDraw, element: TimelineElement) -> int:
        if not element.items:
            return 0
        axis_h = 24
        row_h = 44
        return axis_h + (len(element.items) * row_h) + 8

    def _measure_bar_list_element(self, draw: ImageDraw.ImageDraw, element: BarListElement) -> int:
        if not element.items:
            return 0
        row_h = 46
        return 12 + (len(element.items) * row_h)

    def _measure_callout_element(self, draw: ImageDraw.ImageDraw, element: CalloutElement) -> int:
        inner_w = max(80, self.content_width - 46)
        h = 10
        if element.title:
            h += _line_advance(draw, self.font_body_bold, extra=3)
        lines = _wrap_text(draw, element.text, self.font_body, inner_w)
        h += len(lines) * _line_advance(draw, self.font_body, extra=4)
        return max(h + 10, 40)

    def _measure_image_element(self, draw: ImageDraw.ImageDraw, element: ImageElement) -> int:
        size = _probe_image_size(element.image_bytes)
        if size is None:
            base_h = 44
        else:
            _disp_w, disp_h = _compute_image_display_size(
                size[0], size[1], self.content_width - 4, element.max_height
            )
            base_h = disp_h + 4
        total = base_h
        if element.caption:
            cap_lines = _wrap_text(draw, element.caption, self.font_small, self.content_width)
            if cap_lines:
                adv = _line_advance(draw, self.font_small, extra=3)
                total += 5 + (len(cap_lines) * adv)
        return total

    def _measure_image_grid_element(self, draw: ImageDraw.ImageDraw, element: ImageGridElement) -> int:
        images = list(element.images or [])[:4]
        if not images:
            base_h = 0
        elif len(images) >= 2:
            # Windows Picture & Fax Viewer single-photo gallery stage + toolbar
            stage_max_h = min(self.gallery_stage_max_h, element.max_cell_height or self.gallery_stage_max_h)
            # Use max display height across all gallery images so layout never jumps between clicks!
            max_disp_h = 150
            for raw in images:
                sz = _probe_image_size(raw)
                if sz is not None:
                    _, dh = _compute_image_display_size(sz[0], sz[1], self.content_width - 4, stage_max_h)
                    max_disp_h = max(max_disp_h, dh)
            base_h = (max_disp_h + 4) + 28  # recessed photo matte + Picture & Fax Viewer toolbar
        else:
            sizes = [_probe_image_size(b) for b in images]
            _cells, total_h = _compute_image_grid_layout(
                sizes, self.content_width, element.gap, element.max_cell_height
            )
            base_h = total_h
        total = base_h
        if element.caption:
            cap_lines = _wrap_text(draw, element.caption, self.font_small, self.content_width)
            if cap_lines:
                adv = _line_advance(draw, self.font_small, extra=3)
                total += (5 + len(cap_lines) * adv) if images else (len(cap_lines) * adv)
        return total

    def _draw_element(
        self,
        draw: ImageDraw.ImageDraw,
        img: Image.Image,
        element: CardElement,
        x: int,
        y: int,
    ) -> int:
        if isinstance(element, TextElement):
            font = (
                self.font_mono
                if element.is_code
                else (self.font_body_bold if element.bold else self.font_body)
            )
            if element.color:
                color = _ensure_readable_on_light(
                    element.color, self.palette.client_bg, fallback_hex=self.theme.text_primary
                )
            else:
                color = self.theme.text_muted if element.muted else self.theme.text_primary
            lines = _wrap_text(draw, element.text, font, self.content_width)
            if element.max_lines is not None and len(lines) > element.max_lines:
                lines = lines[: element.max_lines]
                if lines:
                    lines[-1] = _fit_text(draw, lines[-1], font, self.content_width, overflow="ellipsis")
            line_h = _line_advance(draw, font, extra=5)
            for line in lines:
                _draw_text_ink(draw, x, y, line, font, color)
                y += line_h
            return y

        if isinstance(element, KeyValuesElement):
            return self._draw_key_values_element(draw, img, element, x, y)

        if isinstance(element, TableElement):
            return self._draw_table_element(draw, img, element, x, y)

        if isinstance(element, DividerElement):
            y += element.margin_top
            if element.line:
                draw_xp_groove(draw, x, y, x + self.content_width)
                y += 2
            y += element.margin_bottom
            return y

        if isinstance(element, ProgressBarElement):
            return self._draw_progress_bar_element(draw, img, element, x, y)

        if isinstance(element, CodeBlockElement):
            return self._draw_code_block_element(draw, element, x, y)

        if isinstance(element, ImageElement):
            return self._draw_image_element(draw, img, element, x, y)

        if isinstance(element, ImageGridElement):
            return self._draw_image_grid_element(draw, img, element, x, y)

        if isinstance(element, SectionHeaderElement):
            return self._draw_section_header(draw, element, x, y)

        if isinstance(element, HeroElement):
            return self._draw_hero_element(draw, img, element, x, y)

        if isinstance(element, StatGridElement):
            return self._draw_stat_grid_element(draw, element, x, y)

        if isinstance(element, TimelineElement):
            return self._draw_timeline_element(draw, img, element, x, y)

        if isinstance(element, BarListElement):
            return self._draw_bar_list_element(draw, img, element, x, y)

        if isinstance(element, RangeBarElement):
            return self._draw_range_bar_element(draw, img, element, x, y)

        if isinstance(element, CalloutElement):
            return self._draw_callout_element(draw, element, x, y)

        return y

    def _draw_key_values_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: KeyValuesElement, x: int, y: int
    ) -> int:
        cols = max(1, min(element.columns, 4))
        rows_count = max(1, (len(element.items) + cols - 1) // cols)
        row_h = 28
        box_h = 14 + (rows_count * row_h)

        # Classic XP GroupBox panel
        draw_xp_sunken_panel(
            draw,
            x,
            y,
            self.content_width,
            box_h,
            fill=self.palette.panel_soft,
            border=self.palette.border_steel,
        )

        inner_x = x + 10
        inner_w = self.content_width - 20
        col_w = inner_w // cols

        for c in range(1, cols):
            sep_x = inner_x + c * col_w - 5
            draw.line([(sep_x, y + 7), (sep_x, y + box_h - 7)], fill="#c8c4b4", width=1)
            draw.line([(sep_x + 1, y + 7), (sep_x + 1, y + box_h - 7)], fill="#ffffff", width=1)

        for idx, (k, v) in enumerate(element.items):
            col_idx = idx % cols
            row_idx = idx // cols
            item_x = inner_x + (col_idx * col_w)
            item_y = y + 7 + (row_idx * row_h)
            avail_w = col_w - 12

            key_text = f"{sanitize_for_pil(k)}:"
            fitted_key = _fit_text(
                draw, key_text, self.font_label, max(20, avail_w - 20), overflow=element.overflow
            )
            kw, _ = _draw_text_vcenter(
                draw, item_x, item_y, row_h, fitted_key, self.font_label, self.theme.text_secondary
            )
            kw += 7
            max_val_w = max(10, avail_w - kw)

            if isinstance(v, Badge):
                _, bh = _measure_badge(draw, v, self.font_small_bold)
                by = item_y + (row_h - bh) // 2
                draw_xp_badge(img, draw, v, item_x + kw, by, self.font_small_bold)
            else:
                fitted_val = _fit_text(
                    draw, str(v), self.font_body_bold, max_val_w, overflow=element.overflow
                )
                _draw_text_vcenter(
                    draw, item_x + kw, item_y, row_h, fitted_val, self.font_body_bold, self.theme.text_primary
                )

        return y + box_h

    def _draw_table_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: TableElement, x: int, y: int
    ) -> int:
        cols = len(element.headers)
        if cols == 0:
            return y

        header_h = 26
        row_h = 28
        alignments = element.alignments or ["left"] * cols
        col_widths = _calculate_col_widths(self.content_width, cols, element.col_widths)
        mono_cols = set(element.mono_cols or [])
        bold_cols = set(element.bold_cols or [])

        rows_to_render = element.rows
        has_overflow_row = False
        hidden_rows_count = 0
        if element.max_rows is not None and len(element.rows) > element.max_rows:
            rows_to_render = element.rows[: element.max_rows]
            has_overflow_row = True
            hidden_rows_count = len(element.rows) - element.max_rows

        total_rows = len(rows_to_render) + (1 if has_overflow_row else 0)
        total_h = header_h + 2 + (total_rows * row_h) + 2
        table_top = y

        # Classic Windows XP Explorer SysListView32 header bar
        draw_xp_column_header(img, draw, x + 1, y + 1, self.content_width - 1, header_h - 1)

        curr_x = x
        for i, header in enumerate(element.headers):
            w_i = col_widths[i]
            align = alignments[i] if i < len(alignments) else "left"
            if i > 0:
                draw.line([(curr_x, y + 4), (curr_x, y + header_h - 4)], fill="#b6b19d", width=1)
                draw.line([(curr_x + 1, y + 4), (curr_x + 1, y + header_h - 4)], fill="#ffffff", width=1)
            fitted_header = _fit_text(
                draw, header, self.font_table_header, w_i - 14, overflow=element.overflow
            )
            hw = _get_text_width(draw, fitted_header, self.font_table_header)
            if align == "right":
                tx = curr_x + w_i - hw - 8
            elif align == "center":
                tx = curr_x + (w_i - hw) // 2
            else:
                tx = curr_x + 8
            _draw_text_vcenter(
                draw, tx, y, header_h, fitted_header, self.font_table_header, "#3a3832"
            )
            curr_x += w_i

        y += header_h + 2

        for row_idx, row in enumerate(rows_to_render):
            row_bg = "#ffffff" if row_idx % 2 == 0 else "#f2f5fb"
            draw.rectangle([(x + 1, y), (x + self.content_width - 1, y + row_h - 1)], fill=row_bg)
            if row_idx > 0:
                draw.line([(x + 1, y), (x + self.content_width - 1, y)], fill="#e6eaf2", width=1)

            curr_x = x
            for i in range(cols):
                w_i = col_widths[i]
                cell_val = row[i] if i < len(row) else ""
                align = alignments[i] if i < len(alignments) else "left"

                if isinstance(cell_val, Badge):
                    bw, bh = _measure_badge(draw, cell_val, self.font_small_bold)
                    if align == "right":
                        bx = curr_x + w_i - bw - 8
                    elif align == "center":
                        bx = curr_x + (w_i - bw) // 2
                    else:
                        bx = curr_x + 8
                    by = y + (row_h - bh) // 2
                    draw_xp_badge(img, draw, cell_val, bx, by, self.font_small_bold)
                else:
                    is_primary = element.primary_col is not None and i == element.primary_col
                    is_bold = is_primary or (i in bold_cols)
                    is_mono = i in mono_cols

                    if is_mono and is_bold:
                        cell_font = self.font_mono_bold
                        cell_color = "#111111"
                    elif is_mono:
                        cell_font = self.font_mono
                        cell_color = "#3b3a34"
                    elif is_primary:
                        cell_font = self.font_primary_item
                        cell_color = "#0a246a"
                    elif is_bold:
                        cell_font = self.font_body_bold
                        cell_color = "#111111"
                    else:
                        cell_font = self.font_body
                        cell_color = "#33322d"

                    fitted_val = _fit_text(
                        draw, str(cell_val), cell_font, w_i - 14, overflow=element.overflow
                    )
                    vw = _get_text_width(draw, fitted_val, cell_font)
                    if align == "right":
                        tx = curr_x + w_i - vw - 8
                    elif align == "center":
                        tx = curr_x + (w_i - vw) // 2
                    else:
                        tx = curr_x + 8
                    _draw_text_vcenter(draw, tx, y, row_h, fitted_val, cell_font, cell_color)
                curr_x += w_i
            y += row_h

        if has_overflow_row:
            overflow_bg = "#f7f6f0"
            draw.rectangle([(x + 1, y), (x + self.content_width - 1, y + row_h - 1)], fill=overflow_bg)
            overflow_text = f"… (+{hidden_rows_count} muuta riviä)"
            _draw_text_vcenter(
                draw, x + 8, y, row_h, overflow_text, self.font_small, self.theme.text_muted
            )
            y += row_h

        # Crisp Luna Steel Blue ListView border
        draw.rectangle(
            [(x, table_top), (x + self.content_width, table_top + total_h - 1)],
            outline=self.palette.border_steel,
            width=1,
        )
        return table_top + total_h

    def _draw_progress_bar_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: ProgressBarElement, x: int, y: int
    ) -> int:
        label_text = sanitize_for_pil(element.label)
        pct = 0.0
        if element.max_value > 0:
            pct = max(0.0, min(1.0, element.value / element.max_value))

        unit = element.unit or ""
        if unit.strip() == "%" and abs(element.max_value - 100.0) < 1e-6:
            pct_str = f"{element.value:g}%"
            val_text = f"{element.sublabel} • {pct_str}" if element.sublabel else pct_str
        else:
            unit_part = f" {unit}" if unit else ""
            base = f"{element.value:g} / {element.max_value:g}{unit_part}"
            if element.show_percentage:
                base = f"{base} ({pct * 100:.0f}%)"
            val_text = f"{element.sublabel} • {base}" if element.sublabel else base
        val_text = sanitize_for_pil(val_text)

        _draw_text_ink(draw, x, y + 1, label_text, self.font_body_bold, self.theme.text_primary)
        vw = _get_text_width(draw, val_text, self.font_mono_bold)
        _draw_text_ink(
            draw, x + self.content_width - vw, y + 1, val_text, self.font_mono_bold, "#0a246a"
        )
        y += 20

        # Iconic Windows XP glossy segmented progress bar!
        bar_color = _enrich_accent_for_xp(element.color) if element.color else self.palette.progress_green
        draw_xp_segmented_bar(img, draw, x, y, self.content_width, 14, pct, bar_color=bar_color)
        return y + 18

    def _draw_code_block_element(
        self, draw: ImageDraw.ImageDraw, element: CodeBlockElement, x: int, y: int
    ) -> int:
        """Draw an embedded authentic Windows XP Command Prompt (cmd.exe) console box."""
        clean_code = sanitize_for_pil(element.code)
        lines = clean_code.splitlines() or [""]
        hidden_lines = 0
        if element.max_lines is not None and len(lines) > element.max_lines:
            hidden_lines = len(lines) - element.max_lines
            lines = lines[: element.max_lines]

        line_h = _line_advance(draw, self.font_mono, extra=4)
        total_lines_count = len(lines) + (1 if hidden_lines > 0 else 0)
        block_h = (total_lines_count * line_h) + 18
        max_code_w = self.content_width - 26

        # Authentic 3D sunken cmd.exe black console frame
        draw.rectangle(
            [(x, y), (x + self.content_width, y + block_h)],
            fill=self.theme.code_bg,
            outline="#404040",
            width=1,
        )
        draw.line([(x, y), (x + self.content_width, y)], fill="#6e6b5e", width=1)
        draw.line([(x, y), (x, y + block_h)], fill="#6e6b5e", width=1)
        draw.line([(x, y + block_h), (x + self.content_width, y + block_h)], fill="#ffffff", width=1)
        draw.line([(x + self.content_width, y), (x + self.content_width, y + block_h)], fill="#ffffff", width=1)

        tag = sanitize_for_pil(element.language).upper() if element.language else "C:\\>"
        lw = _get_text_width(draw, tag, self.font_small_bold)
        _draw_text_ink(
            draw, x + self.content_width - lw - 8, y + 5, tag, self.font_small_bold, "#8892a0"
        )

        curr_y = y + 9
        last_line_end_x = x + 12
        last_line_y = curr_y
        for line in lines:
            fitted_line = _fit_text(draw, line, self.font_mono, max_code_w, overflow=element.overflow)
            lw_line, _ = _draw_text_ink(draw, x + 12, curr_y, fitted_line, self.font_mono, self.theme.code_fg)
            last_line_end_x = x + 12 + lw_line + 3
            last_line_y = curr_y
            curr_y += line_h

        # Classic blinking DOS/cmd underscore cursor on last line
        if self._cmd_cursor_on and hidden_lines == 0 and last_line_end_x + 8 < x + self.content_width - 8:
            draw.rectangle(
                [(last_line_end_x, last_line_y + line_h - 6), (last_line_end_x + 7, last_line_y + line_h - 4)],
                fill="#e2e2e2",
            )

        if hidden_lines > 0:
            overflow_text = f"… (+{hidden_lines} riviä)"
            _draw_text_ink(draw, x + 12, curr_y, overflow_text, self.font_mono, "#9ca3af")

        return y + block_h

    def _draw_section_header(
        self, draw: ImageDraw.ImageDraw, element: SectionHeaderElement, x: int, y: int
    ) -> int:
        title = sanitize_for_pil(element.title)
        title_color = self.palette.section_title
        if element.accent_color:
            title_color = _ensure_readable_on_light(
                element.accent_color, self.palette.client_bg, fallback_hex=self.palette.section_title
            )
        tw, _ = _draw_text_vcenter(draw, x, y, 18, title, self.font_section, title_color)
        line_start = x + tw + 8
        line_end = x + self.content_width
        if element.right_text:
            rtext = sanitize_for_pil(element.right_text)
            rw = _get_text_width(draw, rtext, self.font_small_bold)
            _draw_text_vcenter(
                draw, x + self.content_width - rw, y, 18, rtext, self.font_small_bold, self.theme.text_muted
            )
            line_end -= rw + 8
        if line_end > line_start + 10:
            draw_xp_groove(draw, line_start, y + 9, line_end)
        return y + 20

    def _draw_hero_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: HeroElement, x: int, y: int
    ) -> int:
        h = self._measure_hero_element(draw, element)
        raw_accent = element.accent_color or self.card.accent_color or self.palette.accent_blue
        accent = _enrich_accent_for_xp(raw_accent)

        # Clean XP Task-Pane / System Properties white-to-sky highlight box
        paste_vertical_gradient(
            img,
            x + 1,
            y + 1,
            self.content_width - 1,
            h - 1,
            (
                (0.0, (255, 255, 255)),
                (0.70, (245, 248, 254)),
                (1.0, (233, 241, 252)),
            ),
        )
        draw.rectangle(
            [(x, y), (x + self.content_width, y + h)],
            outline=self.palette.border_steel,
            width=1,
        )
        # Left 4px rich accent bar
        draw.rectangle([(x, y), (x + 4, y + h)], fill=accent)

        cursor_x = x + 16
        if element.icon:
            icon_cx = cursor_x + 22
            icon_cy = y + h // 2
            draw_icon(
                draw,
                element.icon,
                icon_cx,
                icon_cy,
                size=42,
                color=accent,
                secondary_color="#475569",
            )
            cursor_x += 58

        val_text = sanitize_for_pil(element.value)
        vw, _ = _draw_text_vcenter(draw, cursor_x, y, h, val_text, self.font_hero, "#0a246a")
        cursor_x += vw + 16

        right_reserved = 0
        if element.right_value or element.right_label:
            r_val = sanitize_for_pil(element.right_value or "")
            r_lbl = sanitize_for_pil(element.right_label or "")
            rw = max(
                _get_text_width(draw, r_val, self.font_mono_bold),
                _get_text_width(draw, r_lbl, self.font_small),
            )
            right_reserved = rw + 24
            rx = x + self.content_width - 14
            if r_lbl and r_val:
                lw = _get_text_width(draw, r_lbl, self.font_small)
                vw_r = _get_text_width(draw, r_val, self.font_mono_bold)
                _draw_text_ink(draw, rx - lw, y + 16, r_lbl, self.font_small, self.theme.text_muted)
                _draw_text_ink(draw, rx - vw_r, y + 34, r_val, self.font_mono_bold, "#0a246a")
            elif r_val:
                vw_r = _get_text_width(draw, r_val, self.font_mono_bold)
                _draw_text_vcenter(draw, rx - vw_r, y, h, r_val, self.font_mono_bold, "#0a246a")

        avail_lbl_w = max(55, (x + self.content_width - right_reserved) - cursor_x - 8)
        lbl = _fit_text(draw, element.label, self.font_body_bold, avail_lbl_w)
        if element.subtext:
            sub = _fit_text(draw, element.subtext, self.font_label, avail_lbl_w)
            lbl_adv = _line_advance(draw, self.font_body_bold, extra=4)
            sub_h = _get_text_height(draw, sub or "Ag", self.font_label)
            stack_h = lbl_adv + sub_h
            top_y = y + (h - stack_h) // 2
            _draw_text_ink(draw, cursor_x, top_y, lbl, self.font_body_bold, self.theme.text_primary)
            _draw_text_ink(
                draw, cursor_x, top_y + lbl_adv, sub, self.font_label, self.theme.text_secondary
            )
        else:
            _draw_text_vcenter(draw, cursor_x, y, h, lbl, self.font_body_bold, self.theme.text_primary)

        return y + h

    def _draw_stat_grid_element(
        self, draw: ImageDraw.ImageDraw, element: StatGridElement, x: int, y: int
    ) -> int:
        if not element.items:
            return y
        cols = max(1, min(element.columns, 4))
        gap = 8
        has_sub = any(t.subtext for t in element.items)
        tile_h = 68 if has_sub else 54
        tile_w = (self.content_width - gap * (cols - 1)) // cols

        for idx, tile in enumerate(element.items):
            r = idx // cols
            c = idx % cols
            is_last_col = c == cols - 1
            tx = x + c * (tile_w + gap)
            tw = (self.content_width - (tx - x)) if is_last_col else tile_w
            ty = y + r * (tile_h + gap)
            raw_accent = tile.accent_color or self.card.accent_color or self.palette.accent_blue
            accent = _enrich_accent_for_xp(raw_accent)

            draw_xp_sunken_panel(
                draw, tx, ty, tw, tile_h, fill="#ffffff", border=self.palette.border_steel
            )
            # Top 3px colored XP tile bar
            draw.rectangle([(tx + 1, ty + 1), (tx + tw - 1, ty + 3)], fill=accent)

            inner_w = max(20, tw - 16)
            lbl = _fit_text(draw, tile.label.upper(), self.font_table_header, inner_w)
            _draw_text_ink(draw, tx + 8, ty + 9, lbl, self.font_table_header, self.theme.text_muted)

            val = _fit_text(draw, tile.value, self.font_stat_value, inner_w)
            _draw_text_ink(draw, tx + 8, ty + 25, val, self.font_stat_value, "#0a246a")

            if tile.subtext:
                sub = _fit_text(draw, tile.subtext, self.font_small, inner_w)
                _draw_text_ink(draw, tx + 8, ty + 49, sub, self.font_small, self.theme.text_secondary)

        rows = (len(element.items) + cols - 1) // cols
        return y + (rows * tile_h) + max(0, rows - 1) * gap

    def _draw_timeline_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: TimelineElement, x: int, y: int
    ) -> int:
        if not element.items:
            return y

        total_h = self._measure_timeline_element(draw, element)
        axis_h = 24
        row_h = 44
        label_col_w = min(124, max(88, int(self.content_width * 0.19)))
        track_x = x + label_col_w + 8
        track_w = self.content_width - label_col_w - 16

        draw.rectangle(
            [(x, y), (x + self.content_width, y + total_h)],
            fill="#ffffff",
            outline=self.palette.border_steel,
            width=1,
        )

        # XP Explorer column header strip for timeline axis
        draw_xp_column_header(img, draw, x + 1, y + 1, self.content_width - 1, axis_h - 1)
        _draw_text_vcenter(draw, x + 8, y, axis_h, "Kanava", self.font_table_header, "#3a3832")

        start_lbl = sanitize_for_pil(element.start_label)
        end_lbl = sanitize_for_pil(element.end_label)
        if start_lbl:
            _draw_text_vcenter(draw, track_x, y, axis_h, start_lbl, self.font_mono_bold, "#2d3748")
        if end_lbl:
            ew = _get_text_width(draw, end_lbl, self.font_mono_bold)
            _draw_text_vcenter(draw, track_x + track_w - ew, y, axis_h, end_lbl, self.font_mono_bold, "#2d3748")

        rows_top = y + axis_h + 2
        rows_bot = y + total_h - 3

        curr_y = rows_top
        for idx, _item in enumerate(element.items):
            if idx % 2 == 1:
                draw.rectangle(
                    [(x + 1, curr_y), (x + self.content_width - 1, curr_y + row_h - 1)],
                    fill="#f3f6fb",
                )
            curr_y += row_h

        for frac in (0.25, 0.5, 0.75):
            gx = track_x + int(track_w * frac)
            draw.line([(gx, rows_top), (gx, rows_bot)], fill="#dfe4ee", width=1)

        now_color = "#1f9d3a"
        nx: int | None = None
        if element.now_fraction is not None:
            nf = max(0.0, min(1.0, element.now_fraction))
            nx = track_x + int(track_w * nf)
            draw.line([(nx, rows_top), (nx, rows_bot)], fill="#b5e7bf", width=1)

        curr_y = rows_top
        for item in element.items:
            ch_txt = _fit_text(draw, item.label, self.font_body_bold, label_col_w - 12)
            _draw_text_vcenter(draw, x + 8, curr_y, row_h, ch_txt, self.font_body_bold, "#0a246a")

            time_txt = sanitize_for_pil(item.time_text)
            time_w = _get_text_width(draw, time_txt, self.font_mono)
            title_avail = max(40, track_w - time_w - 12)
            title_txt = _fit_text(draw, item.title, self.font_body_bold, title_avail)
            title_color = "#111111" if item.is_live else "#4a4840"
            _draw_text_ink(draw, track_x, curr_y + 5, title_txt, self.font_body_bold, title_color)
            _draw_text_ink(
                draw, track_x + track_w - time_w, curr_y + 6, time_txt, self.font_mono, self.theme.text_muted
            )

            bar_y = curr_y + 25
            bar_h = 12
            draw.rectangle(
                [(track_x, bar_y), (track_x + track_w, bar_y + bar_h)],
                fill="#eef1f6",
                outline="#b4c2d4",
                width=1,
            )

            sf = max(0.0, min(1.0, item.start_frac))
            ef = max(sf, min(1.0, item.end_frac))
            bx1 = track_x + int(track_w * sf)
            bx2 = min(track_x + track_w, max(bx1 + 5, track_x + int(track_w * ef)))

            bar_color = _enrich_accent_for_xp(item.color) if item.color else ("#22a845" if item.is_live else "#2563eb")
            if item.is_live:
                draw.rectangle(
                    [(bx1, bar_y), (bx2, bar_y + bar_h)],
                    fill=_blend_hex("#ffffff", bar_color, 0.24),
                    outline=bar_color,
                    width=1,
                )
                if item.progress is not None:
                    prog = max(0.0, min(1.0, item.progress))
                    fill_end = bx1 + int((bx2 - bx1) * prog)
                    if fill_end > bx1 + 2:
                        draw.rectangle(
                            [(bx1 + 1, bar_y + 1), (fill_end, bar_y + bar_h - 1)],
                            fill=bar_color,
                        )
            else:
                draw.rectangle(
                    [(bx1, bar_y), (bx2, bar_y + bar_h)],
                    fill=_blend_hex("#ffffff", bar_color, 0.45),
                    outline=bar_color,
                    width=1,
                )

            if nx is not None:
                draw.rectangle([(nx - 1, bar_y - 2), (nx + 1, bar_y + bar_h + 2)], fill=now_color)

            curr_y += row_h

        if nx is not None:
            now_lbl = sanitize_for_pil(element.now_label).upper()
            if now_lbl:
                nw = _get_text_width(draw, now_lbl, self.font_small_bold) + 8
                nh = 16
                tag_x = max(track_x, min(nx - nw // 2, track_x + track_w - nw))
                tag_y = y + (axis_h - nh) // 2
                draw.rectangle([(tag_x, tag_y), (tag_x + nw, tag_y + nh)], fill=now_color, outline="#14532d")
                _draw_text_vcenter(draw, tag_x + 4, tag_y, nh, now_lbl, self.font_small_bold, "#ffffff")

        return y + total_h

    def _draw_bar_list_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: BarListElement, x: int, y: int
    ) -> int:
        if not element.items:
            return y

        total_h = self._measure_bar_list_element(draw, element)
        max_val = element.max_value
        if max_val is None or max_val <= 0:
            max_val = max((max(0.0, it.value) for it in element.items), default=1.0) or 1.0

        draw_xp_sunken_panel(
            draw, x, y, self.content_width, total_h, fill="#ffffff", border=self.palette.border_steel
        )

        row_h = 46
        inner_x = x + 10
        inner_w = self.content_width - 20
        curr_y = y + 6

        for idx, item in enumerate(element.items):
            bar_color = _enrich_accent_for_xp(item.color) if item.color else self.palette.progress_green
            val_txt = sanitize_for_pil(item.value_text)
            val_w = _get_text_width(draw, val_txt, self.font_mono_bold)

            left_x = inner_x
            if element.show_rank:
                rank_txt = f"#{idx + 1}"
                rw, _ = _draw_text_ink(
                    draw, left_x, curr_y + 3, rank_txt, self.font_mono_bold, self.theme.text_muted
                )
                left_x += rw + 8

            badge_w = 0
            if item.badge:
                bw, _ = _measure_badge(draw, item.badge, self.font_small_bold)
                badge_w = bw + 8

            sub_txt = sanitize_for_pil(item.subtext or "")
            sub_w = _get_text_width(draw, f" • {sub_txt}", self.font_small) if sub_txt else 0
            lbl_max = max(40, (inner_x + inner_w) - left_x - val_w - badge_w - sub_w - 10)
            lbl_txt = _fit_text(draw, item.label, self.font_body_bold, lbl_max)
            lw, _ = _draw_text_ink(
                draw, left_x, curr_y + 3, lbl_txt, self.font_body_bold, "#0a246a"
            )

            badge_x = left_x + lw + 7
            if item.badge:
                bw, _ = draw_xp_badge(img, draw, item.badge, badge_x, curr_y, self.font_small_bold)
                badge_x += bw + 7

            if sub_txt:
                avail_sub = (inner_x + inner_w) - badge_x - val_w - 8
                if avail_sub > 28:
                    fitted_sub = _fit_text(draw, sub_txt, self.font_small, avail_sub)
                    _draw_text_ink(
                        draw, badge_x, curr_y + 5, fitted_sub, self.font_small, self.theme.text_muted
                    )

            _draw_text_ink(
                draw, inner_x + inner_w - val_w, curr_y + 3, val_txt, self.font_mono_bold, "#111111"
            )

            frac = max(0.0, min(1.0, item.value / max_val))
            draw_xp_segmented_bar(img, draw, inner_x, curr_y + 24, inner_w, 12, frac, bar_color=bar_color)
            curr_y += row_h

        return y + total_h

    def _draw_range_bar_element(
        self, draw: ImageDraw.ImageDraw, img: Image.Image, element: RangeBarElement, x: int, y: int
    ) -> int:
        """Draw a classic Windows XP Trackbar / Slider control."""
        h = 54
        raw_accent = element.color or self.card.accent_color or self.palette.accent_blue
        accent = _enrich_accent_for_xp(raw_accent)

        draw_xp_sunken_panel(
            draw, x, y, self.content_width, h, fill=self.palette.panel_soft, border=self.palette.border_steel
        )

        inner_x = x + 10
        inner_w = self.content_width - 20
        _draw_text_ink(
            draw, inner_x, y + 7, sanitize_for_pil(element.label), self.font_body_bold, self.theme.text_primary
        )
        if element.current_label:
            cur = sanitize_for_pil(element.current_label)
            cw = _get_text_width(draw, cur, self.font_mono_bold)
            _draw_text_ink(draw, inner_x + inner_w - cw, y + 7, cur, self.font_mono_bold, "#0a246a")

        bar_y = y + 26
        bar_h = 7
        draw.rectangle(
            [(inner_x, bar_y), (inner_x + inner_w, bar_y + bar_h)],
            fill="#e2dfd2",
            outline="#8b8779",
            width=1,
        )
        draw.line([(inner_x + 1, bar_y + bar_h + 1), (inner_x + inner_w, bar_y + bar_h + 1)], fill="#ffffff", width=1)

        frac = max(0.0, min(1.0, element.value_frac))
        fill_x = inner_x + int(inner_w * frac)
        if fill_x > inner_x + 1:
            draw.rectangle([(inner_x + 1, bar_y + 1), (fill_x, bar_y + bar_h - 1)], fill=accent)

        # Classic XP raised beveled slider thumb
        mx = max(inner_x + 4, min(inner_x + inner_w - 4, fill_x))
        thumb = [
            (mx - 5, bar_y - 4),
            (mx + 5, bar_y - 4),
            (mx + 5, bar_y + bar_h + 1),
            (mx, bar_y + bar_h + 5),
            (mx - 5, bar_y + bar_h + 1),
        ]
        draw.polygon(thumb, fill="#ece9d8", outline="#003c74")
        draw.line([(mx - 3, bar_y - 2), (mx + 3, bar_y - 2)], fill="#ffffff", width=1)

        s_lbl = sanitize_for_pil(element.start_label)
        e_lbl = sanitize_for_pil(element.end_label)
        _draw_text_ink(draw, inner_x, y + 38, s_lbl, self.font_small, self.theme.text_muted)
        ew = _get_text_width(draw, e_lbl, self.font_small)
        _draw_text_ink(draw, inner_x + inner_w - ew, y + 38, e_lbl, self.font_small, self.theme.text_muted)
        return y + h

    def _draw_callout_element(
        self, draw: ImageDraw.ImageDraw, element: CalloutElement, x: int, y: int
    ) -> int:
        """Draw an authentic Windows XP Notification Balloon / Dialog Info Banner."""
        h = self._measure_callout_element(draw, element)
        bg, border_hex, title_hex = _tone_xp_colors(element.tone)
        if element.color:
            border_hex = _enrich_accent_for_xp(element.color)
            title_hex = _ensure_readable_on_light(element.color, bg, fallback_hex=title_hex)

        draw.rectangle(
            [(x, y), (x + self.content_width, y + h)],
            fill=bg,
            outline=border_hex,
            width=1,
        )
        # Subtle inner top highlight
        draw.line([(x + 1, y + 1), (x + self.content_width - 1, y + 1)], fill="#ffffff", width=1)

        # Authentic XP circular/triangular dialog icon on left
        draw_xp_dialog_icon(draw, element.tone, x + 20, y + h // 2, size=20)

        inner_x = x + 38
        inner_w = max(80, self.content_width - 46)
        curr_y = y + 9
        if element.title:
            title_txt = _fit_text(draw, element.title, self.font_body_bold, inner_w)
            _draw_text_ink(draw, inner_x, curr_y, title_txt, self.font_body_bold, title_hex)
            curr_y += _line_advance(draw, self.font_body_bold, extra=3)

        lines = _wrap_text(draw, element.text, self.font_body, inner_w)
        adv = _line_advance(draw, self.font_body, extra=4)
        for line in lines:
            _draw_text_ink(draw, inner_x, curr_y, line, self.font_body, "#1a1a1a")
            curr_y += adv

        return y + h

    def _draw_image_element(
        self,
        draw: ImageDraw.ImageDraw,
        img: Image.Image,
        element: ImageElement,
        x: int,
        y: int,
    ) -> int:
        """Draw photo inside a Windows Picture & Fax Viewer sunken 3D frame."""
        size = _probe_image_size(element.image_bytes)
        if size is None:
            box_h = 44
            draw_xp_sunken_panel(draw, x, y, self.content_width, box_h, fill="#f7f5ee", border=self.palette.border_steel)
            _draw_text_vcenter(
                draw, x + 12, y, box_h, "Kuvaa ei voitu näyttää", self.font_small, self.theme.text_muted
            )
            y += box_h
        else:
            disp_w, disp_h = _compute_image_display_size(
                size[0], size[1], self.content_width - 4, element.max_height
            )
            frame_w = disp_w + 4
            frame_h = disp_h + 4
            x_offset = x + (self.content_width - frame_w) // 2 if frame_w < self.content_width else x
            try:
                with Image.open(BytesIO(element.image_bytes)) as pil_img:
                    try:
                        from PIL import ImageOps

                        pil_img = ImageOps.exif_transpose(pil_img)
                    except Exception:
                        pass
                    if pil_img.mode in ("RGBA", "LA", "PA"):
                        canvas = Image.new("RGB", pil_img.size, "#ffffff")
                        try:
                            alpha = pil_img.split()[-1]
                            canvas.paste(pil_img.convert("RGB"), mask=alpha)
                            pil_img = canvas
                        except Exception:
                            pil_img = pil_img.convert("RGB")
                    else:
                        pil_img = pil_img.convert("RGB")
                    if (pil_img.width, pil_img.height) != (disp_w, disp_h):
                        pil_img = pil_img.resize((disp_w, disp_h), Image.LANCZOS)
                    draw.rectangle(
                        [(x_offset, y), (x_offset + frame_w - 1, y + frame_h - 1)],
                        fill="#ffffff",
                        outline=self.palette.border_steel,
                        width=1,
                    )
                    img.paste(pil_img, (x_offset + 2, y + 2))
            except Exception:
                draw_xp_sunken_panel(draw, x, y, self.content_width, 44, fill="#f7f5ee", border=self.palette.border_steel)
                _draw_text_vcenter(
                    draw, x + 12, y, 44, "Kuvaa ei voitu näyttää", self.font_small, self.theme.text_muted
                )
                y += 44
            else:
                y += frame_h

        if element.caption:
            cap_lines = _wrap_text(draw, element.caption, self.font_small, self.content_width)
            adv = _line_advance(draw, self.font_small, extra=3)
            y += 5
            for line in cap_lines:
                lw = _get_text_width(draw, line, self.font_small)
                tx = x + (self.content_width - lw) // 2 if lw < self.content_width else x
                _draw_text_ink(draw, tx, y, line, self.font_small, self.theme.text_muted)
                y += adv
        return y

    def _paste_cell_image(
        self, img: Image.Image, image_bytes: bytes, abs_x: int, abs_y: int, disp_w: int, disp_h: int
    ) -> bool:
        try:
            with Image.open(BytesIO(image_bytes)) as pil_img:
                try:
                    from PIL import ImageOps

                    pil_img = ImageOps.exif_transpose(pil_img)
                except Exception:
                    pass
                if pil_img.mode in ("RGBA", "LA", "PA"):
                    canvas = Image.new("RGB", pil_img.size, "#ffffff")
                    try:
                        alpha = pil_img.split()[-1]
                        canvas.paste(pil_img.convert("RGB"), mask=alpha)
                        pil_img = canvas
                    except Exception:
                        pil_img = pil_img.convert("RGB")
                else:
                    pil_img = pil_img.convert("RGB")
                if (pil_img.width, pil_img.height) != (disp_w, disp_h):
                    pil_img = pil_img.resize((disp_w, disp_h), Image.LANCZOS)
                img.paste(pil_img, (abs_x, abs_y))
                return True
        except Exception:
            return False

    def _draw_grid_label(
        self, draw: ImageDraw.ImageDraw, abs_x: int, abs_y: int, label: str
    ) -> None:
        """Classic Windows XP pale-yellow tooltip tag for camera grid labels."""
        text = sanitize_for_pil(str(label)).strip()
        if not text:
            return
        pad_h, pad_v = 6, 2
        text_w = _get_text_width(draw, text, self.font_small_bold)
        text_h = _get_text_height(draw, "ÄG", self.font_small_bold)
        box_w, box_h = text_w + pad_h * 2, text_h + pad_v * 2
        bx, by = abs_x + 5, abs_y + 5
        draw.rectangle(
            [(bx, by), (bx + box_w, by + box_h)],
            fill="#ffffe1",
            outline="#1a1a1a",
            width=1,
        )
        _draw_text_vcenter(draw, bx + pad_h, by, box_h, text, self.font_small_bold, "#111111")

    def _draw_image_grid_element(
        self,
        draw: ImageDraw.ImageDraw,
        img: Image.Image,
        element: ImageGridElement,
        x: int,
        y: int,
    ) -> int:
        images = list(element.images or [])[:4]
        if not images:
            if element.caption:
                cap_lines = _wrap_text(draw, element.caption, self.font_small, self.content_width)
                adv = _line_advance(draw, self.font_small, extra=3)
                for line in cap_lines:
                    lw = _get_text_width(draw, line, self.font_small)
                    tx = x + (self.content_width - lw) // 2 if lw < self.content_width else x
                    _draw_text_ink(draw, tx, y, line, self.font_small, self.theme.text_muted)
                    y += adv
            return y

        labels = list(element.labels or [])

        # Multi-photo gallery -> authentic Windows Picture & Fax Viewer interactive stage!
        if len(images) >= 2:
            stage_max_h = min(self.gallery_stage_max_h, element.max_cell_height or self.gallery_stage_max_h)
            stage_h = 150
            for raw in images:
                sz = _probe_image_size(raw)
                if sz is not None:
                    _, dh = _compute_image_display_size(sz[0], sz[1], self.content_width - 4, stage_max_h)
                    stage_h = max(stage_h, dh)
            frame_h = stage_h + 4
            active_idx = self._active_photo_index % len(images)

            # Recessed Windows Picture & Fax Viewer matte + crisp inner photo border
            draw.rectangle(
                [(x, y), (x + self.content_width - 1, y + frame_h - 1)],
                fill="#eef2f8",
                outline=self.palette.border_steel,
                width=1,
            )
            sz = _probe_image_size(images[active_idx])
            if sz is not None:
                disp_w, disp_h = _compute_image_display_size(
                    sz[0], sz[1], self.content_width - 4, stage_h
                )
                px = x + (self.content_width - disp_w) // 2
                py = y + (frame_h - disp_h) // 2
                ok = self._paste_cell_image(img, images[active_idx], px, py, disp_w, disp_h)
                if ok:
                    draw.rectangle(
                        [(px - 1, py - 1), (px + disp_w, py + disp_h)],
                        outline="#7f9db9",
                        width=1,
                    )
                else:
                    _draw_text_vcenter(
                        draw, x + 12, y, frame_h, "Kuvaa ei voitu näyttää", self.font_small, self.theme.text_muted
                    )
            else:
                _draw_text_vcenter(
                    draw, x + 12, y, frame_h, "Kuvaa ei voitu näyttää", self.font_small, self.theme.text_muted
                )

            # Camera angle badge in top-left corner of viewer
            angle_lbl = (
                f"Kulma {labels[active_idx]}"
                if active_idx < len(labels) and labels[active_idx]
                else f"Kuva {active_idx + 1}"
            )
            self._draw_grid_label(draw, x + 2, y + 2, angle_lbl)

            # Windows Picture & Fax Viewer toolbar directly beneath photo
            toolbar_y = y + frame_h
            toolbar_h = 28
            self._gallery_toolbar_rects = draw_xp_photo_viewer_toolbar(
                img,
                draw,
                x=x,
                y=toolbar_y,
                w=self.content_width,
                h=toolbar_h,
                active_index=active_idx,
                total_count=len(images),
                font_small=self.font_small,
                font_bold=self.font_small_bold,
                hover_target=self._gallery_hover_target,
                pressed_target=self._gallery_pressed_target,
            )
            y = toolbar_y + toolbar_h
        else:
            sizes = [_probe_image_size(b) for b in images]
            cells, total_h = _compute_image_grid_layout(
                sizes, self.content_width, element.gap, element.max_cell_height
            )
            for idx, (disp_w, disp_h, x_rel, y_rel) in enumerate(cells):
                abs_x, abs_y = x + x_rel, y + y_rel
                ok = self._paste_cell_image(img, images[idx], abs_x, abs_y, disp_w, disp_h)
                if not ok:
                    draw_xp_sunken_panel(draw, abs_x, abs_y, disp_w, disp_h, fill="#f7f5ee", border=self.palette.border_steel)
                    _draw_text_vcenter(
                        draw, abs_x + 8, abs_y, disp_h, "Kuvaa ei voitu näyttää", self.font_small, self.theme.text_muted
                    )
                else:
                    draw.rectangle(
                        [(abs_x, abs_y), (abs_x + disp_w - 1, abs_y + disp_h - 1)],
                        outline=self.palette.border_steel,
                        width=1,
                    )
                if idx < len(labels) and labels[idx]:
                    self._draw_grid_label(draw, abs_x, abs_y, labels[idx])
            y += total_h

        if element.caption:
            cap_lines = _wrap_text(draw, element.caption, self.font_small, self.content_width)
            adv = _line_advance(draw, self.font_small, extra=3)
            y += 5
            for line in cap_lines:
                lw = _get_text_width(draw, line, self.font_small)
                tx = x + (self.content_width - lw) // 2 if lw < self.content_width else x
                _draw_text_ink(draw, tx, y, line, self.font_small, self.theme.text_muted)
                y += adv
        return y


def render_card(card: Card, theme: Theme = XP_THEME) -> bytes:
    """Renders a Card as a Windows XP Luna window on a vintage CRT monitor into PNG bytes."""
    renderer = CardRenderer(card, theme)
    return renderer.render()


def render_text_card(
    title: str,
    text: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_color: str = "blue",
    footer: str | None = None,
    theme: Theme = XP_THEME,
) -> bytes:
    """Convenience function: renders a formatted text card as a Windows XP CRT PNG."""
    card = Card(title=title, subtitle=subtitle, footer=footer)
    if badge:
        card.set_badge(badge, color=badge_color)

    lines = text.splitlines()
    in_code_block = False
    code_lines: list[str] = []
    normal_lines: list[str] = []

    def flush_normal() -> None:
        if normal_lines:
            card.add_text("\n".join(normal_lines))
            normal_lines.clear()

    def flush_code() -> None:
        if code_lines:
            card.add_code_block("\n".join(code_lines))
            code_lines.clear()

    for line in lines:
        if line.strip().startswith("```"):
            if in_code_block:
                flush_code()
                in_code_block = False
            else:
                flush_normal()
                in_code_block = True
            continue

        if in_code_block:
            code_lines.append(line)
        else:
            normal_lines.append(line)

    if in_code_block:
        flush_code()
    else:
        flush_normal()

    return render_card(card, theme)


def render_table_card(
    title: str,
    headers: list[str],
    rows: list[list[str | Badge]],
    subtitle: str | None = None,
    badge: str | None = None,
    badge_color: str = "blue",
    footer: str | None = None,
    col_widths: list[int | float] | None = None,
    max_rows: int | None = None,
    overflow: str = "ellipsis",
    primary_col: int | None = 0,
    bold_cols: list[int] | None = None,
    theme: Theme = XP_THEME,
) -> bytes:
    """Convenience function: renders a table card as a Windows XP CRT PNG."""
    card = Card(title=title, subtitle=subtitle, footer=footer)
    if badge:
        card.set_badge(badge, color=badge_color)

    card.add_table(
        headers=headers,
        rows=rows,
        col_widths=col_widths,
        max_rows=max_rows,
        overflow=overflow,
        primary_col=primary_col,
        bold_cols=bold_cols,
    )
    return render_card(card, theme)
