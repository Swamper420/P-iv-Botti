"""Parametric vintage beige CRT monitor SVG generator and glass screen compositor."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from io import BytesIO
import logging
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOGGER = logging.getLogger(__name__)

_SANS_BOLD_PATHS = (
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
)


@functools.lru_cache(maxsize=24)
def _crt_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _SANS_BOLD_PATHS:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, max(6, int(size)))
            except Exception:
                continue
    return ImageFont.load_default()

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_SVG_ASSET_PATH = ASSETS_DIR / "crt_monitor.svg"


@dataclass(frozen=True)
class CRTGeometry:
    """Exact pixel coordinates of the CRT monitor housing and inner glass screen."""

    total_w: int
    total_h: int
    desk_x: int
    desk_top: int
    desk_bot: int
    stand_h: int
    body_x: int
    body_y: int
    body_w: int
    body_h: int
    outer_r: int
    bezel_side: int
    bezel_top: int
    bezel_bottom: int
    screen_x: int
    screen_y: int
    screen_w: int
    screen_h: int
    tube_r: int

    @property
    def vertical_chrome(self) -> int:
        return self.total_h - self.screen_h

    @property
    def horizontal_chrome(self) -> int:
        return self.total_w - self.screen_w


def compute_crt_geometry(
    total_w: int,
    screen_h: int | None = None,
    *,
    max_total_h: int | None = None,
) -> CRTGeometry:
    """Compute proportional CRT monitor geometry.

    When ``screen_h`` is omitted (default), uses an authentic 4:3 CRT screen
    aspect ratio (``screen_h = round(screen_w * 3 / 4)``).
    """
    w = max(300, int(total_w))
    if w % 2 == 1:
        w -= 1
    scale = max(0.55, min(1.35, w / 800.0))

    desk_x = max(5, int(round(8 * scale)))
    desk_top = max(4, int(round(6 * scale)))
    desk_bot = max(4, int(round(6 * scale)))
    stand_h = max(10, int(round(16 * scale)))

    bezel_side = max(20, int(round(34 * scale)))
    bezel_top = max(18, int(round(30 * scale)))
    bezel_bottom = max(40, int(round(56 * scale)))

    outer_r = max(10, int(round(16 * scale)))
    tube_r = max(6, int(round(10 * scale)))

    body_x = desk_x
    body_y = desk_top
    body_w = w - 2 * desk_x

    screen_x = body_x + bezel_side
    screen_y = body_y + bezel_top
    screen_w = max(160, body_w - 2 * bezel_side)

    vert_chrome = desk_top + bezel_top + bezel_bottom + stand_h + desk_bot
    if screen_h is None:
        eff_screen_h = max(120, int(round(screen_w * 3.0 / 4.0)))
    else:
        eff_screen_h = max(120, int(screen_h))
    if max_total_h is not None:
        max_h = max(160, int(max_total_h))
        if eff_screen_h + vert_chrome > max_h:
            # Keep bezel slightly tighter if max_total_h is very constrained
            avail_for_screen = max_h - vert_chrome
            if avail_for_screen < 120:
                bezel_top = max(12, bezel_top // 2)
                bezel_bottom = max(26, int(bezel_bottom * 0.65))
                stand_h = max(6, stand_h // 2)
                screen_y = body_y + bezel_top
                vert_chrome = desk_top + bezel_top + bezel_bottom + stand_h + desk_bot
            eff_screen_h = max(80, max_h - vert_chrome)

    body_h = bezel_top + eff_screen_h + bezel_bottom
    total_h = desk_top + body_h + stand_h + desk_bot
    # Keep total_h even for H.264 yuv420p video encoding compatibility
    if total_h % 2 == 1:
        if max_total_h is not None and total_h >= int(max_total_h):
            eff_screen_h = max(80, eff_screen_h - 1)
        else:
            eff_screen_h += 1
        body_h = bezel_top + eff_screen_h + bezel_bottom
        total_h = desk_top + body_h + stand_h + desk_bot

    return CRTGeometry(
        total_w=w,
        total_h=total_h,
        desk_x=desk_x,
        desk_top=desk_top,
        desk_bot=desk_bot,
        stand_h=stand_h,
        body_x=body_x,
        body_y=body_y,
        body_w=body_w,
        body_h=body_h,
        outer_r=outer_r,
        bezel_side=bezel_side,
        bezel_top=bezel_top,
        bezel_bottom=bezel_bottom,
        screen_x=screen_x,
        screen_y=screen_y,
        screen_w=screen_w,
        screen_h=eff_screen_h,
        tube_r=tube_r,
    )


def compute_crt_4_3_geometry(
    total_w: int,
    *,
    max_total_h: int | None = None,
) -> CRTGeometry:
    """Compute strict 4:3 CRT monitor geometry for the given total width."""
    return compute_crt_geometry(total_w, screen_h=None, max_total_h=max_total_h)


def build_crt_monitor_svg(geo: CRTGeometry) -> str:
    """Generate a rich, parametric vintage beige CRT monitor SVG shell.

    The inner glass aperture is left dark/recessed so the rendered Windows XP
    desktop screen can be composited cleanly into (screen_x, screen_y, screen_w, screen_h).
    """
    w = geo.total_w
    h = geo.total_h
    bx, by, bw, bh = geo.body_x, geo.body_y, geo.body_w, geo.body_h
    sx, sy, sw, sh = geo.screen_x, geo.screen_y, geo.screen_w, geo.screen_h
    r = geo.outer_r
    tr = geo.tube_r

    # Recessed outer bevel frame coordinates around the screen
    chamfer = max(8, min(14, int(geo.bezel_side * 0.42)))
    gasket = max(4, min(7, int(geo.bezel_side * 0.20)))

    cx1 = sx - chamfer - gasket
    cy1 = sy - chamfer - gasket
    cx2 = sx + sw + chamfer + gasket
    cy2 = sy + sh + chamfer + gasket

    gx1 = sx - gasket
    gy1 = sy - gasket
    gx2 = sx + sw + gasket
    gy2 = sy + sh + gasket
    gw = gx2 - gx1
    gh = gy2 - gy1

    # Pedestal / swivel stand geometry at bottom center
    stand_top_y = by + bh - 2
    neck_w = int(bw * 0.36)
    neck_x = bx + (bw - neck_w) // 2
    foot_w = int(bw * 0.56)
    foot_x = bx + (bw - foot_w) // 2
    foot_y = stand_top_y + max(4, geo.stand_h // 2)
    foot_h = max(6, geo.stand_h - max(3, geo.stand_h // 3))

    # Chin layout coordinates
    chin_y = cy2 + 2
    chin_h = max(26, (by + bh) - chin_y - 4)
    chin_mid_y = chin_y + chin_h * 0.48

    # Top subtle louver vents
    vent_lines: list[str] = []
    vent_y = by + max(5, int(geo.bezel_top * 0.26))
    vent_w = max(42, int(bw * 0.14))
    for side_x in (bx + r + 14, bx + bw - r - 14 - vent_w):
        for i in range(3):
            vy = vent_y + i * 3
            vent_lines.append(
                f'<line x1="{side_x}" y1="{vy}" x2="{side_x + vent_w}" y2="{vy}" '
                f'stroke="#9e9581" stroke-width="1.2" stroke-linecap="round" opacity="0.65"/>'
            )
            vent_lines.append(
                f'<line x1="{side_x}" y1="{vy + 1.1}" x2="{side_x + vent_w}" y2="{vy + 1.1}" '
                f'stroke="#f0ebdc" stroke-width="0.9" stroke-linecap="round" opacity="0.65"/>'
            )
    vents_svg = "\n    ".join(vent_lines)

    # TCO'99 style micro compliance badge on left of chin
    tco_x = sx + 2
    tco_w = 38
    tco_h = 15
    tco_y = chin_mid_y - tco_h / 2

    # Brand nameplate in center of chin
    brand_cx = w / 2.0
    brand_font = max(10, min(13, int(chin_h * 0.34)))
    model_font = max(7, min(8, int(chin_h * 0.22)))
    plate_w = max(130, int(brand_font * 11.0))
    plate_h = max(22, int(chin_h * 0.72))
    plate_x = brand_cx - plate_w / 2.0
    plate_y = chin_mid_y - plate_h / 2.0

    # OSD buttons + Power button + Green LED on right side of chin
    led_r = max(3.2, min(4.6, chin_h * 0.115))
    led_cx = sx + sw - 6
    led_cy = chin_mid_y

    pwr_r = max(6.5, min(8.8, chin_h * 0.23))
    pwr_cx = led_cx - led_r - pwr_r - 11
    pwr_cy = chin_mid_y

    # 4 OSD tactile buttons to the left of power button
    btn_w = max(14, min(19, int(chin_h * 0.46)))
    btn_h = max(6.5, min(8.5, int(chin_h * 0.24)))
    btn_gap = 6
    osd_right = pwr_cx - pwr_r - 16
    osd_labels = ("MENU", "-", "+", "AUTO")
    osd_parts: list[str] = []
    for idx, lbl in enumerate(osd_labels):
        rev_idx = len(osd_labels) - 1 - idx
        bx_btn = osd_right - (rev_idx + 1) * btn_w - rev_idx * btn_gap
        by_btn = chin_mid_y - btn_h / 2.0 - 3.0
        osd_parts.append(
            f'<rect x="{bx_btn - 1:.1f}" y="{by_btn - 1:.1f}" width="{btn_w + 2:.1f}" '
            f'height="{btn_h + 2:.1f}" rx="2.5" fill="#8b826f"/>'
        )
        osd_parts.append(
            f'<rect x="{bx_btn:.1f}" y="{by_btn:.1f}" width="{btn_w:.1f}" '
            f'height="{btn_h:.1f}" rx="2" fill="url(#osdBtnGrad)" stroke="#f1ecde" stroke-width="0.6"/>'
        )
        osd_parts.append(
            f'<text x="{bx_btn + btn_w / 2:.1f}" y="{by_btn + btn_h + 7.2:.1f}" '
            f'text-anchor="middle" font-family="Liberation Sans, DejaVu Sans, sans-serif" '
            f'font-size="6.0" font-weight="700" fill="#5e5749" letter-spacing="0.3">{lbl}</text>'
        )
    osd_svg = "\n    ".join(osd_parts)

    # Molded casing seam inset
    seam = 6

    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <!-- Dark desk studio backdrop -->
    <radialGradient id="deskBg" cx="50%" cy="42%" r="72%">
      <stop offset="0%" stop-color="#262421"/>
      <stop offset="65%" stop-color="#181614"/>
      <stop offset="100%" stop-color="#0f0e0d"/>
    </radialGradient>

    <!-- Warm 2001 vintage beige ABS CRT plastic housing -->
    <linearGradient id="beigeBody" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ebe5d3"/>
      <stop offset="18%" stop-color="#ddd6c2"/>
      <stop offset="55%" stop-color="#cfc7b0"/>
      <stop offset="88%" stop-color="#bfb69e"/>
      <stop offset="100%" stop-color="#ada48b"/>
    </linearGradient>

    <!-- Top ambient sheen on front bezel -->
    <linearGradient id="bezelSheen" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="0.34"/>
      <stop offset="10%" stop-color="#ffffff" stop-opacity="0.06"/>
      <stop offset="88%" stop-color="#000000" stop-opacity="0.0"/>
      <stop offset="100%" stop-color="#3a3428" stop-opacity="0.22"/>
    </linearGradient>

    <!-- Stand neck and swivel base gradients -->
    <linearGradient id="standNeck" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#655e50"/>
      <stop offset="45%" stop-color="#8c8370"/>
      <stop offset="100%" stop-color="#5d574a"/>
    </linearGradient>
    <linearGradient id="standFoot" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#d5cdb9"/>
      <stop offset="50%" stop-color="#bbb29a"/>
      <stop offset="100%" stop-color="#8a816e"/>
    </linearGradient>

    <!-- Chamfered inner bezel slopes (3D overhead studio lighting) -->
    <linearGradient id="slopeTop" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#9e9580"/>
      <stop offset="100%" stop-color="#706958"/>
    </linearGradient>
    <linearGradient id="slopeLeft" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#b8af99"/>
      <stop offset="100%" stop-color="#8b836f"/>
    </linearGradient>
    <linearGradient id="slopeBottom" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#c4bba5"/>
      <stop offset="45%" stop-color="#e5dfd0"/>
      <stop offset="100%" stop-color="#ece6d6"/>
    </linearGradient>
    <linearGradient id="slopeRight" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#bdb49f"/>
      <stop offset="100%" stop-color="#ddd6c3"/>
    </linearGradient>

    <!-- Dark tube rubber surround -->
    <linearGradient id="tubeGasket" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#191817"/>
      <stop offset="50%" stop-color="#262422"/>
      <stop offset="100%" stop-color="#35322e"/>
    </linearGradient>

    <!-- Metallic recessed brand nameplate -->
    <linearGradient id="plateGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#b9b19c"/>
      <stop offset="18%" stop-color="#d8d1be"/>
      <stop offset="82%" stop-color="#ccc4af"/>
      <stop offset="100%" stop-color="#ece6d6"/>
    </linearGradient>

    <!-- OSD button face -->
    <linearGradient id="osdBtnGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#e8e2d1"/>
      <stop offset="65%" stop-color="#cbc3ae"/>
      <stop offset="100%" stop-color="#b3aa93"/>
    </linearGradient>

    <!-- Power button face -->
    <radialGradient id="pwrBtnGrad" cx="35%" cy="30%" r="70%">
      <stop offset="0%" stop-color="#efeade"/>
      <stop offset="60%" stop-color="#cbc2ac"/>
      <stop offset="100%" stop-color="#9e9580"/>
    </radialGradient>

    <!-- Phosphor green Power LED + glow -->
    <radialGradient id="ledCore" cx="35%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#caffb8"/>
      <stop offset="35%" stop-color="#45f52f"/>
      <stop offset="78%" stop-color="#12a30a"/>
      <stop offset="100%" stop-color="#074d04"/>
    </radialGradient>
    <radialGradient id="ledHalo" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#48ff38" stop-opacity="0.62"/>
      <stop offset="45%" stop-color="#2de01e" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#1fbf11" stop-opacity="0.0"/>
    </radialGradient>
  </defs>

  <!-- Studio desk backdrop -->
  <rect x="0" y="0" width="{w}" height="{h}" fill="url(#deskBg)"/>

  <!-- Soft cast shadow under monitor stand -->
  <ellipse cx="{w / 2:.1f}" cy="{h - max(3, geo.desk_bot // 2):.1f}" rx="{foot_w * 0.56:.1f}" ry="{max(4, geo.desk_bot):.1f}" fill="#000000" opacity="0.65"/>

  <!-- Monitor swivel stand neck & base -->
  <path d="M {neck_x} {stand_top_y} L {neck_x + neck_w} {stand_top_y} L {neck_x + neck_w - 8} {foot_y + 2} L {neck_x + 8} {foot_y + 2} Z" fill="url(#standNeck)"/>
  <rect x="{foot_x}" y="{foot_y}" width="{foot_w}" height="{foot_h}" rx="4" fill="url(#standFoot)" stroke="#6e6656" stroke-width="1"/>
  <line x1="{foot_x + 6}" y1="{foot_y + 1.5}" x2="{foot_x + foot_w - 6}" y2="{foot_y + 1.5}" stroke="#ebe5d5" stroke-width="1" opacity="0.6"/>

  <!-- Drop shadow behind CRT chassis -->
  <rect x="{bx + 2}" y="{by + 4}" width="{bw}" height="{bh}" rx="{r}" fill="#000000" opacity="0.48"/>

  <!-- Main Beige CRT Monitor Chassis -->
  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="{r}" fill="url(#beigeBody)" stroke="#6b6354" stroke-width="1.5"/>
  <rect x="{bx + 1}" y="{by + 1}" width="{bw - 2}" height="{bh - 2}" rx="{max(4, r - 1)}" fill="url(#bezelSheen)"/>

  <!-- Top-left crisp molded plastic edge highlight -->
  <path d="M {bx + r} {by + 1.5} L {bx + bw - r} {by + 1.5}" stroke="#f7f3e8" stroke-width="1.4" opacity="0.8"/>
  <path d="M {bx + 1.5} {by + r} L {bx + 1.5} {by + bh - r}" stroke="#f0eadb" stroke-width="1.2" opacity="0.55"/>

  <!-- Subtle outer molded fascia contour seam -->
  <rect x="{bx + seam}" y="{by + seam}" width="{bw - seam * 2}" height="{bh - seam * 2}" rx="{max(4, r - 4)}" fill="none" stroke="#9e9682" stroke-width="1" opacity="0.52"/>
  <rect x="{bx + seam + 1}" y="{by + seam + 1}" width="{bw - seam * 2 - 2}" height="{bh - seam * 2 - 2}" rx="{max(4, r - 5)}" fill="none" stroke="#f2ede0" stroke-width="0.9" opacity="0.55"/>

  <!-- Subtle top ventilation grooves -->
  {vents_svg}

  <!-- Deep 4-sided 3D chamfered recessed bezel sloping toward CRT glass -->
  <!-- Top slope -->
  <polygon points="{cx1},{cy1} {cx2},{cy1} {gx2},{gy1} {gx1},{gy1}" fill="url(#slopeTop)"/>
  <!-- Left slope -->
  <polygon points="{cx1},{cy1} {gx1},{gy1} {gx1},{gy2} {cx1},{cy2}" fill="url(#slopeLeft)"/>
  <!-- Bottom slope -->
  <polygon points="{cx1},{cy2} {gx1},{gy2} {gx2},{gy2} {cx2},{cy2}" fill="url(#slopeBottom)"/>
  <!-- Right slope -->
  <polygon points="{cx2},{cy1} {cx2},{cy2} {gx2},{gy2} {gx2},{gy1}" fill="url(#slopeRight)"/>

  <!-- Crisp chamfer crease lines -->
  <rect x="{cx1}" y="{cy1}" width="{cx2 - cx1}" height="{cy2 - cy1}" rx="4" fill="none" stroke="#857c69" stroke-width="1" opacity="0.75"/>
  <line x1="{cx1 + 1}" y1="{cy2 + 1}" x2="{cx2}" y2="{cy2 + 1}" stroke="#f4efe2" stroke-width="1.1" opacity="0.8"/>
  <line x1="{cx2 + 1}" y1="{cy1 + 1}" x2="{cx2 + 1}" y2="{cy2}" stroke="#ebe5d5" stroke-width="1" opacity="0.7"/>

  <!-- Inner dark charcoal CRT tube gasket -->
  <rect x="{gx1}" y="{gy1}" width="{gw}" height="{gh}" rx="{tr + 3}" fill="url(#tubeGasket)" stroke="#11100f" stroke-width="1.2"/>

  <!-- Dark CRT glass cavity (Windows XP screen gets composited here) -->
  <rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="{tr}" fill="#0a0c10"/>

  <!-- === MONITOR CHIN DETAILS === -->

  <!-- Left: Vintage TCO'99-style compliance badge sticker -->
  <g>
    <rect x="{tco_x:.1f}" y="{tco_y:.1f}" width="{tco_w}" height="{tco_h}" rx="2" fill="#e8e5da" stroke="#99917e" stroke-width="0.9"/>
    <rect x="{tco_x + 2.5:.1f}" y="{tco_y + 2.5:.1f}" width="3.5" height="{tco_h - 5}" fill="#1b75bc"/>
    <rect x="{tco_x + 6.5:.1f}" y="{tco_y + 2.5:.1f}" width="2.5" height="{tco_h - 5}" fill="#39b54a"/>
    <text x="{tco_x + 24:.1f}" y="{tco_y + 10.6:.1f}" text-anchor="middle" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="7.2" font-weight="700" fill="#2d3138">TCO'99</text>
  </g>

  <!-- Center: Embossed Metallic Brand Nameplate -->
  <g>
    <rect x="{plate_x:.1f}" y="{plate_y:.1f}" width="{plate_w:.1f}" height="{plate_h:.1f}" rx="3" fill="url(#plateGrad)" stroke="#9a917d" stroke-width="0.9"/>
    <line x1="{plate_x + 3:.1f}" y1="{plate_y + plate_h + 0.8:.1f}" x2="{plate_x + plate_w - 3:.1f}" y2="{plate_y + plate_h + 0.8:.1f}" stroke="#f4efe2" stroke-width="0.9" opacity="0.8"/>
    <text x="{brand_cx:.1f}" y="{plate_y + plate_h * 0.50:.1f}" text-anchor="middle" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="{brand_font}" font-weight="700" letter-spacing="2.2" fill="#f5f1e4" opacity="0.65">P-IV BOTTI</text>
    <text x="{brand_cx:.1f}" y="{plate_y + plate_h * 0.47:.1f}" text-anchor="middle" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="{brand_font}" font-weight="700" letter-spacing="2.2" fill="#3a3730">P-IV BOTTI</text>
    <text x="{brand_cx:.1f}" y="{plate_y + plate_h * 0.83:.1f}" text-anchor="middle" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="{model_font}" font-weight="700" letter-spacing="1.4" fill="#635d50">TRINITRON XP-17</text>
  </g>

  <!-- Right: Tactile OSD control buttons -->
  <g>
    {osd_svg}
  </g>

  <!-- Right: Recessed circular Power Button -->
  <g>
    <circle cx="{pwr_cx:.1f}" cy="{pwr_cy:.1f}" r="{pwr_r + 1.8:.1f}" fill="#847b68"/>
    <circle cx="{pwr_cx:.1f}" cy="{pwr_cy:.1f}" r="{pwr_r:.1f}" fill="url(#pwrBtnGrad)" stroke="#efe9db" stroke-width="0.8"/>
    <!-- Tiny power glyph -->
    <path d="M {pwr_cx - 2.6:.1f} {pwr_cy - 1.8:.1f} A 3.4 3.4 0 1 0 {pwr_cx + 2.6:.1f} {pwr_cy - 1.8:.1f}" fill="none" stroke="#4f4a3f" stroke-width="1.2" stroke-linecap="round"/>
    <line x1="{pwr_cx:.1f}" y1="{pwr_cy - 3.9:.1f}" x2="{pwr_cx:.1f}" y2="{pwr_cy - 0.6:.1f}" stroke="#4f4a3f" stroke-width="1.2" stroke-linecap="round"/>
  </g>

  <!-- Far Right: Glowing Green Power LED -->
  <g>
    <circle cx="{led_cx:.1f}" cy="{led_cy:.1f}" r="{led_r * 3.4:.1f}" fill="url(#ledHalo)"/>
    <circle cx="{led_cx:.1f}" cy="{led_cy:.1f}" r="{led_r + 1.1:.1f}" fill="#595346"/>
    <circle cx="{led_cx:.1f}" cy="{led_cy:.1f}" r="{led_r:.1f}" fill="url(#ledCore)"/>
    <circle cx="{led_cx - led_r * 0.30:.1f}" cy="{led_cy - led_r * 0.30:.1f}" r="{max(0.9, led_r * 0.28):.1f}" fill="#ffffff" opacity="0.85"/>
  </g>
</svg>
'''


def build_crt_glass_overlay_svg(geo: CRTGeometry) -> str:
    """Build a translucent curved-glass inner shadow + subtle specular glare overlay SVG."""
    sw, sh, tr = geo.screen_w, geo.screen_h, geo.tube_r
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">
  <defs>
    <!-- Top & bottom recessed bezel overhang shadows -->
    <linearGradient id="innerShadowTop" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#000000" stop-opacity="0.46"/>
      <stop offset="28%" stop-color="#000000" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#000000" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="innerShadowBottom" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" stop-color="#000000" stop-opacity="0.34"/>
      <stop offset="35%" stop-color="#000000" stop-opacity="0.08"/>
      <stop offset="100%" stop-color="#000000" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="innerShadowLeft" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#000000" stop-opacity="0.34"/>
      <stop offset="35%" stop-color="#000000" stop-opacity="0.08"/>
      <stop offset="100%" stop-color="#000000" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="innerShadowRight" x1="100%" y1="0%" x2="0%" y2="0%">
      <stop offset="0%" stop-color="#000000" stop-opacity="0.30"/>
      <stop offset="35%" stop-color="#000000" stop-opacity="0.07"/>
      <stop offset="100%" stop-color="#000000" stop-opacity="0.0"/>
    </linearGradient>

    <!-- Subtle curved glass top-left reflection sheen -->
    <linearGradient id="glassGlare" x1="0%" y1="0%" x2="65%" y2="85%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="0.08"/>
      <stop offset="38%" stop-color="#ffffff" stop-opacity="0.03"/>
      <stop offset="100%" stop-color="#ffffff" stop-opacity="0.0"/>
    </linearGradient>

    <clipPath id="tubeClip">
      <rect x="0" y="0" width="{sw}" height="{sh}" rx="{tr}" ry="{tr}"/>
    </clipPath>
  </defs>

  <g clip-path="url(#tubeClip)">
    <!-- Subtle diagonal curved glass reflection -->
    <path d="M 0 0 L {sw * 0.72:.1f} 0 Q {sw * 0.34:.1f} {sh * 0.22:.1f} 0 {sh * 0.42:.1f} Z" fill="url(#glassGlare)"/>

    <!-- Inner tube edge overhang shadows -->
    <rect x="0" y="0" width="{sw}" height="18" fill="url(#innerShadowTop)"/>
    <rect x="0" y="{sh - 14}" width="{sw}" height="14" fill="url(#innerShadowBottom)"/>
    <rect x="0" y="0" width="14" height="{sh}" fill="url(#innerShadowLeft)"/>
    <rect x="{sw - 14}" y="0" width="14" height="{sh}" fill="url(#innerShadowRight)"/>

    <!-- Crisp dark tube seal rim -->
    <rect x="0.5" y="0.5" width="{sw - 1}" height="{sh - 1}" rx="{tr}" ry="{tr}" fill="none" stroke="#08090c" stroke-width="1.5" opacity="0.72"/>
  </g>
</svg>
'''


@functools.lru_cache(maxsize=1)
def _find_rsvg_convert() -> str | None:
    return shutil.which("rsvg-convert")


@functools.lru_cache(maxsize=32)
def _rasterize_svg_cached(svg_xml: str, width: int, height: int) -> bytes | None:
    rsvg = _find_rsvg_convert()
    if not rsvg:
        return None
    try:
        proc = subprocess.run(
            [rsvg, "-w", str(width), "-h", str(height), "-f", "png"],
            input=svg_xml.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=True,
        )
        return proc.stdout
    except Exception as exc:
        LOGGER.warning("rsvg-convert failed, falling back to PIL CRT bezel: %s", exc)
        return None


def _rasterize_svg(svg_xml: str, width: int, height: int) -> Image.Image | None:
    png_bytes = _rasterize_svg_cached(svg_xml, width, height)
    if not png_bytes:
        return None
    try:
        with Image.open(BytesIO(png_bytes)) as img:
            return img.convert("RGBA")
    except Exception:
        return None


def _interp_stops(
    t: np.ndarray,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
) -> np.ndarray:
    """Interpolate RGB (H, W, 3) float32 array from normalized coordinate field t in [0, 1]."""
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    r = np.interp(t, pos, [s[1][0] for s in stops])
    g = np.interp(t, pos, [s[1][1] for s in stops])
    b = np.interp(t, pos, [s[1][2] for s in stops])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _linear_grad_image(
    width: int,
    height: int,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
    direction: str = "vertical",
) -> Image.Image:
    w, h = max(1, int(width)), max(1, int(height))
    if direction == "horizontal":
        t = np.broadcast_to(np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :], (h, w))
    elif direction == "diagonal":
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        t = 0.5 * (xx + yy)
    else:
        t = np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w))
    return Image.fromarray(_interp_stops(t, stops), mode="RGB")


def _draw_rounded_outline_aa(
    base: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    radius: int,
    color: tuple[int, int, int, int],
    stroke: int = 1,
) -> None:
    """Draw a smooth 2x supersampled anti-aliased rounded rectangle outline onto RGBA base."""
    if w <= 2 or h <= 2:
        return
    outer = _rounded_rect_alpha_mask(w, h, radius)
    inner_w = max(0, w - 2 * stroke)
    inner_h = max(0, h - 2 * stroke)
    if inner_w > 0 and inner_h > 0:
        inner = _rounded_rect_alpha_mask(inner_w, inner_h, max(0, radius - stroke))
        outer_arr = np.asarray(outer, dtype=np.int16).copy()
        inner_arr = np.asarray(inner, dtype=np.int16)
        outer_arr[stroke : stroke + inner_h, stroke : stroke + inner_w] = np.clip(
            outer_arr[stroke : stroke + inner_h, stroke : stroke + inner_w] - inner_arr,
            0,
            255,
        )
        ring_alpha = (outer_arr.astype(np.float32) * (color[3] / 255.0)).astype(np.uint8)
    else:
        ring_alpha = (np.asarray(outer, dtype=np.float32) * (color[3] / 255.0)).astype(np.uint8)

    layer = Image.new("RGBA", (w, h), (color[0], color[1], color[2], 255))
    layer.putalpha(Image.fromarray(ring_alpha, mode="L"))
    base.alpha_composite(layer, (x, y))


def _draw_tracked_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: float = 1.5,
) -> None:
    """Draw horizontally tracked text centered at (cx, cy)."""
    if not text:
        return
    widths = [draw.textbbox((0, 0), ch, font=font)[2] - draw.textbbox((0, 0), ch, font=font)[0] for ch in text]
    # Preserve sensible space width
    space_w = max(3, int(draw.textbbox((0, 0), "A", font=font)[2] * 0.55))
    widths = [space_w if ch == " " else max(1, w) for ch, w in zip(text, widths)]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    ref_b = draw.textbbox((0, 0), "ÄG", font=font)
    ink_h = ref_b[3] - ref_b[1]
    cursor_x = cx - total_w / 2.0
    top_y = cy - ink_h / 2.0 - ref_b[1]
    for ch, cw in zip(text, widths):
        if ch != " ":
            cb = draw.textbbox((0, 0), ch, font=font)
            draw.text((cursor_x - cb[0], top_y), ch, font=font, fill=fill)
        cursor_x += cw + tracking


@functools.lru_cache(maxsize=32)
def _render_crt_bezel_pil_fallback(geo: CRTGeometry) -> Image.Image:
    """Zero-dependency Pillow + NumPy CRT monitor renderer matching the SVG 1:1."""
    w, h = geo.total_w, geo.total_h
    bx, by, bw, bh = geo.body_x, geo.body_y, geo.body_w, geo.body_h
    sx, sy, sw, sh = geo.screen_x, geo.screen_y, geo.screen_w, geo.screen_h
    r = geo.outer_r
    tr = geo.tube_r

    chamfer = max(8, min(14, int(geo.bezel_side * 0.42)))
    gasket = max(4, min(7, int(geo.bezel_side * 0.20)))
    cx1 = sx - chamfer - gasket
    cy1 = sy - chamfer - gasket
    cx2 = sx + sw + chamfer + gasket
    cy2 = sy + sh + chamfer + gasket
    gx1 = sx - gasket
    gy1 = sy - gasket
    gx2 = sx + sw + gasket
    gy2 = sy + sh + gasket
    gw = gx2 - gx1
    gh = gy2 - gy1

    # 1. Radial dark desk studio backdrop
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    dist = np.sqrt(((xx - 0.50) / 0.72) ** 2 + ((yy - 0.42) / 0.72) ** 2)
    bg_rgb = _interp_stops(
        np.clip(dist, 0.0, 1.0),
        (
            (0.00, (38, 36, 33)),
            (0.65, (24, 22, 20)),
            (1.00, (15, 14, 13)),
        ),
    )
    img = Image.fromarray(bg_rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(img)

    # 2. Monitor swivel stand cast shadow, neck & foot
    stand_top_y = by + bh - 2
    neck_w = int(bw * 0.36)
    neck_x = bx + (bw - neck_w) // 2
    foot_w = int(bw * 0.56)
    foot_x = bx + (bw - foot_w) // 2
    foot_y = stand_top_y + max(4, geo.stand_h // 2)
    foot_h = max(6, geo.stand_h - max(3, geo.stand_h // 3))

    sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh_d = ImageDraw.Draw(sh_layer)
    shadow_rx = int(foot_w * 0.56)
    shadow_ry = max(4, geo.desk_bot)
    shadow_cy = h - max(3, geo.desk_bot // 2)
    sh_d.ellipse(
        [(w // 2 - shadow_rx, shadow_cy - shadow_ry), (w // 2 + shadow_rx, shadow_cy + shadow_ry)],
        fill=(0, 0, 0, 165),
    )
    img.alpha_composite(sh_layer)

    neck_h = max(2, (foot_y + 2) - stand_top_y)
    neck_grad = _linear_grad_image(
        neck_w,
        neck_h,
        ((0.0, (101, 94, 80)), (0.45, (140, 131, 112)), (1.0, (93, 87, 74))),
        "vertical",
    )
    neck_mask = Image.new("L", (neck_w, neck_h), 0)
    ImageDraw.Draw(neck_mask).polygon(
        [(0, 0), (neck_w - 1, 0), (neck_w - 9, neck_h - 1), (8, neck_h - 1)],
        fill=255,
    )
    img.paste(neck_grad.convert("RGBA"), (neck_x, stand_top_y), mask=neck_mask)

    foot_grad = _linear_grad_image(
        foot_w,
        foot_h,
        ((0.0, (213, 205, 185)), (0.50, (187, 178, 154)), (1.0, (138, 129, 110))),
        "vertical",
    )
    foot_mask = _rounded_rect_alpha_mask(foot_w, foot_h, 4)
    img.paste(foot_grad.convert("RGBA"), (foot_x, foot_y), mask=foot_mask)
    _draw_rounded_outline_aa(img, foot_x, foot_y, foot_w, foot_h, 4, (110, 102, 86, 255), stroke=1)
    draw = ImageDraw.Draw(img)
    draw.line([(foot_x + 6, foot_y + 1), (foot_x + foot_w - 6, foot_y + 1)], fill=(235, 229, 213, 160), width=1)

    # 3. Drop shadow behind main CRT chassis
    body_mask = _rounded_rect_alpha_mask(bw, bh, r)
    body_shadow = Image.new("RGBA", (bw, bh), (0, 0, 0, 122))
    sh_alpha = (np.asarray(body_mask, dtype=np.float32) * (122.0 / 255.0)).astype(np.uint8)
    body_shadow.putalpha(Image.fromarray(sh_alpha, mode="L"))
    img.alpha_composite(body_shadow, (min(w - bw, bx + 2), min(h - bh, by + 4)))

    # 4. Main Beige CRT Chassis (diagonal gradient + vertical studio sheen)
    beige_img = _linear_grad_image(
        bw,
        bh,
        (
            (0.00, (235, 229, 211)),
            (0.18, (221, 214, 194)),
            (0.55, (207, 199, 176)),
            (0.88, (191, 182, 158)),
            (1.00, (173, 164, 139)),
        ),
        "diagonal",
    )
    b_arr = np.asarray(beige_img, dtype=np.float32)
    by_norm = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
    # Top highlight sheen & bottom ambient darkening
    top_sheen = np.interp(by_norm, [0.0, 0.10, 0.25, 1.0], [0.34, 0.06, 0.0, 0.0])[:, :, None]
    bot_shade = np.interp(by_norm, [0.0, 0.86, 1.0], [0.0, 0.0, 0.22])[:, :, None]
    b_arr = b_arr * (1.0 - top_sheen) + 255.0 * top_sheen
    b_arr = b_arr * (1.0 - bot_shade) + np.array([58.0, 52.0, 40.0], dtype=np.float32) * bot_shade
    np.clip(b_arr, 0.0, 255.0, out=b_arr)
    beige_rgba = Image.fromarray(b_arr.astype(np.uint8), mode="RGB").convert("RGBA")
    img.paste(beige_rgba, (bx, by), mask=body_mask)

    # Outer chassis border & molded plastic highlights
    _draw_rounded_outline_aa(img, bx, by, bw, bh, r, (107, 99, 84, 255), stroke=2)
    draw = ImageDraw.Draw(img)
    draw.line([(bx + r, by + 2), (bx + bw - r, by + 2)], fill=(247, 243, 232, 205), width=1)
    draw.line([(bx + 2, by + r), (bx + 2, by + bh - r)], fill=(240, 234, 219, 145), width=1)

    # Molded casing contour seam
    seam = 6
    _draw_rounded_outline_aa(
        img, bx + seam, by + seam, bw - seam * 2, bh - seam * 2, max(4, r - 4), (158, 150, 130, 132), stroke=1
    )
    _draw_rounded_outline_aa(
        img,
        bx + seam + 1,
        by + seam + 1,
        bw - seam * 2 - 2,
        bh - seam * 2 - 2,
        max(4, r - 5),
        (242, 237, 224, 140),
        stroke=1,
    )

    # Top subtle ventilation grooves
    draw = ImageDraw.Draw(img)
    vent_y = by + max(5, int(geo.bezel_top * 0.26))
    vent_w = max(42, int(bw * 0.14))
    for side_x in (bx + r + 14, bx + bw - r - 14 - vent_w):
        for i in range(3):
            vy = vent_y + i * 3
            draw.line([(side_x, vy), (side_x + vent_w, vy)], fill=(158, 149, 129, 170), width=1)
            draw.line([(side_x, vy + 1), (side_x + vent_w, vy + 1)], fill=(240, 235, 220, 165), width=1)

    # 5. Deep 4-sided 3D chamfered recessed bezel slopes
    c_w = cx2 - cx1
    c_h = cy2 - cy1

    def _paste_slope(
        pts: list[tuple[int, int]],
        stops: tuple[tuple[float, tuple[int, int, int]], ...],
        direction: str,
        rx: int,
        ry: int,
        rw: int,
        rh: int,
    ) -> None:
        if rw <= 0 or rh <= 0:
            return
        g_img = _linear_grad_image(rw, rh, stops, direction).convert("RGBA")
        m = Image.new("L", (rw, rh), 0)
        rel_pts = [(px - rx, py - ry) for px, py in pts]
        ImageDraw.Draw(m).polygon(rel_pts, fill=255)
        img.paste(g_img, (rx, ry), mask=m)

    _paste_slope(
        [(cx1, cy1), (cx2, cy1), (gx2, gy1), (gx1, gy1)],
        ((0.0, (158, 149, 128)), (1.0, (112, 105, 88))),
        "vertical",
        cx1,
        cy1,
        c_w,
        gy1 - cy1 + 1,
    )
    _paste_slope(
        [(cx1, cy1), (gx1, gy1), (gx1, gy2), (cx1, cy2)],
        ((0.0, (184, 175, 153)), (1.0, (139, 131, 111))),
        "horizontal",
        cx1,
        cy1,
        gx1 - cx1 + 1,
        c_h,
    )
    _paste_slope(
        [(cx1, cy2), (gx1, gy2), (gx2, gy2), (cx2, cy2)],
        ((0.0, (196, 187, 165)), (0.45, (229, 223, 208)), (1.0, (236, 230, 214))),
        "vertical",
        cx1,
        gy2,
        c_w,
        cy2 - gy2 + 1,
    )
    _paste_slope(
        [(cx2, cy1), (cx2, cy2), (gx2, gy2), (gx2, gy1)],
        ((0.0, (189, 180, 159)), (1.0, (221, 214, 195))),
        "horizontal",
        gx2,
        cy1,
        cx2 - gx2 + 1,
        c_h,
    )

    _draw_rounded_outline_aa(img, cx1, cy1, c_w, c_h, 4, (133, 124, 105, 190), stroke=1)
    draw = ImageDraw.Draw(img)
    draw.line([(cx1 + 1, cy2 + 1), (cx2, cy2 + 1)], fill=(244, 239, 226, 205), width=1)
    draw.line([(cx2 + 1, cy1 + 1), (cx2 + 1, cy2)], fill=(235, 229, 213, 180), width=1)

    # 6. Dark charcoal CRT tube gasket + inner cavity
    gasket_grad = _linear_grad_image(
        gw,
        gh,
        ((0.0, (25, 24, 23)), (0.5, (38, 36, 34)), (1.0, (53, 50, 46))),
        "diagonal",
    ).convert("RGBA")
    gasket_mask = _rounded_rect_alpha_mask(gw, gh, tr + 3)
    img.paste(gasket_grad, (gx1, gy1), mask=gasket_mask)
    _draw_rounded_outline_aa(img, gx1, gy1, gw, gh, tr + 3, (17, 16, 15, 255), stroke=1)

    cavity = Image.new("RGBA", (sw, sh), (10, 12, 16, 255))
    img.paste(cavity, (sx, sy), mask=_rounded_rect_alpha_mask(sw, sh, tr))

    # 7. === MONITOR CHIN DETAILS ===
    chin_y = cy2 + 2
    chin_h = max(26, (by + bh) - chin_y - 4)
    chin_mid_y = chin_y + chin_h * 0.48
    draw = ImageDraw.Draw(img)

    # Left: Vintage TCO'99 micro compliance sticker
    tco_x = sx + 2
    tco_w = 38
    tco_h = 15
    tco_y = int(round(chin_mid_y - tco_h / 2.0))
    tco_box = Image.new("RGBA", (tco_w, tco_h), (232, 229, 218, 255))
    img.paste(tco_box, (tco_x, tco_y), mask=_rounded_rect_alpha_mask(tco_w, tco_h, 2))
    _draw_rounded_outline_aa(img, tco_x, tco_y, tco_w, tco_h, 2, (153, 145, 126, 255), stroke=1)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(tco_x + 3, tco_y + 3), (tco_x + 5, tco_y + tco_h - 3)], fill=(27, 117, 188, 255))
    draw.rectangle([(tco_x + 7, tco_y + 3), (tco_x + 8, tco_y + tco_h - 3)], fill=(57, 181, 74, 255))
    tco_font = _crt_font(7)
    _draw_tracked_centered_text(
        draw, tco_x + 23.5, tco_y + tco_h / 2.0, "TCO'99", tco_font, (45, 49, 56, 255), tracking=0.1
    )

    # Center: Embossed Metallic Brand Nameplate
    brand_cx = w / 2.0
    brand_font_sz = max(10, min(13, int(chin_h * 0.34)))
    model_font_sz = max(7, min(8, int(chin_h * 0.22)))
    plate_w = max(130, int(brand_font_sz * 11.0))
    plate_h = max(22, int(chin_h * 0.72))
    plate_x = int(round(brand_cx - plate_w / 2.0))
    plate_y = int(round(chin_mid_y - plate_h / 2.0))

    plate_grad = _linear_grad_image(
        plate_w,
        plate_h,
        (
            (0.00, (185, 177, 156)),
            (0.18, (216, 209, 190)),
            (0.82, (204, 196, 175)),
            (1.00, (236, 230, 214)),
        ),
        "vertical",
    ).convert("RGBA")
    img.paste(plate_grad, (plate_x, plate_y), mask=_rounded_rect_alpha_mask(plate_w, plate_h, 3))
    _draw_rounded_outline_aa(img, plate_x, plate_y, plate_w, plate_h, 3, (154, 145, 125, 255), stroke=1)
    draw = ImageDraw.Draw(img)
    draw.line(
        [(plate_x + 3, plate_y + plate_h), (plate_x + plate_w - 3, plate_y + plate_h)],
        fill=(244, 239, 226, 205),
        width=1,
    )

    b_font = _crt_font(brand_font_sz)
    m_font = _crt_font(model_font_sz)
    _draw_tracked_centered_text(
        draw, brand_cx, plate_y + plate_h * 0.34 + 1, "P-IV BOTTI", b_font, (245, 241, 228, 165), tracking=2.0
    )
    _draw_tracked_centered_text(
        draw, brand_cx, plate_y + plate_h * 0.34, "P-IV BOTTI", b_font, (58, 55, 48, 255), tracking=2.0
    )
    _draw_tracked_centered_text(
        draw, brand_cx, plate_y + plate_h * 0.75, "TRINITRON XP-17", m_font, (99, 93, 80, 255), tracking=1.2
    )

    # Right: OSD buttons + Power button + Glowing Green Power LED
    led_r = max(3.2, min(4.6, chin_h * 0.115))
    led_cx = float(sx + sw - 6)
    led_cy = chin_mid_y

    pwr_r = max(6.5, min(8.8, chin_h * 0.23))
    pwr_cx = led_cx - led_r - pwr_r - 11.0
    pwr_cy = chin_mid_y

    btn_w = max(14, min(19, int(chin_h * 0.46)))
    btn_h = max(7, min(9, int(round(chin_h * 0.24))))
    btn_gap = 6
    osd_right = pwr_cx - pwr_r - 16.0
    osd_labels = ("MENU", "-", "+", "AUTO")
    osd_font = _crt_font(7)
    osd_grad = _linear_grad_image(
        btn_w,
        btn_h,
        ((0.0, (232, 226, 209)), (0.65, (203, 195, 174)), (1.0, (179, 170, 147))),
        "vertical",
    ).convert("RGBA")
    osd_mask = _rounded_rect_alpha_mask(btn_w, btn_h, 2)
    well_mask = _rounded_rect_alpha_mask(btn_w + 2, btn_h + 2, 3)
    well_fill = Image.new("RGBA", (btn_w + 2, btn_h + 2), (139, 130, 111, 255))

    for idx, lbl in enumerate(osd_labels):
        rev_idx = len(osd_labels) - 1 - idx
        bx_btn = int(round(osd_right - (rev_idx + 1) * btn_w - rev_idx * btn_gap))
        by_btn = int(round(chin_mid_y - btn_h / 2.0 - 3.0))
        img.paste(well_fill, (bx_btn - 1, by_btn - 1), mask=well_mask)
        img.paste(osd_grad, (bx_btn, by_btn), mask=osd_mask)
        draw = ImageDraw.Draw(img)
        draw.line([(bx_btn + 1, by_btn), (bx_btn + btn_w - 2, by_btn)], fill=(241, 236, 222, 210), width=1)
        _draw_tracked_centered_text(
            draw, bx_btn + btn_w / 2.0, by_btn + btn_h + 5.0, lbl, osd_font, (94, 87, 73, 255), tracking=0.2
        )

    # Recessed circular Power Button (2x supersampled)
    pr_box = int(round((pwr_r + 3.0) * 2))
    pr_s = pr_box * 2
    p_layer = Image.new("RGBA", (pr_s, pr_s), (0, 0, 0, 0))
    py_g, px_g = np.mgrid[0:pr_s, 0:pr_s].astype(np.float32)
    pc = pr_s / 2.0
    p_dist = np.sqrt((px_g - pc) ** 2 + (py_g - pc) ** 2)
    # Recessed well ring
    well_r_s = (pwr_r + 1.8) * 2.0
    btn_r_s = pwr_r * 2.0
    p_arr = np.zeros((pr_s, pr_s, 4), dtype=np.uint8)
    well_m = p_dist <= well_r_s
    p_arr[well_m] = (132, 123, 104, 255)
    # Radial-lit button face
    g_dist = np.sqrt((px_g - (pc - btn_r_s * 0.25)) ** 2 + (py_g - (pc - btn_r_s * 0.30)) ** 2) / (btn_r_s * 1.35)
    btn_rgb = _interp_stops(
        np.clip(g_dist, 0.0, 1.0),
        ((0.0, (239, 234, 222)), (0.60, (203, 194, 172)), (1.0, (158, 149, 128))),
    )
    btn_m = p_dist <= btn_r_s
    p_arr[btn_m, :3] = btn_rgb[btn_m]
    p_arr[btn_m, 3] = 255
    p_layer = Image.fromarray(p_arr, mode="RGBA")
    pd = ImageDraw.Draw(p_layer)
    # Rim & power glyph
    pd.ellipse([(pc - btn_r_s, pc - btn_r_s), (pc + btn_r_s, pc + btn_r_s)], outline=(239, 233, 219, 210), width=2)
    glyph_r = 6.8
    pd.arc([(pc - glyph_r, pc - glyph_r), (pc + glyph_r, pc + glyph_r)], start=310, end=230, fill=(79, 74, 63, 255), width=2)
    pd.line([(pc, pc - glyph_r - 1.5), (pc, pc - 1.0)], fill=(79, 74, 63, 255), width=2)
    p_small = p_layer.resize((pr_box, pr_box), Image.LANCZOS)
    img.alpha_composite(p_small, (int(round(pwr_cx - pr_box / 2.0)), int(round(pwr_cy - pr_box / 2.0))))

    # Glowing Green Power LED + radial phosphor halo
    halo_r = int(round(led_r * 3.8))
    h_sz = halo_r * 2 + 1
    ly_g, lx_g = np.mgrid[0:h_sz, 0:h_sz].astype(np.float32)
    lc = halo_r
    l_dist = np.sqrt((lx_g - lc) ** 2 + (ly_g - lc) ** 2)
    halo_t = np.clip(l_dist / max(1.0, led_r * 3.4), 0.0, 1.0)
    halo_a = np.interp(halo_t, [0.0, 0.45, 1.0], [160.0, 56.0, 0.0])
    led_arr = np.zeros((h_sz, h_sz, 4), dtype=np.uint8)
    led_arr[:, :, 0] = 68
    led_arr[:, :, 1] = 245
    led_arr[:, :, 2] = 52
    led_arr[:, :, 3] = halo_a.astype(np.uint8)

    # Dark LED bezel ring
    ring_m = l_dist <= (led_r + 1.1)
    led_arr[ring_m] = (89, 83, 70, 255)

    # Bright phosphor green LED core
    core_dist = np.sqrt((lx_g - (lc - led_r * 0.25)) ** 2 + (ly_g - (lc - led_r * 0.25)) ** 2) / max(1.0, led_r * 1.25)
    core_rgb = _interp_stops(
        np.clip(core_dist, 0.0, 1.0),
        (
            (0.00, (202, 255, 184)),
            (0.35, (69, 245, 47)),
            (0.78, (18, 163, 10)),
            (1.00, (7, 77, 4)),
        ),
    )
    core_m = l_dist <= led_r
    led_arr[core_m, :3] = core_rgb[core_m]
    led_arr[core_m, 3] = 255

    # Tiny white specular glint
    glint_dist = np.sqrt((lx_g - (lc - led_r * 0.30)) ** 2 + (ly_g - (lc - led_r * 0.30)) ** 2)
    glint_m = glint_dist <= max(0.9, led_r * 0.28)
    led_arr[glint_m] = (255, 255, 255, 220)

    led_layer = Image.fromarray(led_arr, mode="RGBA")
    img.alpha_composite(led_layer, (int(round(led_cx - halo_r)), int(round(led_cy - halo_r))))
    return img


@functools.lru_cache(maxsize=32)
def _render_crt_glass_overlay_pil(geo: CRTGeometry) -> Image.Image:
    """Zero-dependency Pillow + NumPy curved CRT glass inner shadow & glare overlay."""
    sw, sh, tr = geo.screen_w, geo.screen_h, geo.tube_r
    yy = np.arange(sh, dtype=np.float32)[:, None]
    xx = np.arange(sw, dtype=np.float32)[None, :]

    # Subtle curved top-left glass glare sheen (matches SVG quadratic curve)
    x_norm = xx / max(1.0, sw * 0.72)
    y_norm = yy / max(1.0, sh * 0.42)
    # Convex curve boundary: sqrt(x) + sqrt(y) <= 1 approximates Q(0.34, 0.22)
    glare_curve = (x_norm + y_norm + 0.35 * x_norm * y_norm) <= 1.0
    glare_t = np.clip((xx / max(1.0, sw * 0.65)) * 0.55 + (yy / max(1.0, sh * 0.85)) * 0.45, 0.0, 1.0)
    glare_a = np.where(glare_curve, np.interp(glare_t, [0.0, 0.38, 1.0], [21.0, 8.0, 0.0]), 0.0)

    # Inner bezel overhang shadows (top 18px, bottom 14px, left 14px, right 14px)
    s_top = np.interp(yy, [0.0, 5.0, 18.0], [118.0, 36.0, 0.0])
    s_bot = np.interp((sh - 1.0) - yy, [0.0, 5.0, 14.0], [88.0, 20.0, 0.0])
    s_left = np.interp(xx, [0.0, 5.0, 14.0], [88.0, 20.0, 0.0])
    s_right = np.interp((sw - 1.0) - xx, [0.0, 5.0, 14.0], [76.0, 18.0, 0.0])
    shadow_a = np.maximum(np.maximum(s_top, s_bot), np.maximum(s_left, s_right))

    # Composite glare (white) first, then dark inner overhang shadows
    out = np.zeros((sh, sw, 4), dtype=np.uint8)
    out[:, :, 0] = 255
    out[:, :, 1] = 255
    out[:, :, 2] = 255
    out[:, :, 3] = glare_a.astype(np.uint8)
    glass = Image.fromarray(out, mode="RGBA")

    sh_arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    sh_arr[:, :, 3] = shadow_a.astype(np.uint8)
    glass.alpha_composite(Image.fromarray(sh_arr, mode="RGBA"))

    # Crisp dark tube seal rim
    _draw_rounded_outline_aa(glass, 0, 0, sw, sh, tr, (8, 9, 12, 185), stroke=2)

    # Clip to tube rounded aperture
    tube_mask = np.asarray(_rounded_rect_alpha_mask(sw, sh, tr), dtype=np.float32) / 255.0
    g_arr = np.asarray(glass, dtype=np.uint8).copy()
    g_arr[:, :, 3] = (g_arr[:, :, 3].astype(np.float32) * tube_mask).astype(np.uint8)
    return Image.fromarray(g_arr, mode="RGBA")


@functools.lru_cache(maxsize=32)
def _rounded_rect_alpha_mask(width: int, height: int, radius: int) -> Image.Image:
    """Create a smooth 2x supersampled anti-aliased rounded rectangle alpha mask."""
    r = max(0, min(radius, width // 2, height // 2))
    if r == 0:
        return Image.new("L", (width, height), 255)
    scale = 2
    sw, sh, sr = width * scale, height * scale, r * scale
    mask = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(mask)
    # Build rounded rect using rectangles + corner pieslices (no rounded_rectangle call)
    d.rectangle([(sr, 0), (sw - sr - 1, sh - 1)], fill=255)
    d.rectangle([(0, sr), (sw - 1, sh - sr - 1)], fill=255)
    d.pieslice([(0, 0), (sr * 2, sr * 2)], 180, 270, fill=255)
    d.pieslice([(sw - sr * 2 - 1, 0), (sw - 1, sr * 2)], 270, 360, fill=255)
    d.pieslice([(0, sh - sr * 2 - 1), (sr * 2, sh - 1)], 90, 180, fill=255)
    d.pieslice([(sw - sr * 2 - 1, sh - sr * 2 - 1), (sw - 1, sh - 1)], 0, 90, fill=255)
    return mask.resize((width, height), Image.LANCZOS)


@functools.lru_cache(maxsize=16)
def _crt_screen_modulation(width: int, height: int) -> np.ndarray:
    """Precompute combined CRT scanline + super-ellipse vignette + phosphor tint array."""
    scan = np.ones((height, 1, 1), dtype=np.float32)
    scan[1::2, 0, 0] = 0.952

    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r4 = (xx * xx) ** 2 + (yy * yy) ** 2
    vignette = 1.0 - 0.11 * np.clip(r4 - 0.35, 0.0, 1.65)

    tint = np.array([1.006, 1.0, 1.004], dtype=np.float32)[None, None, :]
    return scan * vignette[:, :, None] * tint


def apply_crt_screen_effects(screen_img: Image.Image) -> Image.Image:
    """Apply subtle, readable CRT phosphor scanlines and corner vignette via NumPy."""
    rgb = screen_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    arr *= _crt_screen_modulation(w, h)
    np.clip(arr, 0.0, 255.0, out=arr)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


class CRTCompositor:
    """Fast multi-frame CRT compositor precomputing static bezel, mask, and glass overlay once."""

    def __init__(self, geo: CRTGeometry) -> None:
        self.geo = geo
        bezel_svg = build_crt_monitor_svg(geo)
        bezel_img = _rasterize_svg(bezel_svg, geo.total_w, geo.total_h)
        if bezel_img is None:
            bezel_img = _render_crt_bezel_pil_fallback(geo)
        self._base_bezel = bezel_img.convert("RGB")

        # Precompute tube mask and glass overlay as fast NumPy float32 alpha blend layers
        tube_mask = _rounded_rect_alpha_mask(geo.screen_w, geo.screen_h, geo.tube_r)
        self._tube_alpha = np.asarray(tube_mask, dtype=np.float32)[:, :, None] / 255.0

        glass_svg = build_crt_glass_overlay_svg(geo)
        glass_img = _rasterize_svg(glass_svg, geo.screen_w, geo.screen_h)
        if glass_img is None:
            glass_img = _render_crt_glass_overlay_pil(geo)
        g_arr = np.asarray(glass_img.convert("RGBA"), dtype=np.float32)
        self._glass_rgb = g_arr[:, :, :3]
        self._glass_alpha = g_arr[:, :, 3:4] / 255.0

        # Background bezel pixels behind the tube corners (for seamless anti-aliased blending)
        crop_bezel = self._base_bezel.crop(
            (geo.screen_x, geo.screen_y, geo.screen_x + geo.screen_w, geo.screen_y + geo.screen_h)
        )
        self._aperture_bg = np.asarray(crop_bezel, dtype=np.float32)
        self._screen_mod = _crt_screen_modulation(geo.screen_w, geo.screen_h)
        # Glass overlay + tube blend folded into one gain and one offset per pixel
        self._gain = ((1.0 - self._glass_alpha) * self._tube_alpha).astype(np.float32)
        self._offset = (
            self._glass_rgb * self._glass_alpha * self._tube_alpha
            + self._aperture_bg * (1.0 - self._tube_alpha)
        ).astype(np.float32)

    def _shade(self, pixels: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        x0, y0, x1, y1 = box
        area = np.s_[y0:y1, x0:x1]
        arr = np.asarray(pixels.convert("RGB"), dtype=np.float32) * self._screen_mod[area]
        np.clip(arr, 0.0, 255.0, out=arr)
        arr *= self._gain[area]
        arr += self._offset[area]
        np.clip(arr, 0.0, 255.0, out=arr)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    def composite_frame(self, screen_img: Image.Image) -> Image.Image:
        """Composite one full screen frame into the cached CRT monitor."""
        geo = self.geo
        if screen_img.size != (geo.screen_w, geo.screen_h):
            screen_img = screen_img.resize((geo.screen_w, geo.screen_h), Image.LANCZOS)
        out = self._base_bezel.copy()
        shaded = self._shade(screen_img, (0, 0, geo.screen_w, geo.screen_h))
        out.paste(shaded, (geo.screen_x, geo.screen_y))
        return out

    def update_region(
        self, frame: Image.Image, screen_img: Image.Image, box: tuple[int, int, int, int]
    ) -> None:
        """Re-composite only ``box`` (screen px) of ``screen_img`` into an existing frame."""
        geo = self.geo
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(geo.screen_w, box[2]), min(geo.screen_h, box[3])
        if x1 <= x0 or y1 <= y0:
            return
        region = (x0, y0, x1, y1)
        frame.paste(self._shade(screen_img.crop(region), region), (geo.screen_x + x0, geo.screen_y + y0))


def composite_into_crt(screen_img: Image.Image, geo: CRTGeometry) -> Image.Image:
    """Composite a rendered Windows XP screen inside the vintage beige CRT monitor."""
    return CRTCompositor(geo).composite_frame(screen_img)
