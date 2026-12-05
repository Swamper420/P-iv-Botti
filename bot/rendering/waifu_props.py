"""Desktop props for waifu care commands (!syötä, !pasko, !kuse).

Draws the persistent left-corner poop pile (scaling from a tiny coil to a
steaming mountain with flies), the golden pee arc stream + splash droplets,
falling poop drops, and cartoon snack props while she eats.
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from bot.rendering.waifu import _paste_rgba_clipped

Box = tuple[int, int, int, int]

_POOP_OUTLINE = (38, 20, 10, 255)
_POOP_DARK = (82, 47, 22, 255)
_POOP_MID = (118, 69, 32, 255)
_POOP_LIGHT = (156, 98, 49, 255)
_POOP_SHINE = (188, 128, 72, 210)
_STINK_COLOR = (124, 152, 54, 175)
_PISS_OUTER = (232, 184, 18, 175)
_PISS_CORE = (255, 226, 62, 240)
_PISS_SHINE = (255, 252, 205, 235)
_PISS_PUDDLE = (238, 198, 32, 165)


def poop_pile_anchor(screen_w: int, screen_h: int, taskbar_h: int) -> tuple[int, int]:
    """Return ``(center_x, floor_y)`` of the left-corner poop pile on the XP desktop."""
    cx = max(68, min(116, int(round(screen_w * 0.105))))
    floor_y = screen_h - taskbar_h
    return cx, floor_y


def resolve_food_kind(food_arg: str | None, seed: int = 0) -> str:
    """Pick a cartoon food sprite kind from an optional Finnish food argument."""
    low = (food_arg or "").strip().lower()
    if any(k in low for k in ("pitsa", "pizza", "lätty")):
        return "pizza"
    if any(k in low for k in ("donitsi", "munkki", "donut", "rinkeli")):
        return "donut"
    if any(k in low for k in ("kakku", "leivos", "pull", "cake", "herkku")):
        return "cake"
    if any(k in low for k in ("burger", "hampuril", "mäkki", "hese", "puril")):
        return "burger"
    choices = ("burger", "pizza", "donut", "cake")
    return choices[abs(int(seed)) % len(choices)]


def draw_poop_pile(
    img: Image.Image,
    pile_level: float,
    *,
    screen_w: int,
    screen_h: int,
    taskbar_h: int,
    time_s: float = 0.0,
    splashing: bool = False,
) -> Box | None:
    """Draw the persistent left-corner poop pile scaled to ``pile_level`` (0..10)."""
    level = max(0.0, min(10.0, float(pile_level)))
    if level <= 0.02:
        if not splashing:
            return None
        # Even when empty, show a little golden puddle on the corner floor during !kuse
        cx, floor_y = poop_pile_anchor(screen_w, screen_h, taskbar_h)
        pw, ph = 46, 16
        overlay = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse([2, 3, pw - 3, ph - 2], fill=_PISS_PUDDLE, outline=(196, 152, 14, 210), width=1)
        dx, dy = cx - pw // 2, floor_y - ph + 4
        _paste_rgba_clipped(img, overlay, dx, dy)
        return (dx, dy, dx + pw, dy + ph)

    cx, floor_y = poop_pile_anchor(screen_w, screen_h, taskbar_h)
    # Smoothly grow width & height from tiny coil (level ~0.5) to massive steaming mountain (level 10)
    scale = 0.48 + 0.52 * (level**0.62)
    base_w = int(round(36 * scale))
    total_h = int(round(30 * scale))
    tiers = 2 if level < 1.2 else (3 if level < 3.2 else (4 if level < 6.0 else 5))

    pad_x = 30
    pad_top = 42 if level >= 1.2 else 16
    pad_bot = 10
    ov_w = base_w + pad_x * 2
    ov_h = total_h + pad_top + pad_bot
    overlay = Image.new("RGBA", (ov_w, ov_h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    ox = ov_w // 2
    oy = ov_h - pad_bot

    # Contact shadow (plus golden puddle when being peed on)
    sh_rx = int(base_w * 0.56)
    sh_ry = max(4, int(base_w * 0.14))
    od.ellipse([ox - sh_rx, oy - sh_ry, ox + sh_rx, oy + sh_ry], fill=(22, 14, 8, 115))
    if splashing:
        pud_rx = int(base_w * 0.68)
        pud_ry = max(5, int(base_w * 0.19))
        od.ellipse(
            [ox - pud_rx, oy - pud_ry + 1, ox + pud_rx, oy + pud_ry + 1],
            fill=_PISS_PUDDLE,
            outline=(196, 152, 14, 200),
            width=1,
        )

    # Stacked coiled tiers from bottom to top
    cur_y = float(oy - 2)
    tier_h_base = total_h / (tiers * 0.78 + 0.45)
    for t_idx in range(tiers):
        frac = t_idx / max(1, tiers)
        rx = max(7.0, (base_w * 0.50) * (1.0 - frac * 0.64))
        ry = max(5.0, tier_h_base * (0.64 - frac * 0.08))
        ty = cur_y - ry * 0.72
        # Main coil body with dark outline
        box = [ox - rx, ty - ry, ox + rx, ty + ry]
        od.ellipse(box, fill=_POOP_MID, outline=_POOP_OUTLINE, width=2)
        # Bottom crevice shadow
        od.arc([ox - rx + 2, ty - ry + 2, ox + rx - 2, ty + ry - 1], start=15, end=165, fill=_POOP_DARK, width=max(2, int(ry * 0.35)))
        # Upper-left highlight ridge
        hi_rx = max(3.0, rx * 0.56)
        hi_ry = max(2.0, ry * 0.38)
        od.ellipse(
            [ox - rx * 0.55, ty - ry * 0.58, ox - rx * 0.55 + hi_rx, ty - ry * 0.58 + hi_ry],
            fill=_POOP_LIGHT,
        )
        od.ellipse(
            [ox - rx * 0.42, ty - ry * 0.48, ox - rx * 0.42 + hi_rx * 0.45, ty - ry * 0.48 + hi_ry * 0.45],
            fill=_POOP_SHINE,
        )
        cur_y = ty - ry * 0.38

    # Classic soft-serve swirl tip on top
    tip_w = max(6.0, base_w * 0.14)
    tip_h = max(8.0, tier_h_base * 0.92)
    tip_pts = [
        (ox - tip_w, cur_y + 3),
        (ox - tip_w * 0.3, cur_y - tip_h * 0.65),
        (ox + tip_w * 0.35, cur_y - tip_h),
        (ox + tip_w * 0.25, cur_y - tip_h * 0.35),
        (ox + tip_w, cur_y + 3),
    ]
    od.polygon(tip_pts, fill=_POOP_MID, outline=_POOP_OUTLINE)
    od.line([tip_pts[0], tip_pts[1], tip_pts[2]], fill=_POOP_LIGHT, width=1)

    # Rising wavy stink lines when the pile is noticeable
    if level >= 1.2:
        n_fumes = 2 if level < 3.5 else 3
        for fi in range(n_fumes):
            fx = ox + (fi - (n_fumes - 1) / 2.0) * max(10.0, base_w * 0.22)
            fume_pts: list[tuple[float, float]] = []
            fume_h = min(30.0, 14.0 + level * 2.0)
            for s in range(9):
                u = s / 8.0
                wx = fx + math.sin(u * math.pi * 2.2 - time_s * 5.0 + fi * 1.9) * 3.5
                wy = (cur_y - tip_h - 3) - u * fume_h
                fume_pts.append((wx, wy))
            od.line(fume_pts, fill=_STINK_COLOR, width=2, joint="curve")

    # Orbiting tiny flies on big piles
    if level >= 2.8:
        n_flies = 2 if level < 6.0 else 4
        for fl in range(n_flies):
            ang = time_s * (3.6 + fl * 0.7) + fl * 2.1
            orbit_x = ox + math.cos(ang) * (base_w * 0.38 + 6.0)
            orbit_y = (cur_y - tip_h * 0.5) + math.sin(ang * 1.6) * 10.0 - 6.0
            od.ellipse([orbit_x - 2, orbit_y - 1.5, orbit_x + 2, orbit_y + 1.5], fill=(24, 24, 28, 235))
            wing_y = orbit_y - 2.0 + math.sin(time_s * 42.0 + fl) * 1.2
            od.ellipse([orbit_x - 3, wing_y - 1.2, orbit_x + 3, wing_y + 1.2], fill=(230, 238, 250, 175))

    # Golden splash droplets when being sprayed by !kuse
    if splashing:
        for di in range(7):
            phase = (time_s * 7.5 + di * 0.37) % 1.0
            angle = -math.pi * (0.18 + 0.64 * ((di * 0.618) % 1.0))
            dist = phase * (14.0 + base_w * 0.26)
            sx = ox + math.cos(angle) * dist
            sy = (oy - total_h * 0.45) + math.sin(angle) * dist + 14.0 * phase * phase
            r = max(1.5, 3.2 * (1.0 - phase * 0.6))
            od.ellipse([sx - r, sy - r, sx + r, sy + r], fill=_PISS_CORE, outline=_PISS_OUTER, width=1)

    dx = int(round(cx - ox))
    dy = int(round(floor_y - oy))
    _paste_rgba_clipped(img, overlay, dx, dy)
    return (dx, dy, dx + ov_w, dy + ov_h)


def draw_piss_stream(
    img: Image.Image,
    *,
    waifu_x: float,
    bottom_y: float,
    waifu_height: int,
    facing: str,
    target_x: float,
    target_y: float,
    time_s: float = 0.0,
) -> Box | None:
    """Draw a bright golden parabolic piss stream from the squatting waifu onto the pile."""
    dir_sign = -1.0 if facing == "left" else 1.0
    start_x = waifu_x + dir_sign * (waifu_height * 0.06)
    start_y = bottom_y - waifu_height * 0.31

    x0 = int(min(start_x, target_x)) - 18
    y0 = int(min(start_y, target_y)) - 22
    x1 = int(max(start_x, target_x)) + 18
    y1 = int(max(start_y, target_y)) + 18
    w = max(8, x1 - x0)
    h = max(8, y1 - y0)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    pts: list[tuple[float, float]] = []
    n_seg = 18
    for i in range(n_seg + 1):
        u = i / n_seg
        px = start_x + (target_x - start_x) * u
        # Parabolic arc with slight lively stream flutter
        arc_lift = math.sin(u * math.pi) * 14.0
        wobble = math.sin(u * 12.0 - time_s * 24.0) * 1.4 * u
        py = start_y + (target_y - start_y) * (u * u * 0.72 + u * 0.28) - arc_lift + wobble
        pts.append((px - x0, py - y0))

    od.line(pts, fill=_PISS_OUTER, width=7, joint="curve")
    od.line(pts, fill=_PISS_CORE, width=4, joint="curve")

    # Moving specular glints along the stream
    for g in range(4):
        u = (time_s * 2.8 + g * 0.25) % 1.0
        idx = min(n_seg - 1, int(u * n_seg))
        p_a, p_b = pts[idx], pts[idx + 1]
        od.line([p_a, p_b], fill=_PISS_SHINE, width=2)

    # Impact splash ring at target
    tx, ty = target_x - x0, target_y - y0
    for s in range(5):
        ph = (time_s * 9.0 + s * 0.21) % 1.0
        ang = -math.pi * (0.15 + 0.7 * (s / 4.0))
        dx_s = math.cos(ang) * (4.0 + 11.0 * ph)
        dy_s = math.sin(ang) * (5.0 + 10.0 * ph) + 8.0 * ph * ph
        r = max(1.2, 2.5 * (1.0 - ph * 0.5))
        od.ellipse([tx + dx_s - r, ty + dy_s - r, tx + dx_s + r, ty + dy_s + r], fill=_PISS_CORE)

    _paste_rgba_clipped(img, overlay, x0, y0)
    return (x0, y0, x1, y1)


def draw_poop_drop(
    img: Image.Image,
    *,
    x: float,
    start_y: float,
    end_y: float,
    progress: float,
) -> Box | None:
    """Draw a falling brown turd dropping from beneath the squatting waifu onto the pile."""
    u = max(0.0, min(1.0, float(progress)))
    if u <= 0.01 or u >= 0.99:
        return None
    py = start_y + (end_y - start_y) * (u * u)
    size = 24
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cx, cy = size // 2, size // 2
    od.ellipse([cx - 6, cy - 8, cx + 6, cy + 7], fill=_POOP_MID, outline=_POOP_OUTLINE, width=2)
    od.ellipse([cx - 3, cy - 5, cx + 1, cy - 1], fill=_POOP_LIGHT)
    dx, dy = int(round(x - cx)), int(round(py - cy))
    _paste_rgba_clipped(img, overlay, dx, dy)
    return (dx, dy, dx + size, dy + size)


def draw_food_prop(
    img: Image.Image,
    *,
    waifu_x: float,
    bottom_y: float,
    waifu_height: int,
    facing: str,
    food_kind: str = "burger",
    bite_progress: float = 0.0,
    time_s: float = 0.0,
) -> Box | None:
    """Draw a cute cartoon food item held near the waifu's mouth while she eats."""
    prog = max(0.0, min(1.0, float(bite_progress)))
    scale = max(0.25, 1.0 - prog * 0.72)
    dir_sign = -1.0 if facing == "left" else 1.0
    bob = math.sin(time_s * 14.0) * 3.0
    fx = waifu_x + dir_sign * (waifu_height * 0.14)
    fy = bottom_y - waifu_height * 0.73 + bob

    side = 44
    overlay = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cx, cy = side / 2.0, side / 2.0
    r = 14.0 * scale

    if food_kind == "pizza":
        pts = [(cx - r, cy - r * 0.8), (cx + r * 1.1, cy - r * 0.2), (cx - r * 0.2, cy + r * 1.1)]
        od.polygon(pts, fill=(248, 206, 82, 255), outline=(60, 28, 12, 255))
        od.line([pts[0], pts[1]], fill=(208, 138, 62, 255), width=max(2, int(4 * scale)))
        for px, py in ((cx - r * 0.15, cy - r * 0.1), (cx + r * 0.25, cy + r * 0.05), (cx - r * 0.1, cy + r * 0.42)):
            pr = max(1.5, 2.8 * scale)
            od.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(204, 48, 34, 255))
    elif food_kind == "donut":
        od.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(224, 166, 98, 255), outline=(66, 34, 18, 255), width=2)
        od.ellipse([cx - r * 0.88, cy - r * 0.88, cx + r * 0.88, cy + r * 0.72], fill=(246, 128, 178, 255))
        hole = max(2.0, r * 0.34)
        od.ellipse([cx - hole, cy - hole, cx + hole, cy + hole], fill=(0, 0, 0, 0), outline=(66, 34, 18, 255), width=1)
    elif food_kind == "cake":
        pts = [(cx - r, cy + r * 0.7), (cx + r, cy + r * 0.7), (cx + r, cy - r * 0.3), (cx - r * 0.7, cy - r * 0.75)]
        od.polygon(pts, fill=(252, 240, 212, 255), outline=(72, 36, 20, 255))
        od.line([(cx - r, cy + r * 0.2), (cx + r, cy + r * 0.2)], fill=(238, 86, 118, 255), width=max(2, int(3 * scale)))
        cr = max(2.0, 3.6 * scale)
        od.ellipse([cx - cr, cy - r * 0.95 - cr, cx + cr, cy - r * 0.95 + cr], fill=(224, 34, 48, 255), outline=(72, 16, 20, 255))
    else:  # burger
        od.chord([cx - r, cy - r * 0.95, cx + r, cy + r * 0.15], 180, 360, fill=(228, 162, 74, 255), outline=(68, 34, 14, 255), width=2)
        od.rectangle([cx - r * 1.05, cy - r * 0.12, cx + r * 1.05, cy + r * 0.14], fill=(86, 188, 66, 255))
        od.rectangle([cx - r * 1.02, cy + r * 0.12, cx + r * 1.02, cy + r * 0.45], fill=(122, 62, 32, 255), outline=(56, 24, 10, 255))
        od.rectangle([cx - r * 0.95, cy + r * 0.44, cx + r * 0.95, cy + r * 0.78], fill=(222, 156, 68, 255), outline=(68, 34, 14, 255))

    # Flying crumbs while munching
    for ci in range(4):
        ph = (time_s * 6.0 + ci * 0.27) % 1.0
        ang = -math.pi * 0.2 + ci * 1.15
        cx_p = cx + math.cos(ang) * (r + ph * 10.0)
        cy_p = cy + math.sin(ang) * (r * 0.7 + ph * 6.0) + ph * ph * 8.0
        od.ellipse([cx_p - 1.5, cy_p - 1.5, cx_p + 1.5, cy_p + 1.5], fill=(238, 186, 98, int(230 * (1.0 - ph))))

    dx, dy = int(round(fx - cx)), int(round(fy - cy))
    _paste_rgba_clipped(img, overlay, dx, dy)
    return (dx, dy, dx + side, dy + side)
