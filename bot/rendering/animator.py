"""Animated 4:3 Windows XP CRT desktop GIF storyboard engine.

Choreographs realistic Windows XP desktop interactions:
- Smooth mouse cursor glides with natural easing
- Clicking through multi-image galleries in Windows Picture & Fax Viewer
- Grabbing and dragging the Luna vertical scrollbar through long content
- Subtle living desktop details (blinking system tray network monitors & cmd cursor)

Keyframes describe the desktop and *what* the assistant does. Between them every output
frame is simulated by ``WaifuActor``, so she keeps breathing, blinking and settling even
while the desktop itself holds still.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from io import BytesIO
import logging
import math
from pathlib import Path
from random import randrange
import shutil
import subprocess
import tempfile

from PIL import Image

from bot.rendering.crt_monitor import CRTCompositor
from bot.rendering.desktop_state import DesktopState, app_display_name
from bot.rendering.engine import CardRenderer, DesktopScene
from bot.rendering.models import XP_THEME, Card, Theme
from bot.rendering.sound import SAMPLE_RATE, build_xp_soundtrack_wav
from bot.rendering.waifu import draw_waifu_frame
from bot.rendering.waifu_actor import HANDWALK_DISMOUNT_S, HANDWALK_KICK_UP_S, STEP_DT, WaifuActor, plan_walk
from bot.rendering.waifu_props import (
    draw_food_prop,
    draw_piss_stream,
    draw_poop_drop,
    draw_poop_pile,
    poop_pile_anchor,
    resolve_food_kind,
)
from bot.rendering.waifu_rig import PUBIC_HAIR_PINK
from bot.rendering.xp_chrome import draw_xp_cursor, get_xp_window_close_rect

LOGGER = logging.getLogger(__name__)

# How long the chat must have been quiet before she greets / has fallen asleep
AWAY_GREETING_S = 10 * 60
AWAY_SLEEP_S = 3 * 60 * 60
_GIF_WALK_MS = 90
_GIF_HOLD_MS = 240


@dataclass(frozen=True)
class RenderedVideo:
    """Encoded video payload with exact dimensions and duration for Telegram reply_video."""

    data: bytes
    width: int
    height: int
    duration: int
    mime_type: str = "video/mp4"
    next_desktop_state: DesktopState | None = None


@dataclass(frozen=True)
class _Keyframe:
    duration_ms: int
    scroll_y: int = 0
    photo_index: int = 0
    gallery_hover: str | None = None
    gallery_pressed: str | None = None
    scrollbar_hover: bool = False
    scrollbar_pressed: bool = False
    cursor_pos: tuple[int, int] | None = None
    cursor_kind: str = "arrow"
    net_rx: bool = True
    net_tx: bool = True
    cmd_cursor_on: bool = True
    waifu_pose: str = "idle"
    waifu_speech: str | None = None
    waifu_x: int | None = None
    waifu_facing: str = "left"
    show_active_window: bool = True
    closing_window_visible: bool = False
    closing_window_raised: bool = True
    close_hovered: bool = False
    close_pressed: bool = False
    selected_icon_id: str | None = None
    zoom_rect: tuple[int, int, int, int] | None = None
    waifu_fatness: float | None = None
    poop_pile: float | None = None
    prop_kind: str | None = None
    prop_progress: float = 0.0


def _ease_in_out(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def _cursor_arc(
    p0: tuple[int, int],
    p1: tuple[int, int],
    t: float,
    arc: float = 12.0,
) -> tuple[int, int]:
    """Interpolate cursor along a gentle organic curve between p0 and p1."""
    e = _ease_in_out(t)
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 8.0:
        return int(round(p0[0] + dx * e)), int(round(p0[1] + dy * e))
    # Slight perpendicular bow proportional to travel distance
    bow = math.sin(e * math.pi) * min(arc, dist * 0.10)
    nx = -dy / dist
    ny = dx / dist
    x = p0[0] + dx * e + nx * bow
    y = p0[1] + dy * e + ny * bow
    return int(round(x)), int(round(y))


def _scrollbar_thumb_center(scene: DesktopScene, scroll_y: int) -> tuple[int, int]:
    """Compute exact screen coordinates of the XP scrollbar thumb center for scroll_y."""
    bar_w = max(12, scene.scrollbar_w)
    btn_h = bar_w
    track_top = scene.body_y + btn_h + 1
    track_bot = scene.body_y + scene.viewport_h - btn_h - 1
    track_h = max(20, track_bot - track_top)
    vis = max(0.14, min(1.0, scene.visible_ratio))
    thumb_h = max(28, min(track_h, int(round(track_h * vis))))
    frac = max(0.0, min(1.0, scroll_y / max(1, scene.max_scroll)))
    thumb_y = track_top + int(round((track_h - thumb_h) * frac))
    return scene.scrollbar_x + bar_w // 2, thumb_y + thumb_h // 2


def _add_cursor_glide(
    frames: list[_Keyframe],
    p0: tuple[int, int],
    p1: tuple[int, int],
    steps: int,
    step_ms: int,
    *,
    scroll_y: int,
    photo_index: int,
    end_kind: str = "arrow",
    start_kind: str = "arrow",
    tick_offset: int = 0,
    waifu_pose: str = "work",
    waifu_speech: str | None = None,
) -> None:
    for i in range(1, steps + 1):
        t = i / steps
        pos = _cursor_arc(p0, p1, t)
        kind = end_kind if i == steps else start_kind
        tick = tick_offset + i
        frames.append(
            _Keyframe(
                duration_ms=step_ms,
                scroll_y=scroll_y,
                photo_index=photo_index,
                cursor_pos=pos,
                cursor_kind=kind,
                net_rx=(tick % 3 != 0),
                net_tx=(tick % 2 == 0),
                cmd_cursor_on=(tick % 2 == 0),
                waifu_pose=waifu_pose,
                waifu_speech=waifu_speech,
            )
        )


def _add_scroll_drag(
    frames: list[_Keyframe],
    scene: DesktopScene,
    start_y: int,
    end_y: int,
    steps: int,
    step_ms: int,
    *,
    photo_index: int = 0,
    tick_offset: int = 0,
    waifu_speech: str | None = "Vieritetään...",
) -> None:
    for i in range(1, steps + 1):
        e = _ease_in_out(i / steps)
        sy = int(round(start_y + (end_y - start_y) * e))
        pos = _scrollbar_thumb_center(scene, sy)
        tick = tick_offset + i
        frames.append(
            _Keyframe(
                duration_ms=step_ms,
                scroll_y=sy,
                photo_index=photo_index,
                scrollbar_hover=True,
                scrollbar_pressed=True,
                cursor_pos=pos,
                cursor_kind="arrow",
                net_rx=(tick % 2 == 0),
                net_tx=(tick % 3 != 0),
                cmd_cursor_on=(tick % 2 == 0),
                waifu_pose="work",
                waifu_speech=waifu_speech,
            )
        )


def _lerp_rect(
    r0: tuple[int, int, int, int],
    r1: tuple[int, int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    e = _ease_in_out(t)
    return (
        int(round(r0[0] + (r1[0] - r0[0]) * e)),
        int(round(r0[1] + (r1[1] - r0[1]) * e)),
        int(round(r0[2] + (r1[2] - r0[2]) * e)),
        int(round(r0[3] + (r1[3] - r0[3]) * e)),
    )


_ACRO_TRICKS: dict[str, tuple[str, int]] = {
    "backflip": ("Kyaa~ Voltti!", 940),
    "twirl": ("Ehehe~ Pyörähdys!", 780),
    "handstand": ("Katso~ Käsilläseisonta!", 1160),
    "headstand": ("Tadaa~ Päälläseisonta!", 1160),
}
_ACRO_TRICK_ROTATION = (
    "backflip", "handstand", "headstand", "handstand",
    "twirl", "headstand", "handstand", "headstand",
)


def _acro_seed(scene: DesktopScene, desktop_state: DesktopState | None) -> int:
    if desktop_state is not None:
        return int(desktop_state.action_counter)
    return sum(ord(ch) for ch in (scene.app_id or "app"))


def _pick_acro_trick(scene: DesktopScene, desktop_state: DesktopState | None) -> tuple[str, str, int]:
    pose = _ACRO_TRICK_ROTATION[_acro_seed(scene, desktop_state) % len(_ACRO_TRICK_ROTATION)]
    speech, duration_ms = _ACRO_TRICKS[pose]
    return pose, speech, duration_ms


def _add_waifu_walk(
    frames: list[_Keyframe],
    scene: DesktopScene,
    *,
    wx0: int,
    wx1: int,
    p0: tuple[int, int],
    p1: tuple[int, int],
    smooth_video: bool,
    end_facing: str = "left",
    end_pose: str = "point",
    end_kind: str = "arrow",
    waifu_speech: str | None = None,
    tick_offset: int = 0,
    acro_cartwheel: bool = False,
    handwalk: bool = False,
    **desktop: object,
) -> None:
    """Walk her to ``wx1`` at a natural pace, moving the cursor as she arrives."""
    step_ms = 42 if smooth_video else _GIF_WALK_MS
    glide = 11 if smooth_video else 5
    path = [float(wx1)]
    if scene.show_waifu and abs(wx1 - wx0) >= 6:
        dt = STEP_DT if smooth_video else step_ms / 1000.0
        # More positions along the same route slow the hand walk at the output frame rate.
        path = plan_walk(wx0, wx1, dt * 0.70 if handwalk else dt, height=scene.waifu_height)
    path += [float(wx1)] * max(0, glide - len(path))
    total = len(path)
    travel_facing = "right" if wx1 > wx0 else "left"
    dismount_at = 0
    handwalk_speech = "Wiii~ Käsilläkävely!"
    if handwalk:
        # Leave space for the dismount before she reaches the edge of the desktop.
        landing_room = scene.waifu_height * 0.12
        dismount_at = next(i for i, wx in enumerate(path, start=1) if abs(wx1 - wx) <= landing_room)
        frames.append(
            _Keyframe(
                duration_ms=round(HANDWALK_KICK_UP_S * 1000),
                cursor_pos=p0,
                waifu_pose="handwalk",
                waifu_speech=handwalk_speech,
                waifu_x=wx0,
                waifu_facing=travel_facing,
                **desktop,
            )
        )
    cartwheel_span: tuple[int, int] | None = None
    if acro_cartwheel and smooth_video and scene.show_waifu and abs(wx1 - wx0) >= 165 and total >= 22:
        cw_len = 17
        cw_start = max(3, (total - cw_len) // 2)
        cartwheel_span = (cw_start, cw_start + cw_len)
    for i, wx in enumerate(path, start=1):
        arrived = abs(wx - wx1) < 5.0
        tick = tick_offset + i
        in_cw = cartwheel_span is not None and cartwheel_span[0] <= i < cartwheel_span[1] and not arrived
        pose = "cartwheel" if in_cw else (end_pose if arrived else "walk")
        speech = "Wiii~ Kärrynpyörä!" if in_cw else waifu_speech
        if i <= dismount_at:
            pose, speech = "handwalk", handwalk_speech
        frames.append(
            _Keyframe(
                duration_ms=step_ms,
                cursor_pos=_cursor_arc(p0, p1, (i - (total - glide)) / glide),
                cursor_kind=end_kind if i == total else "arrow",
                net_rx=(tick % 12 < 8),
                net_tx=(tick % 8 < 4),
                cmd_cursor_on=(tick % 24 < 12),
                waifu_pose=pose,
                waifu_speech=speech,
                waifu_x=int(round(wx)),
                waifu_facing=end_facing if arrived and i > dismount_at else travel_facing,
                **desktop,
            )
        )
        if i == dismount_at:
            frames.append(
                replace(
                    frames[-1],
                    duration_ms=round(HANDWALK_DISMOUNT_S * 1000),
                    waifu_pose="handwalk_dismount",
                    waifu_speech=waifu_speech,
                )
            )


def _add_opening(
    frames: list[_Keyframe],
    scene: DesktopScene,
    cursor: tuple[int, int],
    desktop_state: DesktopState | None,
) -> None:
    """Pick up the desktop exactly where the previous video left it."""
    if desktop_state is None or desktop_state.waifu_x is None:
        return
    base = _Keyframe(
        duration_ms=300,
        cursor_pos=cursor,
        waifu_x=scene.initial_waifu_x,
        waifu_facing=desktop_state.waifu_facing,
        show_active_window=False,
        closing_window_visible=scene.window_to_close is not None,
        closing_window_raised=False,
    )
    away = desktop_state.seconds_away()
    if scene.show_waifu and away is not None and away >= AWAY_SLEEP_S:
        frames.append(replace(base, duration_ms=1300, waifu_pose="sleep", waifu_speech="Zzz..."))
        frames.append(replace(base, duration_ms=800, waifu_pose="startled", waifu_speech="Oho! Hereillä ollaan!"))
    elif scene.show_waifu and away is not None and away >= AWAY_GREETING_S:
        frames.append(replace(base, duration_ms=1000, waifu_pose="wave", waifu_speech="Moi taas!"))
    else:
        frames.append(base)


def _add_program_launch_intro(
    frames: list[_Keyframe],
    scene: DesktopScene,
    rest_pos: tuple[int, int],
    *,
    smooth_video: bool,
    desktop_state: DesktopState | None,
) -> None:
    """Choreograph closing any old window, clicking the command's desktop icon, and launching it."""
    if not scene.icon_rects or scene.app_id not in scene.icon_rects:
        return

    cur_wx = scene.initial_waifu_x
    cur_cursor = rest_pos
    if desktop_state is not None and desktop_state.cursor_pos is not None:
        cx, cy = desktop_state.cursor_pos
        cur_cursor = (max(2, min(scene.screen_w - 4, cx)), max(2, min(scene.screen_h - 4, cy)))
    if desktop_state is None or desktop_state.waifu_x is None:
        # First time on this desktop: she walks in from outside the screen
        cur_wx = scene.screen_w + scene.waifu_height // 4
    _add_opening(frames, scene, cur_cursor, desktop_state)

    # 1. If an old window must be closed first, bring it to front and click its red [X] button!
    if scene.window_to_close is not None:
        w_old = scene.window_to_close
        if scene.closing_tab_rect is not None:
            tx0, ty0, tx1, ty1 = scene.closing_tab_rect
            tab_pt = ((tx0 + tx1) // 2, (ty0 + ty1) // 2)
            _add_waifu_walk(
                frames,
                scene,
                wx0=cur_wx,
                wx1=cur_wx,
                p0=cur_cursor,
                p1=tab_pt,
                smooth_video=smooth_video,
                end_pose="work",
                waifu_speech="Missä se ikkuna on...",
                show_active_window=False,
                closing_window_visible=True,
                closing_window_raised=False,
            )
            cur_cursor = tab_pt
            frames.append(
                _Keyframe(
                    duration_ms=260,
                    cursor_pos=tab_pt,
                    waifu_pose="work",
                    waifu_x=cur_wx,
                    waifu_speech="Tuossa!",
                    show_active_window=False,
                    closing_window_visible=True,
                )
            )
        close_rect = get_xp_window_close_rect(
            w_old.win_x, w_old.win_y, w_old.win_w, titlebar_h=30, border_w=3
        )
        close_pt = ((close_rect[0] + close_rect[2]) // 2, (close_rect[1] + close_rect[3]) // 2)
        near_close_wx = max(140, min(scene.screen_w - 54, w_old.win_x + w_old.win_w + 34))
        _add_waifu_walk(
            frames,
            scene,
            wx0=cur_wx,
            wx1=near_close_wx,
            p0=cur_cursor,
            p1=close_pt,
            smooth_video=smooth_video,
            end_pose="work",
            end_kind="arrow",
            waifu_speech="Suljetaan vanha~",
            tick_offset=1,
            show_active_window=False,
            closing_window_visible=True,
        )
        cur_wx = near_close_wx
        cur_cursor = close_pt

        # Hover & press [X], then the window is simply gone
        hover = _Keyframe(
            duration_ms=140,
            cursor_pos=close_pt,
            waifu_pose="work",
            waifu_x=cur_wx,
            waifu_speech="Klik!",
            show_active_window=False,
            closing_window_visible=True,
            close_hovered=True,
        )
        frames.append(hover)
        frames.append(replace(hover, duration_ms=110, close_hovered=False, close_pressed=True))
        frames.append(
            replace(
                hover,
                duration_ms=220,
                close_hovered=False,
                closing_window_visible=False,
                waifu_pose="idle",
                waifu_speech="Noin~",
            )
        )
    elif scene.background_windows:
        # An old window is open and we're going to open the new app on top of it!
        frames.append(
            _Keyframe(
                duration_ms=340,
                cursor_pos=cur_cursor,
                waifu_pose="ara",
                waifu_x=cur_wx,
                waifu_facing="left",
                waifu_speech="Ara~ Avataan päälle!",
                show_active_window=False,
                closing_window_visible=False,
            )
        )

    # 2. Walk over toward the command's desktop app icon and double-click it!
    ix0, iy0, ix1, iy1 = scene.icon_rects[scene.app_id]
    icon_pt = ((ix0 + ix1) // 2, max(16, (iy0 + iy1) // 2 - 4))
    walk_icon_wx = max(145, min(scene.screen_w - 72, ix1 + 118))
    app_label = app_display_name(scene.app_id)

    _add_waifu_walk(
        frames,
        scene,
        wx0=cur_wx,
        wx1=walk_icon_wx,
        p0=cur_cursor,
        p1=icon_pt,
        smooth_video=smooth_video,
        end_pose="point",
        waifu_speech=f"Avataan {app_label}!",
        tick_offset=12,
        show_active_window=False,
    )
    cur_wx = walk_icon_wx

    # Select icon + double-click
    select = _Keyframe(
        duration_ms=230,
        cursor_pos=icon_pt,
        waifu_pose="point",
        waifu_x=cur_wx,
        waifu_speech=f"Avataan {app_label}!",
        show_active_window=False,
        selected_icon_id=scene.app_id,
    )
    frames.append(select)
    frames.append(
        replace(select, duration_ms=110, cursor_pos=(icon_pt[0] + 1, icon_pt[1] + 1), waifu_speech="Klik-klik~!")
    )

    # 3. Classic Windows XP wireframe zoom-open from desktop icon to target window!
    win_rect = (scene.win_x, scene.win_y, scene.win_x + scene.win_w, scene.win_y + scene.win_h)
    zoom_steps = 5 if smooth_video else 3
    for zi in range(1, zoom_steps + 1):
        frames.append(
            replace(
                select,
                duration_ms=42 if smooth_video else 60,
                waifu_speech="Klik-klik~!",
                zoom_rect=_lerp_rect((ix0, iy0, ix1, iy1), win_rect, zi / (zoom_steps + 1)),
            )
        )

    # 4. Window pops open! She walks back to her presentation spot on the right.
    is_care_action = scene.waifu_action in ("feed", "poop", "pee")
    handwalk = (
        not is_care_action
        and scene.show_waifu
        and abs(scene.waifu_anchor_x - cur_wx) >= 165
        and randrange(3) == 0
    )
    _add_waifu_walk(
        frames,
        scene,
        wx0=cur_wx,
        wx1=scene.waifu_anchor_x,
        p0=icon_pt,
        p1=rest_pos,
        smooth_video=smooth_video,
        end_pose="idle",
        waifu_speech="Katsotaan!",
        tick_offset=30,
        acro_cartwheel=not is_care_action and not handwalk and _acro_seed(scene, desktop_state) % 2 == 0,
        handwalk=handwalk,
        scroll_y=0,
    )


def _add_waifu_care_sequence(
    frames: list[_Keyframe],
    scene: DesktopScene,
    rest_pos: tuple[int, int],
    *,
    smooth_video: bool,
) -> None:
    """Choreograph !syötä (feed), !pasko (poop in left corner), or !kuse (piss on pile)."""
    action = scene.waifu_action
    f0, f1 = scene.initial_waifu_fatness, scene.final_waifu_fatness
    p0, p1 = scene.initial_poop_pile, scene.final_poop_pile
    pile_cx, _ = poop_pile_anchor(scene.screen_w, scene.screen_h, scene.taskbar_h)

    if action == "feed":
        munch_steps = 4
        for i in range(munch_steps):
            frac = (i + 1) / munch_steps
            frames.append(
                _Keyframe(
                    duration_ms=420,
                    cursor_pos=rest_pos,
                    net_rx=(i % 2 == 0),
                    net_tx=(i % 2 == 1),
                    waifu_pose="eat",
                    waifu_speech="Nam nam! Herkullista~" if i < 2 else "Mmh~ Lisää!",
                    waifu_x=scene.waifu_anchor_x,
                    waifu_facing="left",
                    waifu_fatness=f0 + (f1 - f0) * frac,
                    poop_pile=p0,
                    prop_kind="food",
                    prop_progress=min(0.95, frac * 0.9),
                )
            )
        after_speech = "Uuh... Ihan täynnä!" if f1 >= 3.5 else "Mmh~ Kiitos ruoasta! UwU~"
        frames.append(
            _Keyframe(
                duration_ms=950,
                cursor_pos=rest_pos,
                net_rx=True,
                net_tx=False,
                waifu_pose="happy",
                waifu_speech=after_speech,
                waifu_x=scene.waifu_anchor_x,
                waifu_facing="left",
                waifu_fatness=f1,
                poop_pile=p1,
            )
        )
        return

    if action == "poop":
        corner_x = max(56, pile_cx + 6)
        _add_waifu_walk(
            frames,
            scene,
            wx0=scene.waifu_anchor_x,
            wx1=corner_x,
            p0=rest_pos,
            p1=rest_pos,
            smooth_video=smooth_video,
            end_facing="right",
            end_pose="poop",
            waifu_speech="Hätä tulee! Nurkkaan!",
            tick_offset=50,
            waifu_fatness=f0,
            poop_pile=p0,
        )
        squat_steps = 4
        for i in range(squat_steps):
            frac = (i + 1) / squat_steps
            frames.append(
                _Keyframe(
                    duration_ms=360,
                    cursor_pos=rest_pos,
                    net_rx=(i % 2 == 0),
                    net_tx=(i % 2 == 1),
                    waifu_pose="poop",
                    waifu_speech="Nngh...!" if i == 0 else "*prööt* Aah~",
                    waifu_x=corner_x,
                    waifu_facing="right",
                    waifu_fatness=f0 + (f1 - f0) * frac,
                    poop_pile=p0 + (p1 - p0) * frac,
                    prop_kind="poop_drop" if i in (1, 2) else None,
                    prop_progress=0.35 if i == 1 else (0.85 if i == 2 else 0.0),
                )
            )
        frames.append(
            _Keyframe(
                duration_ms=520,
                cursor_pos=rest_pos,
                net_rx=True,
                net_tx=False,
                waifu_pose="happy",
                waifu_speech="Aah~ Paljon kevyempi!",
                waifu_x=corner_x,
                waifu_facing="right",
                waifu_fatness=f1,
                poop_pile=p1,
            )
        )
        _add_waifu_walk(
            frames,
            scene,
            wx0=corner_x,
            wx1=scene.waifu_anchor_x,
            p0=rest_pos,
            p1=rest_pos,
            smooth_video=smooth_video,
            end_facing="left",
            end_pose="idle",
            waifu_speech="Noin~ Helpotus!",
            tick_offset=90,
            waifu_fatness=f1,
            poop_pile=p1,
        )
        frames.append(
            _Keyframe(
                duration_ms=650,
                cursor_pos=rest_pos,
                net_rx=False,
                net_tx=True,
                waifu_pose="happy",
                waifu_speech="Valmis! UwU~",
                waifu_x=scene.waifu_anchor_x,
                waifu_facing="left",
                waifu_fatness=f1,
                poop_pile=p1,
            )
        )
        return

    if action == "pee":
        pee_x = max(112, pile_cx + 66)
        has_pile = p0 > 0.02
        _add_waifu_walk(
            frames,
            scene,
            wx0=scene.waifu_anchor_x,
            wx1=pee_x,
            p0=rest_pos,
            p1=rest_pos,
            smooth_video=smooth_video,
            end_facing="left",
            end_pose="pee",
            waifu_speech="Kustaan kasa pois!" if has_pile else "Nurkkaan kuselle~",
            tick_offset=50,
            waifu_fatness=f0,
            poop_pile=p0,
        )
        pee_steps = 4
        for i in range(pee_steps):
            frac = (i + 1) / pee_steps
            frames.append(
                _Keyframe(
                    duration_ms=380,
                    cursor_pos=rest_pos,
                    net_rx=(i % 2 == 0),
                    net_tx=(i % 2 == 1),
                    waifu_pose="pee",
                    waifu_speech="Tsss~ Kasa sulaa!" if has_pile else "Tsss~ Puhdas nurkka!",
                    waifu_x=pee_x,
                    waifu_facing="left",
                    waifu_fatness=f1,
                    poop_pile=p0 + (p1 - p0) * frac,
                    prop_kind="piss_stream",
                    prop_progress=frac,
                )
            )
        frames.append(
            _Keyframe(
                duration_ms=480,
                cursor_pos=rest_pos,
                net_rx=True,
                net_tx=False,
                waifu_pose="happy",
                waifu_speech="Noin~ Siistimpää!" if has_pile else "Helpotus! UwU~",
                waifu_x=pee_x,
                waifu_facing="left",
                waifu_fatness=f1,
                poop_pile=p1,
            )
        )
        _add_waifu_walk(
            frames,
            scene,
            wx0=pee_x,
            wx1=scene.waifu_anchor_x,
            p0=rest_pos,
            p1=rest_pos,
            smooth_video=smooth_video,
            end_facing="left",
            end_pose="idle",
            waifu_speech="Valmis! UwU~",
            tick_offset=90,
            waifu_fatness=f1,
            poop_pile=p1,
        )
        frames.append(
            _Keyframe(
                duration_ms=650,
                cursor_pos=rest_pos,
                net_rx=False,
                net_tx=True,
                waifu_pose="happy",
                waifu_speech="Valmis! UwU~",
                waifu_x=scene.waifu_anchor_x,
                waifu_facing="left",
                waifu_fatness=f1,
                poop_pile=p1,
            )
        )


def _build_storyboard(
    scene: DesktopScene,
    gallery_rects: dict[str, tuple[int, int, int, int]],
    *,
    smooth_video: bool = False,
    desktop_state: DesktopState | None = None,
) -> list[_Keyframe]:
    """Build a natural, readable keyframe sequence for the given 4:3 Windows XP desktop scene.

    When ``smooth_video=True`` (for 24fps H.264 MP4), motion segments use finer
    42ms steps for silky-smooth cursor glides and scrollbar dragging.
    """
    frames: list[_Keyframe] = []
    glide_steps = 8 if smooth_video else 4
    glide_ms = 42 if smooth_video else 70
    drag_steps_single = 20 if smooth_video else 10
    drag_steps_multi = 15 if smooth_video else 8
    drag_ms = 42 if smooth_video else 75
    return_steps = 14 if smooth_video else 8
    return_ms = 42 if smooth_video else 65

    rest_pos = (
        scene.win_x + int(scene.win_w * 0.72),
        scene.win_y + min(scene.win_h - 36, max(72, int(scene.win_h * 0.30))),
    )

    _add_program_launch_intro(
        frames, scene, rest_pos, smooth_video=smooth_video, desktop_state=desktop_state
    )

    if scene.waifu_action in ("feed", "poop", "pee") and scene.show_waifu:
        _add_waifu_care_sequence(frames, scene, rest_pos, smooth_video=smooth_video)
        return frames

    has_gallery = scene.gallery_count >= 2 and "next" in gallery_rects

    if has_gallery:
        # Locate the Picture & Fax Viewer "Next" button in body coords
        nx, ny, nw, nh = gallery_rects["next"]
        # Ensure gallery toolbar AND caption below it are cleanly visible in viewport
        toolbar_bottom = ny + nh + 24
        gallery_scroll = max(0, min(scene.max_scroll, toolbar_bottom - scene.viewport_h))
        next_screen_pt = (
            scene.client_x + nx + nw // 2,
            scene.body_y + (ny - gallery_scroll) + nh // 2,
        )

        # 1. Opening hold on Photo 1
        frames.append(
            _Keyframe(
                duration_ms=1350,
                scroll_y=gallery_scroll,
                photo_index=0,
                cursor_pos=rest_pos,
                cursor_kind="arrow",
                net_rx=True,
                net_tx=False,
                waifu_pose="idle",
                waifu_speech="UwU! Katsotaan!",
            )
        )

        # 2. Glide cursor to '>' Next button
        _add_cursor_glide(
            frames,
            rest_pos,
            next_screen_pt,
            steps=glide_steps,
            step_ms=glide_ms,
            scroll_y=gallery_scroll,
            photo_index=0,
            start_kind="arrow",
            end_kind="hand",
            tick_offset=1,
            waifu_pose="work",
            waifu_speech="Klikataan~",
        )

        # 3. Click through every remaining camera angle (1 -> 2 -> ... -> N-1)
        for next_idx in range(1, scene.gallery_count):
            cur_idx = next_idx - 1
            frames.append(
                _Keyframe(
                    duration_ms=160,
                    scroll_y=gallery_scroll,
                    photo_index=cur_idx,
                    gallery_hover="next",
                    cursor_pos=next_screen_pt,
                    cursor_kind="hand",
                    net_rx=True,
                    net_tx=True,
                    waifu_pose="work",
                    waifu_speech="Klikataan~",
                )
            )
            frames.append(
                _Keyframe(
                    duration_ms=125,
                    scroll_y=gallery_scroll,
                    photo_index=cur_idx,
                    gallery_pressed="next",
                    cursor_pos=(next_screen_pt[0] + 1, next_screen_pt[1] + 1),
                    cursor_kind="hand",
                    net_rx=False,
                    net_tx=True,
                    waifu_pose="work",
                    waifu_speech="Hai! Klik~",
                )
            )
            photo_tag = "OwO" if (next_idx % 2 == 1) else "Nyaa~"
            frames.append(
                _Keyframe(
                    duration_ms=1550,
                    scroll_y=gallery_scroll,
                    photo_index=next_idx,
                    gallery_hover="next",
                    cursor_pos=next_screen_pt,
                    cursor_kind="hand",
                    net_rx=True,
                    net_tx=(next_idx % 2 == 0),
                    waifu_pose="point",
                    waifu_speech=f"{photo_tag} {next_idx + 1}/{scene.gallery_count}!",
                )
            )

        last_photo = scene.gallery_count - 1
        cur_cursor = next_screen_pt

        # 4. If more weather/info content sits below the photo viewer, scroll smoothly down to show it!
        if scene.scrollable and scene.max_scroll > gallery_scroll + 24:
            thumb_top_pt = _scrollbar_thumb_center(scene, gallery_scroll)
            _add_cursor_glide(
                frames,
                cur_cursor,
                thumb_top_pt,
                steps=glide_steps,
                step_ms=glide_ms,
                scroll_y=gallery_scroll,
                photo_index=last_photo,
                start_kind="arrow",
                end_kind="arrow",
                tick_offset=10,
                waifu_pose="work",
                waifu_speech="Vieritetään...",
            )
            frames.append(
                _Keyframe(
                    duration_ms=130,
                    scroll_y=gallery_scroll,
                    photo_index=last_photo,
                    scrollbar_hover=True,
                    cursor_pos=thumb_top_pt,
                    cursor_kind="arrow",
                    net_rx=True,
                    net_tx=True,
                    waifu_pose="work",
                    waifu_speech="Vieritetään...",
                )
            )

            rem = scene.max_scroll - gallery_scroll
            stops = 2 if rem > scene.viewport_h * 0.95 else 1
            prev_y = gallery_scroll
            for s in range(1, stops + 1):
                target_y = gallery_scroll + int(round(rem * (s / stops)))
                _add_scroll_drag(
                    frames,
                    scene,
                    prev_y,
                    target_y,
                    steps=drag_steps_multi if stops > 1 else drag_steps_single,
                    step_ms=drag_ms,
                    photo_index=last_photo,
                    tick_offset=20 + s * 10,
                    waifu_speech="Vieritetään...",
                )
                stop_pt = _scrollbar_thumb_center(scene, target_y)
                frames.append(
                    _Keyframe(
                        duration_ms=2000,
                        scroll_y=target_y,
                        photo_index=last_photo,
                        scrollbar_hover=True,
                        cursor_pos=stop_pt,
                        cursor_kind="arrow",
                        net_rx=True,
                        net_tx=False,
                        waifu_pose="happy" if s == stops else "point",
                        waifu_speech="Valmis! UwU~" if s == stops else "OwO Katso!",
                    )
                )
                prev_y = target_y

            _add_scroll_drag(
                frames,
                scene,
                scene.max_scroll,
                gallery_scroll,
                steps=return_steps,
                step_ms=return_ms,
                photo_index=last_photo,
                tick_offset=60,
                waifu_speech="Takaisin! UwU~",
            )
            frames.append(
                _Keyframe(
                    duration_ms=300,
                    scroll_y=gallery_scroll,
                    photo_index=0,
                    cursor_pos=rest_pos,
                    cursor_kind="arrow",
                    net_rx=True,
                    net_tx=True,
                    waifu_pose="idle",
                    waifu_speech="UwU! Katsotaan!",
                )
            )
        else:
            frames.append(
                _Keyframe(
                    duration_ms=125,
                    scroll_y=gallery_scroll,
                    photo_index=last_photo,
                    gallery_pressed="next",
                    cursor_pos=(next_screen_pt[0] + 1, next_screen_pt[1] + 1),
                    cursor_kind="hand",
                    net_rx=True,
                    net_tx=True,
                    waifu_pose="happy",
                    waifu_speech="Valmis! UwU~",
                )
            )
        return frames

    if scene.scrollable:
        frames.append(
            _Keyframe(
                duration_ms=900,
                scroll_y=0,
                cursor_pos=rest_pos,
                cursor_kind="arrow",
                net_rx=True,
                net_tx=False,
                cmd_cursor_on=True,
                waifu_pose="idle",
                waifu_speech="UwU! Tarkistetaan!",
            )
        )
        frames.append(
            _Keyframe(
                duration_ms=900,
                scroll_y=0,
                cursor_pos=rest_pos,
                cursor_kind="arrow",
                net_rx=True,
                net_tx=True,
                cmd_cursor_on=False,
                waifu_pose="point",
                waifu_speech="Nyaa~ Loput!",
            )
        )

        thumb_start = _scrollbar_thumb_center(scene, 0)
        _add_cursor_glide(
            frames,
            rest_pos,
            thumb_start,
            steps=glide_steps + 1,
            step_ms=glide_ms,
            scroll_y=0,
            photo_index=0,
            tick_offset=2,
            waifu_pose="work",
            waifu_speech="Ehehe~ Vieritän!",
        )
        frames.append(
            _Keyframe(
                duration_ms=140,
                scroll_y=0,
                scrollbar_hover=True,
                cursor_pos=thumb_start,
                cursor_kind="arrow",
                net_rx=False,
                net_tx=True,
                cmd_cursor_on=True,
                waifu_pose="work",
                waifu_speech="Ehehe~ Vieritän!",
            )
        )

        num_stops = min(4, max(1, int(math.ceil(scene.max_scroll / max(1.0, scene.viewport_h * 0.85)))))
        prev_y = 0
        for s in range(1, num_stops + 1):
            target_y = int(round(scene.max_scroll * (s / num_stops)))
            drag_steps = drag_steps_single if num_stops == 1 else drag_steps_multi
            _add_scroll_drag(
                frames,
                scene,
                prev_y,
                target_y,
                steps=drag_steps,
                step_ms=drag_ms,
                tick_offset=10 * s,
                waifu_speech="Ehehe~ Vieritän!",
            )
            stop_pt = _scrollbar_thumb_center(scene, target_y)
            hold_ms = 2300 if s == num_stops else 1800
            is_last = s == num_stops
            trick_pose, trick_speech, _ = _pick_acro_trick(scene, desktop_state)
            frames.append(
                _Keyframe(
                    duration_ms=hold_ms // 2,
                    scroll_y=target_y,
                    scrollbar_hover=True,
                    cursor_pos=stop_pt,
                    cursor_kind="arrow",
                    net_rx=True,
                    net_tx=False,
                    cmd_cursor_on=True,
                    waifu_pose=trick_pose if is_last else "point",
                    waifu_speech=trick_speech if is_last else "OwO Katso!",
                )
            )
            frames.append(
                _Keyframe(
                    duration_ms=hold_ms - hold_ms // 2,
                    scroll_y=target_y,
                    scrollbar_hover=True,
                    cursor_pos=stop_pt,
                    cursor_kind="arrow",
                    net_rx=False,
                    net_tx=True,
                    cmd_cursor_on=False,
                    waifu_pose="happy" if is_last else "idle",
                    waifu_speech="Valmis! UwU~" if is_last else "OwO Katso!",
                )
            )
            prev_y = target_y

        _add_scroll_drag(
            frames,
            scene,
            scene.max_scroll,
            0,
            steps=return_steps,
            step_ms=return_ms,
            tick_offset=70,
            waifu_speech="Takaisin! UwU~",
        )
        frames.append(
            _Keyframe(
                duration_ms=200,
                scroll_y=0,
                scrollbar_hover=False,
                cursor_pos=thumb_start,
                cursor_kind="arrow",
                net_rx=True,
                net_tx=True,
                cmd_cursor_on=True,
                waifu_pose="idle",
                waifu_speech="UwU! Tarkistetaan!",
            )
        )
        return frames

    # Compact floating desktop card: calm living XP desktop loop!
    is_err = scene.icon_kind == "error"
    start_pos = (max(scene.win_x + 28, rest_pos[0] - 32), max(scene.win_y + 42, rest_pos[1] - 20))
    frames.append(
        _Keyframe(
            duration_ms=650,
            cursor_pos=start_pos,
            net_rx=True,
            net_tx=False,
            cmd_cursor_on=True,
            waifu_pose="sad" if is_err else "work",
            waifu_speech="Uuu... Virhe!" if is_err else "UwU! Hetkinen...",
        )
    )
    _add_cursor_glide(
        frames,
        start_pos,
        rest_pos,
        steps=6 if smooth_video else 3,
        step_ms=glide_ms if smooth_video else 80,
        scroll_y=0,
        photo_index=0,
        tick_offset=1,
        waifu_pose="work",
        waifu_speech="Uuu... Virhe!" if is_err else "UwU! Avataan~",
    )
    if is_err:
        idle_states = (
            (650, True, True, True, "sad", "Uuu... Virhe!"),
            (650, False, True, False, "sad", "Uuu... Virhe!"),
            (650, True, False, True, "work", "Kokeile uudestaan!"),
            (650, False, False, False, "idle", "Kokeile uudestaan!"),
        )
    else:
        trick_pose, trick_speech, trick_ms = _pick_acro_trick(scene, desktop_state)
        idle_states = (
            (650, True, True, True, "point", "Nyaa~ Ole hyvä!"),
            (650, False, True, False, "ara", "Ara~ Katsohan~"),
            (650, True, False, True, "shy", "Mmh~ UwU..."),
            (trick_ms, False, True, True, trick_pose, trick_speech),
            (650, False, False, False, "happy", "Valmis! UwU~"),
        )
    for dur, rx, tx, cmd_on, w_pose, w_speech in idle_states:
        frames.append(
            _Keyframe(
                duration_ms=dur,
                cursor_pos=rest_pos,
                net_rx=rx,
                net_tx=tx,
                cmd_cursor_on=cmd_on,
                waifu_pose=w_pose,
                waifu_speech=w_speech,
            )
        )
    return frames


# Canonical high-salience XP UI colors anchored into every GIF palette so tiny
# accents (Close 'X' crimson, 4-color Windows flag, green power LED, badges) stay vivid.
_XP_PALETTE_ANCHORS: tuple[tuple[int, int, int], ...] = (
    (226, 78, 52),   # XP Close button highlight red
    (198, 42, 20),   # XP Close button crimson
    (154, 24, 10),   # XP Close button deep red
    (242, 80, 34),   # Windows flag red
    (127, 186, 0),   # Windows flag green
    (0, 164, 239),   # Windows flag blue
    (255, 185, 0),   # Windows flag yellow
    (69, 245, 47),   # CRT power LED green
    (40, 184, 40),   # XP progress bar green
    (0, 84, 227),    # XP Luna royal blue
    (220, 38, 38),   # Error badge red
    (202, 138, 4),   # Warning badge amber
    (147, 51, 234),  # Purple accent
    PUBIC_HAIR_PINK,
    (255, 255, 225), # XP tooltip pale yellow
    (236, 233, 216), # XP Luna dialog beige
    (255, 255, 255), # Pure white
    (0, 0, 0),       # Pure black
)


def _build_master_palette(rgb_frames: list[Image.Image], has_photos: bool) -> Image.Image:
    """Build a single shared 256-color palette covering CRT bezel, XP UI accents, and photos."""
    n = len(rgb_frames)
    sample_indices = sorted({0, n // 3, (2 * n) // 3, n - 1}) if n > 1 else [0]
    sample_imgs = [rgb_frames[i] for i in sample_indices]

    tw = max(120, sample_imgs[0].width // 2)
    th = max(90, sample_imgs[0].height // 2)
    # Add a small anchor strip at the bottom of the temporary palette atlas so tiny
    # vivid XP UI colors (like the red Close button) always receive exact palette entries.
    anchor_h = 16
    atlas = Image.new("RGB", (tw * len(sample_imgs), th + anchor_h))
    for idx, im in enumerate(sample_imgs):
        atlas.paste(im.resize((tw, th), Image.BILINEAR), (idx * tw, 0))

    swatch_w = max(4, atlas.width // len(_XP_PALETTE_ANCHORS))
    for idx, col in enumerate(_XP_PALETTE_ANCHORS):
        x0 = idx * swatch_w
        x1 = atlas.width if idx == len(_XP_PALETTE_ANCHORS) - 1 else (idx + 1) * swatch_w
        atlas.paste(Image.new("RGB", (max(1, x1 - x0), anchor_h), col), (x0, th))

    # FASTOCTREE preserves vibrant small accents cleanly alongside smooth gradients & photos
    return atlas.quantize(colors=256, method=Image.Quantize.FASTOCTREE)


def _quantize_frames_clean(
    rgb_frames: list[Image.Image],
    master_palette: Image.Image,
    scene: DesktopScene,
    has_photos: bool,
) -> list[Image.Image]:
    """Quantize frames with zero dither shimmer on the static CRT bezel and smooth photos."""
    if not has_photos or not scene.crt_enabled:
        return [
            im.quantize(palette=master_palette, dither=Image.Dither.NONE) for im in rgb_frames
        ]

    # Quantize the static CRT bezel once with NONE dithering (zero grain, tiny GIF deltas),
    # and dither ONLY inside the CRT screen aperture where photos live!
    geo = scene.geo
    sx, sy, sw, sh = geo.screen_x, geo.screen_y, geo.screen_w, geo.screen_h
    base_p = rgb_frames[0].quantize(palette=master_palette, dither=Image.Dither.NONE)
    p_frames: list[Image.Image] = []
    for im in rgb_frames:
        frame_p = base_p.copy()
        screen_crop = im.crop((sx, sy, sx + sw, sy + sh))
        screen_p = screen_crop.quantize(
            palette=master_palette, dither=Image.Dither.FLOYDSTEINBERG
        )
        frame_p.paste(screen_p, (sx, sy))
        p_frames.append(frame_p)
    return p_frames


class _FramePainter:
    """Turns keyframes into finished output frames.

    The desktop layer is only recomposed when the desktop itself changes; otherwise just the
    area around the assistant and the cursor is redrawn and re-shaded by the CRT.
    """

    def __init__(
        self,
        renderer: CardRenderer,
        scene: DesktopScene,
        body0: Image.Image,
        desktop_state: DesktopState | None,
        first_keyframe: _Keyframe,
        *,
        dt: float = STEP_DT,
    ) -> None:
        self.renderer = renderer
        self.scene = scene
        self.dt = dt
        self._bodies: dict[tuple[int, str | None, str | None, bool], Image.Image] = {
            (0, None, None, True): body0
        }
        self._compositor = CRTCompositor(scene.geo) if scene.crt_enabled else None
        self._layer_key: _Keyframe | None = None
        self._layer: Image.Image | None = None
        self._layer_out: Image.Image | None = None
        self.bottom_y = scene.screen_h - scene.taskbar_h
        self._poop_pile = scene.initial_poop_pile
        self._time_s = 0.0
        self._food_kind = resolve_food_kind(
            scene.waifu_action_arg,
            seed=desktop_state.action_counter if desktop_state else 0,
        )
        self.actor: WaifuActor | None = None
        if scene.show_waifu:
            start_x = first_keyframe.waifu_x
            self.actor = WaifuActor(
                start_x if start_x is not None else scene.waifu_anchor_x,
                height=scene.waifu_height,
                bottom_y=self.bottom_y,
                facing=first_keyframe.waifu_facing,
                pose=first_keyframe.waifu_pose if first_keyframe.waifu_pose != "walk" else "idle",
                seed=desktop_state.action_counter if desktop_state else 0,
                fatness=scene.initial_waifu_fatness,
            )

    def body_for(self, kf: _Keyframe) -> Image.Image:
        cmd_key = kf.cmd_cursor_on if self.scene.has_code_block else True
        key = (kf.photo_index, kf.gallery_hover, kf.gallery_pressed, cmd_key)
        body = self._bodies.get(key)
        if body is None:
            body, _ = self.renderer.render_body_canvas(
                self.scene,
                photo_index=kf.photo_index,
                hover_target=kf.gallery_hover,
                pressed_target=kf.gallery_pressed,
                cmd_cursor_on=cmd_key,
            )
            self._bodies[key] = body
        return body

    def _update_layer(self, kf: _Keyframe) -> None:
        # Everything that does not change the desktop layer is blanked out of the cache key
        key = replace(
            kf, duration_ms=0, cursor_pos=None, cursor_kind="arrow", waifu_pose="", waifu_speech=None,
            waifu_x=None, waifu_facing="", waifu_fatness=None, poop_pile=None, prop_kind=None, prop_progress=0.0,
            cmd_cursor_on=kf.cmd_cursor_on if self.scene.has_code_block else True,
        )
        if key == self._layer_key:
            return
        self._layer, _ = self.renderer.compose_desktop_layer(
            self.scene,
            self.body_for(kf),
            scroll_y=kf.scroll_y,
            scrollbar_hover=kf.scrollbar_hover,
            scrollbar_pressed=kf.scrollbar_pressed,
            net_rx=kf.net_rx,
            net_tx=kf.net_tx,
            show_active_window=kf.show_active_window,
            closing_window_visible=kf.closing_window_visible,
            closing_window_raised=kf.closing_window_raised,
            close_hovered=kf.close_hovered,
            close_pressed=kf.close_pressed,
            selected_icon_id=kf.selected_icon_id,
            zoom_rect=kf.zoom_rect,
        )
        self._layer_out = (
            self._compositor.composite_frame(self._layer) if self._compositor is not None else self._layer
        )
        self._layer_key = key

    def paint(self, kf: _Keyframe) -> Image.Image:
        """Compose the current simulation state on top of the desktop described by ``kf``."""
        self._update_layer(kf)
        assert self._layer is not None and self._layer_out is not None
        screen = self._layer.copy()
        touched: list[tuple[int, int, int, int]] = []
        is_peeing = kf.prop_kind == "piss_stream"
        pile_cx, pile_floor = poop_pile_anchor(
            self.scene.screen_w, self.scene.screen_h, self.scene.taskbar_h
        )
        if self._poop_pile > 0.02 or is_peeing:
            pile_box = draw_poop_pile(
                screen,
                self._poop_pile,
                screen_w=self.scene.screen_w,
                screen_h=self.scene.screen_h,
                taskbar_h=self.scene.taskbar_h,
                time_s=self._time_s,
                splashing=is_peeing,
            )
            if pile_box is not None:
                touched.append(pile_box)
        if kf.prop_kind == "poop_drop":
            drop_box = draw_poop_drop(
                screen,
                x=pile_cx,
                start_y=self.bottom_y - self.scene.waifu_height * 0.28,
                end_y=pile_floor - 6,
                progress=kf.prop_progress,
            )
            if drop_box is not None:
                touched.append(drop_box)
        if self.actor is not None:
            box = draw_waifu_frame(
                screen,
                self.actor.rig,
                x=self.actor.x,
                bottom_y=self.bottom_y,
                height=self.scene.waifu_height,
                speech=kf.waifu_speech,
                font_speech=self.renderer.font_small_bold,
            )
            if box is not None:
                touched.append(box)
            if is_peeing:
                piss_box = draw_piss_stream(
                    screen,
                    waifu_x=self.actor.x,
                    bottom_y=self.bottom_y,
                    waifu_height=self.scene.waifu_height,
                    facing=self.actor.facing,
                    target_x=pile_cx,
                    target_y=pile_floor - 10,
                    time_s=self._time_s,
                )
                if piss_box is not None:
                    touched.append(piss_box)
            elif kf.prop_kind == "food":
                food_box = draw_food_prop(
                    screen,
                    waifu_x=self.actor.x,
                    bottom_y=self.bottom_y,
                    waifu_height=self.scene.waifu_height,
                    facing=self.actor.facing,
                    food_kind=self._food_kind,
                    bite_progress=kf.prop_progress,
                    time_s=self._time_s,
                )
                if food_box is not None:
                    touched.append(food_box)
        if kf.cursor_pos is not None:
            cx, cy = kf.cursor_pos
            draw_xp_cursor(screen, cx, cy, kind=kf.cursor_kind)
            touched.append((cx - 24, cy - 24, cx + 40, cy + 40))
        if self._compositor is None:
            return screen
        out = self._layer_out.copy()
        for box in touched:
            self._compositor.update_region(out, screen, box)
        return out

    def _target_x(self, kf: _Keyframe) -> float:
        return float(kf.waifu_x if kf.waifu_x is not None else self.scene.waifu_anchor_x)

    def frames(self, kf: _Keyframe, count: int, *, last_only: bool = False) -> Iterator[Image.Image]:
        """Simulate ``count`` output frames of ``kf``. Unchanged frames repeat the same object."""
        previous: Image.Image | None = None
        start_x = self.actor.x if self.actor is not None else 0.0
        start_pile = self._poop_pile
        target_pile = kf.poop_pile if kf.poop_pile is not None else start_pile
        for i in range(1, count + 1):
            frac = i / count
            self._time_s += self.dt
            self._poop_pile = start_pile + (target_pile - start_pile) * frac
            if self.actor is not None:
                self.actor.step(
                    x=start_x + (self._target_x(kf) - start_x) * frac,
                    facing=kf.waifu_facing,
                    pose=kf.waifu_pose,
                    speech=kf.waifu_speech,
                    look_at=kf.cursor_pos,
                    dt=self.dt,
                    fatness=kf.waifu_fatness,
                )
            if last_only and i < count:
                continue
            # Calm moments are drawn "on twos" like hand-drawn animation; action on ones
            prop_active = kf.prop_kind is not None or self._poop_pile >= 1.2
            still = not prop_active and (self.actor is None or (not self.actor.is_moving and i % 2 == 0))
            if previous is None or not still:
                previous = self.paint(kf)
            yield previous


def _prepare_performance(
    card: Card,
    theme: Theme,
    *,
    smooth_video: bool,
    desktop_state: DesktopState | None,
    dt: float = STEP_DT,
) -> tuple[CardRenderer, DesktopScene, list[_Keyframe], _FramePainter]:
    renderer = CardRenderer(card, theme, desktop_state=desktop_state)
    scene = renderer.build_scene()
    body0, gallery_rects = renderer.render_body_canvas(scene, photo_index=0, cmd_cursor_on=True)
    keyframes = _build_storyboard(
        scene, gallery_rects, smooth_video=smooth_video, desktop_state=desktop_state
    )
    if not smooth_video and scene.show_waifu:
        keyframes = _split_long_holds(keyframes, _GIF_HOLD_MS)
    painter = _FramePainter(renderer, scene, body0, desktop_state, keyframes[0], dt=dt)
    return renderer, scene, keyframes, painter


def _split_long_holds(keyframes: list[_Keyframe], max_ms: int) -> list[_Keyframe]:
    """Cut long holds into pieces so she stays alive in keyframe-based formats (GIF)."""
    out: list[_Keyframe] = []
    for kf in keyframes:
        # A regular hold can skip over the inverted pose of a fast flip.
        hold_ms = max_ms
        if kf.waifu_pose in {"backflip", "cartwheel", "handstand", "headstand"}:
            hold_ms = min(hold_ms, round(2 * STEP_DT * 1000))
        parts = max(1, math.ceil(kf.duration_ms / hold_ms))
        base = kf.duration_ms // parts
        out += [replace(kf, duration_ms=base)] * (parts - 1)
        out.append(replace(kf, duration_ms=kf.duration_ms - base * (parts - 1)))
    return out


def _state_after(
    renderer: CardRenderer, scene: DesktopScene, painter: _FramePainter, last: _Keyframe
) -> DesktopState:
    """Desktop state matching the final frame the chat saw."""
    return renderer.build_next_desktop_state(
        scene,
        final_waifu_x=last.waifu_x,
        window_png=renderer.capture_window_pixels(scene, painter.body_for(last), scroll_y=last.scroll_y),
        waifu_facing=last.waifu_facing,
        cursor_pos=last.cursor_pos,
    )


def _paint_keyframes(
    painter: _FramePainter, keyframes: list[_Keyframe]
) -> tuple[list[Image.Image], list[int]]:
    """One image per keyframe, with the simulation still running at full rate in between."""
    durations = [max(40, int(kf.duration_ms)) for kf in keyframes]
    images = [
        next(painter.frames(kf, max(1, round(ms / 1000.0 / STEP_DT)), last_only=True))
        for kf, ms in zip(keyframes, durations)
    ]
    return images, durations


def _render_rgb_keyframes_with_renderer(
    card: Card,
    theme: Theme,
    *,
    smooth_video: bool = False,
    desktop_state: DesktopState | None = None,
) -> tuple[CardRenderer, DesktopScene, list[_Keyframe], list[Image.Image], list[int]]:
    """Render one 24-bit RGB image per storyboard keyframe + durations (ms)."""
    renderer, scene, keyframes, painter = _prepare_performance(
        card, theme, smooth_video=smooth_video, desktop_state=desktop_state
    )
    rgb_frames, durations = _paint_keyframes(painter, keyframes)
    return renderer, scene, keyframes, rgb_frames, durations


def _render_rgb_keyframes(
    card: Card,
    theme: Theme,
    *,
    smooth_video: bool = False,
    desktop_state: DesktopState | None = None,
) -> tuple[DesktopScene, list[_Keyframe], list[Image.Image], list[int]]:
    """Render one 24-bit RGB image per storyboard keyframe + durations (ms)."""
    _renderer, scene, keyframes, rgb_frames, durations = _render_rgb_keyframes_with_renderer(
        card, theme, smooth_video=smooth_video, desktop_state=desktop_state
    )
    return scene, keyframes, rgb_frames, durations


def _ensure_even_rgb(frame: Image.Image) -> Image.Image:
    w, h = frame.size
    ew = w - (w % 2)
    eh = h - (h % 2)
    if (ew, eh) == (w, h):
        return frame
    return frame.crop((0, 0, ew, eh))


def _resolve_ffmpeg(ffmpeg_path: str | None) -> str | None:
    candidate = (ffmpeg_path or "ffmpeg").strip() or "ffmpeg"
    if Path(candidate).is_file():
        return candidate
    return shutil.which(candidate)


def render_card_video(
    card: Card,
    theme: Theme = XP_THEME,
    *,
    fps: int = 24,
    crf: int = 17,
    ffmpeg_path: str | None = None,
    sound: bool | None = None,
    desktop_state: DesktopState | None = None,
) -> RenderedVideo:
    """Render a Card as a full 24-bit color H.264 MP4 video of a 4:3 Windows XP CRT desktop.

    Produces a streaming-ready (`+faststart`, `yuv420p`) MP4 with synchronized stereo
    AAC Windows XP / CRT / mouse / waifu audio suitable for Telegram `reply_video`.
    """
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path or getattr(theme, "ffmpeg_path", "ffmpeg"))
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found for MP4 video rendering")

    eff_fps = max(12, min(60, int(fps)))
    renderer, scene, keyframes, painter = _prepare_performance(
        card, theme, smooth_video=True, desktop_state=desktop_state, dt=1.0 / eff_fps
    )
    durations = [max(40, int(kf.duration_ms)) for kf in keyframes]
    total_size = (scene.geo.total_w, scene.geo.total_h) if scene.crt_enabled else (scene.screen_w, scene.screen_h)
    w, h = (side - side % 2 for side in total_size)

    # Precompute exact per-keyframe output frame repeats so audio aligns to 0ms drift
    repeats = [max(1, int(round(dur_ms * eff_fps / 1000.0))) for dur_ms in durations]
    frame_starts_s: list[float] = []
    cum_frames = 0
    for rep in repeats:
        frame_starts_s.append(cum_frames / eff_fps)
        cum_frames += rep
    total_out_frames = cum_frames
    total_duration_s = total_out_frames / eff_fps

    use_sound = bool(getattr(theme, "sound_enabled", True)) if sound is None else bool(sound)

    with tempfile.TemporaryDirectory(prefix="piv_xp_vid_") as tmpdir:
        out_path = str(Path(tmpdir) / "card.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(eff_fps),
            "-i",
            "pipe:0",
        ]

        if use_sound:
            wav_path = Path(tmpdir) / "soundtrack.wav"
            wav_bytes = build_xp_soundtrack_wav(
                keyframes,
                frame_starts_s,
                total_duration_s,
                crt_enabled=scene.crt_enabled,
                is_error=(scene.icon_kind == "error"),
                waifu_enabled=scene.show_waifu,
                screen_w=scene.geo.screen_w,
                sr=SAMPLE_RATE,
            )
            wav_path.write_bytes(wav_bytes)
            cmd.extend(["-i", str(wav_path)])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "high",
                "-level",
                "4.0",
                "-movflags",
                "+faststart",
            ]
        )

        if use_sound:
            cmd.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "2",
                    "-shortest",
                ]
            )
        else:
            cmd.append("-an")

        cmd.extend(["-f", "mp4", out_path])

        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        ) as proc:
            assert proc.stdin is not None
            try:
                # Frames are streamed: a whole video of raw frames would not fit in memory
                last_frame: Image.Image | None = None
                raw = b""
                for kf, repeat in zip(keyframes, repeats):
                    for frame in painter.frames(kf, repeat):
                        if frame is not last_frame:
                            raw = _ensure_even_rgb(frame).convert("RGB").tobytes()
                            last_frame = frame
                        proc.stdin.write(raw)
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            ret = proc.wait(timeout=60)
            if ret != 0:
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg MP4 encode failed (exit {ret}): {err_txt}")

        mp4_bytes = Path(out_path).read_bytes()

    next_state = _state_after(renderer, scene, painter, keyframes[-1])
    duration_sec = max(1, int(round(total_out_frames / eff_fps)))
    return RenderedVideo(
        data=mp4_bytes,
        width=w,
        height=h,
        duration=duration_sec,
        mime_type="video/mp4",
        next_desktop_state=next_state,
    )


def render_card_mp4(
    card: Card,
    theme: Theme = XP_THEME,
    *,
    fps: int = 24,
    crf: int = 17,
    ffmpeg_path: str | None = None,
    sound: bool | None = None,
    desktop_state: DesktopState | None = None,
) -> bytes:
    """Convenience wrapper returning raw H.264 MP4 bytes for a 4:3 Windows XP CRT card."""
    return render_card_video(
        card,
        theme,
        fps=fps,
        crf=crf,
        ffmpeg_path=ffmpeg_path,
        sound=sound,
        desktop_state=desktop_state,
    ).data


def render_card_gif(
    card: Card,
    theme: Theme = XP_THEME,
    *,
    desktop_state: DesktopState | None = None,
) -> bytes:
    """Render a Card as an animated 4:3 Windows XP Luna desktop inside a CRT monitor (GIF bytes)."""
    return render_card_animation(card, theme, desktop_state=desktop_state).data


def render_card_animation(
    card: Card,
    theme: Theme = XP_THEME,
    *,
    desktop_state: DesktopState | None = None,
) -> RenderedVideo:
    """Render the GIF version together with the desktop state it leaves behind."""
    renderer, scene, keyframes, painter = _prepare_performance(
        card, theme, smooth_video=False, desktop_state=desktop_state
    )
    rgb_frames, durations = _paint_keyframes(painter, keyframes)

    # Quantize all frames against one shared palette so the static CRT bezel stays rock-solid
    # with zero dither shimmer and tiny delta-optimized GIF file size!
    has_photos = scene.gallery_count > 0 or any(
        el.__class__.__name__ in ("ImageElement", "ImageGridElement") for el in card.elements
    )
    master_palette = _build_master_palette(rgb_frames, has_photos=has_photos)
    p_frames = _quantize_frames_clean(rgb_frames, master_palette, scene, has_photos=has_photos)

    out = BytesIO()
    p_frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=p_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return RenderedVideo(
        data=out.getvalue(),
        width=rgb_frames[0].width,
        height=rgb_frames[0].height,
        duration=max(1, round(sum(durations) / 1000.0)),
        mime_type="image/gif",
        next_desktop_state=_state_after(renderer, scene, painter, keyframes[-1]),
    )


def render_card_still(
    card: Card,
    theme: Theme = XP_THEME,
    *,
    desktop_state: DesktopState | None = None,
) -> RenderedVideo:
    """Render the static PNG version together with the desktop state it leaves behind."""
    renderer = CardRenderer(card, theme, desktop_state=desktop_state)
    data, next_state = renderer.render_with_state()
    with Image.open(BytesIO(data)) as im:
        width, height = im.size
    return RenderedVideo(
        data=data, width=width, height=height, duration=0, mime_type="image/png", next_desktop_state=next_state
    )
