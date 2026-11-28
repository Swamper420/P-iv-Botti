"""Animated 4:3 Windows XP CRT desktop GIF storyboard engine.

Choreographs realistic Windows XP desktop interactions:
- Smooth mouse cursor glides with natural easing
- Clicking through multi-image galleries in Windows Picture & Fax Viewer
- Grabbing and dragging the Luna vertical scrollbar through long content
- Subtle living desktop details (blinking system tray network monitors & cmd cursor)
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import logging
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image

from bot.rendering.crt_monitor import CRTCompositor
from bot.rendering.desktop_state import DesktopState, app_display_name
from bot.rendering.engine import CardRenderer, DesktopScene
from bot.rendering.models import XP_THEME, Card, Theme
from bot.rendering.sound import SAMPLE_RATE, build_xp_soundtrack_wav
from bot.rendering.xp_chrome import get_xp_window_close_rect

LOGGER = logging.getLogger(__name__)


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
    waifu_bob_y: int = 0
    waifu_lean_x: int = 0
    waifu_speech: str | None = None
    waifu_x: int | None = None
    waifu_facing: str = "left"
    waifu_tilt_deg: float = 0.0
    show_active_window: bool = True
    closing_window_visible: bool = False
    closing_window_active: bool = True
    close_hovered: bool = False
    close_pressed: bool = False
    selected_icon_id: str | None = None
    zoom_rect: tuple[int, int, int, int] | None = None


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
        bob = -2 if (i % 4 in (1, 2)) else 0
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
                waifu_bob_y=bob,
                waifu_lean_x=-4 if waifu_pose == "work" else 0,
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
        bob = -2 if (i % 4 in (1, 2)) else 0
        lean = -5 - (1 if (i % 3 == 0) else 0)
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
                waifu_bob_y=bob,
                waifu_lean_x=lean,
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


def _add_waifu_walk(
    frames: list[_Keyframe],
    *,
    wx0: int,
    wx1: int,
    p0: tuple[int, int],
    p1: tuple[int, int],
    steps: int,
    step_ms: int,
    show_active_window: bool = False,
    closing_window_visible: bool = False,
    closing_window_active: bool = True,
    selected_icon_id: str | None = None,
    scroll_y: int = 0,
    photo_index: int = 0,
    end_facing: str = "left",
    end_pose: str = "point",
    end_kind: str = "arrow",
    waifu_speech: str | None = None,
    tick_offset: int = 0,
) -> None:
    """Choreograph the waifu walking smoothly across the screen with stride bob & tilt."""
    dx = wx1 - wx0
    move_facing = "right" if dx > 10 else "left"
    step_cycles = max(1.0, abs(dx) / 72.0)
    for i in range(1, steps + 1):
        t = i / steps
        e = _ease_in_out(t)
        wx = int(round(wx0 + dx * e))
        pos = _cursor_arc(p0, p1, t)
        is_last = i == steps
        if is_last or abs(dx) < 8:
            facing = end_facing
            bob = 0
            tilt = 0.0
            pose = end_pose
        else:
            facing = move_facing
            phase = t * step_cycles * math.pi
            bob = -int(round(abs(math.sin(phase)) * 5.0))
            tilt = math.sin(phase * 2.0) * 2.4
            pose = "work" if (i % 2 == 1) else "idle"
        tick = tick_offset + i
        frames.append(
            _Keyframe(
                duration_ms=step_ms,
                scroll_y=scroll_y,
                photo_index=photo_index,
                cursor_pos=pos,
                cursor_kind=end_kind if is_last else "arrow",
                net_rx=(tick % 3 != 0),
                net_tx=(tick % 2 == 0),
                cmd_cursor_on=(tick % 2 == 0),
                waifu_pose=pose,
                waifu_bob_y=bob,
                waifu_lean_x=-2 if pose == "work" else 0,
                waifu_speech=waifu_speech,
                waifu_x=wx,
                waifu_facing=facing,
                waifu_tilt_deg=tilt,
                show_active_window=show_active_window,
                closing_window_visible=closing_window_visible,
                closing_window_active=closing_window_active,
                selected_icon_id=selected_icon_id,
            )
        )


def _add_program_launch_intro(
    frames: list[_Keyframe],
    scene: DesktopScene,
    rest_pos: tuple[int, int],
    *,
    smooth_video: bool,
) -> None:
    """Choreograph closing any old window, clicking the command's desktop icon, and launching it."""
    if not scene.icon_rects or scene.app_id not in scene.icon_rects:
        return

    step_ms = 42 if smooth_video else 65
    walk_steps = 8 if smooth_video else 4
    cur_wx = scene.initial_waifu_x
    cur_cursor = rest_pos

    # 1. If an old window must be closed first, walk near it and click its red [X] button!
    if scene.window_to_close is not None:
        w_old = scene.window_to_close
        close_rect = get_xp_window_close_rect(
            w_old.win_x, w_old.win_y, w_old.win_w, titlebar_h=30, border_w=3
        )
        close_pt = ((close_rect[0] + close_rect[2]) // 2, (close_rect[1] + close_rect[3]) // 2)
        frames.append(
            _Keyframe(
                duration_ms=320,
                cursor_pos=cur_cursor,
                waifu_pose="idle",
                waifu_x=cur_wx,
                waifu_facing="left",
                waifu_speech="Suljetaan vanha~",
                show_active_window=False,
                closing_window_visible=True,
                closing_window_active=True,
            )
        )
        near_close_wx = max(140, min(scene.screen_w - 54, w_old.win_x + w_old.win_w + 34))
        _add_waifu_walk(
            frames,
            wx0=cur_wx,
            wx1=near_close_wx,
            p0=cur_cursor,
            p1=close_pt,
            steps=walk_steps,
            step_ms=step_ms,
            show_active_window=False,
            closing_window_visible=True,
            closing_window_active=True,
            end_facing="left",
            end_pose="work",
            end_kind="hand",
            waifu_speech="Suljetaan vanha~",
            tick_offset=1,
        )
        cur_wx = near_close_wx
        cur_cursor = close_pt

        # Hover & press [X]
        frames.append(
            _Keyframe(
                duration_ms=110,
                cursor_pos=close_pt,
                cursor_kind="hand",
                waifu_pose="work",
                waifu_lean_x=-3,
                waifu_x=cur_wx,
                waifu_speech="Klik!",
                show_active_window=False,
                closing_window_visible=True,
                closing_window_active=True,
                close_hovered=True,
            )
        )
        frames.append(
            _Keyframe(
                duration_ms=110,
                cursor_pos=(close_pt[0] + 1, close_pt[1] + 1),
                cursor_kind="hand",
                waifu_pose="work",
                waifu_bob_y=-2,
                waifu_lean_x=-5,
                waifu_x=cur_wx,
                waifu_speech="Klik!",
                show_active_window=False,
                closing_window_visible=True,
                closing_window_active=True,
                close_pressed=True,
            )
        )
        # Quick XP wireframe shrink toward taskbar
        old_rect = (w_old.win_x, w_old.win_y, w_old.win_x + w_old.win_w, w_old.win_y + w_old.win_h)
        taskbar_target = (140, scene.screen_h - scene.taskbar_h, 240, scene.screen_h - 4)
        for z_idx in (1, 2):
            frames.append(
                _Keyframe(
                    duration_ms=50,
                    cursor_pos=close_pt,
                    waifu_pose="idle",
                    waifu_x=cur_wx,
                    waifu_speech="Noin~",
                    show_active_window=False,
                    closing_window_visible=False,
                    zoom_rect=_lerp_rect(old_rect, taskbar_target, z_idx / 3.0),
                )
            )
    elif scene.background_windows:
        # An old window is open and we're going to open the new app on top of it!
        frames.append(
            _Keyframe(
                duration_ms=340,
                cursor_pos=cur_cursor,
                waifu_pose="idle",
                waifu_x=cur_wx,
                waifu_facing="left",
                waifu_speech="Avataan päälle! UwU~",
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
        wx0=cur_wx,
        wx1=walk_icon_wx,
        p0=cur_cursor,
        p1=icon_pt,
        steps=walk_steps + 2,
        step_ms=step_ms,
        show_active_window=False,
        closing_window_visible=False,
        end_facing="left",
        end_pose="point",
        end_kind="hand",
        waifu_speech=f"Avataan {app_label}!",
        tick_offset=12,
    )
    cur_wx = walk_icon_wx

    # Select icon + double-click
    frames.append(
        _Keyframe(
            duration_ms=120,
            cursor_pos=icon_pt,
            cursor_kind="hand",
            waifu_pose="point",
            waifu_bob_y=-2,
            waifu_x=cur_wx,
            waifu_facing="left",
            waifu_speech=f"Avataan {app_label}!",
            show_active_window=False,
            selected_icon_id=scene.app_id,
        )
    )
    frames.append(
        _Keyframe(
            duration_ms=110,
            cursor_pos=(icon_pt[0] + 1, icon_pt[1] + 1),
            cursor_kind="hand",
            waifu_pose="work",
            waifu_bob_y=-3,
            waifu_lean_x=-3,
            waifu_x=cur_wx,
            waifu_facing="left",
            waifu_speech="Klik-klik~!",
            show_active_window=False,
            selected_icon_id=scene.app_id,
        )
    )

    # 3. Classic Windows XP wireframe zoom-open from desktop icon to target window!
    win_rect = (scene.win_x, scene.win_y, scene.win_x + scene.win_w, scene.win_y + scene.win_h)
    zoom_steps = 3
    for zi in range(1, zoom_steps + 1):
        frac = zi / (zoom_steps + 1)
        wx_step = int(round(cur_wx + (scene.waifu_anchor_x - cur_wx) * (frac * 0.35)))
        frames.append(
            _Keyframe(
                duration_ms=48,
                cursor_pos=icon_pt,
                cursor_kind="arrow",
                waifu_pose="idle",
                waifu_bob_y=-2 if zi % 2 else 0,
                waifu_x=wx_step,
                waifu_facing="right" if scene.waifu_anchor_x > cur_wx + 10 else "left",
                waifu_speech="UwU~",
                show_active_window=False,
                selected_icon_id=scene.app_id,
                zoom_rect=_lerp_rect((ix0, iy0, ix1, iy1), win_rect, frac),
            )
        )
    mid_wx = int(round(cur_wx + (scene.waifu_anchor_x - cur_wx) * 0.35))

    # 4. Window pops open! Waifu walks smoothly back to her presentation spot on the right
    _add_waifu_walk(
        frames,
        wx0=mid_wx,
        wx1=scene.waifu_anchor_x,
        p0=icon_pt,
        p1=rest_pos,
        steps=walk_steps,
        step_ms=step_ms,
        show_active_window=True,
        end_facing="left",
        end_pose="idle",
        end_kind="arrow",
        waifu_speech="UwU! Katsotaan!",
        tick_offset=30,
    )


def _build_storyboard(
    scene: DesktopScene,
    gallery_rects: dict[str, tuple[int, int, int, int]],
    *,
    smooth_video: bool = False,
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

    _add_program_launch_intro(frames, scene, rest_pos, smooth_video=smooth_video)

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
                    waifu_lean_x=-4,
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
                    waifu_bob_y=-3,
                    waifu_lean_x=-6,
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
                    waifu_bob_y=-1,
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
                    waifu_lean_x=-5,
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
                        waifu_bob_y=-1,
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
                waifu_bob_y=-1,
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
                waifu_lean_x=-5,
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
                    waifu_pose="happy" if is_last else "point",
                    waifu_bob_y=-1,
                    waifu_speech="Valmis! UwU~" if is_last else "OwO Katso!",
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
                    waifu_bob_y=0,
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
            waifu_pose="work",
            waifu_lean_x=-3,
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
            (650, True, True, True, "work", 0, "Uuu... Virhe!"),
            (650, False, True, False, "idle", -1, "Uuu... Virhe!"),
            (650, True, False, True, "work", 0, "OwO? Kokeile taas!"),
            (650, False, False, False, "idle", -1, "OwO? Kokeile taas!"),
        )
    else:
        idle_states = (
            (650, True, True, True, "point", -1, "Nyaa~ Ole hyvä!"),
            (650, False, True, False, "point", 0, "Nyaa~ Ole hyvä!"),
            (650, True, False, True, "happy", -2, "Valmis! UwU~"),
            (650, False, False, False, "happy", 0, "Valmis! UwU~"),
        )
    for dur, rx, tx, cmd_on, w_pose, w_bob, w_speech in idle_states:
        frames.append(
            _Keyframe(
                duration_ms=dur,
                cursor_pos=rest_pos,
                net_rx=rx,
                net_tx=tx,
                cmd_cursor_on=cmd_on,
                waifu_pose=w_pose,
                waifu_bob_y=w_bob,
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


def _render_rgb_keyframes_with_renderer(
    card: Card,
    theme: Theme,
    *,
    smooth_video: bool = False,
    desktop_state: DesktopState | None = None,
) -> tuple[CardRenderer, DesktopScene, list[_Keyframe], list[Image.Image], list[int]]:
    """Render all storyboard keyframes as crisp 24-bit RGB images + durations (ms)."""
    renderer = CardRenderer(card, theme, desktop_state=desktop_state)
    scene = renderer.build_scene()

    body_cache: dict[tuple[int, str | None, str | None, bool], Image.Image] = {}
    body0, gallery_rects = renderer.render_body_canvas(
        scene, photo_index=0, cmd_cursor_on=True
    )
    body_cache[(0, None, None, True)] = body0

    keyframes = _build_storyboard(scene, gallery_rects, smooth_video=smooth_video)
    compositor = CRTCompositor(scene.geo) if scene.crt_enabled else None

    rgb_frames: list[Image.Image] = []
    durations: list[int] = []

    for kf in keyframes:
        cmd_key = kf.cmd_cursor_on if scene.has_code_block else True
        cache_key = (kf.photo_index, kf.gallery_hover, kf.gallery_pressed, cmd_key)
        body = body_cache.get(cache_key)
        if body is None:
            body, _ = renderer.render_body_canvas(
                scene,
                photo_index=kf.photo_index,
                hover_target=kf.gallery_hover,
                pressed_target=kf.gallery_pressed,
                cmd_cursor_on=cmd_key,
            )
            body_cache[cache_key] = body

        screen_img, _ = renderer.compose_desktop_frame(
            scene,
            body,
            scroll_y=kf.scroll_y,
            scrollbar_hover=kf.scrollbar_hover,
            scrollbar_pressed=kf.scrollbar_pressed,
            cursor_pos=kf.cursor_pos,
            cursor_kind=kf.cursor_kind,
            net_rx=kf.net_rx,
            net_tx=kf.net_tx,
            waifu_pose=kf.waifu_pose,
            waifu_bob_y=kf.waifu_bob_y,
            waifu_lean_x=kf.waifu_lean_x,
            waifu_speech=kf.waifu_speech,
            waifu_x=kf.waifu_x,
            waifu_facing=kf.waifu_facing,
            waifu_tilt_deg=kf.waifu_tilt_deg,
            show_active_window=kf.show_active_window,
            closing_window_visible=kf.closing_window_visible,
            closing_window_active=kf.closing_window_active,
            close_hovered=kf.close_hovered,
            close_pressed=kf.close_pressed,
            selected_icon_id=kf.selected_icon_id,
            zoom_rect=kf.zoom_rect,
        )
        frame_rgb = compositor.composite_frame(screen_img) if compositor is not None else screen_img
        rgb_frames.append(frame_rgb)
        durations.append(max(40, int(kf.duration_ms)))

    return renderer, scene, keyframes, rgb_frames, durations


def _render_rgb_keyframes(
    card: Card,
    theme: Theme,
    *,
    smooth_video: bool = False,
    desktop_state: DesktopState | None = None,
) -> tuple[DesktopScene, list[_Keyframe], list[Image.Image], list[int]]:
    """Render all storyboard keyframes as crisp 24-bit RGB images + durations (ms)."""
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
    renderer, scene, keyframes, rgb_frames, durations = _render_rgb_keyframes_with_renderer(
        card, theme, smooth_video=True, desktop_state=desktop_state
    )
    if not rgb_frames:
        raise RuntimeError("No frames generated for video")

    first = _ensure_even_rgb(rgb_frames[0])
    w, h = first.size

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
                for idx, (frame, repeat) in enumerate(zip(rgb_frames, repeats)):
                    im = first if idx == 0 else _ensure_even_rgb(frame)
                    raw = im.convert("RGB").tobytes()
                    for _ in range(repeat):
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

    final_wx = keyframes[-1].waifu_x if keyframes and keyframes[-1].waifu_x is not None else scene.waifu_anchor_x
    next_state = renderer.build_next_desktop_state(scene, final_waifu_x=final_wx)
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
    scene, _keyframes, rgb_frames, durations = _render_rgb_keyframes(
        card, theme, smooth_video=False, desktop_state=desktop_state
    )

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
    return out.getvalue()
