"""Persistent Windows XP desktop across bot commands.

Every chat owns one desktop. Its JSON record keeps open windows (position, z-order), the
mouse cursor and the assistant; the real pixels of each window's client area are stored as
PNG files next to it, so a window left open shows exactly what it showed before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any

from bot.rendering.icons import sanitize_for_pil
from bot.rendering.models import (
    BarListElement,
    CalloutElement,
    Card,
    CodeBlockElement,
    HeroElement,
    KeyValuesElement,
    ProgressBarElement,
    RangeBarElement,
    SectionHeaderElement,
    StatGridElement,
    TableElement,
    TextElement,
    TimelineElement,
)
from bot.storage import load_json_data, save_json_data

LOGGER = logging.getLogger(__name__)

DEFAULT_DESKTOP_STATE_PATH = Path("storage/desktop_state.json")
MAX_OPEN_WINDOWS = 3
SNAPSHOT_DIR_NAME = "desktop_snapshots"
_SNAPSHOT_NAME = re.compile(r"[0-9a-f]{12}_[0-9a-f]{16}\.png")

MAX_WAIFU_FATNESS = 6.0
MAX_POOP_PILE = 10.0
FEED_FATNESS_GAIN = 0.65
POOP_FATNESS_LOSS = 0.90
POOP_PILE_GAIN = 1.0
POOP_PILE_GAIN_EMPTY = 0.6
PEE_PILE_CLEAR = 0.5

_STATE_LOCK = threading.Lock()


def clamp_fatness(value: float) -> float:
    """Clamp waifu fatness to its valid persistent range."""
    return round(max(0.0, min(MAX_WAIFU_FATNESS, float(value))), 3)


def clamp_poop_pile(value: float) -> float:
    """Clamp the left-corner poop pile to its valid persistent range."""
    return round(max(0.0, min(MAX_POOP_PILE, float(value))), 3)


def compute_waifu_action_outcome(
    action: str | None,
    *,
    fatness: float,
    poop_pile: float,
) -> tuple[float, float]:
    """Compute ``(next_fatness, next_poop_pile)`` for a waifu care action."""
    cur_fat = clamp_fatness(fatness)
    cur_pile = clamp_poop_pile(poop_pile)
    if action == "feed":
        return clamp_fatness(cur_fat + FEED_FATNESS_GAIN), cur_pile
    if action == "poop":
        pile_delta = POOP_PILE_GAIN if cur_fat > 0.05 else POOP_PILE_GAIN_EMPTY
        return clamp_fatness(cur_fat - POOP_FATNESS_LOSS), clamp_poop_pile(cur_pile + pile_delta)
    if action == "pee":
        return cur_fat, clamp_poop_pile(cur_pile - PEE_PILE_CLEAR)
    return cur_fat, cur_pile


def resolve_app_id(icon_kind: str | None) -> str:
    """Map a window/card icon_kind to a clickable desktop program icon ID."""
    k = (icon_kind or "app").strip().lower()
    if k in ("weather", "mine", "mumble", "tv"):
        return k
    return "app"


def app_display_name(app_id: str) -> str:
    """Return the Finnish desktop icon label for an app_id."""
    return {
        "weather": "Sääasema",
        "mine": "Minecraft",
        "mumble": "Mumble",
        "tv": "Telkkari",
        "app": "P-iv-Botti",
    }.get(app_id, "P-iv-Botti")


def _as_int(value: Any, default: int) -> int:
    """Tolerant int parsing so one damaged field never breaks a whole desktop."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_optional_int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and abs(value) < 1e6 else None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


@dataclass
class DesktopWindowState:
    """Serializable snapshot of an open Windows XP program window on the desktop."""

    app_id: str
    title: str
    icon_kind: str = "app"
    subtitle: str | None = None
    badge_text: str | None = None
    badge_color: str | None = None
    footer: str | None = None
    summary_lines: list[str] = field(default_factory=list)
    win_x: int = 74
    win_y: int = 14
    win_w: int = 640
    win_h: int = 340
    opened_at: float = 0.0
    snapshot_file: str | None = None
    snapshot_png: bytes | None = field(default=None, repr=False)  # lives in its own file, not in JSON

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_id": self.app_id,
            "title": self.title,
            "icon_kind": self.icon_kind,
            "subtitle": self.subtitle,
            "badge_text": self.badge_text,
            "badge_color": self.badge_color,
            "footer": self.footer,
            "summary_lines": list(self.summary_lines),
            "win_x": int(self.win_x),
            "win_y": int(self.win_y),
            "win_w": int(self.win_w),
            "win_h": int(self.win_h),
            "opened_at": float(self.opened_at),
            "snapshot_file": self.snapshot_file,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DesktopWindowState:
        snapshot = raw.get("snapshot_file")
        lines = raw.get("summary_lines")
        return cls(
            app_id=str(raw.get("app_id") or "app"),
            title=str(raw.get("title") or "P-iv-Botti"),
            icon_kind=str(raw.get("icon_kind") or "app"),
            subtitle=raw.get("subtitle"),
            badge_text=raw.get("badge_text"),
            badge_color=raw.get("badge_color"),
            footer=raw.get("footer"),
            summary_lines=[str(x) for x in lines][:10] if isinstance(lines, list) else [],
            win_x=_as_int(raw.get("win_x"), 74),
            win_y=_as_int(raw.get("win_y"), 14),
            win_w=_as_int(raw.get("win_w"), 640),
            win_h=_as_int(raw.get("win_h"), 340),
            opened_at=_as_float(raw.get("opened_at")),
            snapshot_file=snapshot if isinstance(snapshot, str) and _SNAPSHOT_NAME.fullmatch(snapshot) else None,
        )


@dataclass
class DesktopState:
    """Everything that stays the same on a chat's desktop between two commands."""

    open_windows: list[DesktopWindowState] = field(default_factory=list)
    waifu_x: int | None = None
    action_counter: int = 0
    waifu_facing: str = "left"
    cursor_x: int | None = None
    cursor_y: int | None = None
    last_active: float = 0.0
    waifu_fatness: float = 0.0
    poop_pile: float = 0.0

    @property
    def cursor_pos(self) -> tuple[int, int] | None:
        if self.cursor_x is None or self.cursor_y is None:
            return None
        return self.cursor_x, self.cursor_y

    def seconds_away(self, now: float | None = None) -> float | None:
        """Seconds since the desktop was last used, or None when it never was."""
        if self.last_active <= 0.0:
            return None
        return max(0.0, (time.time() if now is None else now) - self.last_active)

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_windows": [w.to_dict() for w in self.open_windows[-MAX_OPEN_WINDOWS:]],
            "waifu_x": int(self.waifu_x) if self.waifu_x is not None else None,
            "action_counter": int(self.action_counter),
            "waifu_facing": self.waifu_facing,
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "last_active": float(self.last_active),
            "waifu_fatness": clamp_fatness(self.waifu_fatness),
            "poop_pile": clamp_poop_pile(self.poop_pile),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> DesktopState:
        if not isinstance(raw, dict):
            return cls()
        raw_wins = raw.get("open_windows")
        wins: list[DesktopWindowState] = []
        if isinstance(raw_wins, list):
            for item in raw_wins[-MAX_OPEN_WINDOWS:]:
                if isinstance(item, dict):
                    wins.append(DesktopWindowState.from_dict(item))
        return cls(
            open_windows=wins,
            waifu_x=_as_optional_int(raw.get("waifu_x")),
            action_counter=_as_int(raw.get("action_counter"), 0),
            waifu_facing="right" if raw.get("waifu_facing") == "right" else "left",
            cursor_x=_as_optional_int(raw.get("cursor_x")),
            cursor_y=_as_optional_int(raw.get("cursor_y")),
            last_active=_as_float(raw.get("last_active")),
            waifu_fatness=clamp_fatness(_as_float(raw.get("waifu_fatness"), 0.0)),
            poop_pile=clamp_poop_pile(_as_float(raw.get("poop_pile"), 0.0)),
        )


def extract_card_summary_lines(card: Card, max_lines: int = 8) -> list[str]:
    """Extract compact readable lines from a Card so background windows look authentic."""
    lines: list[str] = []
    for el in card.elements:
        if len(lines) >= max_lines:
            break
        if isinstance(el, HeroElement):
            part = f"{el.value} — {el.label}".strip(" —")
            if part:
                lines.append(sanitize_for_pil(part))
            if el.subtext and len(lines) < max_lines:
                lines.append(sanitize_for_pil(el.subtext))
        elif isinstance(el, TextElement):
            for raw_line in sanitize_for_pil(el.text).splitlines():
                clean = raw_line.strip()
                if clean:
                    lines.append(clean)
                    if len(lines) >= max_lines:
                        break
        elif isinstance(el, KeyValuesElement):
            for k, v in el.items[:4]:
                val_txt = v.text if hasattr(v, "text") else str(v)
                lines.append(sanitize_for_pil(f"{k}: {val_txt}"))
                if len(lines) >= max_lines:
                    break
        elif isinstance(el, StatGridElement):
            parts = [f"{t.label}: {t.value}" for t in el.items[:4]]
            if parts:
                lines.append(sanitize_for_pil("  |  ".join(parts)))
        elif isinstance(el, ProgressBarElement):
            lines.append(sanitize_for_pil(f"{el.label}: {el.value:.0f}/{el.max_value:.0f} {el.unit}".strip()))
        elif isinstance(el, RangeBarElement):
            cur = f" ({el.current_label})" if el.current_label else ""
            lines.append(sanitize_for_pil(f"{el.label}: {el.start_label} - {el.end_label}{cur}"))
        elif isinstance(el, SectionHeaderElement):
            lines.append(sanitize_for_pil(f"[{el.title}]"))
        elif isinstance(el, TableElement):
            for row in el.rows[:4]:
                cells = [c.text if hasattr(c, "text") else str(c) for c in row[:3]]
                lines.append(sanitize_for_pil("  •  ".join(c for c in cells if c)))
                if len(lines) >= max_lines:
                    break
        elif isinstance(el, BarListElement):
            for item in el.items[:4]:
                lines.append(sanitize_for_pil(f"{item.label}: {item.value_text}"))
                if len(lines) >= max_lines:
                    break
        elif isinstance(el, TimelineElement):
            for item in el.items[:4]:
                lines.append(sanitize_for_pil(f"{item.label}: {item.title} ({item.time_text})"))
                if len(lines) >= max_lines:
                    break
        elif isinstance(el, CalloutElement):
            prefix = f"{el.title}: " if el.title else ""
            lines.append(sanitize_for_pil(f"{prefix}{el.text}"))
        elif isinstance(el, CodeBlockElement):
            for raw_line in sanitize_for_pil(el.code).splitlines()[:2]:
                clean = raw_line.strip()
                if clean:
                    lines.append(f"> {clean}")
                    if len(lines) >= max_lines:
                        break
    return [ln for ln in lines[:max_lines] if ln.strip()]


def plan_desktop_transition(
    state: DesktopState | None,
    new_app_id: str,
) -> tuple[list[DesktopWindowState], DesktopWindowState | None, bool]:
    """Decide how the new command interacts with existing open windows.

    Returns ``(remaining_background_windows, window_to_close, should_cascade)``:
    - Fresh desktop: ``([], None, False)``
    - Same app already open: close that old window first, keep any others beneath.
    - 2+ windows already open: close the top-most window to keep the desktop tidy.
    - 1 different window open: leave it open behind and cascade the new window on top!
    """
    if state is None or not state.open_windows:
        return [], None, False

    wins = list(state.open_windows)

    # 1. If the same app is already open, close it and re-launch cleanly
    for idx in range(len(wins) - 1, -1, -1):
        if wins[idx].app_id == new_app_id:
            to_close = wins.pop(idx)
            return wins, to_close, len(wins) > 0

    # 2. If 2+ windows are already open, close the active top-most one first
    if len(wins) >= 2:
        to_close = wins.pop()
        return wins, to_close, len(wins) > 0

    # 3. Exactly 1 different window is open: keep it open and cascade the new one on top!
    return wins, None, True


def build_window_state_from_card(
    card: Card,
    *,
    app_id: str,
    icon_kind: str,
    win_x: int,
    win_y: int,
    win_w: int,
    win_h: int,
    snapshot_png: bytes | None = None,
) -> DesktopWindowState:
    """Create a persistent DesktopWindowState snapshot for a newly opened Card."""
    badge_text = card.badge.text if card.badge else None
    badge_color = (
        card.badge.color.value
        if card.badge and hasattr(card.badge.color, "value")
        else (str(card.badge.color) if card.badge else None)
    )
    return DesktopWindowState(
        app_id=app_id,
        title=card.title,
        icon_kind=icon_kind,
        subtitle=card.subtitle,
        badge_text=badge_text,
        badge_color=badge_color,
        footer=card.footer,
        summary_lines=extract_card_summary_lines(card),
        win_x=win_x,
        win_y=win_y,
        win_w=win_w,
        win_h=win_h,
        opened_at=time.time(),
        snapshot_png=snapshot_png,
    )


def _chat_key(chat_id: str | int | None) -> str:
    return str(chat_id) if chat_id is not None else "default"


def _snapshot_prefix(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def load_desktop_state(
    chat_id: str | int | None = None,
    state_path: Path = DEFAULT_DESKTOP_STATE_PATH,
) -> DesktopState:
    """Load the persistent desktop of ``chat_id`` including window pixels (thread-safe)."""
    with _STATE_LOCK:
        all_data = load_json_data(state_path, default_factory=dict)
        if not isinstance(all_data, dict):
            return DesktopState()
        state = DesktopState.from_dict(all_data.get(_chat_key(chat_id)))
        for win in state.open_windows:
            if win.snapshot_file is None:
                continue
            try:
                win.snapshot_png = (state_path.parent / SNAPSHOT_DIR_NAME / win.snapshot_file).read_bytes()
            except OSError as exc:
                LOGGER.warning("Desktop window snapshot unavailable (%s); using text summary.", exc)
        return state


def _write_snapshots(directory: Path, prefix: str, state: DesktopState) -> None:
    for win in state.open_windows:
        if win.snapshot_png is None:
            win.snapshot_file = None
            continue
        digest = hashlib.sha256(win.snapshot_png).hexdigest()[:16]
        win.snapshot_file = f"{prefix}_{digest}.png"
        target = directory / win.snapshot_file
        if not target.exists():
            directory.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            temp.write_bytes(win.snapshot_png)
            temp.replace(target)


def save_desktop_state(
    chat_id: str | int | None,
    state: DesktopState,
    state_path: Path = DEFAULT_DESKTOP_STATE_PATH,
) -> None:
    """Persist the desktop of ``chat_id`` (thread-safe).

    Window pixels are written before the JSON that refers to them and closed windows'
    pixels are removed after it, so an interrupted save never leaves a broken desktop.
    """
    key = _chat_key(chat_id)
    prefix = _snapshot_prefix(key)
    directory = state_path.parent / SNAPSHOT_DIR_NAME
    with _STATE_LOCK:
        state.open_windows = state.open_windows[-MAX_OPEN_WINDOWS:]
        _write_snapshots(directory, prefix, state)
        all_data = load_json_data(state_path, default_factory=dict)
        if not isinstance(all_data, dict):
            all_data = {}
        all_data[key] = state.to_dict()
        save_json_data(state_path, all_data)
        in_use = {win.snapshot_file for win in state.open_windows}
        for old in directory.glob(f"{prefix}_*"):
            if old.name not in in_use:
                old.unlink(missing_ok=True)
