"""Persistent Windows XP desktop window & waifu state across bot commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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

DEFAULT_DESKTOP_STATE_PATH = Path("storage/desktop_state.json")
MAX_OPEN_WINDOWS = 3

_STATE_LOCK = threading.Lock()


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
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DesktopWindowState:
        return cls(
            app_id=str(raw.get("app_id") or "app"),
            title=str(raw.get("title") or "P-iv-Botti"),
            icon_kind=str(raw.get("icon_kind") or "app"),
            subtitle=raw.get("subtitle"),
            badge_text=raw.get("badge_text"),
            badge_color=raw.get("badge_color"),
            footer=raw.get("footer"),
            summary_lines=[str(x) for x in (raw.get("summary_lines") or [])][:10],
            win_x=int(raw.get("win_x", 74)),
            win_y=int(raw.get("win_y", 14)),
            win_w=int(raw.get("win_w", 640)),
            win_h=int(raw.get("win_h", 340)),
            opened_at=float(raw.get("opened_at", 0.0)),
        )


@dataclass
class DesktopState:
    """Per-chat persistent Windows XP desktop state (open windows & waifu position)."""

    open_windows: list[DesktopWindowState] = field(default_factory=list)
    waifu_x: int | None = None
    action_counter: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_windows": [w.to_dict() for w in self.open_windows[-MAX_OPEN_WINDOWS:]],
            "waifu_x": int(self.waifu_x) if self.waifu_x is not None else None,
            "action_counter": int(self.action_counter),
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
        wx = raw.get("waifu_x")
        return cls(
            open_windows=wins,
            waifu_x=int(wx) if isinstance(wx, (int, float)) else None,
            action_counter=int(raw.get("action_counter", 0) or 0),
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
    )


def load_desktop_state(
    chat_id: str | int | None = None,
    state_path: Path = DEFAULT_DESKTOP_STATE_PATH,
) -> DesktopState:
    """Load persistent DesktopState for ``chat_id`` (thread-safe)."""
    key = str(chat_id) if chat_id is not None else "default"
    with _STATE_LOCK:
        all_data = load_json_data(state_path, default_factory=dict)
        if not isinstance(all_data, dict):
            return DesktopState()
        return DesktopState.from_dict(all_data.get(key))


def save_desktop_state(
    chat_id: str | int | None,
    state: DesktopState,
    state_path: Path = DEFAULT_DESKTOP_STATE_PATH,
) -> None:
    """Persist DesktopState for ``chat_id`` atomically (thread-safe)."""
    key = str(chat_id) if chat_id is not None else "default"
    with _STATE_LOCK:
        all_data = load_json_data(state_path, default_factory=dict)
        if not isinstance(all_data, dict):
            all_data = {}
        all_data[key] = state.to_dict()
        save_json_data(state_path, all_data)
