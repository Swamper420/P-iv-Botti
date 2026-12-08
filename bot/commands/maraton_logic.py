from __future__ import annotations

from datetime import date
import html
import re

from bot.config import MaratonConfig
from bot.tasks.maraton_logic import (
    RELAY_LEGS,
    WEEKDAY_NAMES_FI,
    build_maraton_briefing,
    format_finnish_date,
    format_maraton_text,
    select_phase,
)


def parse_maraton_command(text: str) -> tuple[bool, str]:
    """Parses !maraton command text into (is_match, action).

    Actions: 'status', 'legs', 'week', 'help'
    """
    if not text:
        return False, ""

    match = re.match(r"(?i)^\s*!maraton(?:\s+(.*))?$", text.strip())
    if not match:
        return False, ""

    args = (match.group(1) or "").strip().lower()
    if not args:
        return True, "status"

    if args in ("osuudet", "osuus", "viesti", "reitti", "legs"):
        return True, "legs"

    if args in ("treeni", "vinkki", "viikko", "ohjelma", "plan"):
        return True, "week"

    if args in ("help", "ohje", "?"):
        return True, "help"

    return True, "status"


def _build_legs_response(config: MaratonConfig, today: date | None = None) -> str:
    briefing = build_maraton_briefing(config, today=today)
    date_str = format_finnish_date(briefing.event_date)

    lines = [
        f"<b>TAMPERE MARATON 2027 — MARATONVIESTIN OSUUDET</b> · <i>{date_str}</i>",
        "Yhteensä <b>42,195 km</b> (4 juoksijaa, Ratinan stadion):",
        "",
    ]
    for leg in RELAY_LEGS:
        lines.append(
            f"<blockquote><b>{leg.number}. osuus — {leg.distance_km}</b> "
            f"<i>({html.escape(leg.role)}, {html.escape(leg.loops)})</i>\n"
            f"<b>Huomio:</b> {html.escape(leg.danger_note)}.\n"
            f"<i>Taktiikka: {html.escape(leg.tactical_tip)}</i></blockquote>"
        )
    return "\n".join(lines)


def _build_week_response(config: MaratonConfig, today: date | None = None) -> str:
    briefing = build_maraton_briefing(config, today=today)
    date_str = format_finnish_date(briefing.event_date)
    phase = select_phase(max(1, briefing.days_remaining))

    lines = [
        f"<b>VIIKKOTREENIOHJELMA — {html.escape(phase.name)}</b>",
        f"Tampere Maraton 2027 ({date_str}): <b>{max(0, briefing.days_remaining)} pv jäljellä</b>",
        "",
    ]
    day_lines: list[str] = []
    for day_name, workout in zip(WEEKDAY_NAMES_FI, phase.weekly_workouts):
        if day_name == briefing.weekday_name:
            day_lines.append(
                f"▸ <b>{day_name} (tänään):</b> {html.escape(workout)}"
            )
        else:
            day_lines.append(f"• <b>{day_name}:</b> {html.escape(workout)}")

    lines.append("<blockquote>" + "\n".join(day_lines) + "</blockquote>")
    lines.append("")
    lines.append(f"<i>Valmentajan vinkki: {html.escape(briefing.coach_tip)}</i>")
    return "\n".join(lines)


def _build_help_response(config: MaratonConfig) -> str:
    return (
        "<b>Tampere Maraton 2027 — Maratonviesti</b>\n"
        "<blockquote>"
        "• <code>!maraton</code> — Päivän laskuri, pelottelu ja päivän treeniohje\n"
        "• <code>!maraton osuudet</code> — 4-osuuksisen viestin matkat ja taktiikka\n"
        "• <code>!maraton treeni</code> — Koko viikon treeniohjelma nykyiselle vaiheelle\n"
        f"• Päivittäinen automaattimuistutus klo <b>{html.escape(config.send_time)}</b> "
        f"({html.escape(config.timezone)})"
        "</blockquote>"
    )


def handle_maraton_command(
    config: MaratonConfig,
    command_text: str,
    today: date | None = None,
) -> str:
    """Processes !maraton command and returns Telegram HTML text."""
    is_match, action = parse_maraton_command(command_text)
    if not is_match:
        return ""

    if action == "help":
        return _build_help_response(config)
    if action == "legs":
        return _build_legs_response(config, today=today)
    if action == "week":
        return _build_week_response(config, today=today)

    briefing = build_maraton_briefing(config, today=today)
    return format_maraton_text(briefing)
