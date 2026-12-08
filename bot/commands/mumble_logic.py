from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bot.config import MumbleConfig
    from bot.tasks.mumble_logic import MumbleManager, MumbleServerSnapshot, MumbleUserInfo


def parse_mumble_command(text: str) -> tuple[bool, str, str | None]:
    """
    Parses !mumble command text.
    Returns: (is_match, action, target)
    action can be: 'summary', 'stats', 'help'
    """
    if not text:
        return False, "", None

    match = re.match(r"(?i)^\s*!mumble(?:\s+(.*))?$", text.strip())
    if not match:
        return False, "", None

    args = (match.group(1) or "").strip()
    if not args:
        return True, "summary", None

    if args.lower() in ("help", "ohje", "?"):
        return True, "help", None

    # Check for '!mumble stats <user>'
    stats_match = re.match(r"(?i)^stats\s+(.+)$", args)
    if stats_match:
        return True, "stats", stats_match.group(1).strip()

    # Otherwise treat the argument as the username for stats
    return True, "stats", args


def format_duration(seconds: int | None) -> str:
    """Formats an elapsed duration in seconds into a friendly human-readable Finnish string."""
    if seconds is None or seconds < 0:
        return "tuntematon"

    if seconds < 60:
        return f"{seconds} s"

    if seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        if secs == 0:
            return f"{minutes} min"
        return f"{minutes} min {secs} s"

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    if hours >= 24:
        days = hours // 24
        hours = hours % 24
        if hours == 0 and minutes == 0:
            return f"{days} pv"
        if hours == 0:
            return f"{days} pv {minutes} min"
        return f"{days} pv {hours} t {minutes} min"

    if minutes == 0:
        return f"{hours} t"
    return f"{hours} t {minutes} min"


def _user_status_tags(user: MumbleUserInfo) -> str:
    tags: list[str] = []
    if user.is_deafened or user.is_self_deafened:
        tags.append("DEAF")
    elif user.is_muted or user.is_self_muted:
        tags.append("MUTE")
    if user.is_recording:
        tags.append("REC")
    if user.is_priority_speaker:
        tags.append("PRIO")
    if not tags:
        return ""
    return " " + " ".join(f"<code>[{t}]</code>" for t in tags)


def format_mumble_summary(
    snapshot: MumbleServerSnapshot, config: MumbleConfig
) -> str:
    """Formats the overview of users and channels on the Mumble server in Telegram HTML."""
    if not config.is_configured:
        return (
            "<b>Mumble ei ole käytössä.</b> "
            "<i>Aseta <code>MUMBLE_HOST</code> .env-tiedostoon.</i>"
        )

    if not snapshot.is_connected:
        server_str = f"{config.host}:{config.port}"
        err = f" ({html.escape(snapshot.error_message)})" if snapshot.error_message else ""
        return (
            f"<b>Ei yhteyttä Mumble-palvelimeen</b> (<code>{html.escape(server_str)}</code>){err}.\n"
            "<i>Yhdistetään uudelleen...</i>"
        )

    server_display = html.escape(snapshot.server_name or config.host)
    active_users = snapshot.active_users
    total_count = len(active_users)

    lines = [
        f"<b>Mumble — {server_display}</b> · <code>{total_count} paikalla</code>",
        "",
    ]

    if total_count == 0:
        lines.append("<i>Ei muita käyttäjiä kanavilla.</i>")
        return "\n".join(lines)

    # Group users by channel
    channels_with_users: dict[int, list[MumbleUserInfo]] = {}
    for user in active_users:
        channels_with_users.setdefault(user.channel_id, []).append(user)

    def _channel_sort_key(ch_id: int) -> tuple[str, int]:
        ch_info = snapshot.channels.get(ch_id)
        name = ch_info.name if ch_info else f"Kanava {ch_id}"
        return (name.casefold(), ch_id)

    for ch_id in sorted(channels_with_users.keys(), key=_channel_sort_key):
        users = channels_with_users[ch_id]
        ch_info = snapshot.channels.get(ch_id)
        channel_name = html.escape(ch_info.name if ch_info else f"Kanava {ch_id}")
        ch_lines = [f"<b>{channel_name}</b> <i>({len(users)})</i>"]

        for user in sorted(users, key=lambda u: u.name.lower()):
            tag_str = _user_status_tags(user)
            meta: list[str] = [format_duration(user.online_seconds)]
            if user.idle_seconds is not None and user.idle_seconds >= 60:
                meta.append(f"idle {format_duration(user.idle_seconds)}")
            if user.ping_ms is not None:
                meta.append(f"{user.ping_ms:.0f} ms")
            ch_lines.append(
                f"• <b>{html.escape(user.name)}</b>{tag_str} — <code>{' · '.join(meta)}</code>"
            )

        lines.append("<blockquote>" + "\n".join(ch_lines) + "</blockquote>")

    return "\n".join(lines).rstrip()


def format_user_details(user: MumbleUserInfo, server_name: str) -> str:
    """Formats in-depth statistics for an individual Mumble user in Telegram HTML."""
    status_parts = []
    if user.is_deafened:
        status_parts.append("Kuulokkeet pois")
    elif user.is_muted:
        status_parts.append("Mykistetty")
    else:
        status_parts.append("Äänessä")

    if user.is_recording:
        status_parts.append("Nauhoittaa")
    if user.is_priority_speaker:
        status_parts.append("Priority speaker")

    detail_lines = [
        f"<b>Kanava:</b> {html.escape(user.channel_name)}",
        f"<b>Tila:</b> {html.escape(', '.join(status_parts))}",
        f"<b>Paikallaolo:</b> <code>{format_duration(user.online_seconds)}</code>",
    ]

    if user.idle_seconds is not None:
        if user.idle_seconds >= 60:
            detail_lines.append(
                f"<b>Toimettomana:</b> <code>{format_duration(user.idle_seconds)}</code>"
            )
        else:
            detail_lines.append("<b>Toimettomana:</b> aktiivinen")

    if user.ping_ms is not None:
        detail_lines.append(f"<b>Viive:</b> <code>{user.ping_ms:.1f} ms</code>")

    if user.bandwidth_kbps is not None and user.bandwidth_kbps > 0:
        detail_lines.append(f"<b>Kaista:</b> <code>{user.bandwidth_kbps:.0f} kbps</code>")

    if user.packets_good > 0 or user.packets_lost > 0:
        total_p = user.packets_good + user.packets_lost
        loss_pct = (user.packets_lost / total_p * 100.0) if total_p > 0 else 0.0
        detail_lines.append(
            f"<b>Paketit:</b> <code>{user.packets_good}</code> ok · <code>{loss_pct:.1f} %</code> hävikki"
        )

    if user.client_release or user.client_os:
        client_desc = (
            f"{user.client_release} ({user.client_os})".strip()
            if user.client_os
            else user.client_release
        )
        detail_lines.append(f"<b>Asiakas:</b> {html.escape(client_desc)}")

    header = f"<b>Mumble — {html.escape(user.name)}</b>"
    if server_name:
        header += f" · <i>{html.escape(server_name)}</i>"
    return f"{header}\n<blockquote>" + "\n".join(detail_lines) + "</blockquote>"


async def handle_mumble_command(
    manager: MumbleManager | None,
    config: MumbleConfig,
    command_text: str,
) -> str:
    """Main command handler executing parsed action and returning Telegram HTML reply."""
    is_match, action, target = parse_mumble_command(command_text)
    if not is_match:
        return ""

    if action == "help":
        return (
            "<b>Mumble-komennon käyttö</b>\n"
            "<blockquote>"
            "• <code>!mumble</code> — Näytä palvelimen käyttäjät, kanavat ja kesto\n"
            "• <code>!mumble &lt;käyttäjä&gt;</code> — Näytä käyttäjän tarkemmat tilastot\n"
            "• <code>!mumble stats &lt;käyttäjä&gt;</code> — Sama kuin yllä"
            "</blockquote>"
        )

    if not config.is_configured:
        return (
            "<b>Mumble ei ole käytössä.</b> "
            "<i>Aseta <code>MUMBLE_HOST</code> .env-tiedostoon.</i>"
        )

    if manager is None:
        server_str = f"{config.host}:{config.port}"
        return f"<b>Mumble-taustapalvelu ei ole käynnissä</b> (<code>{html.escape(server_str)}</code>)."

    refresh_timeout = min(config.stats_timeout_seconds, 2.0)
    await manager.refresh_stats(timeout=refresh_timeout)
    snapshot = manager.get_snapshot()

    if not snapshot.is_connected or action == "summary":
        return format_mumble_summary(snapshot, config)

    if action == "stats" and target:
        target_lower = target.strip().lower()
        active_users = snapshot.active_users

        for u in active_users:
            if u.name.lower() == target_lower:
                return format_user_details(u, snapshot.server_name)

        matches = [u for u in active_users if target_lower in u.name.lower()]
        if len(matches) == 1:
            return format_user_details(matches[0], snapshot.server_name)
        if len(matches) > 1:
            names = ", ".join(f"<code>{html.escape(m.name)}</code>" for m in matches)
            return f"Useampi käyttäjä vastaa hakua <b>{html.escape(target)}</b>: {names}"

        return f"Käyttäjää <b>{html.escape(target)}</b> ei löytynyt Mumble-palvelimelta."

    return format_mumble_summary(snapshot, config)
