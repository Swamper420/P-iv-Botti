"""!mumina: who is on the Mumina voice server.

Mumina (https://github.com/Swamper420/Mumina) speaks QUIC with Ed25519 bot identities, TOFU
certificate pinning and Opus, so instead of a protocol client this module asks Mumina's own
`mumina-bot-bridge` binary: it connects once (deaf, as a BOT-badged user), reads the bridge's
`ready` event (channels + everyone connected) and quits. Snapshots are cached for
`MUMINA_CACHE_SECONDS` so a burst of !mumina calls connects only once. The bridge protocol is
documented in Mumina's docs/BOTS.md (section 5).
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bot.rendering import Badge, BadgeColor, Card

if TYPE_CHECKING:
    from bot.config import MuminaConfig

BRIDGE_PROTOCOL_VERSION = 1
_BRIDGE_LINE_LIMIT = 1 << 20
_QUIT_TIMEOUT_SECONDS = 3.0
_NO_CHANNEL = "Ei kanavalla"
_FOOTER = "P-iv-Botti Mumina"


@dataclass(frozen=True)
class MuminaChannel:
    id: int
    name: str
    is_default: bool = False


@dataclass(frozen=True)
class MuminaPeer:
    session_id: int
    nickname: str
    channel_id: int | None
    self_muted: bool = False
    self_deafened: bool = False
    is_bot: bool = False


@dataclass(frozen=True)
class MuminaSnapshot:
    is_connected: bool
    server_name: str = ""
    channels: dict[int, MuminaChannel] = field(default_factory=dict)
    # Everyone connected except P-iv-Botti's own short-lived session.
    peers: tuple[MuminaPeer, ...] = ()
    error_message: str = ""

    def channel_name(self, channel_id: int | None) -> str:
        if channel_id is None:
            return _NO_CHANNEL
        channel = self.channels.get(channel_id)
        return channel.name if channel else f"Kanava {channel_id}"


def parse_mumina_command(text: str) -> tuple[bool, str, str | None]:
    """Returns (is_match, action, target); action is 'summary', 'user' or 'help'."""
    if not text:
        return False, "", None
    match = re.match(r"(?i)^\s*!mumina(?:\s+(.*))?$", text.strip())
    if not match:
        return False, "", None
    args = (match.group(1) or "").strip()
    if not args:
        return True, "summary", None
    if args.lower() in ("help", "ohje", "?"):
        return True, "help", None
    return True, "user", args


def snapshot_from_ready(event: dict[str, Any]) -> MuminaSnapshot:
    """Builds a snapshot from the bridge's `ready` event."""
    if event.get("protocol") != BRIDGE_PROTOCOL_VERSION:
        return MuminaSnapshot(
            is_connected=False,
            error_message=(
                f"mumina-bot-bridge puhuu protokollaa {event.get('protocol')}, "
                f"odotettiin {BRIDGE_PROTOCOL_VERSION}"
            ),
        )
    own_session = event.get("session_id")
    channels = {
        int(c["id"]): MuminaChannel(
            id=int(c["id"]), name=str(c.get("name", "")), is_default=bool(c.get("is_default"))
        )
        for c in event.get("channels", [])
    }
    peers = tuple(
        MuminaPeer(
            session_id=int(p["session_id"]),
            nickname=str(p.get("nickname", "")),
            channel_id=p.get("channel_id"),
            self_muted=bool(p.get("self_muted")),
            self_deafened=bool(p.get("self_deafened")),
            is_bot=bool(p.get("is_bot")),
        )
        for p in event.get("peers", [])
        if p.get("session_id") != own_session
    )
    return MuminaSnapshot(
        is_connected=True,
        server_name=str(event.get("server_name", "")),
        channels=channels,
        peers=peers,
    )


async def _read_first_state(stdout: asyncio.StreamReader) -> MuminaSnapshot:
    while True:
        raw = await stdout.readline()
        if not raw:
            return MuminaSnapshot(is_connected=False, error_message="mumina-bot-bridge sulkeutui")
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "ready":
            return snapshot_from_ready(event)
        if kind == "connect_failed":
            return MuminaSnapshot(
                is_connected=False, error_message=str(event.get("message", "yhteys epäonnistui"))
            )


async def _close_bridge(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None and proc.stdin is not None:
        with contextlib.suppress(Exception):
            proc.stdin.write(b'{"cmd":"quit"}\n')
            await proc.stdin.drain()
            proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), _QUIT_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


def _bridge_command(config: MuminaConfig, executable: str) -> list[str]:
    args = [
        executable,
        "--server", config.server,
        "--nickname", config.nickname,
        "--data-dir", config.data_dir,
        "--deaf",
        "--log", "warn",
    ]
    if config.fingerprint:
        args += ["--fingerprint", config.fingerprint]
    if config.trust_on_first_use:
        args.append("--trust-on-first-use")
    return args


async def fetch_mumina_snapshot(config: MuminaConfig) -> MuminaSnapshot:
    """Connects through mumina-bot-bridge, reads who is online, and disconnects."""
    executable = shutil.which(config.bridge_path) or (
        config.bridge_path if os.path.isfile(config.bridge_path) else None
    )
    if executable is None:
        return MuminaSnapshot(
            is_connected=False,
            error_message=f"mumina-bot-bridge puuttuu ({config.bridge_path})",
        )
    env = dict(os.environ)
    env.pop("MUMINA_BOT_PASSWORD", None)
    if config.password:
        # Environment, not argv: argv is visible to every local user in `ps`.
        env["MUMINA_BOT_PASSWORD"] = config.password
    try:
        proc = await asyncio.create_subprocess_exec(
            *_bridge_command(config, executable),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            limit=_BRIDGE_LINE_LIMIT,
        )
    except OSError as exc:
        return MuminaSnapshot(is_connected=False, error_message=f"bridge ei käynnisty: {exc}")
    try:
        assert proc.stdout is not None
        return await asyncio.wait_for(_read_first_state(proc.stdout), config.timeout_seconds)
    except asyncio.TimeoutError:
        return MuminaSnapshot(is_connected=False, error_message="aikakatkaisu")
    finally:
        await _close_bridge(proc)


class MuminaClient:
    """Serializes and caches snapshot fetches (one bridge connection at a time)."""

    def __init__(
        self,
        config: MuminaConfig,
        fetcher: Callable[[MuminaConfig], Awaitable[MuminaSnapshot]] = fetch_mumina_snapshot,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._fetcher = fetcher
        self._clock = clock
        self._lock = asyncio.Lock()
        self._cached: MuminaSnapshot | None = None
        self._cached_at = 0.0

    async def get_snapshot(self) -> MuminaSnapshot:
        async with self._lock:
            if (
                self._cached is not None
                and self._clock() - self._cached_at < self._config.cache_seconds
            ):
                return self._cached
            snapshot = await self._fetcher(self._config)
            # Only successes are cached, so a server coming back shows up immediately.
            if snapshot.is_connected:
                self._cached, self._cached_at = snapshot, self._clock()
            return snapshot


def _status_icons(peer: MuminaPeer) -> str:
    icons = []
    if peer.self_deafened:
        icons.append("🔕")
    elif peer.self_muted:
        icons.append("🔇")
    if peer.is_bot:
        icons.append("🤖")
    return "".join(icons)


def _status_badge(peer: MuminaPeer) -> Badge:
    if peer.self_deafened:
        return Badge("DEAF", BadgeColor.RED)
    if peer.self_muted:
        return Badge("MUTE", BadgeColor.YELLOW)
    return Badge("ÄÄNESSÄ", BadgeColor.GREEN)


def _status_text(peer: MuminaPeer) -> str:
    if peer.self_deafened:
        return "Kuulokkeet pois"
    if peer.self_muted:
        return "Mykistetty"
    return "Äänessä"


def _grouped(snapshot: MuminaSnapshot) -> list[tuple[str, list[MuminaPeer]]]:
    """Peers grouped by channel, channels by name, people without a channel last."""
    groups: dict[int | None, list[MuminaPeer]] = {}
    for peer in snapshot.peers:
        groups.setdefault(peer.channel_id, []).append(peer)

    def key(channel_id: int | None) -> tuple[int, str, int]:
        if channel_id is None:
            return (1, "", 0)
        return (0, snapshot.channel_name(channel_id).casefold(), channel_id)

    return [
        (
            snapshot.channel_name(channel_id),
            sorted(groups[channel_id], key=lambda p: p.nickname.casefold()),
        )
        for channel_id in sorted(groups, key=key)
    ]


def _server_label(snapshot: MuminaSnapshot) -> str:
    return snapshot.server_name or "Mumina"


def _offline_text(snapshot: MuminaSnapshot, config: MuminaConfig) -> str:
    err = f" ({html.escape(snapshot.error_message)})" if snapshot.error_message else ""
    return f"⚠️ <b>Ei yhteyttä Mumina-palvelimeen</b> (<code>{html.escape(config.server)}</code>){err}."


def format_mumina_summary(snapshot: MuminaSnapshot, config: MuminaConfig) -> str:
    if not snapshot.is_connected:
        return _offline_text(snapshot, config)
    lines = [
        f"🎧 <b>Mumina: {html.escape(_server_label(snapshot))}</b>",
        f"Käyttäjiä paikalla: <b>{len(snapshot.peers)}</b>",
        "",
    ]
    if not snapshot.peers:
        lines.append("<i>Ei muita käyttäjiä palvelimella.</i>")
        return "\n".join(lines)
    for channel_name, peers in _grouped(snapshot):
        lines.append(f"📁 <b>{html.escape(channel_name)}</b>")
        for peer in peers:
            icons = _status_icons(peer)
            lines.append(f"  • <b>{html.escape(peer.nickname)}</b>{' ' + icons if icons else ''}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_mumina_summary_card(snapshot: MuminaSnapshot, config: MuminaConfig) -> Card:
    server = _server_label(snapshot)
    if not snapshot.is_connected:
        err = f" ({snapshot.error_message})" if snapshot.error_message else ""
        return (
            Card(title=f"Mumina: {server}", subtitle=config.server, footer=_FOOTER, accent_color="#ef4444")
            .set_badge("OFFLINE", BadgeColor.RED)
            .add_callout(f"Ei yhteyttä Mumina-palvelimeen{err}.", tone="error")
        )

    total = len(snapshot.peers)
    card = Card(
        title=f"Mumina: {server}",
        subtitle=config.server,
        footer=f"Kanavia: {len(snapshot.channels)} • {_FOOTER}",
        accent_color="#22c55e" if total > 0 else "#64748b",
    ).set_badge(f"{total} ONLINE", BadgeColor.GREEN if total > 0 else BadgeColor.GRAY)
    if total == 0:
        card.add_callout("Ei käyttäjiä palvelimella.", tone="info")
        return card

    for channel_name, peers in _grouped(snapshot):
        card.add_section(channel_name, right_text=f"{len(peers)} hlö")
        rows: list[list[str | Badge]] = [
            [
                peer.nickname,
                Badge("BOT", BadgeColor.PURPLE) if peer.is_bot else "Ihminen",
                _status_badge(peer),
            ]
            for peer in peers
        ]
        card.add_table(
            headers=["Käyttäjä", "Tyyppi", "Tila"],
            rows=rows,
            alignments=["left", "center", "center"],
            col_widths=[2.6, 1.2, 1.4],
            primary_col=0,
            bold_cols=[0],
        )
    return card


def format_mumina_user(peer: MuminaPeer, snapshot: MuminaSnapshot) -> str:
    lines = [
        f"👤 <b>Mumina: {html.escape(peer.nickname)}</b>",
        f"• Kanava: <b>{html.escape(snapshot.channel_name(peer.channel_id))}</b>",
        f"• Tila: <b>{_status_text(peer)}</b>",
    ]
    if peer.is_bot:
        lines.append("• Tyyppi: <b>🤖 Botti</b>")
    return "\n".join(lines)


def build_mumina_user_card(peer: MuminaPeer, snapshot: MuminaSnapshot) -> Card:
    badge = _status_badge(peer)
    accent = {BadgeColor.RED: "#ef4444", BadgeColor.YELLOW: "#eab308"}.get(badge.color, "#22c55e")
    return (
        Card(
            title=f"Mumina: {peer.nickname}",
            subtitle=f"Kanava: {snapshot.channel_name(peer.channel_id)}",
            footer=f"Palvelin: {_server_label(snapshot)} • {_FOOTER}",
            accent_color=accent,
        )
        .set_badge("BOT" if peer.is_bot else "ONLINE", BadgeColor.PURPLE if peer.is_bot else badge.color)
        .add_key_values(
            [
                ("Kanava", snapshot.channel_name(peer.channel_id)),
                ("Tila", badge),
                ("Tyyppi", "Botti" if peer.is_bot else "Ihminen"),
            ],
            columns=2,
        )
    )


def _help() -> tuple[str, Card]:
    text = (
        "🎧 <b>Mumina-komennon käyttö:</b>\n\n"
        "• <code>!mumina</code> — Näytä Mumina-palvelimen käyttäjät ja kanavat\n"
        "• <code>!mumina &lt;käyttäjä&gt;</code> — Näytä tietyn käyttäjän kanava ja tila"
    )
    card = (
        Card(title="Mumina Ohje", footer=_FOOTER)
        .set_badge("OHJE", BadgeColor.BLUE)
        .add_text("!mumina — Näytä Mumina-palvelimen käyttäjät ja kanavat")
        .add_text("!mumina <käyttäjä> — Näytä käyttäjän kanava ja tila")
        .add_code_block("!mumina\n!mumina Teppo")
    )
    return text, card


def _find_user(snapshot: MuminaSnapshot, target: str) -> tuple[str, Card]:
    wanted = target.strip().casefold()
    exact = [p for p in snapshot.peers if p.nickname.casefold() == wanted]
    matches = exact or [p for p in snapshot.peers if wanted in p.nickname.casefold()]
    if len(matches) == 1:
        return format_mumina_user(matches[0], snapshot), build_mumina_user_card(matches[0], snapshot)
    if len(matches) > 1:
        names = ", ".join(f"<code>{html.escape(p.nickname)}</code>" for p in matches)
        card = (
            Card(title="Mumina Haku", subtitle=f"Hakusana: {target}", footer=_FOOTER)
            .set_badge("USEITA TULOKSIA", BadgeColor.YELLOW)
            .add_text("Useampi käyttäjä vastaa hakua:\n" + ", ".join(p.nickname for p in matches))
        )
        return f"❓ Useampi käyttäjä vastaa hakua '<b>{html.escape(target)}</b>': {names}", card
    card = (
        Card(title="Mumina Haku", subtitle=f"Hakusana: {target}", footer=_FOOTER)
        .set_badge("EI LÖYTYNYT", BadgeColor.RED)
        .add_text(f"Käyttäjää '{target}' ei löytynyt Mumina-palvelimelta.")
    )
    return f"❌ Käyttäjää '<b>{html.escape(target)}</b>' ei löytynyt Mumina-palvelimelta.", card


async def handle_mumina_card_command(
    client: MuminaClient,
    config: MuminaConfig,
    command_text: str,
) -> tuple[str, Card | None]:
    """Returns (html_reply_text, card_or_none) for a !mumina message."""
    is_match, action, target = parse_mumina_command(command_text)
    if not is_match:
        return "", None
    if action == "help":
        return _help()
    if not config.is_configured:
        card = (
            Card(title="Mumina", footer=_FOOTER)
            .set_badge("EI KÄYTÖSSÄ", BadgeColor.GRAY)
            .add_text("Mumina ei ole käytössä. Aseta MUMINA_SERVER .env-tiedostoon.")
        )
        return "⚠️ <b>Mumina ei ole käytössä.</b> Aseta <code>MUMINA_SERVER</code> .env-tiedostoon.", card

    snapshot = await client.get_snapshot()
    if action == "user" and target and snapshot.is_connected:
        return _find_user(snapshot, target)
    return format_mumina_summary(snapshot, config), build_mumina_summary_card(snapshot, config)
