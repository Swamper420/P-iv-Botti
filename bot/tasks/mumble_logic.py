from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import time
from typing import TYPE_CHECKING

from bot.tasks._mumble_protocol import (
    AsyncMumbleClient,
    DecodedUserStats,
    UserRecord,
)

if TYPE_CHECKING:
    from bot.config import MumbleConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class UserStatsData:
    session: int
    online_seconds: int | None = None
    idle_seconds: int | None = None
    tcp_ping_avg: float | None = None
    udp_ping_avg: float | None = None
    bandwidth: int | None = None
    client_release: str = ""
    client_os: str = ""
    client_os_version: str = ""
    packets_good: int = 0
    packets_lost: int = 0
    updated_at: float = field(default_factory=time.time)


@dataclass
class MumbleUserInfo:
    session: int
    name: str
    channel_id: int
    channel_name: str
    is_muted: bool = False
    is_deafened: bool = False
    is_self_muted: bool = False
    is_self_deafened: bool = False
    is_recording: bool = False
    is_priority_speaker: bool = False
    is_myself: bool = False
    online_seconds: int | None = None
    idle_seconds: int | None = None
    ping_ms: float | None = None
    bandwidth_kbps: float | None = None
    client_os: str = ""
    client_release: str = ""
    packets_good: int = 0
    packets_lost: int = 0
    joined_at: float | None = None


@dataclass
class MumbleChannelInfo:
    channel_id: int
    name: str
    parent_id: int | None = None
    user_sessions: list[int] = field(default_factory=list)


@dataclass
class MumbleServerSnapshot:
    is_connected: bool
    host: str
    port: int
    server_name: str
    bot_user: str
    channels: dict[int, MumbleChannelInfo] = field(default_factory=dict)
    users: dict[int, MumbleUserInfo] = field(default_factory=dict)
    error_message: str | None = None
    connected_at: float | None = None

    @property
    def active_users(self) -> list[MumbleUserInfo]:
        return [u for u in self.users.values() if not u.is_myself]

    @property
    def total_active_users(self) -> int:
        return len(self.active_users)


class MumbleManager:
    """
    Manages the lifecycle of an async Mumble TCP control connection and maintains
    up-to-date server, channel, user, and statistics information without pymumble.
    """

    def __init__(self, config: MumbleConfig) -> None:
        self.config = config
        self._client: AsyncMumbleClient | None = None
        self._task: asyncio.Task[None] | None = None
        self._is_running = False
        self._connected_at: float | None = None
        self._last_error: str | None = None

        # Session tracking
        self._user_join_times: dict[int, float] = {}
        self._user_stats: dict[int, UserStatsData] = {}
        self._stats_waiters: list[tuple[set[int], asyncio.Event]] = []

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    def start(self) -> None:
        if not self.config.is_configured:
            LOGGER.info("Mumble is not configured (MUMBLE_HOST empty). Task disabled.")
            return

        if self._is_running:
            return

        self._is_running = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            LOGGER.warning("No running asyncio event loop; Mumble task will not start.")
            self._is_running = False
            return

        self._task = loop.create_task(self._connection_loop())
        LOGGER.info(
            "Mumble client task started for %s:%s as %s",
            self.config.host,
            self.config.port,
            self.config.user,
        )

    async def stop(self) -> None:
        self._is_running = False
        task = self._task
        self._task = None

        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        client = self._client
        self._client = None
        if client is not None:
            await client.close()

        self._connected_at = None
        self._user_join_times.clear()
        self._user_stats.clear()
        self._release_all_waiters()
        LOGGER.info("Mumble client stopped.")

    def _build_client(self) -> AsyncMumbleClient:
        return AsyncMumbleClient(
            host=self.config.host,
            port=self.config.port,
            user=self.config.user,
            password=self.config.password,
            certfile=self.config.certfile,
            keyfile=self.config.keyfile,
            on_connected=self._on_connected,
            on_disconnected=self._on_disconnected,
            on_user_created=self._on_user_created,
            on_user_updated=self._on_user_updated,
            on_user_removed=self._on_user_removed,
            on_user_stats=self._handle_user_stats,
        )

    async def _connection_loop(self) -> None:
        while self._is_running:
            self._client = self._build_client()
            try:
                err = await self._client.run_once()
                if err:
                    self._last_error = err
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = str(exc)
                LOGGER.error("Mumble connection loop error: %s", exc)

            if not self._is_running:
                break

            LOGGER.info(
                "Reconnecting to Mumble %s:%s in %ss...",
                self.config.host,
                self.config.port,
                self.config.reconnect_delay_seconds,
            )
            await asyncio.sleep(self.config.reconnect_delay_seconds)

    async def _on_connected(self) -> None:
        self._connected_at = time.time()
        self._last_error = None
        client = self._client
        if client is None:
            return

        LOGGER.info(
            "Mumble client successfully connected to %s:%s (session=%s)",
            self.config.host,
            self.config.port,
            client.myself_session,
        )

        # Resolve target channel if configured
        target_channel_id: int | None = None
        if self.config.channel:
            target = client.find_channel_by_name(self.config.channel)
            if target is not None:
                target_channel_id = target.channel_id
                LOGGER.info("Mumble bot moving to channel %s", target.name)
            else:
                LOGGER.warning(
                    "Configured Mumble channel %r was not found on server.",
                    self.config.channel,
                )

        # Apply auto-mute, auto-deafen, and channel move in a single UserState update
        if self.config.auto_mute or self.config.auto_deafen or target_channel_id is not None:
            try:
                await client.update_self_state(
                    channel_id=target_channel_id,
                    self_mute=True if self.config.auto_mute else None,
                    self_deaf=True if self.config.auto_deafen else None,
                )
            except Exception as err:
                LOGGER.warning("Failed to apply initial Mumble bot state: %s", err)

        # Record join times and request full initial stats (including client version/OS)
        current_time = time.time()
        for session in list(client.users.keys()):
            if session not in self._user_join_times:
                self._user_join_times[session] = current_time
            await self._request_user_stats(client, session, stats_only=False)

    def _notify_waiters_for_session(self, session: int) -> None:
        for pending, event in list(self._stats_waiters):
            pending.discard(session)
            if not pending:
                event.set()

    def _release_all_waiters(self) -> None:
        for pending, event in list(self._stats_waiters):
            pending.clear()
            event.set()
        self._stats_waiters.clear()

    async def _on_disconnected(self, error_reason: str | None = None) -> None:
        self._connected_at = None
        if error_reason:
            self._last_error = error_reason
        self._user_join_times.clear()
        self._user_stats.clear()
        self._release_all_waiters()
        LOGGER.warning(
            "Mumble client disconnected from %s:%s%s",
            self.config.host,
            self.config.port,
            f" ({error_reason})" if error_reason else "",
        )

    async def _on_user_created(self, user: UserRecord) -> None:
        session = user.session
        if session not in self._user_join_times:
            self._user_join_times[session] = time.time()
        client = self._client
        if client is not None and client.is_connected:
            await self._request_user_stats(client, session, stats_only=False)

    async def _on_user_updated(self, user: UserRecord) -> None:
        LOGGER.debug("Mumble user %s updated (channel=%s)", user.name, user.channel_id)

    async def _on_user_removed(self, session: int) -> None:
        self._user_join_times.pop(session, None)
        self._user_stats.pop(session, None)
        self._notify_waiters_for_session(session)

    async def _request_user_stats(
        self,
        client: AsyncMumbleClient,
        session: int,
        *,
        stats_only: bool,
    ) -> None:
        try:
            await client.request_user_stats(session, stats_only=stats_only)
        except Exception as err:
            LOGGER.debug("Failed to send UserStats request for session %s: %s", session, err)

    async def _handle_user_stats(self, mess: DecodedUserStats) -> None:
        session = mess.session
        if session is None:
            return

        prev = self._user_stats.get(session)

        client_release = prev.client_release if prev is not None else ""
        client_os = prev.client_os if prev is not None else ""
        client_os_version = prev.client_os_version if prev is not None else ""
        if mess.version is not None:
            if mess.version.release:
                client_release = mess.version.release
            if mess.version.os:
                client_os = mess.version.os
            if mess.version.os_version:
                client_os_version = mess.version.os_version

        packets_good = prev.packets_good if prev is not None else 0
        packets_lost = prev.packets_lost if prev is not None else 0
        if mess.from_client is not None:
            packets_good = mess.from_client.good
            packets_lost = mess.from_client.lost

        stats_entry = UserStatsData(
            session=session,
            online_seconds=mess.onlinesecs,
            idle_seconds=mess.idlesecs,
            tcp_ping_avg=mess.tcp_ping_avg,
            udp_ping_avg=mess.udp_ping_avg,
            bandwidth=mess.bandwidth,
            client_release=client_release,
            client_os=client_os,
            client_os_version=client_os_version,
            packets_good=packets_good,
            packets_lost=packets_lost,
            updated_at=time.time(),
        )
        self._user_stats[session] = stats_entry
        self._notify_waiters_for_session(session)

    async def refresh_stats(self, timeout: float = 1.5) -> None:
        """
        Request fresh user statistics for all connected users and return as soon
        as all replies arrive (or when timeout expires).
        """
        client = self._client
        if client is None or not client.is_connected:
            return

        sessions = [
            s for s in list(client.users.keys()) if s != client.myself_session
        ]
        if not sessions:
            return

        waiter = (set(sessions), asyncio.Event())
        self._stats_waiters.append(waiter)
        try:
            for session in sessions:
                existing = self._user_stats.get(session)
                need_full = existing is None or (
                    not existing.client_release and not existing.client_os
                )
                await self._request_user_stats(client, session, stats_only=not need_full)

            try:
                await asyncio.wait_for(waiter[1].wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        finally:
            try:
                self._stats_waiters.remove(waiter)
            except ValueError:
                pass

    def get_snapshot(self) -> MumbleServerSnapshot:
        """
        Generate an immutable snapshot of the current server state,
        including channels, users, durations, and statistics.
        """
        host = self.config.host
        port = self.config.port
        bot_user = self.config.user
        client = self._client
        connected_at = self._connected_at
        last_err = self._last_error

        if client is None or not client.is_connected:
            return MumbleServerSnapshot(
                is_connected=False,
                host=host,
                port=port,
                server_name=host,
                bot_user=bot_user,
                error_message=last_err,
            )

        server_name = client.host or host
        myself_session = client.myself_session

        # Build channels map
        channels_map: dict[int, MumbleChannelInfo] = {}
        for ch_id, ch in client.channels.items():
            parent_id = ch.parent if ch.parent != ch_id else None
            channels_map[ch_id] = MumbleChannelInfo(
                channel_id=ch_id,
                name=ch.name,
                parent_id=parent_id,
            )

        # Build users map
        now = time.time()
        users_map: dict[int, MumbleUserInfo] = {}
        for session, user in client.users.items():
            channel_id = user.channel_id
            channel_info = channels_map.get(channel_id)
            channel_name = channel_info.name if channel_info else "Juuri"

            if channel_info is not None:
                channel_info.user_sessions.append(session)

            is_myself = session == myself_session
            is_muted = bool(user.mute or user.self_mute)
            is_deafened = bool(user.deaf or user.self_deaf)

            stats = self._user_stats.get(session)
            joined_at = self._user_join_times.get(session)

            online_seconds: int | None = None
            idle_seconds: int | None = None
            ping_ms: float | None = None
            bandwidth_kbps: float | None = None
            client_os = ""
            client_release = ""
            packets_good = 0
            packets_lost = 0

            if stats is not None:
                age = max(0.0, now - stats.updated_at)
                if stats.online_seconds is not None:
                    online_seconds = int(stats.online_seconds + age)
                elif joined_at is not None:
                    online_seconds = int(max(0.0, now - joined_at))

                if stats.idle_seconds is not None:
                    idle_seconds = int(stats.idle_seconds + age)

                if stats.udp_ping_avg is not None and stats.udp_ping_avg > 0:
                    ping_ms = stats.udp_ping_avg
                elif stats.tcp_ping_avg is not None and stats.tcp_ping_avg > 0:
                    ping_ms = stats.tcp_ping_avg

                if stats.bandwidth is not None and stats.bandwidth > 0:
                    bandwidth_kbps = (stats.bandwidth * 8) / 1000.0

                client_os = stats.client_os
                if stats.client_os_version:
                    client_os = f"{client_os} {stats.client_os_version}".strip()
                client_release = stats.client_release
                packets_good = stats.packets_good
                packets_lost = stats.packets_lost
            elif joined_at is not None:
                online_seconds = int(max(0.0, now - joined_at))

            users_map[session] = MumbleUserInfo(
                session=session,
                name=user.name,
                channel_id=channel_id,
                channel_name=channel_name,
                is_muted=is_muted,
                is_deafened=is_deafened,
                is_self_muted=user.self_mute,
                is_self_deafened=user.self_deaf,
                is_recording=user.recording,
                is_priority_speaker=user.priority_speaker,
                is_myself=is_myself,
                online_seconds=online_seconds,
                idle_seconds=idle_seconds,
                ping_ms=ping_ms,
                bandwidth_kbps=bandwidth_kbps,
                client_os=client_os,
                client_release=client_release,
                packets_good=packets_good,
                packets_lost=packets_lost,
                joined_at=joined_at,
            )

        return MumbleServerSnapshot(
            is_connected=True,
            host=host,
            port=port,
            server_name=server_name,
            bot_user=bot_user,
            channels=channels_map,
            users=users_map,
            connected_at=connected_at,
        )
