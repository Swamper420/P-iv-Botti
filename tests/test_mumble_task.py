from __future__ import annotations

import asyncio
import os
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from bot.config import BotConfig, MumbleConfig
from bot.tasks._mumble_protocol import (
    AsyncMumbleClient,
    ChannelRecord,
    DecodedPacketStats,
    DecodedUserStats,
    DecodedVersion,
    UserRecord,
)
from bot.tasks.mumble import (
    MumbleTask,
    get_mumble_manager,
    register,
    set_mumble_manager,
)
from bot.tasks.mumble_logic import (
    MumbleManager,
    UserStatsData,
)


class TestMumbleTask(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        set_mumble_manager(None)

    async def test_manager_not_configured_start(self) -> None:
        cfg = MumbleConfig(host="")
        manager = MumbleManager(cfg)
        self.assertFalse(manager.is_connected)
        manager.start()
        self.assertFalse(manager.is_connected)
        await manager.stop()

    async def test_manager_handle_user_stats_and_preserve_version(self) -> None:
        cfg = MumbleConfig(host="localhost")
        manager = MumbleManager(cfg)

        full_stats = DecodedUserStats(
            session=42,
            stats_only=False,
            from_client=DecodedPacketStats(good=500, lost=1),
            udp_ping_avg=12.3,
            tcp_ping_avg=15.5,
            version=DecodedVersion(
                release="1.4.287",
                os="Linux",
                os_version="6.8.0",
            ),
            bandwidth=72000,
            onlinesecs=1200,
            idlesecs=60,
        )
        await manager._handle_user_stats(full_stats)

        stats = manager._user_stats.get(42)
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats.session, 42)
        self.assertEqual(stats.online_seconds, 1200)
        self.assertEqual(stats.idle_seconds, 60)
        self.assertEqual(stats.tcp_ping_avg, 15.5)
        self.assertEqual(stats.udp_ping_avg, 12.3)
        self.assertEqual(stats.client_release, "1.4.287")
        self.assertEqual(stats.client_os, "Linux")
        self.assertEqual(stats.client_os_version, "6.8.0")
        self.assertEqual(stats.packets_good, 500)
        self.assertEqual(stats.packets_lost, 1)

        # Subsequent stats_only update without version should preserve client version/OS
        light_stats = DecodedUserStats(
            session=42,
            stats_only=True,
            from_client=DecodedPacketStats(good=520, lost=2),
            udp_ping_avg=11.0,
            onlinesecs=1260,
            idlesecs=5,
        )
        await manager._handle_user_stats(light_stats)
        updated = manager._user_stats.get(42)
        assert updated is not None
        self.assertEqual(updated.online_seconds, 1260)
        self.assertEqual(updated.packets_good, 520)
        self.assertEqual(updated.client_release, "1.4.287")
        self.assertEqual(updated.client_os, "Linux")
        self.assertEqual(updated.client_os_version, "6.8.0")

    async def test_manager_user_lifecycle(self) -> None:
        cfg = MumbleConfig(host="localhost")
        manager = MumbleManager(cfg)

        await manager._on_user_created(UserRecord(session=10, name="Matti"))
        self.assertIn(10, manager._user_join_times)

        manager._user_stats[10] = UserStatsData(session=10, online_seconds=50)

        await manager._on_user_removed(10)
        self.assertNotIn(10, manager._user_join_times)
        self.assertNotIn(10, manager._user_stats)

    async def test_manager_refresh_stats_wakes_immediately(self) -> None:
        cfg = MumbleConfig(host="mumble.test")
        manager = MumbleManager(cfg)
        client = AsyncMumbleClient(host="mumble.test", port=64738, user="Botti")
        client.is_connected = True
        client.myself_session = 1
        client.users = {
            1: UserRecord(session=1, name="Botti", channel_id=0),
            2: UserRecord(session=2, name="Pekka", channel_id=0),
        }

        async def fake_request(session: int, *, stats_only: bool = True) -> None:
            # Simulate quick server reply
            await manager._handle_user_stats(
                DecodedUserStats(session=session, onlinesecs=400, udp_ping_avg=9.5)
            )

        client.request_user_stats = AsyncMock(side_effect=fake_request)  # type: ignore[method-assign]
        manager._client = client

        start = time.monotonic()
        await manager.refresh_stats(timeout=2.0)
        elapsed = time.monotonic() - start

        # Must return promptly without waiting the full 2s timeout
        self.assertLess(elapsed, 0.5)
        client.request_user_stats.assert_awaited_once_with(2, stats_only=False)
        self.assertEqual(manager._user_stats[2].online_seconds, 400)

    async def test_manager_on_connected_applies_self_state_and_channel(self) -> None:
        cfg = MumbleConfig(
            host="mumble.test",
            channel="Sauna",
            auto_mute=True,
            auto_deafen=True,
        )
        manager = MumbleManager(cfg)
        client = AsyncMumbleClient(host="mumble.test", port=64738, user="Botti")
        client.is_connected = True
        client.myself_session = 1
        client.channels = {
            0: ChannelRecord(channel_id=0, name="Root", parent=0),
            5: ChannelRecord(channel_id=5, name="Sauna", parent=0),
        }
        client.users = {
            1: UserRecord(session=1, name="Botti", channel_id=0),
            2: UserRecord(session=2, name="Kalle", channel_id=5),
        }
        client.update_self_state = AsyncMock()  # type: ignore[method-assign]
        client.request_user_stats = AsyncMock()  # type: ignore[method-assign]
        manager._client = client

        await manager._on_connected()

        client.update_self_state.assert_awaited_once_with(
            channel_id=5,
            self_mute=True,
            self_deaf=True,
        )
        self.assertEqual(client.request_user_stats.await_count, 2)

    def test_manager_get_snapshot_disconnected(self) -> None:
        cfg = MumbleConfig(host="mumble.test", port=64738)
        manager = MumbleManager(cfg)
        snap = manager.get_snapshot()
        self.assertFalse(snap.is_connected)
        self.assertEqual(snap.host, "mumble.test")
        self.assertEqual(snap.port, 64738)

    def test_manager_get_snapshot_connected(self) -> None:
        cfg = MumbleConfig(host="mumble.test", port=64738, user="Botti")
        manager = MumbleManager(cfg)
        manager._connected_at = time.time()

        client = AsyncMumbleClient(host="mumble.test", port=64738, user="Botti")
        client.is_connected = True
        client.myself_session = 1
        client.users = {
            1: UserRecord(session=1, name="Botti", channel_id=0),
            2: UserRecord(
                session=2,
                name="Pekka",
                channel_id=1,
                mute=True,
                self_deaf=True,
            ),
        }
        client.channels = {
            0: ChannelRecord(channel_id=0, name="Root", parent=0),
            1: ChannelRecord(channel_id=1, name="Sauna", parent=0),
        }
        manager._client = client

        manager._user_stats[2] = UserStatsData(
            session=2,
            online_seconds=300,
            idle_seconds=70,
            udp_ping_avg=14.0,
            client_release="1.5.0",
            client_os="Windows",
            bandwidth=64000,
        )

        snap = manager.get_snapshot()
        self.assertTrue(snap.is_connected)
        self.assertEqual(snap.total_active_users, 1)
        self.assertEqual(len(snap.active_users), 1)

        pekka = snap.active_users[0]
        self.assertEqual(pekka.name, "Pekka")
        self.assertEqual(pekka.channel_name, "Sauna")
        self.assertTrue(pekka.is_muted)
        self.assertTrue(pekka.is_deafened)
        self.assertGreaterEqual(pekka.online_seconds or 0, 300)
        self.assertGreaterEqual(pekka.idle_seconds or 0, 70)
        self.assertEqual(pekka.ping_ms, 14.0)
        self.assertEqual(pekka.client_os, "Windows")
        self.assertEqual(pekka.client_release, "1.5.0")
        self.assertEqual(pekka.bandwidth_kbps, 512.0)

    async def test_task_lifecycle_and_registration(self) -> None:
        app = MagicMock()
        app.bot_data = {}
        app.post_init = None
        app.post_shutdown = None

        config = MagicMock(spec=BotConfig)
        config.mumble = MumbleConfig(host="")

        task = MumbleTask(app, config)
        self.assertIn("mumble_manager", app.bot_data)
        self.assertIs(get_mumble_manager(app), task.manager)

        task.start()
        await task.stop()

        register(app, config)
        self.assertIsNotNone(app.post_init)
        self.assertIsNotNone(app.post_shutdown)

    def test_mumble_config_validation_from_environment(self) -> None:
        base_env = {"TELEGRAM_BOT_TOKEN": "test-token"}
        with patch.dict(os.environ, {**base_env, "MUMBLE_PORT": "70000"}, clear=True):
            with patch("bot.config._load_env_file"):
                with self.assertRaises(ValueError):
                    BotConfig.from_environment()

        with patch.dict(
            os.environ,
            {
                **base_env,
                "MUMBLE_HOST": "mumble.example.fi",
                "MUMBLE_PORT": "64738",
                "MUMBLE_USER": "TestBot",
                "MUMBLE_CHANNEL": "Lobby",
                "MUMBLE_AUTO_DEAFEN": "false",
            },
            clear=True,
        ):
            with patch("bot.config._load_env_file"):
                cfg = BotConfig.from_environment()
        self.assertTrue(cfg.mumble.is_configured)
        self.assertEqual(cfg.mumble.host, "mumble.example.fi")
        self.assertEqual(cfg.mumble.user, "TestBot")
        self.assertEqual(cfg.mumble.channel, "Lobby")
        self.assertFalse(cfg.mumble.auto_deafen)
        self.assertTrue(cfg.mumble.auto_mute)


if __name__ == "__main__":
    unittest.main()
