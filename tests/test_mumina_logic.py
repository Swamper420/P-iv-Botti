from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from bot.commands.mumina_logic import (
    MuminaClient,
    MuminaPeer,
    MuminaSnapshot,
    build_mumina_summary_card,
    fetch_mumina_snapshot,
    format_mumina_summary,
    handle_mumina_card_command,
    parse_mumina_command,
    snapshot_from_ready,
)
from bot.config import MuminaConfig
from bot.rendering import render_card

READY = {
    "type": "ready",
    "protocol": 1,
    "session_id": 9,
    "nickname": "P-iv-Botti",
    "server_name": "Kotiserveri",
    "identity_fingerprint": "ab:cd",
    "channel_id": 1,
    "channels": [
        {"id": 1, "name": "Lobby", "description": "", "is_default": True},
        {"id": 2, "name": "Pelit", "description": "", "is_default": False},
    ],
    "peers": [
        {"session_id": 9, "nickname": "P-iv-Botti", "channel_id": 1, "self_muted": False,
         "self_deafened": False, "is_bot": True},
        {"session_id": 1, "nickname": "Teppo", "channel_id": 2, "self_muted": True,
         "self_deafened": False, "is_bot": False},
        {"session_id": 2, "nickname": "Seppo", "channel_id": 2, "self_muted": False,
         "self_deafened": False, "is_bot": False},
        {"session_id": 3, "nickname": "MusicBot", "channel_id": 2, "self_muted": False,
         "self_deafened": False, "is_bot": True},
        {"session_id": 4, "nickname": "Liisa", "channel_id": None, "self_muted": False,
         "self_deafened": True, "is_bot": False},
    ],
}

# Speaks mumina-bot-bridge's JSON-lines protocol; behaviour picked by FAKE_MODE.
FAKE_BRIDGE = textwrap.dedent(
    """
    import json, os, sys, time
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps({"argv": sys.argv[1:],
                              "password": os.environ.get("MUMINA_BOT_PASSWORD")}) + "\\n")
    mode = os.environ["FAKE_MODE"]
    if mode == "hang":
        time.sleep(30)
    if mode == "fail":
        print(json.dumps({"type": "connect_failed", "message": "wrong password",
                          "retryable": False}), flush=True)
        sys.exit(2)
    print("not json", flush=True)
    print(json.dumps(json.loads(os.environ["FAKE_READY"])), flush=True)
    for line in sys.stdin:
        with open(os.environ["FAKE_LOG"], "a") as log:
            log.write(line)
        if json.loads(line).get("cmd") == "quit":
            break
    """
)


def _config(**overrides: object) -> MuminaConfig:
    values: dict[str, object] = {"server": "mumina://example:7474#sha256:00"}
    values.update(overrides)
    return MuminaConfig(**values)  # type: ignore[arg-type]


class TestParseAndFormat(unittest.TestCase):
    def test_parse_mumina_command(self) -> None:
        self.assertEqual(parse_mumina_command("!mumina"), (True, "summary", None))
        self.assertEqual(parse_mumina_command("  !MUMINA  "), (True, "summary", None))
        self.assertEqual(parse_mumina_command("!mumina ohje"), (True, "help", None))
        self.assertEqual(parse_mumina_command("!mumina Teppo"), (True, "user", "Teppo"))
        self.assertFalse(parse_mumina_command("!mumble")[0])
        self.assertFalse(parse_mumina_command("!muminat")[0])
        self.assertFalse(parse_mumina_command("")[0])

    def test_snapshot_from_ready_skips_own_session(self) -> None:
        snap = snapshot_from_ready(READY)
        self.assertTrue(snap.is_connected)
        self.assertEqual(snap.server_name, "Kotiserveri")
        self.assertEqual({p.nickname for p in snap.peers}, {"Teppo", "Seppo", "MusicBot", "Liisa"})
        self.assertEqual(snap.channel_name(2), "Pelit")
        self.assertEqual(snap.channel_name(None), "Ei kanavalla")

    def test_snapshot_from_ready_rejects_other_protocols(self) -> None:
        snap = snapshot_from_ready({**READY, "protocol": 2})
        self.assertFalse(snap.is_connected)
        self.assertIn("protokollaa 2", snap.error_message)

    def test_summary_groups_by_channel(self) -> None:
        text = format_mumina_summary(snapshot_from_ready(READY), _config())
        self.assertIn("Mumina: Kotiserveri", text)
        self.assertIn("Käyttäjiä paikalla: <b>4</b>", text)
        # Channels by name, people without a channel last; icons for mute/deaf/bot.
        self.assertLess(text.index("Pelit"), text.index("Ei kanavalla"))
        self.assertIn("<b>Teppo</b> 🔇", text)
        self.assertIn("<b>MusicBot</b> 🤖", text)
        self.assertIn("<b>Liisa</b> 🔕", text)

    def test_summary_escapes_html(self) -> None:
        snap = MuminaSnapshot(
            is_connected=True,
            server_name="<x>",
            peers=(MuminaPeer(session_id=1, nickname="<b>", channel_id=None),),
        )
        text = format_mumina_summary(snap, _config())
        self.assertIn("&lt;x&gt;", text)
        self.assertIn("&lt;b&gt;", text)

    def test_cards_render(self) -> None:
        for snap in (
            snapshot_from_ready(READY),
            MuminaSnapshot(is_connected=True, server_name="Tyhjä"),
            MuminaSnapshot(is_connected=False, error_message="aikakatkaisu"),
        ):
            card = build_mumina_summary_card(snap, _config())
            self.assertTrue(render_card(card))


class _FakeClient:
    def __init__(self, snapshot: MuminaSnapshot) -> None:
        self.snapshot = snapshot
        self.calls = 0

    async def get_snapshot(self) -> MuminaSnapshot:
        self.calls += 1
        return self.snapshot


class TestHandleCommand(unittest.IsolatedAsyncioTestCase):
    async def test_summary_and_user_lookup(self) -> None:
        client = _FakeClient(snapshot_from_ready(READY))
        text, card = await handle_mumina_card_command(client, _config(), "!mumina")  # type: ignore[arg-type]
        self.assertIn("Kotiserveri", text)
        self.assertIsNotNone(card)

        text, card = await handle_mumina_card_command(client, _config(), "!mumina teppo")  # type: ignore[arg-type]
        self.assertIn("Mumina: Teppo", text)
        self.assertIn("Pelit", text)
        self.assertIn("Mykistetty", text)
        self.assertTrue(render_card(card))

        text, _ = await handle_mumina_card_command(client, _config(), "!mumina music")  # type: ignore[arg-type]
        self.assertIn("Botti", text)

        text, _ = await handle_mumina_card_command(client, _config(), "!mumina eppo")  # type: ignore[arg-type]
        self.assertIn("Useampi käyttäjä", text)

        text, _ = await handle_mumina_card_command(client, _config(), "!mumina Kalle")  # type: ignore[arg-type]
        self.assertIn("ei löytynyt", text)

    async def test_offline_lookup_shows_offline_summary(self) -> None:
        client = _FakeClient(MuminaSnapshot(is_connected=False, error_message="wrong password"))
        text, card = await handle_mumina_card_command(client, _config(), "!mumina Teppo")  # type: ignore[arg-type]
        self.assertIn("Ei yhteyttä Mumina-palvelimeen", text)
        self.assertIn("wrong password", text)
        self.assertIsNotNone(card)

    async def test_not_configured_and_help_do_not_connect(self) -> None:
        client = _FakeClient(snapshot_from_ready(READY))
        text, _ = await handle_mumina_card_command(client, MuminaConfig(), "!mumina")  # type: ignore[arg-type]
        self.assertIn("MUMINA_SERVER", text)
        text, card = await handle_mumina_card_command(client, _config(), "!mumina help")  # type: ignore[arg-type]
        self.assertIn("Mumina-komennon käyttö", text)
        self.assertIsNotNone(card)
        text, card = await handle_mumina_card_command(client, _config(), "!other")  # type: ignore[arg-type]
        self.assertEqual((text, card), ("", None))
        self.assertEqual(client.calls, 0)


class TestMuminaClientCache(unittest.IsolatedAsyncioTestCase):
    async def test_caches_successes_only(self) -> None:
        now = [100.0]
        results = [
            MuminaSnapshot(is_connected=False, error_message="down"),
            snapshot_from_ready(READY),
            snapshot_from_ready(READY),
        ]
        calls: list[int] = []

        async def fetcher(config: MuminaConfig) -> MuminaSnapshot:
            calls.append(1)
            return results[len(calls) - 1]

        client = MuminaClient(_config(cache_seconds=15.0), fetcher=fetcher, clock=lambda: now[0])
        self.assertFalse((await client.get_snapshot()).is_connected)
        self.assertTrue((await client.get_snapshot()).is_connected)  # failure was not cached
        now[0] += 10
        await client.get_snapshot()
        self.assertEqual(len(calls), 2, "fresh success is reused")
        now[0] += 10
        await client.get_snapshot()
        self.assertEqual(len(calls), 3, "stale success is refetched")


class TestFetchThroughBridge(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        script = tmp / "fake_bridge.py"
        script.write_text(FAKE_BRIDGE)
        self.bridge = tmp / "mumina-bot-bridge"
        self.bridge.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        self.bridge.chmod(self.bridge.stat().st_mode | stat.S_IEXEC)
        self.log = tmp / "log.jsonl"
        self.log.touch()
        self._saved = dict(os.environ)
        os.environ["FAKE_LOG"] = str(self.log)
        os.environ["FAKE_READY"] = json.dumps(READY)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved)
        self.tmp.cleanup()

    def _cfg(self, **overrides: object) -> MuminaConfig:
        return _config(
            bridge_path=str(self.bridge), data_dir=self.tmp.name, password="salasana", **overrides
        )

    def _log(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]

    async def test_reads_ready_then_quits(self) -> None:
        os.environ["FAKE_MODE"] = "ok"
        snap = await fetch_mumina_snapshot(self._cfg(fingerprint="sha256:11"))
        self.assertTrue(snap.is_connected)
        self.assertEqual(len(snap.peers), 4)
        launch, *commands = self._log()
        argv = launch["argv"]
        self.assertIn("--deaf", argv)
        self.assertEqual(argv[argv.index("--fingerprint") + 1], "sha256:11")
        # The password travels in the environment, never on the command line.
        self.assertEqual(launch["password"], "salasana")
        self.assertNotIn("salasana", argv)
        self.assertEqual(commands, [{"cmd": "quit"}])

    async def test_connect_failure_is_reported(self) -> None:
        os.environ["FAKE_MODE"] = "fail"
        snap = await fetch_mumina_snapshot(self._cfg())
        self.assertFalse(snap.is_connected)
        self.assertEqual(snap.error_message, "wrong password")

    async def test_timeout_kills_the_bridge(self) -> None:
        os.environ["FAKE_MODE"] = "hang"
        snap = await fetch_mumina_snapshot(self._cfg(timeout_seconds=0.5))
        self.assertFalse(snap.is_connected)
        self.assertEqual(snap.error_message, "aikakatkaisu")

    async def test_missing_bridge(self) -> None:
        snap = await fetch_mumina_snapshot(_config(bridge_path=str(Path(self.tmp.name) / "nope")))
        self.assertFalse(snap.is_connected)
        self.assertIn("mumina-bot-bridge puuttuu", snap.error_message)


if __name__ == "__main__":
    unittest.main()
