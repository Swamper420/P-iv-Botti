from __future__ import annotations

import asyncio
import struct
import unittest
from unittest.mock import patch

from bot.tasks._mumble_protocol import (
    AsyncMumbleClient,
    HEADER_FORMAT,
    MSG_AUTHENTICATE,
    MSG_CHANNEL_REMOVE,
    MSG_CHANNEL_STATE,
    MSG_PING,
    MSG_REJECT,
    MSG_SERVER_SYNC,
    MSG_USER_REMOVE,
    MSG_USER_STATE,
    MSG_USER_STATS,
    MSG_VERSION,
    ProtocolError,
    decode_channel_remove,
    decode_channel_state,
    decode_reject,
    decode_server_sync,
    decode_user_remove,
    decode_user_state,
    decode_user_stats,
    decode_varint,
    decode_version,
    encode_authenticate,
    encode_bool_field,
    encode_bytes_field,
    encode_float_field,
    encode_ping,
    encode_string_field,
    encode_user_state_update,
    encode_user_stats_request,
    encode_varint,
    encode_varint_field,
    encode_version,
    iter_protobuf_fields,
    pack_frame,
)


class _FakeWriter:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self._closing = False

    def write(self, data: bytes) -> None:
        self.buffer.extend(data)

    async def drain(self) -> None:
        return None

    def is_closing(self) -> bool:
        return self._closing

    def close(self) -> None:
        self._closing = True

    async def wait_closed(self) -> None:
        return None

    def read_frames(self) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        offset = 0
        raw = bytes(self.buffer)
        while offset < len(raw):
            msg_type, length = struct.unpack_from(HEADER_FORMAT, raw, offset)
            offset += 6
            frames.append((msg_type, raw[offset : offset + length]))
            offset += length
        return frames


class TestMumbleProtocolCodec(unittest.TestCase):
    def test_varint_roundtrip(self) -> None:
        for val in (0, 1, 127, 128, 300, 16384, 65535, 1 << 32, (1 << 48) | (4 << 32)):
            encoded = encode_varint(val)
            decoded, next_offset = decode_varint(encoded, 0)
            self.assertEqual(decoded, val)
            self.assertEqual(next_offset, len(encoded))

    def test_varint_truncated_raises(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_varint(b"\x80\x80", 0)

    def test_version_encode_and_decode(self) -> None:
        payload = encode_version(
            release="P-iv-Botti",
            os_name="Linux",
            os_version="6.12",
            version_v1=(1 << 16) | (4 << 8),
        )
        decoded = decode_version(payload)
        self.assertEqual(decoded.version_v1, (1 << 16) | (4 << 8))
        self.assertEqual(decoded.release, "P-iv-Botti")
        self.assertEqual(decoded.os, "Linux")
        self.assertEqual(decoded.os_version, "6.12")

    def test_authenticate_encoding(self) -> None:
        payload = encode_authenticate(
            username="Botti",
            password="secret",
            tokens=("tok1", "tok2"),
            opus=True,
        )
        fields = list(iter_protobuf_fields(payload))
        self.assertEqual(fields[0], (1, 2, b"Botti"))
        self.assertEqual(fields[1], (2, 2, b"secret"))
        self.assertEqual(fields[2], (3, 2, b"tok1"))
        self.assertEqual(fields[3], (3, 2, b"tok2"))
        self.assertEqual(fields[4], (5, 0, 1))

    def test_ping_encoding(self) -> None:
        payload = encode_ping(1700000000123)
        fields = list(iter_protobuf_fields(payload))
        self.assertEqual(fields, [(1, 0, 1700000000123)])

    def test_reject_decoding(self) -> None:
        payload = encode_varint_field(1, 4) + encode_string_field(2, "Wrong password")
        reject = decode_reject(payload)
        self.assertEqual(reject.reject_type, 4)
        self.assertEqual(reject.type_name, "WrongServerPW")
        self.assertEqual(reject.reason, "Wrong password")

    def test_server_sync_decoding(self) -> None:
        payload = (
            encode_varint_field(1, 7)
            + encode_varint_field(2, 72000)
            + encode_string_field(3, "Tervetuloa!")
        )
        sync = decode_server_sync(payload)
        self.assertEqual(sync.session, 7)
        self.assertEqual(sync.max_bandwidth, 72000)
        self.assertEqual(sync.welcome_text, "Tervetuloa!")

    def test_channel_state_and_remove(self) -> None:
        payload = (
            encode_varint_field(1, 3)
            + encode_varint_field(2, 0)
            + encode_string_field(3, "Sauna")
        )
        ch = decode_channel_state(payload)
        self.assertEqual(ch.channel_id, 3)
        self.assertEqual(ch.parent, 0)
        self.assertEqual(ch.name, "Sauna")

        rem = decode_channel_remove(encode_varint_field(1, 3))
        self.assertEqual(rem, 3)

    def test_user_state_encode_and_decode(self) -> None:
        out = encode_user_state_update(5, channel_id=2, self_mute=True, self_deaf=True)
        decoded = decode_user_state(out)
        self.assertEqual(decoded.session, 5)
        self.assertEqual(decoded.channel_id, 2)
        self.assertTrue(decoded.self_mute)
        self.assertTrue(decoded.self_deaf)
        self.assertIsNone(decoded.name)

        full = (
            encode_varint_field(1, 12)
            + encode_string_field(3, "Teppo")
            + encode_varint_field(5, 4)
            + encode_bool_field(6, True)
            + encode_bool_field(7, False)
            + encode_bool_field(18, True)
            + encode_bool_field(19, True)
        )
        u = decode_user_state(full)
        self.assertEqual(u.session, 12)
        self.assertEqual(u.name, "Teppo")
        self.assertEqual(u.channel_id, 4)
        self.assertTrue(u.mute)
        self.assertFalse(u.deaf)
        self.assertTrue(u.priority_speaker)
        self.assertTrue(u.recording)

        self.assertEqual(decode_user_remove(encode_varint_field(1, 12)), 12)

    def test_user_stats_encode_and_decode(self) -> None:
        req = encode_user_stats_request(42, stats_only=True)
        parsed_req = decode_user_stats(req)
        self.assertEqual(parsed_req.session, 42)
        self.assertTrue(parsed_req.stats_only)

        from_client = (
            encode_varint_field(1, 500)
            + encode_varint_field(2, 3)
            + encode_varint_field(3, 1)
            + encode_varint_field(4, 0)
        )
        version_msg = encode_version(
            release="1.5.634", os_name="Linux", os_version="6.12"
        )
        stats_payload = (
            encode_varint_field(1, 42)
            + encode_bool_field(2, False)
            + encode_bytes_field(4, from_client)
            + encode_float_field(8, 12.5)
            + encode_float_field(10, 15.25)
            + encode_bytes_field(12, version_msg)
            + encode_varint_field(15, 64000)
            + encode_varint_field(16, 1200)
            + encode_varint_field(17, 60)
        )
        stats = decode_user_stats(stats_payload)
        self.assertEqual(stats.session, 42)
        self.assertFalse(stats.stats_only)
        assert stats.from_client is not None
        self.assertEqual(stats.from_client.good, 500)
        self.assertEqual(stats.from_client.lost, 1)
        self.assertAlmostEqual(stats.udp_ping_avg or 0.0, 12.5, places=3)
        self.assertAlmostEqual(stats.tcp_ping_avg or 0.0, 15.25, places=3)
        assert stats.version is not None
        self.assertEqual(stats.version.release, "1.5.634")
        self.assertEqual(stats.version.os, "Linux")
        self.assertEqual(stats.version.os_version, "6.12")
        self.assertEqual(stats.bandwidth, 64000)
        self.assertEqual(stats.onlinesecs, 1200)
        self.assertEqual(stats.idlesecs, 60)


class TestAsyncMumbleClient(unittest.IsolatedAsyncioTestCase):
    async def test_handshake_sync_channels_users_and_stats(self) -> None:
        reader = asyncio.StreamReader()
        writer = _FakeWriter()

        # Feed simulated server responses into StreamReader
        ch0 = encode_varint_field(1, 0) + encode_string_field(3, "Root")
        ch1 = (
            encode_varint_field(1, 1)
            + encode_varint_field(2, 0)
            + encode_string_field(3, "Sauna")
        )
        user_bot = (
            encode_varint_field(1, 1)
            + encode_string_field(3, "P-iv-Botti")
            + encode_varint_field(5, 0)
        )
        user_pekka = (
            encode_varint_field(1, 2)
            + encode_string_field(3, "Pekka")
            + encode_varint_field(5, 1)
            + encode_bool_field(9, True)
        )
        user_pekka_move = (
            encode_varint_field(1, 2)
            + encode_varint_field(5, 0)
        )
        sync = encode_varint_field(1, 1)
        pekka_stats = (
            encode_varint_field(1, 2)
            + encode_varint_field(16, 3600)
            + encode_float_field(8, 18.0)
        )
        pekka_leave = encode_varint_field(1, 2)

        for frame in (
            pack_frame(MSG_VERSION, encode_version(release="Murmur 1.5")),
            pack_frame(MSG_CHANNEL_STATE, ch0),
            pack_frame(MSG_CHANNEL_STATE, ch1),
            pack_frame(MSG_USER_STATE, user_bot),
            pack_frame(MSG_USER_STATE, user_pekka),
            pack_frame(MSG_SERVER_SYNC, sync),
            pack_frame(MSG_USER_STATE, user_pekka_move),
            pack_frame(MSG_USER_STATS, pekka_stats),
            pack_frame(MSG_PING, encode_ping(12345)),
            pack_frame(MSG_USER_REMOVE, pekka_leave),
            pack_frame(MSG_CHANNEL_REMOVE, encode_varint_field(1, 1)),
        ):
            reader.feed_data(frame)
        reader.feed_eof()

        events: list[str] = []

        async def on_connected() -> None:
            events.append(f"connected:{client.myself_session}")

        async def on_user_created(u) -> None:
            events.append(f"created:{u.name}")

        async def on_user_updated(u) -> None:
            events.append(f"updated:{u.name}:{u.channel_id}")

        async def on_user_removed(session: int) -> None:
            events.append(f"removed:{session}")

        async def on_user_stats(stats) -> None:
            events.append(f"stats:{stats.session}:{stats.onlinesecs}")

        async def on_disconnected(reason: str | None) -> None:
            events.append(f"disconnected:{reason}")

        client = AsyncMumbleClient(
            host="mumble.local",
            port=64738,
            user="P-iv-Botti",
            password="pw",
            on_connected=on_connected,
            on_user_created=on_user_created,
            on_user_updated=on_user_updated,
            on_user_removed=on_user_removed,
            on_user_stats=on_user_stats,
            on_disconnected=on_disconnected,
        )

        with patch("asyncio.open_connection", return_value=(reader, writer)):
            reason = await client.run_once()

        self.assertEqual(reason, "Palvelin sulki yhteyden")
        self.assertFalse(client.is_connected)
        self.assertIn("connected:1", events)
        self.assertIn("created:Pekka", events)
        self.assertIn("updated:Pekka:0", events)
        self.assertIn("stats:2:3600", events)
        self.assertIn("removed:2", events)
        self.assertNotIn(2, client.users)
        self.assertNotIn(1, client.channels)

        # Verify client sent Version + Authenticate frames
        sent = writer.read_frames()
        self.assertGreaterEqual(len(sent), 2)
        self.assertEqual(sent[0][0], MSG_VERSION)
        self.assertEqual(sent[1][0], MSG_AUTHENTICATE)

    async def test_reject_closes_with_reason(self) -> None:
        reader = asyncio.StreamReader()
        writer = _FakeWriter()
        reader.feed_data(
            pack_frame(
                MSG_REJECT,
                encode_varint_field(1, 5) + encode_string_field(2, "Username already in use"),
            )
        )
        reader.feed_eof()

        client = AsyncMumbleClient(host="mumble.local", port=64738, user="Botti")
        with patch("asyncio.open_connection", return_value=(reader, writer)):
            reason = await client.run_once()

        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("Username already in use", reason)


if __name__ == "__main__":
    unittest.main()
