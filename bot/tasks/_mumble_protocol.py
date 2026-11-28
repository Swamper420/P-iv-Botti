from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import platform
import ssl
import struct
import time

LOGGER = logging.getLogger(__name__)

# Mumble TCP control protocol constants (Mumble.proto)
MSG_VERSION = 0
MSG_UDP_TUNNEL = 1
MSG_AUTHENTICATE = 2
MSG_PING = 3
MSG_REJECT = 4
MSG_SERVER_SYNC = 5
MSG_CHANNEL_REMOVE = 6
MSG_CHANNEL_STATE = 7
MSG_USER_REMOVE = 8
MSG_USER_STATE = 9
MSG_BAN_LIST = 10
MSG_TEXT_MESSAGE = 11
MSG_PERMISSION_DENIED = 12
MSG_ACL = 13
MSG_QUERY_USERS = 14
MSG_CRYPT_SETUP = 15
MSG_CONTEXT_ACTION_ADD = 16
MSG_CONTEXT_ACTION = 17
MSG_USER_LIST = 18
MSG_VOICE_TARGET = 19
MSG_PERMISSION_QUERY = 20
MSG_CODEC_VERSION = 21
MSG_USER_STATS = 22

HEADER_FORMAT = "!HI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAX_FRAME_LENGTH = 8 * 1024 * 1024  # 8 MiB (Mumble protocol upper bound)

# Wire types (Protobuf binary encoding)
WIRE_VARINT = 0
WIRE_64BIT = 1
WIRE_LENGTH_DELIMITED = 2
WIRE_32BIT = 5

# Advertised protocol version: 1.4.0 (compatible with Mumble 1.2–1.5+)
PROTOCOL_VERSION_V1 = (1 << 16) | (4 << 8) | 0
PROTOCOL_VERSION_V2 = (1 << 48) | (4 << 32) | (0 << 16)

REJECT_TYPES: dict[int, str] = {
    0: "None",
    1: "WrongVersion",
    2: "InvalidUsername",
    3: "WrongUserPW",
    4: "WrongServerPW",
    5: "UsernameInUse",
    6: "ServerFull",
    7: "NoCertificate",
    8: "AuthenticatorFail",
    9: "NoNewConnections",
}


class ProtocolError(Exception):
    """Raised when a Mumble TCP frame or protobuf payload is malformed."""


# ---------------------------------------------------------------------------
# Minimal, spec-compliant Protobuf wire-format encoder & decoder (stdlib only)
# ---------------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    """Encode a non-negative (or 64-bit two's complement) integer as protobuf varint."""
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def decode_varint(buf: bytes, offset: int) -> tuple[int, int]:
    """Decode a protobuf varint from buf[offset:], returning (value, new_offset)."""
    result = 0
    shift = 0
    length = len(buf)
    while offset < length:
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7
        if shift >= 70:
            raise ProtocolError("Varint exceeds 64-bit protobuf limit")
    raise ProtocolError("Truncated varint in protobuf payload")


def encode_tag(field_number: int, wire_type: int) -> bytes:
    return encode_varint((field_number << 3) | wire_type)


def encode_varint_field(field_number: int, value: int) -> bytes:
    return encode_tag(field_number, WIRE_VARINT) + encode_varint(value)


def encode_bool_field(field_number: int, value: bool) -> bytes:
    return encode_tag(field_number, WIRE_VARINT) + (b"\x01" if value else b"\x00")


def encode_bytes_field(field_number: int, value: bytes) -> bytes:
    return (
        encode_tag(field_number, WIRE_LENGTH_DELIMITED)
        + encode_varint(len(value))
        + value
    )


def encode_string_field(field_number: int, value: str) -> bytes:
    return encode_bytes_field(field_number, value.encode("utf-8"))


def encode_float_field(field_number: int, value: float) -> bytes:
    return encode_tag(field_number, WIRE_32BIT) + struct.pack("<f", value)


def iter_protobuf_fields(buf: bytes):
    """
    Yield (field_number, wire_type, raw_value) tuples from a protobuf message buffer.
    - WIRE_VARINT -> int
    - WIRE_64BIT -> 8-byte bytes
    - WIRE_LENGTH_DELIMITED -> bytes slice
    - WIRE_32BIT -> 4-byte bytes
    """
    offset = 0
    length = len(buf)
    while offset < length:
        tag, offset = decode_varint(buf, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07
        if field_number == 0:
            raise ProtocolError("Invalid protobuf field number 0")

        if wire_type == WIRE_VARINT:
            val, offset = decode_varint(buf, offset)
            yield field_number, wire_type, val
        elif wire_type == WIRE_64BIT:
            end = offset + 8
            if end > length:
                raise ProtocolError("Truncated 64-bit protobuf field")
            yield field_number, wire_type, buf[offset:end]
            offset = end
        elif wire_type == WIRE_LENGTH_DELIMITED:
            size, offset = decode_varint(buf, offset)
            end = offset + size
            if end > length:
                raise ProtocolError("Truncated length-delimited protobuf field")
            yield field_number, wire_type, buf[offset:end]
            offset = end
        elif wire_type == WIRE_32BIT:
            end = offset + 4
            if end > length:
                raise ProtocolError("Truncated 32-bit protobuf field")
            yield field_number, wire_type, buf[offset:end]
            offset = end
        else:
            raise ProtocolError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_utf8(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _decode_float32(raw: bytes) -> float:
    return float(struct.unpack("<f", raw)[0])


# ---------------------------------------------------------------------------
# Mumble TCP frame & message codecs
# ---------------------------------------------------------------------------


def pack_frame(msg_type: int, payload: bytes) -> bytes:
    return struct.pack(HEADER_FORMAT, msg_type, len(payload)) + payload


def encode_version(
    release: str = "P-iv-Botti",
    os_name: str | None = None,
    os_version: str | None = None,
    version_v1: int = PROTOCOL_VERSION_V1,
    version_v2: int = PROTOCOL_VERSION_V2,
) -> bytes:
    os_str = os_name if os_name is not None else platform.system()
    os_ver_str = os_version if os_version is not None else platform.release()
    parts = [
        encode_varint_field(1, version_v1),
        encode_string_field(2, release),
        encode_string_field(3, os_str),
        encode_string_field(4, os_ver_str),
        encode_varint_field(5, version_v2),
    ]
    return b"".join(parts)


def encode_authenticate(
    username: str,
    password: str = "",
    tokens: tuple[str, ...] = (),
    opus: bool = True,
) -> bytes:
    parts = [encode_string_field(1, username)]
    if password:
        parts.append(encode_string_field(2, password))
    for token in tokens:
        parts.append(encode_string_field(3, token))
    parts.append(encode_bool_field(5, opus))
    return b"".join(parts)


def encode_ping(timestamp_ms: int) -> bytes:
    return encode_varint_field(1, timestamp_ms)


def encode_user_state_update(
    session: int,
    *,
    channel_id: int | None = None,
    self_mute: bool | None = None,
    self_deaf: bool | None = None,
) -> bytes:
    parts = [encode_varint_field(1, session)]
    if channel_id is not None:
        parts.append(encode_varint_field(5, channel_id))
    if self_mute is not None:
        parts.append(encode_bool_field(9, self_mute))
    if self_deaf is not None:
        parts.append(encode_bool_field(10, self_deaf))
    return b"".join(parts)


def encode_user_stats_request(session: int, *, stats_only: bool = True) -> bytes:
    parts = [encode_varint_field(1, session)]
    if stats_only:
        parts.append(encode_bool_field(2, True))
    return b"".join(parts)


@dataclass(frozen=True)
class DecodedVersion:
    version_v1: int | None = None
    release: str = ""
    os: str = ""
    os_version: str = ""


@dataclass(frozen=True)
class DecodedReject:
    reject_type: int = 0
    reason: str = ""

    @property
    def type_name(self) -> str:
        return REJECT_TYPES.get(self.reject_type, f"Unknown({self.reject_type})")


@dataclass(frozen=True)
class DecodedServerSync:
    session: int | None = None
    max_bandwidth: int | None = None
    welcome_text: str = ""


@dataclass(frozen=True)
class DecodedChannelState:
    channel_id: int | None = None
    parent: int | None = None
    name: str | None = None


@dataclass(frozen=True)
class DecodedUserState:
    session: int | None = None
    name: str | None = None
    channel_id: int | None = None
    mute: bool | None = None
    deaf: bool | None = None
    suppress: bool | None = None
    self_mute: bool | None = None
    self_deaf: bool | None = None
    priority_speaker: bool | None = None
    recording: bool | None = None


@dataclass(frozen=True)
class DecodedPacketStats:
    good: int = 0
    late: int = 0
    lost: int = 0
    resync: int = 0


@dataclass(frozen=True)
class DecodedUserStats:
    session: int | None = None
    stats_only: bool = False
    from_client: DecodedPacketStats | None = None
    udp_ping_avg: float | None = None
    tcp_ping_avg: float | None = None
    version: DecodedVersion | None = None
    bandwidth: int | None = None
    onlinesecs: int | None = None
    idlesecs: int | None = None


def decode_version(payload: bytes) -> DecodedVersion:
    version_v1: int | None = None
    release = ""
    os_name = ""
    os_version = ""
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            version_v1 = val
        elif field_num == 2 and wire_type == WIRE_LENGTH_DELIMITED:
            release = _decode_utf8(val)
        elif field_num == 3 and wire_type == WIRE_LENGTH_DELIMITED:
            os_name = _decode_utf8(val)
        elif field_num == 4 and wire_type == WIRE_LENGTH_DELIMITED:
            os_version = _decode_utf8(val)
    return DecodedVersion(
        version_v1=version_v1,
        release=release,
        os=os_name,
        os_version=os_version,
    )


def decode_reject(payload: bytes) -> DecodedReject:
    reject_type = 0
    reason = ""
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            reject_type = val
        elif field_num == 2 and wire_type == WIRE_LENGTH_DELIMITED:
            reason = _decode_utf8(val)
    return DecodedReject(reject_type=reject_type, reason=reason)


def decode_server_sync(payload: bytes) -> DecodedServerSync:
    session: int | None = None
    max_bandwidth: int | None = None
    welcome_text = ""
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            session = val
        elif field_num == 2 and wire_type == WIRE_VARINT:
            max_bandwidth = val
        elif field_num == 3 and wire_type == WIRE_LENGTH_DELIMITED:
            welcome_text = _decode_utf8(val)
    return DecodedServerSync(
        session=session,
        max_bandwidth=max_bandwidth,
        welcome_text=welcome_text,
    )


def decode_channel_remove(payload: bytes) -> int | None:
    channel_id: int | None = None
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            channel_id = val
    return channel_id


def decode_channel_state(payload: bytes) -> DecodedChannelState:
    channel_id: int | None = None
    parent: int | None = None
    name: str | None = None
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            channel_id = val
        elif field_num == 2 and wire_type == WIRE_VARINT:
            parent = val
        elif field_num == 3 and wire_type == WIRE_LENGTH_DELIMITED:
            name = _decode_utf8(val)
    return DecodedChannelState(channel_id=channel_id, parent=parent, name=name)


def decode_user_remove(payload: bytes) -> int | None:
    session: int | None = None
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            session = val
    return session


def decode_user_state(payload: bytes) -> DecodedUserState:
    session: int | None = None
    name: str | None = None
    channel_id: int | None = None
    mute: bool | None = None
    deaf: bool | None = None
    suppress: bool | None = None
    self_mute: bool | None = None
    self_deaf: bool | None = None
    priority_speaker: bool | None = None
    recording: bool | None = None

    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            session = val
        elif field_num == 3 and wire_type == WIRE_LENGTH_DELIMITED:
            name = _decode_utf8(val)
        elif field_num == 5 and wire_type == WIRE_VARINT:
            channel_id = val
        elif field_num == 6 and wire_type == WIRE_VARINT:
            mute = bool(val)
        elif field_num == 7 and wire_type == WIRE_VARINT:
            deaf = bool(val)
        elif field_num == 8 and wire_type == WIRE_VARINT:
            suppress = bool(val)
        elif field_num == 9 and wire_type == WIRE_VARINT:
            self_mute = bool(val)
        elif field_num == 10 and wire_type == WIRE_VARINT:
            self_deaf = bool(val)
        elif field_num == 18 and wire_type == WIRE_VARINT:
            priority_speaker = bool(val)
        elif field_num == 19 and wire_type == WIRE_VARINT:
            recording = bool(val)

    return DecodedUserState(
        session=session,
        name=name,
        channel_id=channel_id,
        mute=mute,
        deaf=deaf,
        suppress=suppress,
        self_mute=self_mute,
        self_deaf=self_deaf,
        priority_speaker=priority_speaker,
        recording=recording,
    )


def _decode_packet_stats(payload: bytes) -> DecodedPacketStats:
    good = late = lost = resync = 0
    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if wire_type != WIRE_VARINT:
            continue
        if field_num == 1:
            good = val
        elif field_num == 2:
            late = val
        elif field_num == 3:
            lost = val
        elif field_num == 4:
            resync = val
    return DecodedPacketStats(good=good, late=late, lost=lost, resync=resync)


def decode_user_stats(payload: bytes) -> DecodedUserStats:
    session: int | None = None
    stats_only = False
    from_client: DecodedPacketStats | None = None
    udp_ping_avg: float | None = None
    tcp_ping_avg: float | None = None
    version: DecodedVersion | None = None
    bandwidth: int | None = None
    onlinesecs: int | None = None
    idlesecs: int | None = None

    for field_num, wire_type, val in iter_protobuf_fields(payload):
        if field_num == 1 and wire_type == WIRE_VARINT:
            session = val
        elif field_num == 2 and wire_type == WIRE_VARINT:
            stats_only = bool(val)
        elif field_num == 4 and wire_type == WIRE_LENGTH_DELIMITED:
            from_client = _decode_packet_stats(val)
        elif field_num == 8 and wire_type == WIRE_32BIT:
            udp_ping_avg = _decode_float32(val)
        elif field_num == 10 and wire_type == WIRE_32BIT:
            tcp_ping_avg = _decode_float32(val)
        elif field_num == 12 and wire_type == WIRE_LENGTH_DELIMITED:
            version = decode_version(val)
        elif field_num == 15 and wire_type == WIRE_VARINT:
            bandwidth = val
        elif field_num == 16 and wire_type == WIRE_VARINT:
            onlinesecs = val
        elif field_num == 17 and wire_type == WIRE_VARINT:
            idlesecs = val

    return DecodedUserStats(
        session=session,
        stats_only=stats_only,
        from_client=from_client,
        udp_ping_avg=udp_ping_avg,
        tcp_ping_avg=tcp_ping_avg,
        version=version,
        bandwidth=bandwidth,
        onlinesecs=onlinesecs,
        idlesecs=idlesecs,
    )


# ---------------------------------------------------------------------------
# Pure-asyncio TLS Mumble control-channel client
# ---------------------------------------------------------------------------


@dataclass
class ChannelRecord:
    channel_id: int
    name: str
    parent: int | None = None


@dataclass
class UserRecord:
    session: int
    name: str
    channel_id: int = 0
    mute: bool = False
    deaf: bool = False
    suppress: bool = False
    self_mute: bool = False
    self_deaf: bool = False
    priority_speaker: bool = False
    recording: bool = False


class AsyncMumbleClient:
    """
    Lightweight, zero-dependency asyncio Mumble TCP control protocol client.

    Speaks Mumble's TLS-framed protobuf control protocol directly using Python's
    standard library — no pymumble, no protobuf package, no opuslib, no threads.
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str = "",
        certfile: str = "",
        keyfile: str = "",
        *,
        connect_timeout: float = 10.0,
        ping_interval: float = 15.0,
        read_timeout: float = 45.0,
        on_connected: Callable[[], Awaitable[None]] | None = None,
        on_disconnected: Callable[[str | None], Awaitable[None]] | None = None,
        on_user_created: Callable[[UserRecord], Awaitable[None]] | None = None,
        on_user_updated: Callable[[UserRecord], Awaitable[None]] | None = None,
        on_user_removed: Callable[[int], Awaitable[None]] | None = None,
        on_user_stats: Callable[[DecodedUserStats], Awaitable[None]] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.certfile = certfile
        self.keyfile = keyfile
        self.connect_timeout = connect_timeout
        self.ping_interval = ping_interval
        self.read_timeout = read_timeout

        self._on_connected = on_connected
        self._on_disconnected = on_disconnected
        self._on_user_created = on_user_created
        self._on_user_updated = on_user_updated
        self._on_user_removed = on_user_removed
        self._on_user_stats = on_user_stats

        self.channels: dict[int, ChannelRecord] = {}
        self.users: dict[int, UserRecord] = {}
        self.myself_session: int | None = None
        self.is_connected: bool = False
        self.last_error: str | None = None

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._ping_task: asyncio.Task[None] | None = None

    def _build_ssl_context(self) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # Mumble servers commonly use self-signed certificates
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        if self.certfile:
            context.load_cert_chain(
                certfile=self.certfile,
                keyfile=self.keyfile or None,
            )
        return context

    async def send_frame(self, msg_type: int, payload: bytes) -> None:
        writer = self._writer
        if writer is None or writer.is_closing():
            return
        frame = pack_frame(msg_type, payload)
        async with self._write_lock:
            writer.write(frame)
            await writer.drain()

    async def request_user_stats(
        self, session: int, *, stats_only: bool = True
    ) -> None:
        await self.send_frame(
            MSG_USER_STATS,
            encode_user_stats_request(session, stats_only=stats_only),
        )

    async def update_self_state(
        self,
        *,
        channel_id: int | None = None,
        self_mute: bool | None = None,
        self_deaf: bool | None = None,
    ) -> None:
        if self.myself_session is None:
            return
        payload = encode_user_state_update(
            self.myself_session,
            channel_id=channel_id,
            self_mute=self_mute,
            self_deaf=self_deaf,
        )
        await self.send_frame(MSG_USER_STATE, payload)

    def find_channel_by_name(self, name: str) -> ChannelRecord | None:
        target = name.strip()
        if not target:
            return None
        for ch in self.channels.values():
            if ch.name == target:
                return ch
        target_cf = target.casefold()
        for ch in self.channels.values():
            if ch.name.casefold() == target_cf:
                return ch
        return None

    async def run_once(self) -> str | None:
        """
        Open a single TLS connection to the Mumble server, authenticate, and process
        control frames until disconnected or cancelled. Returns an error string if
        disconnection was caused by an error, or None on clean EOF/close.
        """
        self.channels.clear()
        self.users.clear()
        self.myself_session = None
        self.is_connected = False
        self.last_error = None

        error_reason: str | None = None
        try:
            ssl_ctx = self._build_ssl_context()
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    self.host,
                    self.port,
                    ssl=ssl_ctx,
                    server_hostname=self.host or None,
                ),
                timeout=self.connect_timeout,
            )
            self._reader = reader
            self._writer = writer

            # Send Mumble handshake: Version + Authenticate
            await self.send_frame(MSG_VERSION, encode_version(release="P-iv-Botti"))
            await self.send_frame(
                MSG_AUTHENTICATE,
                encode_authenticate(
                    username=self.user,
                    password=self.password,
                    opus=True,
                ),
            )

            self._ping_task = asyncio.create_task(self._ping_loop())
            error_reason = await self._read_loop(reader)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            error_reason = f"Yhteyden aikakatkaisu ({self.host}:{self.port})"
            LOGGER.warning("Mumble connection timeout to %s:%s", self.host, self.port)
        except OSError as err:
            error_reason = str(err)
            LOGGER.warning(
                "Mumble connection error (%s:%s): %s", self.host, self.port, err
            )
        except Exception as err:
            error_reason = str(err)
            LOGGER.error(
                "Unexpected Mumble client error (%s:%s): %s", self.host, self.port, err
            )
        finally:
            self.is_connected = False
            self.last_error = error_reason
            await self._cleanup_connection()
            if self._on_disconnected is not None:
                try:
                    await self._on_disconnected(error_reason)
                except Exception as cb_err:
                    LOGGER.debug("Error in Mumble on_disconnected callback: %s", cb_err)

        return error_reason

    async def close(self) -> None:
        self.is_connected = False
        await self._cleanup_connection()

    async def _cleanup_connection(self) -> None:
        if self._ping_task is not None and not self._ping_task.done():
            self._ping_task.cancel()
            try:
                await self._ping_task
            except asyncio.CancelledError:
                pass
        self._ping_task = None

        writer = self._writer
        self._writer = None
        self._reader = None
        if writer is not None:
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=2.0)
            except Exception:
                pass

    async def _ping_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.ping_interval)
                timestamp_ms = int(time.time() * 1000)
                await self.send_frame(MSG_PING, encode_ping(timestamp_ms))
        except asyncio.CancelledError:
            raise
        except Exception as err:
            LOGGER.debug("Mumble ping loop ended: %s", err)

    async def _read_loop(self, reader: asyncio.StreamReader) -> str | None:
        while True:
            try:
                header = await asyncio.wait_for(
                    reader.readexactly(HEADER_SIZE),
                    timeout=self.read_timeout,
                )
            except asyncio.IncompleteReadError:
                return "Palvelin sulki yhteyden"
            except asyncio.TimeoutError:
                return "Yhteyden aikakatkaisu (ei ping-vastausta)"

            msg_type, msg_len = struct.unpack(HEADER_FORMAT, header)
            if msg_len > MAX_FRAME_LENGTH:
                return f"Virheellinen Mumble-kehyskoko: {msg_len}"

            if msg_len > 0:
                try:
                    payload = await asyncio.wait_for(
                        reader.readexactly(msg_len),
                        timeout=self.read_timeout,
                    )
                except asyncio.IncompleteReadError:
                    return "Palvelin sulki yhteyden kesken sanoman"
                except asyncio.TimeoutError:
                    return "Yhteyden aikakatkaisu sanomaa luettaessa"
            else:
                payload = b""

            reject_err = await self._dispatch_message(msg_type, payload)
            if reject_err is not None:
                return reject_err

    async def _dispatch_message(self, msg_type: int, payload: bytes) -> str | None:
        try:
            if msg_type == MSG_REJECT:
                reject = decode_reject(payload)
                detail = reject.reason or reject.type_name
                LOGGER.error("Mumble server rejected connection: %s", detail)
                return f"Palvelin hylkäsi yhteyden: {detail}"

            if msg_type == MSG_SERVER_SYNC:
                sync = decode_server_sync(payload)
                if sync.session is not None:
                    self.myself_session = sync.session
                self.is_connected = True
                self.last_error = None
                if self._on_connected is not None:
                    await self._on_connected()
                return None

            if msg_type == MSG_CHANNEL_STATE:
                ch = decode_channel_state(payload)
                if ch.channel_id is not None:
                    existing = self.channels.get(ch.channel_id)
                    if existing is None:
                        self.channels[ch.channel_id] = ChannelRecord(
                            channel_id=ch.channel_id,
                            name=ch.name if ch.name is not None else f"Channel {ch.channel_id}",
                            parent=ch.parent,
                        )
                    else:
                        if ch.name is not None:
                            existing.name = ch.name
                        if ch.parent is not None:
                            existing.parent = ch.parent
                return None

            if msg_type == MSG_CHANNEL_REMOVE:
                ch_id = decode_channel_remove(payload)
                if ch_id is not None:
                    self.channels.pop(ch_id, None)
                return None

            if msg_type == MSG_USER_STATE:
                state = decode_user_state(payload)
                if state.session is None:
                    return None
                existing = self.users.get(state.session)
                if existing is None:
                    record = UserRecord(
                        session=state.session,
                        name=state.name if state.name is not None else f"User {state.session}",
                        channel_id=state.channel_id if state.channel_id is not None else 0,
                        mute=bool(state.mute),
                        deaf=bool(state.deaf),
                        suppress=bool(state.suppress),
                        self_mute=bool(state.self_mute),
                        self_deaf=bool(state.self_deaf),
                        priority_speaker=bool(state.priority_speaker),
                        recording=bool(state.recording),
                    )
                    self.users[state.session] = record
                    if self._on_user_created is not None:
                        await self._on_user_created(record)
                else:
                    if state.name is not None:
                        existing.name = state.name
                    if state.channel_id is not None:
                        existing.channel_id = state.channel_id
                    if state.mute is not None:
                        existing.mute = state.mute
                    if state.deaf is not None:
                        existing.deaf = state.deaf
                    if state.suppress is not None:
                        existing.suppress = state.suppress
                    if state.self_mute is not None:
                        existing.self_mute = state.self_mute
                    if state.self_deaf is not None:
                        existing.self_deaf = state.self_deaf
                    if state.priority_speaker is not None:
                        existing.priority_speaker = state.priority_speaker
                    if state.recording is not None:
                        existing.recording = state.recording
                    if self._on_user_updated is not None:
                        await self._on_user_updated(existing)
                return None

            if msg_type == MSG_USER_REMOVE:
                session = decode_user_remove(payload)
                if session is not None:
                    self.users.pop(session, None)
                    if self._on_user_removed is not None:
                        await self._on_user_removed(session)
                return None

            if msg_type == MSG_USER_STATS:
                stats = decode_user_stats(payload)
                if self._on_user_stats is not None:
                    await self._on_user_stats(stats)
                return None

            # Ping, Version, CryptSetup, CodecVersion, UDPTunnel, etc. are safely ignored.
            return None
        except ProtocolError as err:
            LOGGER.warning("Malformed Mumble message (type=%s): %s", msg_type, err)
            return None
