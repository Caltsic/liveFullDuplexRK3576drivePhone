"""Pure-stdlib RFC 6455 asyncio WebSocket client (and minimal local server framing).

Designed for RK3576 Debian 12 with zero third-party pip dependencies:
- Supports `ws://` and `wss://` with SNI TLS and custom auth headers (never logged).
- Sets `TCP_NODELAY` for low-latency 16kHz/24kHz full-duplex audio streaming.
- Handles 7/16/64-bit payload lengths, message fragmentation, and interleaved Ping/Pong/Close.
- Serializes writes with an `asyncio.Lock` and supports instant abort on barge-in/shutdown.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import heapq
import json
import os
import socket
import ssl
import struct
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from .exceptions import ProtocolError, TransportError

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OPCODE_CONT = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA

DEFAULT_MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB hard safety cap
MAX_HANDSHAKE_BYTES = 16384

# Write scheduling priorities (lower value = higher priority)
PRIORITY_CONTROL = 0  # PING / PONG / CLOSE
PRIORITY_HIGH = 1  # Real-time audio PCM, tool responses, setup, text turns
PRIORITY_LOW = 2  # Live video JPEG frames (never jump ahead of audio)
_OFFLOAD_MASK_THRESHOLD_BYTES = 16384


def compute_ws_accept(sec_websocket_key: str) -> str:
    """Compute RFC 6455 `Sec-WebSocket-Accept` digest."""
    digest = hashlib.sha1((sec_websocket_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def apply_ws_mask(payload: bytes, mask_key: bytes) -> bytes:
    """Fast pure-Python XOR masking using CPython arbitrary-precision integer XOR."""
    n = len(payload)
    if n == 0:
        return b""
    repeated = (mask_key * ((n + 3) // 4))[:n]
    return (int.from_bytes(payload, "big") ^ int.from_bytes(repeated, "big")).to_bytes(n, "big")


def encode_ws_frame(
    opcode: int,
    payload: bytes = b"",
    *,
    fin: bool = True,
    masked: bool = True,
) -> bytes:
    """Encode a single RFC 6455 WebSocket frame."""
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    n = len(payload)
    mask_bit = 0x80 if masked else 0x00

    header = bytearray()
    header.append(first)
    if n < 126:
        header.append(mask_bit | n)
    elif n < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", n))

    if masked:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        return bytes(header) + apply_ws_mask(payload, mask_key)
    return bytes(header) + payload


async def read_ws_frame(
    reader: asyncio.StreamReader,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    require_masked: bool = False,
) -> tuple[bool, int, bytes]:
    """Read and decode one RFC 6455 WebSocket frame from an asyncio `StreamReader`."""
    try:
        head = await reader.readexactly(2)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            raise EOFError("WebSocket stream closed cleanly") from exc
        raise TransportError("WebSocket stream truncated in frame header") from exc

    b0, b1 = head[0], head[1]
    fin = bool(b0 & 0x80)
    rsv = b0 & 0x70
    if rsv != 0:
        raise ProtocolError(f"Unsupported non-zero WebSocket RSV bits: {rsv:#x}")
    opcode = b0 & 0x0F
    is_masked = bool(b1 & 0x80)
    if require_masked and not is_masked:
        raise ProtocolError("Client WebSocket frame must be masked")
    length = b1 & 0x7F

    if length == 126:
        ext = await reader.readexactly(2)
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = await reader.readexactly(8)
        length = struct.unpack("!Q", ext)[0]

    if opcode >= 0x8 and (not fin or length > 125):
        raise ProtocolError(f"Invalid WebSocket control frame (opcode={opcode:#x}, fin={fin}, len={length})")
    if length > max_frame_bytes:
        raise ProtocolError(f"WebSocket frame exceeds max limit ({length} > {max_frame_bytes})")

    mask_key = await reader.readexactly(4) if is_masked else b""
    payload = await reader.readexactly(length) if length > 0 else b""
    if is_masked:
        payload = apply_ws_mask(payload, mask_key)
    return fin, opcode, payload


def _configure_socket(writer: asyncio.StreamWriter) -> None:
    """Apply low-latency TCP and best-effort QoS DSCP EF / SO_PRIORITY socket options."""
    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    if hasattr(socket, "TCP_QUICKACK"):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
        except OSError:
            pass
    # Best-effort DSCP EF (0xB8 = 46 << 2) for voice/realtime WMM prioritization
    try:
        family = sock.family
        if family == socket.AF_INET and hasattr(socket, "IP_TOS"):
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)
        elif family == socket.AF_INET6 and hasattr(socket, "IPV6_TCLASS"):
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_TCLASS, 0xB8)
    except OSError:
        pass
    if hasattr(socket, "SO_PRIORITY"):
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_PRIORITY, 6)
        except OSError:
            pass


_set_tcp_nodelay = _configure_socket


class _PriorityLock:
    """Cancellation-safe asyncio lock that wakes higher-priority (lower int) waiters first."""

    def __init__(self) -> None:
        self._locked = False
        self._seq = 0
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []

    async def acquire(self, priority: int = PRIORITY_HIGH) -> None:
        if not self._locked and not self._waiters:
            self._locked = True
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (priority, self._seq, fut))
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                # Ownership was handed to us right before cancellation arrived
                self.release()
            else:
                fut.cancel()
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._locked = False


class AsyncWebSocketClient:
    """Async RFC 6455 WebSocket client built purely on Python stdlib `asyncio`."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        connect_timeout_sec: float = 15.0,
        ping_interval_sec: float = 20.0,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    ) -> None:
        self.url = url
        self._headers = dict(headers or {})
        self._ssl_context = ssl_context
        self.connect_timeout_sec = connect_timeout_sec
        self.ping_interval_sec = ping_interval_sec
        self.max_frame_bytes = max_frame_bytes

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = _PriorityLock()
        self._ping_task: asyncio.Task[None] | None = None
        self._closing = False
        self._closed = False
        self.close_code: int | None = None
        self.close_reason: str = ""
        self.response_headers: dict[str, str] = {}

    @property
    def is_open(self) -> bool:
        return not self._closed and not self._closing and self._writer is not None and not self._writer.is_closing()

    async def connect(self) -> "AsyncWebSocketClient":
        parsed = urlsplit(self.url)
        scheme = parsed.scheme.lower()
        if scheme not in ("ws", "wss"):
            raise TransportError(f"Unsupported WebSocket scheme: {scheme!r}")
        host = parsed.hostname
        if not host:
            raise TransportError("WebSocket URL missing hostname")
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_arg: ssl.SSLContext | None = None
        server_hostname: str | None = None
        if scheme == "wss":
            ssl_arg = self._ssl_context or ssl.create_default_context()
            server_hostname = host

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    host,
                    port,
                    ssl=ssl_arg,
                    server_hostname=server_hostname,
                    limit=max(1024 * 1024, self.max_frame_bytes),
                ),
                timeout=self.connect_timeout_sec,
            )
        except Exception as exc:
            raise TransportError(
                f"Failed to connect WebSocket to {host}:{port} ({type(exc).__name__}): {exc}"
            ) from exc

        _set_tcp_nodelay(writer)
        self._reader = reader
        self._writer = writer
        self._closing = False
        self._closed = False

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = host if (scheme == "wss" and port == 443) or (scheme == "ws" and port == 80) else f"{host}:{port}"

        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_header}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "User-Agent: tspi-live/0.1",
        ]
        reserved = {"host", "upgrade", "connection", "sec-websocket-key", "sec-websocket-version"}
        for k, v in self._headers.items():
            if "\r" in k or "\n" in k or "\r" in v or "\n" in v:
                await self.abort()
                raise TransportError("Invalid CR/LF character in WebSocket header")
            if k.lower() in reserved:
                continue
            req_lines.append(f"{k}: {v}")
        req_lines.append("")
        req_lines.append("")

        try:
            writer.write("\r\n".join(req_lines).encode("utf-8"))
            await asyncio.wait_for(writer.drain(), timeout=self.connect_timeout_sec)
            raw_head = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"),
                timeout=self.connect_timeout_sec,
            )
        except Exception as exc:
            await self.abort()
            raise TransportError(
                f"WebSocket HTTP upgrade handshake failed for {host}:{port} ({type(exc).__name__})"
            ) from exc

        if len(raw_head) > MAX_HANDSHAKE_BYTES:
            await self.abort()
            raise ProtocolError("WebSocket upgrade response headers too large")

        header_text = raw_head.decode("iso-8859-1")
        lines = header_text.split("\r\n")
        status_line = lines[0] if lines else ""
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or parts[1] != "101":
            status_code = parts[1] if len(parts) >= 2 else "invalid"
            reason = parts[2] if len(parts) >= 3 else ""
            await self.abort()
            raise TransportError(
                f"WebSocket upgrade rejected with HTTP {status_code} {reason}".strip(),
                details={"http_status": status_code},
            )

        resp_headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()
        self.response_headers = resp_headers

        expected_accept = compute_ws_accept(ws_key)
        actual_accept = resp_headers.get("sec-websocket-accept", "")
        if actual_accept != expected_accept:
            await self.abort()
            raise ProtocolError("WebSocket Sec-WebSocket-Accept mismatch")

        if self.ping_interval_sec > 0:
            self._ping_task = asyncio.create_task(self._ping_loop(), name="tspi-ws-ping")
        return self

    async def _ping_loop(self) -> None:
        try:
            while self.is_open:
                await asyncio.sleep(self.ping_interval_sec)
                if not self.is_open:
                    break
                await self.ping(b"tspi")
        except asyncio.CancelledError:
            raise
        except Exception:
            # Connection closed or errored; recv loop will surface the closure.
            return

    async def _write_prepared_frame(
        self,
        frame: bytes,
        *,
        priority: int = PRIORITY_HIGH,
        is_close: bool = False,
    ) -> None:
        await self._write_lock.acquire(priority)
        try:
            if is_close:
                if self._closed or self._writer is None or self._writer.is_closing():
                    raise TransportError("WebSocket is not open")
            else:
                if not self.is_open or self._writer is None:
                    raise TransportError("WebSocket is not open")
            try:
                self._writer.write(frame)
                await self._writer.drain()
            except Exception as exc:
                raise TransportError(f"WebSocket write failed ({type(exc).__name__}): {exc}") from exc
            if is_close:
                # RFC 6455 §5.5.1: mark closed BEFORE releasing _write_lock so no queued
                # PRIORITY_HIGH/PRIORITY_LOW data frame can ever be sent after OPCODE_CLOSE!
                self._closed = True
        finally:
            self._write_lock.release()

    async def _send_frame(
        self,
        opcode: int,
        payload: bytes = b"",
        *,
        priority: int = PRIORITY_HIGH,
        offload_mask: bool = False,
    ) -> None:
        is_close = opcode == OPCODE_CLOSE
        if is_close:
            if self._closed or self._writer is None or self._writer.is_closing():
                raise TransportError("WebSocket is not open")
        else:
            if not self.is_open or self._writer is None:
                raise TransportError("WebSocket is not open")
        if offload_mask or len(payload) >= _OFFLOAD_MASK_THRESHOLD_BYTES:
            frame = await asyncio.to_thread(encode_ws_frame, opcode, payload, fin=True, masked=True)
        else:
            frame = encode_ws_frame(opcode, payload, fin=True, masked=True)
        await self._write_prepared_frame(frame, priority=priority, is_close=is_close)

    async def send_text_bytes(
        self,
        payload: bytes,
        *,
        priority: int = PRIORITY_HIGH,
        offload_mask: bool = False,
    ) -> None:
        """Send an already UTF-8/ASCII-encoded text payload without extra decode/encode copies."""
        await self._send_frame(OPCODE_TEXT, payload, priority=priority, offload_mask=offload_mask)

    async def send_text_from_builder(
        self,
        builder: Callable[[], bytes],
        *,
        priority: int = PRIORITY_LOW,
        offload: bool = True,
    ) -> None:
        """Build payload and mask the RFC 6455 frame off-loop before acquiring the priority write lock."""
        if not self.is_open or self._writer is None:
            raise TransportError("WebSocket is not open")
        if offload:
            frame = await asyncio.to_thread(lambda: encode_ws_frame(OPCODE_TEXT, builder(), fin=True, masked=True))
        else:
            frame = encode_ws_frame(OPCODE_TEXT, builder(), fin=True, masked=True)
        await self._write_prepared_frame(frame, priority=priority)

    async def send_text(self, text: str, *, priority: int = PRIORITY_HIGH) -> None:
        await self._send_frame(OPCODE_TEXT, text.encode("utf-8"), priority=priority)

    async def send_json(self, obj: Any, *, priority: int = PRIORITY_HIGH) -> None:
        await self.send_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), priority=priority)

    async def send_bytes(self, data: bytes, *, priority: int = PRIORITY_HIGH) -> None:
        await self._send_frame(OPCODE_BINARY, data, priority=priority)

    async def ping(self, payload: bytes = b"") -> None:
        await self._send_frame(OPCODE_PING, payload[:125], priority=PRIORITY_CONTROL)

    async def _send_pong(self, payload: bytes) -> None:
        try:
            await self._send_frame(OPCODE_PONG, payload[:125], priority=PRIORITY_CONTROL)
        except Exception:
            pass

    async def recv(self) -> str | bytes | None:
        """Receive next complete message (`str` for text, `bytes` for binary, `None` on close)."""
        if self._reader is None or self._closed:
            return None

        frag_opcode: int | None = None
        frag_chunks: list[bytes] = []
        frag_total = 0

        while True:
            try:
                fin, opcode, payload = await read_ws_frame(
                    self._reader,
                    max_frame_bytes=self.max_frame_bytes,
                )
            except EOFError:
                self._closed = True
                return None
            except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
                if self._closed:
                    return None
                self._closed = True
                raise TransportError(f"WebSocket read failed ({type(exc).__name__}): {exc}") from exc

            if opcode == OPCODE_PING:
                await self._send_pong(payload)
                continue
            if opcode == OPCODE_PONG:
                continue
            if opcode == OPCODE_CLOSE:
                if len(payload) >= 2:
                    self.close_code = struct.unpack("!H", payload[:2])[0]
                    self.close_reason = payload[2:].decode("utf-8", errors="replace")
                else:
                    self.close_code = 1005
                    self.close_reason = ""
                if not self._closed and not self._closing:
                    self._closing = True
                    try:
                        await self._send_frame(OPCODE_CLOSE, payload[:2], priority=PRIORITY_CONTROL)
                    except Exception:
                        pass
                await self.abort()
                return None

            if opcode in (OPCODE_TEXT, OPCODE_BINARY):
                if frag_opcode is not None:
                    raise ProtocolError("Received new data frame before previous fragmented message ended")
                if fin:
                    return payload.decode("utf-8") if opcode == OPCODE_TEXT else payload
                frag_opcode = opcode
                frag_chunks = [payload]
                frag_total = len(payload)
                continue

            if opcode == OPCODE_CONT:
                if frag_opcode is None:
                    raise ProtocolError("Unexpected WebSocket continuation frame")
                frag_total += len(payload)
                if frag_total > self.max_frame_bytes:
                    raise ProtocolError("Fragmented WebSocket message exceeded max_frame_bytes")
                frag_chunks.append(payload)
                if fin:
                    full = b"".join(frag_chunks)
                    op = frag_opcode
                    frag_opcode = None
                    frag_chunks = []
                    frag_total = 0
                    return full.decode("utf-8") if op == OPCODE_TEXT else full
                continue

            raise ProtocolError(f"Unsupported WebSocket opcode: {opcode:#x}")

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Perform graceful RFC 6455 close handshake and release resources."""
        if self._closed:
            return
        if self._closing:
            await self.abort()
            return
        can_send_close = self.is_open
        # Reject all new/queued non-CLOSE frames immediately before scheduling OPCODE_CLOSE
        self._closing = True
        payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
        try:
            if can_send_close:
                await asyncio.wait_for(
                    self._send_frame(OPCODE_CLOSE, payload, priority=PRIORITY_CONTROL),
                    timeout=2.0,
                )
        except Exception:
            pass
        await self.abort()

    async def abort(self) -> None:
        """Immediately cancel background ping task and close underlying socket."""
        self._closing = True
        self._closed = True
        if self._ping_task is not None:
            task = self._ping_task
            self._ping_task = None
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        if self._writer is not None:
            writer = self._writer
            self._writer = None
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except Exception:
                pass
        self._reader = None
