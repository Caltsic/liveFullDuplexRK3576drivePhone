"""Unit tests for pure-stdlib RFC 6455 `AsyncWebSocketClient`."""

from __future__ import annotations

import asyncio
import struct

import pytest

from tspi_live.exceptions import ProtocolError, TransportError
from tspi_live.ws_client import (
    OPCODE_BINARY,
    OPCODE_CLOSE,
    OPCODE_CONT,
    OPCODE_PING,
    OPCODE_PONG,
    OPCODE_TEXT,
    PRIORITY_CONTROL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    AsyncWebSocketClient,
    _PriorityLock,
    compute_ws_accept,
    encode_ws_frame,
    read_ws_frame,
)


async def _start_ws_test_server(handler):
    server = await asyncio.start_server(handler, host="127.0.0.1", port=0)
    port = int(server.sockets[0].getsockname()[1])
    return server, port


async def _server_handshake(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, bad_accept: bool = False):
    raw = await reader.readuntil(b"\r\n\r\n")
    lines = raw.decode("iso-8859-1").split("\r\n")
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    accept = "INVALID_ACCEPT" if bad_accept else compute_ws_accept(headers["sec-websocket-key"])
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    writer.write(resp.encode("ascii"))
    await writer.drain()
    return headers


def test_ws_handshake_headers_large_payload_fragmentation_and_ping_pong() -> None:
    async def _run() -> None:
        seen_headers: dict[str, str] = {}
        seen_pong: list[bytes] = []

        async def _handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                hdrs = await _server_handshake(reader, writer)
                seen_headers.update(hdrs)

                # Read masked JSON text from client
                fin, op, payload = await read_ws_frame(reader, require_masked=True)
                assert fin is True and op == OPCODE_TEXT
                assert b"hello-rk3576" in payload

                # Send fragmented message with an interleaved server PING!
                writer.write(encode_ws_frame(OPCODE_TEXT, b'{"part":', fin=False, masked=False))
                writer.write(encode_ws_frame(OPCODE_PING, b"hb", fin=True, masked=False))
                writer.write(encode_ws_frame(OPCODE_CONT, b'"ok"}', fin=True, masked=False))
                await writer.drain()

                # Client should auto-reply with masked PONG echoing b"hb"
                p_fin, p_op, p_payload = await read_ws_frame(reader, require_masked=True)
                assert p_fin is True and p_op == OPCODE_PONG
                seen_pong.append(p_payload)

                # Send a >70 KiB binary frame (tests 64-bit / 16-bit extended lengths)
                big = b"A" * 70000
                writer.write(encode_ws_frame(OPCODE_BINARY, big, fin=True, masked=False))
                await writer.drain()

                # Wait for client close
                c_fin, c_op, _ = await read_ws_frame(reader, require_masked=True)
                assert c_fin is True and c_op == OPCODE_CLOSE
                writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server, port = await _start_ws_test_server(_handler)
        ws = AsyncWebSocketClient(
            f"ws://127.0.0.1:{port}/ws/test",
            headers={"X-TSPI-Token": "tok-123"},
            ping_interval_sec=0.0,
        )
        try:
            await ws.connect()
            assert seen_headers.get("x-tspi-token") == "tok-123"
            await ws.send_json({"msg": "hello-rk3576"})

            frag_msg = await ws.recv()
            assert frag_msg == '{"part":"ok"}'

            # Server sends `big` only after receiving client's auto-PONG, guaranteeing deterministic ordering
            big_msg = await ws.recv()
            assert isinstance(big_msg, bytes) and len(big_msg) == 70000
            assert seen_pong == [b"hb"]

            await ws.close(1000, "done")
            assert not ws.is_open
        finally:
            await ws.abort()
            server.close()
            await server.wait_closed()

    asyncio.run(_run())


def test_ws_rejects_bad_accept_and_non_101_status() -> None:
    async def _run() -> None:
        async def _bad_accept_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await _server_handshake(reader, writer, bad_accept=True)
            finally:
                writer.close()
                await writer.wait_closed()

        srv1, p1 = await _start_ws_test_server(_bad_accept_handler)
        try:
            ws = AsyncWebSocketClient(f"ws://127.0.0.1:{p1}/", ping_interval_sec=0.0)
            with pytest.raises(ProtocolError):
                await ws.connect()
        finally:
            srv1.close()
            await srv1.wait_closed()

        async def _403_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv2, p2 = await _start_ws_test_server(_403_handler)
        try:
            ws2 = AsyncWebSocketClient(f"ws://127.0.0.1:{p2}/", headers={"X-TSPI-Token": "SECRET_TOK"}, ping_interval_sec=0.0)
            with pytest.raises(TransportError) as ei:
                await ws2.connect()
            assert "403" in str(ei.value)
            assert "SECRET_TOK" not in str(ei.value)
        finally:
            srv2.close()
            await srv2.wait_closed()

    asyncio.run(_run())


def test_ws_priority_lock_ordering_cancellation_and_offload_builder() -> None:
    """PR #4 Tier 1: high-priority audio/control frames overtake queued low-priority video frames, and cancellation never deadlocks."""

    async def _run() -> None:
        # 1) Direct _PriorityLock ordering & cancellation handoff safety
        lock = _PriorityLock()
        order: list[str] = []
        await lock.acquire(PRIORITY_HIGH)

        async def _waiter(label: str, prio: int) -> None:
            await lock.acquire(prio)
            try:
                order.append(label)
            finally:
                lock.release()

        t_low = asyncio.create_task(_waiter("video", PRIORITY_LOW))
        t_cancel = asyncio.create_task(_waiter("cancelled_audio", PRIORITY_HIGH))
        t_high = asyncio.create_task(_waiter("audio", PRIORITY_HIGH))
        t_ctrl = asyncio.create_task(_waiter("ctrl", PRIORITY_CONTROL))
        await asyncio.sleep(0.01)
        t_cancel.cancel()
        lock.release()
        await asyncio.gather(t_low, t_high, t_ctrl)
        with pytest.raises(asyncio.CancelledError):
            await t_cancel
        assert order == ["ctrl", "audio", "video"]

        # Cancel a waiter AFTER ownership was handed to it (before its next loop tick) -> must forward lock!
        await lock.acquire(PRIORITY_HIGH)
        t_handoff = asyncio.create_task(_waiter("handoff", PRIORITY_HIGH))
        t_after = asyncio.create_task(_waiter("after", PRIORITY_LOW))
        await asyncio.sleep(0.01)
        lock.release()  # transfers ownership synchronously to t_handoff's Future
        t_handoff.cancel()  # cancel before t_handoff resumes!
        await asyncio.wait_for(t_after, timeout=1.0)
        with pytest.raises(asyncio.CancelledError):
            await t_handoff
        assert order[-1] == "after"

        # 2) End-to-end AsyncWebSocketClient: audio overtakes queued video & off-loop builder sends valid frame
        received_texts: list[str] = []

        async def _prio_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await _server_handshake(reader, writer)
                for _ in range(3):
                    _, op, payload = await read_ws_frame(reader, require_masked=True)
                    if op == OPCODE_TEXT:
                        received_texts.append(payload.decode("utf-8"))
                _, op, _ = await read_ws_frame(reader, require_masked=True)
                if op == OPCODE_CLOSE:
                    writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv, port = await _start_ws_test_server(_prio_handler)
        ws = AsyncWebSocketClient(f"ws://127.0.0.1:{port}/ws", ping_interval_sec=0.0)
        try:
            await ws.connect()
            # Hold write lock briefly so video and audio queue up deterministically
            await ws._write_lock.acquire(PRIORITY_CONTROL)
            t_vid = asyncio.create_task(
                ws.send_text_from_builder(lambda: b'{"kind":"video","pad":"' + (b"x" * 6000) + b'"}', priority=PRIORITY_LOW, offload=True)
            )
            await asyncio.sleep(0.02)
            t_aud1 = asyncio.create_task(ws.send_text_bytes(b'{"kind":"audio1"}', priority=PRIORITY_HIGH))
            t_aud2 = asyncio.create_task(ws.send_text_bytes(b'{"kind":"audio2"}', priority=PRIORITY_HIGH))
            await asyncio.sleep(0.02)
            ws._write_lock.release()
            await asyncio.gather(t_vid, t_aud1, t_aud2)
            await ws.close()
        finally:
            await ws.abort()
            srv.close()
            await srv.wait_closed()

        assert len(received_texts) == 3
        assert received_texts[0] == '{"kind":"audio1"}'
        assert received_texts[1] == '{"kind":"audio2"}'
        assert received_texts[2].startswith('{"kind":"video"')

        # 3) RFC 6455 §5.5.1 regression: close() preempting queued HIGH/LOW writers MUST NOT emit
        #    any DATA frames after OPCODE_CLOSE, and queued writers MUST raise TransportError!
        server_frames: list[tuple[int, bytes]] = []

        async def _close_race_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await _server_handshake(reader, writer)
                while True:
                    try:
                        _, op, payload = await read_ws_frame(reader, require_masked=True)
                    except (EOFError, TransportError, ConnectionError):
                        break
                    server_frames.append((op, payload))
                    if op == OPCODE_CLOSE:
                        writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                        await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv_c, port_c = await _start_ws_test_server(_close_race_handler)
        ws_c = AsyncWebSocketClient(f"ws://127.0.0.1:{port_c}/ws", ping_interval_sec=0.0)
        try:
            await ws_c.connect()
            await ws_c._write_lock.acquire(PRIORITY_CONTROL)
            t_hi = asyncio.create_task(ws_c.send_text_bytes(b"AUDIO_AFTER_CLOSE", priority=PRIORITY_HIGH))
            t_lo = asyncio.create_task(ws_c.send_text_bytes(b"VIDEO_AFTER_CLOSE", priority=PRIORITY_LOW))
            await asyncio.sleep(0.01)
            t_cl = asyncio.create_task(ws_c.close(1000, "bye"))
            await asyncio.sleep(0.01)
            ws_c._write_lock.release()
            res_hi, res_lo, res_cl = await asyncio.gather(t_hi, t_lo, t_cl, return_exceptions=True)
            assert isinstance(res_hi, TransportError), f"Expected TransportError for queued audio, got {res_hi!r}"
            assert isinstance(res_lo, TransportError), f"Expected TransportError for queued video, got {res_lo!r}"
            assert res_cl is None
            await asyncio.sleep(0.03)
        finally:
            await ws_c.abort()
            srv_c.close()
            await srv_c.wait_closed()

        assert len(server_frames) == 1, f"Unexpected frames after OPCODE_CLOSE: {server_frames!r}"
        assert server_frames[0][0] == OPCODE_CLOSE

    asyncio.run(_run())
