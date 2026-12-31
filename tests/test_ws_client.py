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
    AsyncWebSocketClient,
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
