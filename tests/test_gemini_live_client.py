"""Unit tests for `GeminiLiveClient` protocol handling & fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import struct

from tspi_live.config import LiveConfig
from tspi_live.voice_transport import GeminiLiveClient, build_live_setup_payload, parse_live_server_message
from tspi_live.ws_client import (
    OPCODE_BINARY,
    OPCODE_CLOSE,
    OPCODE_TEXT,
    compute_ws_accept,
    encode_ws_frame,
    read_ws_frame,
)


def test_parse_live_server_message_filters_thoughts_and_orders_events() -> None:
    pcm = b"\x01\x02\x03\x04" * 8
    msg = {
        "serverContent": {
            "interrupted": True,
            "inputTranscription": {"text": "你好", "finished": True},
            "modelTurn": {
                "parts": [
                    {"text": "internal chain of thought", "thought": True},
                    {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm).decode()}},
                    {"text": "你好呀"},
                ]
            },
            "outputTranscription": {"text": "你好呀", "finished": True},
            "turnComplete": True,
        }
    }
    evts = parse_live_server_message(msg)
    kinds = [e.kind for e in evts]
    assert kinds == ["interrupted", "input_transcript", "audio", "text", "output_transcript", "turn_complete"]
    assert evts[2].audio_pcm24k == pcm
    assert evts[3].text == "你好呀"


def test_gemini_live_client_full_duplex_and_fallback_model() -> None:
    async def _run() -> None:
        received_setups: list[dict] = []
        received_tool_responses: list[dict] = []
        received_audio_chunks: list[bytes] = []

        async def _mock_gemini_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await reader.readuntil(b"\r\n\r\n")
                headers = {}
                for ln in raw.decode("iso-8859-1").split("\r\n")[1:]:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                accept = compute_ws_accept(headers["sec-websocket-key"])
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()

                _, _, setup_raw = await read_ws_frame(reader, require_masked=True)
                setup_msg = json.loads(setup_raw.decode("utf-8"))
                received_setups.append(setup_msg)
                model = setup_msg["setup"]["model"]

                # Simulate primary model failure -> triggers fallback model with responseModalities: ["AUDIO"]
                if model == "models/gemini-4-live":
                    writer.write(
                        encode_ws_frame(
                            OPCODE_CLOSE,
                            struct.pack("!H", 1008) + b"primary unavailable",
                            fin=True,
                            masked=False,
                        )
                    )
                    await writer.drain()
                    return

                # Fallback succeeds (send JSON in BINARY frame as real Google Live API often does!)
                writer.write(encode_ws_frame(OPCODE_BINARY, json.dumps({"setupComplete": {}}).encode(), fin=True, masked=False))
                await writer.drain()

                # Read audio chunk from client
                _, _, audio_msg_raw = await read_ws_frame(reader, require_masked=True)
                audio_msg = json.loads(audio_msg_raw.decode("utf-8"))
                b64_in = audio_msg["realtimeInput"]["audio"]["data"]
                received_audio_chunks.append(base64.b64decode(b64_in))

                # Send toolCall(end_voice_session) with 0 audio bytes (real gemini-4-live protocol!)
                tc_msg = {
                    "toolCall": {
                        "functionCalls": [
                            {"id": "fc_end_1", "name": "end_voice_session", "args": {"reason": "user_said_bye"}}
                        ]
                    }
                }
                writer.write(encode_ws_frame(OPCODE_BINARY, json.dumps(tc_msg).encode(), fin=True, masked=False))
                await writer.drain()

                # Wait for client's toolResponse
                _, _, tr_raw = await read_ws_frame(reader, require_masked=True)
                received_tool_responses.append(json.loads(tr_raw.decode("utf-8")))

                # Now send farewell 24kHz audio + outputTranscription + turnComplete
                farewell_pcm = b"\x10\x00" * 160
                farewell_msg = {
                    "serverContent": {
                        "modelTurn": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": base64.b64encode(farewell_pcm).decode(),
                                    }
                                }
                            ]
                        },
                        "outputTranscription": {"text": "好的，拜拜！", "finished": True},
                        "turnComplete": True,
                    }
                }
                writer.write(encode_ws_frame(OPCODE_TEXT, json.dumps(farewell_msg).encode(), fin=True, masked=False))
                await writer.drain()

                # Wait for client graceful close
                _, op, _ = await read_ws_frame(reader, require_masked=True)
                if op == OPCODE_CLOSE:
                    writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(_mock_gemini_server, host="127.0.0.1", port=0)
        port = int(server.sockets[0].getsockname()[1])
        try:
            cfg = LiveConfig(
                ws_url=f"ws://127.0.0.1:{port}/ws",
                token="test-token",
                model="models/gemini-4-live",
                fallback_model="models/gemini-3.1-flash-live-preview",
                ping_interval_sec=0.0,
            )
            client = GeminiLiveClient(cfg, allow_fallback=True)
            await client.connect(system_instruction="Be brief.")
            assert client.active_model == "models/gemini-3.1-flash-live-preview"
            assert len(received_setups) == 2
            assert received_setups[1]["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]

            await client.send_audio_pcm16(b"\x00\x01" * 320)
            got_audio = b""
            got_turn_complete = False
            async for ev in client.events():
                if ev.kind == "tool_call":
                    assert ev.tool_calls[0].name == "end_voice_session"
                    await client.send_tool_responses(
                        [{"id": ev.tool_calls[0].call_id, "name": "end_voice_session", "response": {"ok": True}}]
                    )
                elif ev.kind == "audio":
                    got_audio += ev.audio_pcm24k
                elif ev.kind == "turn_complete":
                    got_turn_complete = True
                    await client.close()
                    break

            assert len(received_audio_chunks) == 1
            assert len(received_tool_responses) == 1
            assert got_turn_complete is True
            assert len(got_audio) == 320
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run())


def test_build_live_setup_payload_explicit_audio_modality() -> None:
    cfg = LiveConfig(model="gemini-3.1-flash-live-preview", response_modalities=("AUDIO",))
    payload = build_live_setup_payload(cfg)
    assert payload["setup"]["model"] == "models/gemini-3.1-flash-live-preview"
    assert payload["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]
    # Fallback 3.1-flash omits Gemini 4 thinkingLevel automatically
    assert "thinkingConfig" not in payload["setup"]["generationConfig"]
    assert "inputAudioTranscription" in payload["setup"]
    assert "outputAudioTranscription" in payload["setup"]
    assert payload["setup"]["contextWindowCompression"] == {"slidingWindow": {}}
    assert payload["setup"]["sessionResumption"] == {}

    # Primary gemini-4-live includes thinkingLevel, mediaResolution, NON_BLOCKING, and resumption handle
    cfg4 = LiveConfig(
        model="gemini-4-live",
        thinking_level="MINIMAL",
        media_resolution="MEDIA_RESOLUTION_MEDIUM",
    )
    tools = [{"name": "phone_tap", "behavior": "NON_BLOCKING", "parameters": {"type": "OBJECT", "properties": {}}}]
    p4 = build_live_setup_payload(cfg4, tool_declarations=tools, resumption_handle="h_123")
    assert p4["setup"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert p4["setup"]["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
    assert p4["setup"]["sessionResumption"] == {"handle": "h_123"}
    assert p4["setup"]["tools"][0]["functionDeclarations"][0]["behavior"] == "NON_BLOCKING"
    assert p4["setup"]["realtimeInputConfig"]["automaticActivityDetection"] == {
        "disabled": False,
        "prefixPaddingMs": 120,
        "silenceDurationMs": 320,
        "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH",
        "endOfSpeechSensitivity": "END_SENSITIVITY_HIGH",
    }
    assert p4["setup"]["realtimeInputConfig"]["activityHandling"] == "START_OF_ACTIVITY_INTERRUPTS"

    # Compat mode strips NON_BLOCKING & realtimeInputConfig without mutating caller's tool dict
    p4_compat = build_live_setup_payload(
        cfg4,
        tool_declarations=tools,
        include_non_blocking=False,
        include_thinking=False,
        include_media_resolution=False,
        include_resumption=False,
        include_compression=False,
        include_realtime_input_config=False,
    )
    assert "behavior" not in p4_compat["setup"]["tools"][0]["functionDeclarations"][0]
    assert tools[0]["behavior"] == "NON_BLOCKING"
    assert "thinkingConfig" not in p4_compat["setup"]["generationConfig"]
    assert "sessionResumption" not in p4_compat["setup"]
    assert "realtimeInputConfig" not in p4_compat["setup"]


def test_gemini_live_client_video_scheduling_resumption_and_1007_compat() -> None:
    async def _run() -> None:
        received_setups: list[dict] = []
        received_msgs: list[dict] = []

        async def _mock_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await reader.readuntil(b"\r\n\r\n")
                headers = {}
                for ln in raw.decode("iso-8859-1").split("\r\n")[1:]:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                accept = compute_ws_accept(headers["sec-websocket-key"])
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()

                _, _, setup_raw = await read_ws_frame(reader, require_masked=True)
                setup_msg = json.loads(setup_raw.decode("utf-8"))
                received_setups.append(setup_msg)

                # Reject first attempt with 1007 if thinkingConfig present (test auto-downgrade!)
                if len(received_setups) == 1 and "thinkingConfig" in setup_msg["setup"]["generationConfig"]:
                    writer.write(
                        encode_ws_frame(
                            OPCODE_CLOSE,
                            struct.pack("!H", 1007) + b"unsupported thinkingConfig",
                            fin=True,
                            masked=False,
                        )
                    )
                    await writer.drain()
                    return

                writer.write(encode_ws_frame(OPCODE_TEXT, json.dumps({"setupComplete": {}}).encode(), fin=True, masked=False))
                writer.write(
                    encode_ws_frame(
                        OPCODE_TEXT,
                        json.dumps({"sessionResumptionUpdate": {"newHandle": "tok_resume_abc", "resumable": True}}).encode(),
                        fin=True,
                        masked=False,
                    )
                )
                await writer.drain()

                for _ in range(2):
                    _, op, payload = await read_ws_frame(reader, require_masked=True)
                    if op == OPCODE_CLOSE:
                        break
                    received_msgs.append(json.loads(payload.decode("utf-8")))

                writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(_mock_server, host="127.0.0.1", port=0)
        port = int(server.sockets[0].getsockname()[1])
        try:
            cfg = LiveConfig(
                ws_url=f"ws://127.0.0.1:{port}/ws",
                token="test-token",
                model="models/gemini-4-live",
                ping_interval_sec=0.0,
            )
            client = GeminiLiveClient(cfg, allow_fallback=False)
            tools = [{"name": "phone_tap", "behavior": "NON_BLOCKING", "parameters": {"type": "OBJECT", "properties": {}}}]
            await client.connect(tool_declarations=tools)

            # Should have downgraded cleanly on 1007 to compat mode (still on primary model!)
            assert len(received_setups) == 2
            assert "realtimeInputConfig" in received_setups[0]["setup"]
            assert "realtimeInputConfig" not in received_setups[1]["setup"]
            assert client.compat_downgraded is True
            assert client.non_blocking_supported is False
            assert "behavior" not in received_setups[1]["setup"]["tools"][0]["functionDeclarations"][0]

            # Send large (>4KB) video frame (off-loop builder path) + tool response (scheduling stripped)
            fake_jpg = b"\xff\xd8" + (b"FAKEJPG_" * 600) + b"\xff\xd9"
            await client.send_video_jpeg(fake_jpg)
            await client.send_tool_responses(
                [{"id": "c1", "name": "phone_tap", "response": {"ok": True}, "scheduling": "SILENT"}]
            )

            ev_kinds = []
            async for ev in client.events():
                ev_kinds.append(ev.kind)
                if ev.kind == "closed":
                    break
            assert "session_resumption_update" in ev_kinds
            assert client.latest_resumption_handle == "tok_resume_abc"
            assert received_msgs[0]["realtimeInput"]["video"]["mimeType"] == "image/jpeg"
            assert base64.b64decode(received_msgs[0]["realtimeInput"]["video"]["data"]) == fake_jpg
            assert "scheduling" not in received_msgs[1]["toolResponse"]["functionResponses"][0]
            await client.close()
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run())


def test_gemini_live_client_setup_timeout_cleans_up_socket_and_ping_task() -> None:
    """Regression for M1: setupComplete timeout converts to TransportError and leaks zero sockets/ping tasks."""

    async def _run() -> None:
        async def _stalling_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await reader.readuntil(b"\r\n\r\n")
                headers = {}
                for ln in raw.decode("iso-8859-1").split("\r\n")[1:]:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                accept = compute_ws_accept(headers["sec-websocket-key"])
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()
                # Read setup message, then stall without sending setupComplete
                await read_ws_frame(reader, require_masked=True)
                await asyncio.sleep(2.0)
            except Exception:
                pass
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

        server = await asyncio.start_server(_stalling_server, host="127.0.0.1", port=0)
        port = int(server.sockets[0].getsockname()[1])
        try:
            cfg = LiveConfig(
                ws_url=f"ws://127.0.0.1:{port}/ws",
                token="test-token",
                model="models/gemini-4-live",
                setup_timeout_sec=0.15,
                ping_interval_sec=0.05,
            )
            client = GeminiLiveClient(cfg, allow_fallback=False)
            raised = False
            try:
                await client.connect()
            except Exception as exc:
                raised = True
                assert type(exc).__name__ == "TransportError"
            assert raised is True
            assert client.is_connected is False
            await asyncio.sleep(0.05)
            leaked_pings = [t for t in asyncio.all_tasks() if t.get_name() == "tspi-ws-ping" and not t.done()]
            assert leaked_pings == []
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run())
