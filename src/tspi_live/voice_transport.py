"""Voice Frontend layer: abstract `VoiceTransport` and `GeminiLiveClient`.

Implements Google Gemini Multimodal Live API (`BidiGenerateContent` v1beta):
- 16kHz PCM16 mono realtime audio input & 24kHz PCM16 mono audio output
- Continuous event-driven `realtimeInput.video` (`image/jpeg`) live screen streaming
- Input/output audio transcriptions
- Asynchronous `NON_BLOCKING` tool calling with `scheduling` (`SILENT` / `WHEN_IDLE` / `INTERRUPT`)
  and automatic `1007` compatibility downgrade when an endpoint rejects advanced setup fields
- `thinkingLevel` (`MINIMAL`/`LOW`), optional `mediaResolution`, `contextWindowCompression`,
  and `sessionResumption` (`sessionResumptionUpdate` handle tracking + `goAway` reconnect)
- Instant barge-in (`serverContent.interrupted`) and `toolCallCancellation`
- Graceful self-hangup (`end_voice_session` toolResponse -> farewell audio -> turnComplete)
"""

from __future__ import annotations

import abc
import asyncio
import base64
import json
import ssl
import time
from typing import Any, AsyncIterator, Sequence

from .config import LiveConfig, normalize_model_name
from .events import ToolCallItem, VoiceEvent
from .exceptions import ProtocolError, TransportError
from .ws_client import AsyncWebSocketClient, PRIORITY_HIGH, PRIORITY_LOW

VALID_TOOL_SCHEDULINGS: frozenset[str] = frozenset({"SILENT", "WHEN_IDLE", "INTERRUPT"})

# Pre-allocated ASCII byte templates for hot-path audio & video streaming (3.25x faster than dict+json.dumps)
_AUDIO_FRAME_PREFIX = b'{"realtimeInput":{"audio":{"data":"'
_AUDIO_FRAME_SUFFIX = b'","mimeType":"audio/pcm;rate=16000"}}}'
_AUDIO_STREAM_END_BYTES = b'{"realtimeInput":{"audioStreamEnd":true}}'
_VIDEO_FRAME_PREFIX = b'{"realtimeInput":{"video":{"data":"'
_VIDEO_FRAME_MID = b'","mimeType":'
_VIDEO_FRAME_SUFFIX = b"}}}"


def _model_supports_thinking_level(model: str) -> bool:
    """Return True for Gemini 4 Live models that accept `thinkingConfig.thinkingLevel`."""
    low = (model or "").lower()
    return "gemini-4" in low


def _prepare_tool_declarations(
    tool_declarations: Sequence[dict[str, Any]],
    *,
    include_non_blocking: bool,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for raw in tool_declarations:
        decl = dict(raw)
        if not include_non_blocking and str(decl.get("behavior") or "").upper() == "NON_BLOCKING":
            decl.pop("behavior", None)
        prepared.append(decl)
    return prepared


def build_live_setup_payload(
    config: LiveConfig,
    *,
    model: str | None = None,
    system_instruction: str | None = None,
    tool_declarations: Sequence[dict[str, Any]] | None = None,
    resumption_handle: str | None = None,
    include_non_blocking: bool | None = None,
    include_thinking: bool = True,
    include_media_resolution: bool = True,
    include_resumption: bool = True,
    include_compression: bool = True,
    include_realtime_input_config: bool = True,
) -> dict[str, Any]:
    """Build the initial `BidiGenerateContentSetup` payload."""
    eff_model = normalize_model_name(model or config.model, with_models_prefix=True)
    modalities = list(config.response_modalities) if config.response_modalities else ["AUDIO"]

    gen_cfg: dict[str, Any] = {
        "responseModalities": modalities,
    }
    if "AUDIO" in modalities and config.voice_name:
        gen_cfg["speechConfig"] = {
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": config.voice_name,
                }
            }
        }
    if include_thinking and config.thinking_level and _model_supports_thinking_level(eff_model):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": str(config.thinking_level).upper()}
    if include_media_resolution and config.media_resolution:
        gen_cfg["mediaResolution"] = str(config.media_resolution).upper()

    setup: dict[str, Any] = {
        "model": eff_model,
        "generationConfig": gen_cfg,
    }

    sys_text = (system_instruction if system_instruction is not None else config.system_instruction).strip()
    if sys_text:
        setup["systemInstruction"] = {"parts": [{"text": sys_text}]}

    if tool_declarations:
        use_nb = config.enable_non_blocking_tools if include_non_blocking is None else bool(include_non_blocking)
        setup["tools"] = [
            {"functionDeclarations": _prepare_tool_declarations(tool_declarations, include_non_blocking=use_nb)}
        ]

    if config.enable_input_transcription:
        setup["inputAudioTranscription"] = {}
    if config.enable_output_transcription:
        setup["outputAudioTranscription"] = {}

    if include_compression and config.enable_context_compression:
        setup["contextWindowCompression"] = {"slidingWindow": {}}

    if include_resumption and config.enable_session_resumption:
        clean_handle = (resumption_handle or "").strip()
        setup["sessionResumption"] = {"handle": clean_handle} if clean_handle else {}

    if include_realtime_input_config and config.enable_server_vad_tuning:
        aad: dict[str, Any] = {
            "disabled": False,
            "prefixPaddingMs": max(0, min(1000, int(config.vad_prefix_padding_ms))),
            "silenceDurationMs": max(100, min(2000, int(config.vad_silence_duration_ms))),
        }
        if config.vad_start_sensitivity:
            aad["startOfSpeechSensitivity"] = str(config.vad_start_sensitivity).upper()
        if config.vad_end_sensitivity:
            aad["endOfSpeechSensitivity"] = str(config.vad_end_sensitivity).upper()
        rt_cfg: dict[str, Any] = {"automaticActivityDetection": aad}
        if config.vad_activity_handling:
            rt_cfg["activityHandling"] = str(config.vad_activity_handling).upper()
        setup["realtimeInputConfig"] = rt_cfg

    return {"setup": setup}


def parse_live_server_message(msg: dict[str, Any]) -> list[VoiceEvent]:
    """Decode one `BidiGenerateContentServerMessage` JSON object into ordered `VoiceEvent`s."""
    now = time.time()
    events: list[VoiceEvent] = []

    if "setupComplete" in msg:
        events.append(VoiceEvent(kind="setup_complete", detail=dict(msg.get("setupComplete") or {}), timestamp=now))

    sc = msg.get("serverContent")
    if isinstance(sc, dict):
        if sc.get("interrupted"):
            events.append(VoiceEvent(kind="interrupted", timestamp=now))

        in_tr = sc.get("inputTranscription")
        if isinstance(in_tr, dict):
            txt = str(in_tr.get("text") or "")
            if txt:
                events.append(
                    VoiceEvent(
                        kind="input_transcript",
                        text=txt,
                        detail={"finished": bool(in_tr.get("finished", False))},
                        timestamp=now,
                    )
                )

        mt = sc.get("modelTurn")
        if isinstance(mt, dict):
            parts = mt.get("parts") or []
            if isinstance(parts, list):
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if part.get("thought") is True:
                        continue
                    inline = part.get("inlineData")
                    if isinstance(inline, dict):
                        b64 = inline.get("data")
                        mime = str(inline.get("mimeType") or "")
                        if isinstance(b64, str) and b64:
                            try:
                                raw = base64.b64decode(b64)
                            except Exception:
                                raw = b""
                            if raw:
                                events.append(
                                    VoiceEvent(
                                        kind="audio",
                                        audio_pcm24k=raw,
                                        detail={"mime_type": mime},
                                        timestamp=now,
                                    )
                                )
                    text_val = part.get("text")
                    if isinstance(text_val, str) and text_val:
                        events.append(VoiceEvent(kind="text", text=text_val, timestamp=now))

        out_tr = sc.get("outputTranscription")
        if isinstance(out_tr, dict):
            txt = str(out_tr.get("text") or "")
            if txt:
                events.append(
                    VoiceEvent(
                        kind="output_transcript",
                        text=txt,
                        detail={"finished": bool(out_tr.get("finished", False))},
                        timestamp=now,
                    )
                )

        if sc.get("generationComplete"):
            events.append(VoiceEvent(kind="generation_complete", timestamp=now))
        if sc.get("turnComplete"):
            events.append(VoiceEvent(kind="turn_complete", timestamp=now))

    tc = msg.get("toolCall")
    if isinstance(tc, dict):
        raw_calls = tc.get("functionCalls") or []
        parsed_calls: list[ToolCallItem] = []
        if isinstance(raw_calls, list):
            for idx, item in enumerate(raw_calls):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                call_id = str(item.get("id") or f"call_{idx}")
                args = item.get("args")
                parsed_calls.append(
                    ToolCallItem(
                        call_id=call_id,
                        name=name,
                        args=dict(args) if isinstance(args, dict) else {},
                    )
                )
        if parsed_calls:
            events.append(VoiceEvent(kind="tool_call", tool_calls=tuple(parsed_calls), timestamp=now))

    tcc = msg.get("toolCallCancellation")
    if isinstance(tcc, dict):
        raw_ids = tcc.get("ids") or []
        if isinstance(raw_ids, list):
            ids = tuple(str(x) for x in raw_ids if x is not None)
            if ids:
                events.append(VoiceEvent(kind="tool_call_cancellation", cancelled_ids=ids, timestamp=now))

    sru = msg.get("sessionResumptionUpdate")
    if isinstance(sru, dict):
        new_handle = str(sru.get("newHandle") or "").strip()
        events.append(
            VoiceEvent(
                kind="session_resumption_update",
                detail={
                    "handle": new_handle,
                    "resumable": bool(sru.get("resumable", False)),
                },
                timestamp=now,
            )
        )

    if "goAway" in msg and isinstance(msg["goAway"], dict):
        events.append(VoiceEvent(kind="go_away", detail=dict(msg["goAway"]), timestamp=now))

    if "usageMetadata" in msg and isinstance(msg["usageMetadata"], dict):
        events.append(VoiceEvent(kind="usage", detail=dict(msg["usageMetadata"]), timestamp=now))

    if "error" in msg and isinstance(msg["error"], dict):
        err_msg = str(msg["error"].get("message") or msg["error"])
        events.append(VoiceEvent(kind="error", text=err_msg, detail=dict(msg["error"]), timestamp=now))

    return events


class VoiceTransport(abc.ABC):
    """Abstract full-duplex voice & live-vision frontend transport."""

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool: ...

    @property
    @abc.abstractmethod
    def active_model(self) -> str: ...

    @property
    def latest_resumption_handle(self) -> str | None:
        return None

    @property
    def non_blocking_supported(self) -> bool:
        return True

    @abc.abstractmethod
    async def connect(
        self,
        *,
        system_instruction: str | None = None,
        tool_declarations: Sequence[dict[str, Any]] | None = None,
        resumption_handle: str | None = None,
    ) -> None: ...

    @abc.abstractmethod
    async def send_audio_pcm16(self, pcm_16k: bytes) -> None: ...

    @abc.abstractmethod
    async def send_audio_stream_end(self) -> None: ...

    async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        """Stream a live video frame (JPEG) into the multimodal session (optional no-op default)."""
        return None

    @abc.abstractmethod
    async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None: ...

    @abc.abstractmethod
    async def send_tool_responses(self, responses: Sequence[dict[str, Any]]) -> None: ...

    @abc.abstractmethod
    def events(self) -> AsyncIterator[VoiceEvent]: ...

    @abc.abstractmethod
    async def close(self) -> None: ...


def _is_protocol_1007_error(exc: Exception) -> bool:
    details = getattr(exc, "details", None)
    if isinstance(details, dict) and details.get("close_code") == 1007:
        return True
    return "code=1007" in str(exc)


class GeminiLiveClient(VoiceTransport):
    """Gemini Multimodal Live API client over pure-stdlib `AsyncWebSocketClient`."""

    def __init__(
        self,
        config: LiveConfig,
        *,
        ssl_context: ssl.SSLContext | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.config = config
        self._ssl_context = ssl_context
        self._allow_fallback = allow_fallback
        self._ws: AsyncWebSocketClient | None = None
        self._active_model: str = config.model
        self._buffered_events: list[VoiceEvent] = []
        self._connected_at: float = 0.0
        self._latest_resumption_handle: str | None = None
        self._non_blocking_supported: bool = bool(config.enable_non_blocking_tools)
        self.setup_elapsed_ms: float = 0.0
        self.compat_downgraded: bool = False

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._ws.is_open

    @property
    def active_model(self) -> str:
        return self._active_model

    @property
    def latest_resumption_handle(self) -> str | None:
        return self._latest_resumption_handle

    @property
    def non_blocking_supported(self) -> bool:
        return self._non_blocking_supported

    def _track_resumption_event(self, ev: VoiceEvent) -> None:
        if ev.kind == "session_resumption_update":
            handle = str(ev.detail.get("handle") or "").strip()
            if handle and ev.detail.get("resumable", False):
                self._latest_resumption_handle = handle

    async def _connect_single(
        self,
        *,
        ws_url: str,
        model: str,
        token: str,
        system_instruction: str | None,
        tool_declarations: Sequence[dict[str, Any]] | None,
        resumption_handle: str | None = None,
        compat_mode: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        ws = AsyncWebSocketClient(
            ws_url,
            headers={"X-TSPI-Token": token},
            ssl_context=self._ssl_context,
            connect_timeout_sec=self.config.connect_timeout_sec,
            ping_interval_sec=self.config.ping_interval_sec,
        )
        await ws.connect()
        self._ws = ws
        self._buffered_events.clear()

        try:
            use_nb = False if compat_mode else self.config.enable_non_blocking_tools
            setup_payload = build_live_setup_payload(
                self.config,
                model=model,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                resumption_handle=None if compat_mode else resumption_handle,
                include_non_blocking=use_nb,
                include_thinking=not compat_mode,
                include_media_resolution=not compat_mode,
                include_resumption=not compat_mode,
                include_compression=not compat_mode,
                include_realtime_input_config=not compat_mode,
            )
            await ws.send_json(setup_payload)

            deadline = time.monotonic() + self.config.setup_timeout_sec
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TransportError(f"Timed out waiting for Gemini Live setupComplete ({model})")
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                except asyncio.TimeoutError as exc:
                    raise TransportError(f"Timed out waiting for Gemini Live setupComplete ({model})") from exc
                if raw is None:
                    code = ws.close_code
                    reason = ws.close_reason
                    raise TransportError(
                        f"Gemini Live closed during setup ({model}): code={code} reason={reason!r}",
                        details={"close_code": code, "close_reason": reason},
                    )
                parsed = self._decode_raw_message(raw)
                evts = parse_live_server_message(parsed)
                saw_complete = False
                for ev in evts:
                    self._track_resumption_event(ev)
                    if ev.kind == "error":
                        raise ProtocolError(f"Gemini Live setup error ({model}): {ev.text}", details=ev.detail)
                    if ev.kind == "setup_complete":
                        saw_complete = True
                    else:
                        self._buffered_events.append(ev)
                if saw_complete:
                    self._active_model = normalize_model_name(model, with_models_prefix=True)
                    self._connected_at = time.monotonic()
                    self._non_blocking_supported = bool(use_nb)
                    self.compat_downgraded = bool(compat_mode)
                    self.setup_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return
        except BaseException:
            if self._ws is ws:
                self._ws = None
            await ws.abort()
            raise

    @staticmethod
    def _decode_raw_message(raw: str | bytes) -> dict[str, Any]:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"Malformed JSON from Gemini Live: {text[:160]!r}") from exc
        if not isinstance(obj, dict):
            raise ProtocolError(f"Expected JSON object from Gemini Live, got {type(obj).__name__}")
        return obj

    async def _connect_with_compat(
        self,
        *,
        ws_url: str,
        model: str,
        token: str,
        system_instruction: str | None,
        tool_declarations: Sequence[dict[str, Any]] | None,
        resumption_handle: str | None,
    ) -> None:
        try:
            await self._connect_single(
                ws_url=ws_url,
                model=model,
                token=token,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                resumption_handle=resumption_handle,
                compat_mode=False,
            )
            return
        except Exception as exc:
            # First retry without stale resumption handle (preserving NON_BLOCKING & compression)
            if resumption_handle:
                try:
                    await self._connect_single(
                        ws_url=ws_url,
                        model=model,
                        token=token,
                        system_instruction=system_instruction,
                        tool_declarations=tool_declarations,
                        resumption_handle=None,
                        compat_mode=False,
                    )
                    return
                except Exception as exc2:
                    exc = exc2
            if not _is_protocol_1007_error(exc):
                raise
            # 1007 Invalid Argument: cleanly downgrade advanced setup fields (blocking compat mode)
            await self._connect_single(
                ws_url=ws_url,
                model=model,
                token=token,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                resumption_handle=None,
                compat_mode=True,
            )

    async def connect(
        self,
        *,
        system_instruction: str | None = None,
        tool_declarations: Sequence[dict[str, Any]] | None = None,
        resumption_handle: str | None = None,
    ) -> None:
        token = self.config.require_token()
        primary = self.config.model
        fallback = self.config.fallback_model

        try:
            await self._connect_with_compat(
                ws_url=self.config.ws_url,
                model=primary,
                token=token,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                resumption_handle=resumption_handle,
            )
        except Exception:
            if not self._allow_fallback or not fallback or fallback == primary:
                raise
            await self._connect_with_compat(
                ws_url=self.config.ws_url,
                model=fallback,
                token=token,
                system_instruction=system_instruction,
                tool_declarations=tool_declarations,
                resumption_handle=None,
            )

    async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        if self._ws is None or not self._ws.is_open:
            raise TransportError("GeminiLiveClient is not connected")
        payload = _AUDIO_FRAME_PREFIX + base64.b64encode(pcm_16k) + _AUDIO_FRAME_SUFFIX
        await self._ws.send_text_bytes(payload, priority=PRIORITY_HIGH, offload_mask=False)

    async def send_audio_stream_end(self) -> None:
        if self._ws is None or not self._ws.is_open:
            return
        await self._ws.send_text_bytes(_AUDIO_STREAM_END_BYTES, priority=PRIORITY_HIGH, offload_mask=False)

    async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        """Stream a live JPEG frame into `realtimeInput.video` at low priority with off-loop encoding/masking."""
        if not jpeg_bytes:
            return
        if self._ws is None or not self._ws.is_open:
            raise TransportError("GeminiLiveClient is not connected")
        mime_json = json.dumps(mime_type or "image/jpeg", ensure_ascii=False).encode("utf-8")

        def _build_video_bytes() -> bytes:
            return _VIDEO_FRAME_PREFIX + base64.b64encode(jpeg_bytes) + _VIDEO_FRAME_MID + mime_json + _VIDEO_FRAME_SUFFIX

        await self._ws.send_text_from_builder(
            _build_video_bytes,
            priority=PRIORITY_LOW,
            offload=len(jpeg_bytes) >= 4096,
        )

    async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
        if self._ws is None or not self._ws.is_open:
            raise TransportError("GeminiLiveClient is not connected")
        await self._ws.send_json(
            {
                "clientContent": {
                    "turns": [
                        {
                            "role": role,
                            "parts": [{"text": text}],
                        }
                    ],
                    "turnComplete": bool(end_of_turn),
                }
            }
        )

    async def send_tool_responses(self, responses: Sequence[dict[str, Any]]) -> None:
        if self._ws is None or not self._ws.is_open:
            raise TransportError("GeminiLiveClient is not connected")
        normalized: list[dict[str, Any]] = []
        for item in responses:
            payload = item.get("response")
            if not isinstance(payload, dict):
                payload = {"result": payload}
            entry: dict[str, Any] = {
                "id": str(item["id"]),
                "name": str(item["name"]),
                "response": payload,
            }
            if self._non_blocking_supported:
                sched = str(item.get("scheduling") or "").strip().upper()
                if sched in VALID_TOOL_SCHEDULINGS:
                    entry["scheduling"] = sched
            normalized.append(entry)
        await self._ws.send_json({"toolResponse": {"functionResponses": normalized}})

    async def events(self) -> AsyncIterator[VoiceEvent]:
        while self._buffered_events:
            yield self._buffered_events.pop(0)

        while self._ws is not None:
            ws = self._ws
            try:
                raw = await ws.recv()
            except Exception as exc:
                yield VoiceEvent(kind="error", text=str(exc), detail={"exception": type(exc).__name__})
                break
            if raw is None:
                yield VoiceEvent(
                    kind="closed",
                    detail={"close_code": ws.close_code, "close_reason": ws.close_reason},
                )
                break
            try:
                parsed = self._decode_raw_message(raw)
                for ev in parse_live_server_message(parsed):
                    self._track_resumption_event(ev)
                    yield ev
            except ProtocolError as exc:
                yield VoiceEvent(kind="error", text=str(exc))

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await ws.close(code=1000, reason="client_shutdown")
