"""End-to-end unit tests for `DualBrainOrchestrator` dual-loop, barge-in, guard confirm, hangup, and idle timeout."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Sequence

from tspi_live.audio_io import NullAudioIO
from tspi_live.config import AppConfig, AudioConfig, LiveConfig, SlowBrainConfig, UIBusConfig, VisionConfig
from tspi_live.events import AssistantState, ToolCallItem, UIEvent, VoiceEvent
from tspi_live.orchestrator import DualBrainOrchestrator
from tspi_live.phone_bridge import PhoneBridge
from tspi_live.slow_brain import HeliumSlowBrain, SlowBrainResult
from tspi_live.vision_stream import PhoneScreenStreamer, VideoFrame, VideoSource, VideoSourceMux
from tspi_live.voice_transport import VoiceTransport


class FakeVoiceTransport(VoiceTransport):
    """Scriptable fake full-duplex `VoiceTransport` for deterministic orchestrator testing."""

    def __init__(self) -> None:
        self._connected = False
        self._queue: asyncio.Queue[VoiceEvent | None] = asyncio.Queue()
        self.sent_text_turns: list[str] = []
        self.sent_tool_responses: list[list[dict[str, Any]]] = []
        self.sent_video_frames: list[bytes] = []
        self.sent_audio_bytes: int = 0
        self.close_called: int = 0
        self.connect_resumption_handles: list[str | None] = []

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def active_model(self) -> str:
        return "models/gemini-4-live"

    async def connect(
        self,
        *,
        system_instruction: str | None = None,
        tool_declarations: Sequence[dict[str, Any]] | None = None,
        resumption_handle: str | None = None,
    ) -> None:
        self._connected = True
        self.connect_resumption_handles.append(resumption_handle)

    async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
        self.sent_audio_bytes += len(pcm_16k)

    async def send_audio_stream_end(self) -> None:
        return None

    async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        self.sent_video_frames.append(jpeg_bytes)

    async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
        self.sent_text_turns.append(text)

    async def send_tool_responses(self, responses: Sequence[dict[str, Any]]) -> None:
        self.sent_tool_responses.append([dict(r) for r in responses])

    def push_event(self, ev: VoiceEvent) -> None:
        self._queue.put_nowait(ev)

    async def events(self) -> AsyncIterator[VoiceEvent]:
        while self._connected:
            ev = await self._queue.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        self.close_called += 1
        self._connected = False
        self._queue.put_nowait(None)


class FakeFastPath:
    def execute(self, command: str, *, confirm_token: str | None = None, cancel_token: Any = None):
        class _Res:
            def as_dict(self) -> dict[str, Any]:
                return {"matched": True, "executed": True, "intent": {"action": "key"}, "result": {"ok": True}, "elapsed_ms": 1.0}

        return _Res()


class FakePhoneCtrl:
    is_open = True
    serial = "3B157Q00CAX00000"

    def open(self):
        return self

    def close(self, *, remove_auto_temps: bool = False) -> None:
        return None

    def state(self, *, cancel_token: Any = None):
        class _S:
            def as_dict(self) -> dict[str, Any]:
                return {"screen_on": True, "locked": False, "package": "com.android.launcher"}

        return _S()

    def capabilities(self, *, cancel_token: Any = None):
        class _C:
            model = "RMX5090"
            market_name = "realme GT7 Pro"
            sdk = 36

        return _C()

    def system_info(self, *, cancel_token: Any = None):
        class _Sys:
            def as_dict(self) -> dict[str, Any]:
                return {"battery_level": 88, "wifi_enabled": True}

        return _Sys()

    def tap(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("ref") == 404:
            class _Stale(RuntimeError):
                code = "stale_element"

            raise _Stale("stale ref #404")
        if kwargs.get("text") == "立刻付款" and kwargs.get("confirm_token") != "tok_dir_99":
            class _Guard(RuntimeError):
                code = "confirmation_required"
                confirmation = {
                    "confirm_token": "tok_dir_99",
                    "action_summary": "tap:text:立刻付款",
                    "reasons": ["sensitive_keyword:立刻付款"],
                    "risk_level": "critical",
                    "expires_in_sec": 60.0,
                    "screen_context": {"package": "com.eg.android.AlipayGphone"},
                }

            raise _Guard("blocked direct payment")
        return {"ok": True, "action": "tap", "point": [300, 600], "text": kwargs.get("text")}

    def swipe(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "action": "swipe", "direction": kwargs.get("direction")}

    def scroll_find(self, **kwargs: Any) -> dict[str, Any]:
        import time as _t

        cancel_token = kwargs.get("cancel_token")
        deadline = _t.monotonic() + 2.0
        while _t.monotonic() < deadline:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                cancel_token.check()
            _t.sleep(0.02)
        return {"ok": True, "found": True, "text": kwargs.get("text")}


class _FakeVideoSource(VideoSource):
    def __init__(self) -> None:
        self.seq = 0
        self.echoes: list[tuple[int, int] | None] = []

    @property
    def name(self) -> str:
        return "phone"

    async def capture_frame(
        self,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
        cancel_token: Any | None = None,
    ) -> VideoFrame | None:
        self.seq += 1
        self.echoes.append(click_echo_xy)
        return VideoFrame(
            jpeg_bytes=f"JPG_{self.seq}".encode("ascii"),
            source_name="phone",
            frame_hash=f"h_{self.seq}",
            click_echo_xy=click_echo_xy,
            ui_epoch=self.seq,
        )


class FakeSlowBrain(HeliumSlowBrain):
    def __init__(self, bridge: PhoneBridge) -> None:
        super().__init__(SlowBrainConfig(api_key="fake"), bridge)
        self.resumed_tokens: list[str] = []

    async def run_task(self, goal: str, *, complexity: str = "normal", cancel_token: Any | None = None) -> SlowBrainResult:
        if "支付" in goal:
            class _Err(RuntimeError):
                code = "confirmation_required"
                confirmation = {
                    "confirm_token": "tok_pay_42",
                    "action_summary": "tap:ref:5:确认支付",
                    "reasons": ["sensitive_keyword:确认支付"],
                    "risk_level": "critical",
                    "expires_in_sec": 60.0,
                    "screen_context": {"package": "com.eg.android.AlipayGphone"},
                }

            pending = self.phone.register_guard_block(
                _Err(),
                source="slow_brain",
                replay_kind="phone_tap",
                replay_args={"ref": 5},
                task_id=cancel_token.task_id if cancel_token else "t1",
                goal=goal,
            )
            return SlowBrainResult(
                status="need_confirm",
                task_id=pending.task_id,
                goal=goal,
                model="gemini-helium-low",
                summary="需要确认支付",
                steps=2,
                elapsed_ms=120.0,
                confirmation=pending,
            )

        return SlowBrainResult(
            status="completed",
            task_id=cancel_token.task_id if cancel_token else "t1",
            goal=goal,
            model="gemini-helium-low",
            summary="已打开京东并搜索了AI眼镜。",
            steps=3,
            elapsed_ms=420.0,
        )

    async def resume_after_confirmation(self, confirm_token: str, *, cancel_token: Any | None = None) -> SlowBrainResult:
        self.resumed_tokens.append(confirm_token)
        return SlowBrainResult(
            status="completed",
            task_id="t1",
            goal="支付任务",
            model="gemini-helium-low",
            summary="已按确认完成支付点击。",
            steps=3,
            elapsed_ms=210.0,
        )


def _make_orchestrator(*, idle_timeout_sec: float = 60.0):
    transport = FakeVoiceTransport()
    audio = NullAudioIO(record_playback=True)
    bridge = PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath())
    slow = FakeSlowBrain(bridge)
    events: list[UIEvent] = []
    cfg = AppConfig(
        live=LiveConfig(token="fake", idle_timeout_sec=idle_timeout_sec, farewell_timeout_sec=3.0),
        slow_brain=SlowBrainConfig(api_key="fake"),
        audio=AudioConfig(backend="null"),
        ui_bus=UIBusConfig(enabled=False),
    )
    orch = DualBrainOrchestrator(
        cfg,
        transport_factory=lambda: transport,
        audio_io=audio,
        phone_bridge=bridge,
        slow_brain=slow,
        event_listener=events.append,
    )
    return orch, transport, audio, bridge, slow, events


def test_orchestrator_l0_slow_brain_guard_barge_in_and_graceful_hangup() -> None:
    async def _run() -> None:
        orch, tr, audio, bridge, slow, events = _make_orchestrator()
        await orch.start()
        assert orch.state == AssistantState.SLEEP_KWS

        await orch.open_session(start_capture=False)
        assert orch.state == AssistantState.LISTENING

        # 1) L0 quick action + status
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(call_id="c_l0", name="phone_quick_action", args={"command": "返回"}),
                    ToolCallItem(call_id="c_st", name="phone_get_status", args={"include_sysinfo": True}),
                ),
            )
        )
        await asyncio.sleep(0.05)
        assert len(tr.sent_tool_responses) == 1
        assert tr.sent_tool_responses[0][0]["response"]["executed"] is True
        assert tr.sent_tool_responses[0][1]["response"]["sysinfo"]["battery_level"] == 88

        # 2) Audio streaming + server barge-in flush
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 200))
        await asyncio.sleep(0.03)
        assert orch.state == AssistantState.SPEAKING
        tr.push_event(VoiceEvent(kind="interrupted"))
        await asyncio.sleep(0.03)
        assert audio.flushed_count >= 1
        assert orch.state == AssistantState.LISTENING

        # 3) Background slow-brain task triggering ActionGuard confirmation -> approve with single-use token
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_pay", name="phone_run_task", args={"goal": "去支付宝确认支付"}),),
            )
        )
        await asyncio.sleep(0.1)
        assert orch.state == AssistantState.NEED_CONFIRM
        assert any("tok_pay_42" in t for t in tr.sent_text_turns)

        # Model calls phone_confirm_action after user verbally approves
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(
                        call_id="c_conf",
                        name="phone_confirm_action",
                        args={"decision": "approve", "confirm_token": "tok_pay_42"},
                    ),
                ),
            )
        )
        await asyncio.sleep(0.1)
        assert slow.resumed_tokens == ["tok_pay_42"]
        assert any("后台手机任务已完成" in t for t in tr.sent_text_turns)

        # 4) Graceful end_voice_session:
        # Real `models/gemini-4-live` emits `toolCall(end_voice_session)` (audio=0) followed by a
        # stale sub-turn `turn_complete` BEFORE streaming the farewell audio and final `turn_complete`!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_bye", name="end_voice_session", args={"reason": "bye"}),),
            )
        )
        await asyncio.sleep(0.05)
        assert orch.is_session_active is True
        assert tr.sent_tool_responses[-1][0]["name"] == "end_voice_session"

        # Inject the stale 0-audio sub-turn turn_complete: session MUST stay open for real farewell!
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.05)
        assert orch.is_session_active is True
        assert orch.metrics["farewell_completed"] is False

        # Now model plays farewell audio and emits the real final turnComplete
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x05\x06" * 300))
        tr.push_event(VoiceEvent(kind="output_transcript", text="好的，再见！"))
        tr.push_event(VoiceEvent(kind="turn_complete"))

        closed = await orch.wait_session_closed(timeout_sec=2.0)
        assert closed is True
        assert orch.state == AssistantState.SLEEP_KWS
        assert orch.metrics["farewell_completed"] is True
        assert audio.drained_count >= 1
        assert tr.close_called >= 1

        await orch.shutdown()

    asyncio.run(_run())


def test_orchestrator_idle_timeout_returns_to_sleep_kws() -> None:
    async def _run() -> None:
        orch, tr, _, _, _, _ = _make_orchestrator(idle_timeout_sec=0.25)
        await orch.start()
        await orch.open_session(start_capture=False)
        assert orch.state == AssistantState.LISTENING

        closed = await orch.wait_session_closed(timeout_sec=1.5)
        assert closed is True
        assert orch.state == AssistantState.SLEEP_KWS
        assert orch.metrics["last_close_reason"] == "idle_timeout"
        await orch.shutdown()

    asyncio.run(_run())


def test_orchestrator_direct_hand_eye_silent_stale_refresh_and_direct_guard() -> None:
    async def _run() -> None:
        tr = FakeVoiceTransport()
        audio = NullAudioIO(record_playback=True)
        bridge = PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath())
        slow = FakeSlowBrain(bridge)
        vsrc = _FakeVideoSource()
        vcfg = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.04, post_swipe_delay_sec=0.04)
        mux = VideoSourceMux(vsrc)
        streamer = PhoneScreenStreamer(mux, vcfg)
        events: list[UIEvent] = []
        cfg = AppConfig(
            live=LiveConfig(token="fake", idle_timeout_sec=60.0),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=vcfg,
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(
            cfg,
            transport_factory=lambda: tr,
            audio_io=audio,
            phone_bridge=bridge,
            slow_brain=slow,
            video_mux=mux,
            vision_streamer=streamer,
            event_listener=events.append,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=True)
        assert len(tr.sent_video_frames) == 1  # initial frame pushed on session start

        # 1) Direct phone_tap -> executes immediately + schedules async Push-on-Change with click-echo
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_tap", name="phone_tap", args={"text": "蓝牙"}),),
            )
        )
        await asyncio.sleep(0.10)
        assert tr.sent_tool_responses[-1][0]["scheduling"] == "WHEN_IDLE"
        assert tr.sent_tool_responses[-1][0]["response"]["ok"] is True
        assert (300, 600) in vsrc.echoes
        assert len(tr.sent_video_frames) >= 2

        # 2) Silent rapid swipe -> scheduling=SILENT and does NOT arm _awaiting_tool_followup
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 10))
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.03)
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_sw", name="phone_swipe", args={"direction": "down", "silent": True}),),
            )
        )
        await asyncio.sleep(0.08)
        assert tr.sent_tool_responses[-1][0]["scheduling"] == "SILENT"
        assert orch._awaiting_tool_followup is False

        # 3) StaleElementError -> immediately pushes refreshed frame before toolResponse
        frames_before = len(tr.sent_video_frames)
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_stale", name="phone_tap", args={"ref": 404}),),
            )
        )
        await asyncio.sleep(0.06)
        assert tr.sent_tool_responses[-1][0]["response"]["refreshed_frame_pushed"] is True
        assert len(tr.sent_video_frames) == frames_before + 1

        # 4) Direct ActionGuard block -> pauses vision, NEED_CONFIRM, INTERRUPT -> approve replays & resumes vision
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_pay_dir", name="phone_tap", args={"text": "立刻付款"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert orch.state == AssistantState.NEED_CONFIRM
        assert streamer.is_paused is True
        assert tr.sent_tool_responses[-1][0]["scheduling"] == "INTERRUPT"

        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(
                        call_id="c_ok_dir",
                        name="phone_confirm_action",
                        args={"decision": "approve", "confirm_token": "tok_dir_99"},
                    ),
                ),
            )
        )
        await asyncio.sleep(0.08)
        assert tr.sent_tool_responses[-1][0]["response"]["source"] == "direct"
        assert tr.sent_tool_responses[-1][0]["response"]["result"]["ok"] is True
        assert streamer.is_paused is False

        await orch.shutdown()

    asyncio.run(_run())


def test_orchestrator_sliding_transcript_stop_queued_notices_and_go_away_resumption() -> None:
    async def _run() -> None:
        transports: list[FakeVoiceTransport] = []

        def _factory() -> FakeVoiceTransport:
            t = FakeVoiceTransport()
            transports.append(t)
            return t

        audio = NullAudioIO(record_playback=True)
        bridge = PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath())
        slow = FakeSlowBrain(bridge)
        events: list[UIEvent] = []
        cfg = AppConfig(
            live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(
            cfg,
            transport_factory=_factory,
            audio_io=audio,
            phone_bridge=bridge,
            slow_brain=slow,
            event_listener=events.append,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=False)
        tr1 = transports[0]

        # 1) Sliding input_transcript stop phrase split across fragments ("别" + "动") interrupts active task
        tok = bridge.tasks.begin_task("active_phone_work")
        orch._direct_action_in_flight = True
        tr1.push_event(VoiceEvent(kind="input_transcript", text="好了别", detail={"finished": False}))
        await asyncio.sleep(0.02)
        assert tok.is_cancelled is False
        tr1.push_event(VoiceEvent(kind="input_transcript", text="动", detail={"finished": False}))
        await asyncio.sleep(0.03)
        assert tok.is_cancelled is True
        orch._direct_action_in_flight = False

        # 2) Background notice arriving during SPEAKING is queued, NOT sent mid-turn, then flushed on turn_complete
        tr1.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 50))
        await asyncio.sleep(0.03)
        assert orch.state == AssistantState.SPEAKING
        await orch._notify_live_background("[系统通知·后台任务完成] 测试结果")
        assert len(tr1.sent_text_turns) == 0  # queued!

        tr1.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.04)
        assert len(tr1.sent_text_turns) == 1
        assert "测试结果" in tr1.sent_text_turns[0]

        # 3) goAway triggers transparent reconnect with saved sessionResumption handle
        tr1.push_event(
            VoiceEvent(
                kind="session_resumption_update",
                detail={"handle": "resume_handle_777", "resumable": True},
            )
        )
        tr1.push_event(VoiceEvent(kind="go_away", detail={"timeLeft": "30s"}))
        await asyncio.sleep(0.08)
        assert len(transports) == 2
        assert transports[1].connect_resumption_handles == ["resume_handle_777"]
        assert orch.is_session_active is True
        assert orch.state != AssistantState.SLEEP_KWS
        assert orch.metrics["resumptions_completed"] == 1
        assert tr1.close_called >= 1

        # 4) Slow direct hand-eye call (`phone_scroll_find`) does NOT block `_recv_loop`:
        # `tool_call_cancellation` preempts it immediately and suppresses stale toolResponse!
        tr2 = transports[1]
        tr2.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_sf_slow", name="phone_scroll_find", args={"text": "电池"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert orch._direct_action_in_flight is True
        tr2.push_event(VoiceEvent(kind="tool_call_cancellation", cancelled_ids=("c_sf_slow",)))
        await asyncio.sleep(0.10)
        assert orch._direct_action_in_flight is False
        assert not any(r["id"] == "c_sf_slow" for batch in tr2.sent_tool_responses for r in batch)

        await orch.shutdown()

    asyncio.run(_run())
