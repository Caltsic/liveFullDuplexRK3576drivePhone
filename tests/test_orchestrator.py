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
        await asyncio.sleep(0.05)
        # Live finishes acknowledging task start before queued background confirmation notice flushes
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 20))
        tr.push_event(VoiceEvent(kind="turn_complete"))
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
        await asyncio.sleep(0.05)
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 20))
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.1)
        assert slow.resumed_tokens == ["tok_pay_42"]
        assert any("[执行回调·task_agent·completed]" in t for t in tr.sent_text_turns)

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


def test_orchestrator_regressions_h2_h3_h5_m2_m3_m4() -> None:
    """Regressions for H2 (batch short-circuit + re-block), H3 (interrupt/TTL vision resume), H5 (goAway failure teardown), M2 (model_speaking notice queue + extended speech flush), M3 (counter & subturn), M4 (stop-phrase negation)."""

    class _CountingPhoneCtrl(FakePhoneCtrl):
        def __init__(self) -> None:
            self.taps: list[dict[str, Any]] = []
            self.reblock_once = False

        def tap(self, **kwargs: Any) -> dict[str, Any]:
            self.taps.append(dict(kwargs))
            if kwargs.get("text") == "二次校验":
                if self.reblock_once and kwargs.get("confirm_token") == "tok_dir_1":
                    self.reblock_once = False

                    class _Guard2(RuntimeError):
                        code = "confirmation_required"
                        confirmation = {
                            "confirm_token": "tok_dir_2",
                            "action_summary": "tap:text:二次校验(step2)",
                            "reasons": ["second_step"],
                            "risk_level": "critical",
                            "expires_in_sec": 60.0,
                        }

                    raise _Guard2("second guard")
                if kwargs.get("confirm_token") not in ("tok_dir_1", "tok_dir_2"):
                    class _Guard1(RuntimeError):
                        code = "confirmation_required"
                        confirmation = {
                            "confirm_token": "tok_dir_1",
                            "action_summary": "tap:text:二次校验",
                            "reasons": ["first_step"],
                            "risk_level": "critical",
                            "expires_in_sec": 60.0,
                        }

                    raise _Guard1("first guard")
                return {"ok": True, "action": "tap", "point": [100, 200], "text": kwargs.get("text")}
            return super().tap(**kwargs)

    async def _run() -> None:
        # --- Part A: H2 (batch short-circuit + nested re-block), H3 (interrupt + TTL), M2, M3, M4 ---
        tr = FakeVoiceTransport()
        audio = NullAudioIO(record_playback=True)
        ctrl = _CountingPhoneCtrl()
        ctrl.reblock_once = True
        bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())
        slow = FakeSlowBrain(bridge)
        vsrc = _FakeVideoSource()
        vcfg = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.03)
        streamer = PhoneScreenStreamer(VideoSourceMux(vsrc), vcfg)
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
            vision_streamer=streamer,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=True)

        # H2: Multi-call batch [blocked_tap, innocent_tap] MUST short-circuit innocent_tap
        # while still returning functionResponses for BOTH call_ids!
        taps_before = len(ctrl.taps)
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(call_id="c_blk", name="phone_tap", args={"text": "二次校验"}),
                    ToolCallItem(call_id="c_after", name="phone_tap", args={"text": "蓝牙"}),
                ),
            )
        )
        await asyncio.sleep(0.08)
        assert len(ctrl.taps) == taps_before + 1  # second tap NEVER ran!
        assert orch.state == AssistantState.NEED_CONFIRM
        assert streamer.is_paused is True
        batch_resp = tr.sent_tool_responses[-1]
        assert [r["id"] for r in batch_resp] == ["c_blk", "c_after"]
        assert batch_resp[0]["scheduling"] == "INTERRUPT"
        assert batch_resp[1]["response"]["error"] == "aborted_pending_confirmation"

        # H2: Approving tok_dir_1 triggers nested guard block (tok_dir_2) -> vision MUST stay paused & scheduling=INTERRUPT!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(
                        call_id="c_app1",
                        name="phone_confirm_action",
                        args={"decision": "approve", "confirm_token": "tok_dir_1"},
                    ),
                ),
            )
        )
        await asyncio.sleep(0.08)
        assert orch.state == AssistantState.NEED_CONFIRM
        assert streamer.is_paused is True
        assert tr.sent_tool_responses[-1][0]["response"]["need_confirm"] is True
        assert tr.sent_tool_responses[-1][0]["scheduling"] == "INTERRUPT"

        # H3: interrupt_all() MUST clear pending confirmation and resume paused vision!
        await orch.interrupt_all(reason="test_cancel_confirm")
        assert bridge.pending_confirmation is None
        assert streamer.is_paused is False
        assert orch.state == AssistantState.LISTENING

        # H3: Expired NEED_CONFIRM TTL MUST resume vision and exit NEED_CONFIRM!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_exp", name="phone_tap", args={"text": "立刻付款"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert orch.state == AssistantState.NEED_CONFIRM and streamer.is_paused is True
        # Force expiry of pending confirmation
        from dataclasses import replace as _dc_replace

        assert bridge._pending_confirmation is not None
        bridge._pending_confirmation = _dc_replace(bridge._pending_confirmation, expires_at=0.0)
        # Trigger watchdog check via short wait (loop polls every 1s)
        await asyncio.sleep(1.15)
        assert bridge.pending_confirmation is None
        assert streamer.is_paused is False
        assert orch.state == AssistantState.LISTENING

        # M4: Negated/question stop phrases MUST NOT trigger interrupt; real stop phrases MUST!
        tok = bridge.tasks.begin_task("m4_test")
        orch._direct_action_in_flight = True
        tr.push_event(VoiceEvent(kind="input_transcript", text="千万别停下", detail={"finished": True}))
        await asyncio.sleep(0.03)
        assert tok.is_cancelled is False
        tr.push_event(VoiceEvent(kind="input_transcript", text="帮我看看怎么取消", detail={"finished": True}))
        await asyncio.sleep(0.03)
        assert tok.is_cancelled is False
        tr.push_event(VoiceEvent(kind="input_transcript", text="好了，先停下", detail={"finished": True}))
        await asyncio.sleep(0.03)
        assert tok.is_cancelled is True
        orch._direct_action_in_flight = False

        # M2: Background notice arriving while _model_speaking=True MUST queue even if state became NEED_CONFIRM!
        tr.sent_text_turns.clear()
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 20))
        await asyncio.sleep(0.03)
        assert orch._model_speaking is True
        await orch._set_state(AssistantState.NEED_CONFIRM, reason="sim_slow_confirm_mid_speech")
        await orch._notify_live_background("[系统通知·需要用户二次确认] 测试排队")
        assert len(tr.sent_text_turns) == 0  # queued because _model_speaking is True!
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.04)
        assert len(tr.sent_text_turns) == 1
        assert "测试排队" in tr.sent_text_turns[0]

        # M3: NON_BLOCKING tool whose 0-audio sub-turn already arrived MUST NOT swallow the real turn_complete!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_m3", name="phone_get_status", args={}),),
            )
        )
        await asyncio.sleep(0.04)
        # First turn_complete (0 audio) is suppressed as sub-turn; second turn_complete with audio finishes turn!
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.02)
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x02\x03" * 20))
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.04)
        assert orch._model_speaking is False
        assert orch.state == AssistantState.LISTENING

        await orch.shutdown()

        # --- Part B: H5 (goAway reconnect failure after old transport died tears down cleanly, no zombie session!) ---
        class _FailConnectTransport(FakeVoiceTransport):
            async def connect(self, **kwargs: Any) -> None:
                raise RuntimeError("upstream refused reconnect")

        tr_live = FakeVoiceTransport()
        call_n = 0

        def _factory_fail() -> FakeVoiceTransport:
            nonlocal call_n
            call_n += 1
            return tr_live if call_n == 1 else _FailConnectTransport()

        orch2 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null"),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=_factory_fail,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch2.start()
        await orch2.open_session(start_capture=False, start_vision=False)
        tr_live.push_event(VoiceEvent(kind="session_resumption_update", detail={"handle": "h_fail", "resumable": True}))
        tr_live.push_event(VoiceEvent(kind="go_away", detail={"timeLeft": "1s"}))
        # Simulate old transport closing while reconnect fails
        await tr_live.close()
        await asyncio.sleep(0.12)
        assert orch2.is_session_active is False
        assert orch2.state == AssistantState.SLEEP_KWS
        await orch2.shutdown()

    asyncio.run(_run())


def test_orchestrator_r2_confirm_exception_and_l1_hardening() -> None:
    """Regressions for R2-H1 (confirm replay exception must resume vision, restore state, and send toolResponse) and R2-L1 (awaiting_tool_followup gating + farewell interrupt)."""

    class _ExplodingFastPath(FakeFastPath):
        def execute(self, command: str, *, confirm_token: str | None = None, cancel_token: Any = None):
            if command == "打开支付宝" and confirm_token is None:
                class _G(RuntimeError):
                    code = "confirmation_required"
                    confirmation = {
                        "confirm_token": "tok_fp_boom",
                        "action_summary": "launch:alipay",
                        "reasons": ["sensitive_package"],
                        "risk_level": "high",
                        "expires_in_sec": 60.0,
                    }

                raise _G("blocked fastpath")
            if command == "打开支付宝" and confirm_token == "tok_fp_boom":
                raise RuntimeError("adb disconnected during replay")
            return super().execute(command, confirm_token=confirm_token, cancel_token=cancel_token)

    async def _run() -> None:
        tr = FakeVoiceTransport()
        audio = NullAudioIO(record_playback=True)
        bridge = PhoneBridge(controller=FakePhoneCtrl(), fastpath=_ExplodingFastPath())
        vsrc = _FakeVideoSource()
        vcfg = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.03)
        streamer = PhoneScreenStreamer(VideoSourceMux(vsrc), vcfg)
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
            vision_streamer=streamer,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=True)

        # R2-H1: Fastpath confirm replay raises RuntimeError -> MUST NOT drop toolResponse or wedge vision/state!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_fp_blk", name="phone_quick_action", args={"command": "打开支付宝"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert orch.state == AssistantState.NEED_CONFIRM
        assert streamer.is_paused is True

        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(
                        call_id="c_fp_app",
                        name="phone_confirm_action",
                        args={"decision": "approve", "confirm_token": "tok_fp_boom"},
                    ),
                ),
            )
        )
        await asyncio.sleep(0.08)
        assert orch.state == AssistantState.LISTENING
        assert streamer.is_paused is False
        last_batch = tr.sent_tool_responses[-1]
        assert last_batch[0]["id"] == "c_fp_app"
        assert last_batch[0]["response"]["ok"] is False
        assert last_batch[0]["response"]["decision"] == "approved_error"

        # R2-L1 (2): Background notice queued while _awaiting_tool_followup is True, flushed on turn_complete
        tr.sent_text_turns.clear()
        orch._awaiting_tool_followup = True
        await orch._notify_live_background("[系统通知] 等待工具回复期间排队")
        assert len(tr.sent_text_turns) == 0
        tr.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 10))
        tr.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.04)
        assert len(tr.sent_text_turns) == 1
        assert "等待工具回复期间排队" in tr.sent_text_turns[0]

        # R2-L1 (4): interrupt_all() during farewell (_ending_session=True) MUST NOT unpause vision!
        orch._ending_session = True
        streamer.pause()
        await orch.interrupt_all(reason="farewell_barge")
        assert streamer.is_paused is True
        orch._ending_session = False

        await orch.shutdown()

    asyncio.run(_run())


def test_orchestrator_reviewer2_regressions() -> None:
    """Regressions for Reviewer 2 #3 (cancel direct tokens on close/shutdown), #4 (goAway during SPEAKING + lock-free connect), #6 (clear PendingConfirmation on close), #7 (approve failed replay ok/refresh + _slow_bg_call_id), #9 (no scheduling on aborted end_voice_session)."""

    class _ProbeCtrl(FakePhoneCtrl):
        def __init__(self) -> None:
            self.seen_tokens: list[Any] = []
            self.stale_on_replay = False

        def scroll_find(self, **kwargs: Any) -> dict[str, Any]:
            self.seen_tokens.append(kwargs.get("cancel_token"))
            return super().scroll_find(**kwargs)

        def tap(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("text") == "立刻付款" and kwargs.get("confirm_token") == "tok_dir_99" and self.stale_on_replay:
                class _Stale(RuntimeError):
                    code = "stale_element"

                raise _Stale("element vanished before approval")
            return super().tap(**kwargs)

    async def _run() -> None:
        # --- Part 1: #3 (direct token cancel on close_session), #6 (PendingConfirmation cleared on close), #7 (stale replay ok=False + refresh), #9 (no scheduling on aborted end_voice_session) ---
        tr = FakeVoiceTransport()
        audio = NullAudioIO(record_playback=True)
        ctrl = _ProbeCtrl()
        ctrl.stale_on_replay = True
        bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())
        slow = FakeSlowBrain(bridge)
        vsrc = _FakeVideoSource()
        vcfg = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.03)
        streamer = PhoneScreenStreamer(VideoSourceMux(vsrc), vcfg)
        cfg = AppConfig(
            live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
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
            vision_streamer=streamer,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=True)

        # #9 + #7: Batch [blocked tap, end_voice_session] -> end_voice_session aborted WITHOUT scheduling;
        # then approving tok_dir_99 hits stale_element -> top-level ok=False AND refreshed frame pushed!
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(call_id="c_b1", name="phone_tap", args={"text": "立刻付款"}),
                    ToolCallItem(call_id="c_end_skip", name="end_voice_session", args={"reason": "bye"}),
                ),
            )
        )
        await asyncio.sleep(0.08)
        resp_batch = tr.sent_tool_responses[-1]
        assert resp_batch[1]["id"] == "c_end_skip"
        assert resp_batch[1]["response"]["error"] == "aborted_pending_confirmation"
        assert "scheduling" not in resp_batch[1]

        frames_before = len(tr.sent_video_frames)
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(
                        call_id="c_app_stale",
                        name="phone_confirm_action",
                        args={"decision": "approve", "confirm_token": "tok_dir_99"},
                    ),
                ),
            )
        )
        await asyncio.sleep(0.08)
        app_resp = tr.sent_tool_responses[-1][0]["response"]
        assert app_resp["ok"] is False
        assert app_resp["result"]["needs_frame_refresh"] is True
        assert app_resp["result"]["refreshed_frame_pushed"] is True
        assert len(tr.sent_video_frames) == frames_before + 1

        # #6: Session closed while in NEED_CONFIRM MUST clear PendingConfirmation so Session 2 stays LISTENING
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_b2", name="phone_tap", args={"text": "立刻付款"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert bridge.pending_confirmation is not None
        await orch.close_session(reason="ui_sleep")
        assert bridge.pending_confirmation is None

        # #3: In-flight direct scroll_find token MUST be cancelled on close_session()
        tr_s2 = FakeVoiceTransport()
        orch._transport_factory = lambda: tr_s2
        await orch.open_session(start_capture=False, start_vision=False)
        tr_s2.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.03)
        assert orch.state == AssistantState.LISTENING

        tr_s2.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_sf_close", name="phone_scroll_find", args={"text": "电池"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert len(ctrl.seen_tokens) == 1
        tok_sf = ctrl.seen_tokens[0]
        assert tok_sf.is_cancelled is False
        await orch.close_session(reason="user_sleep")
        assert tok_sf.is_cancelled is True
        await orch.shutdown()

        # --- Part 2: #4a (goAway during SPEAKING transitions out of SPEAKING & flushes queued bg notice!) ---
        transports: list[FakeVoiceTransport] = []

        def _f_goaway() -> FakeVoiceTransport:
            t = FakeVoiceTransport()
            transports.append(t)
            return t

        audio2 = NullAudioIO(record_playback=True)
        orch2 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null"),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=_f_goaway,
            audio_io=audio2,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch2.start()
        await orch2.open_session(start_capture=False, start_vision=False)
        tr1 = transports[0]
        tr1.push_event(VoiceEvent(kind="session_resumption_update", detail={"handle": "h_speak", "resumable": True}))
        tr1.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 50))
        await asyncio.sleep(0.04)
        assert orch2.state == AssistantState.SPEAKING
        await orch2._notify_live_background("[系统通知·后台任务完成] 说话中途重连")
        assert len(tr1.sent_text_turns) == 0

        tr1.push_event(VoiceEvent(kind="go_away", detail={"timeLeft": "5s"}))
        await asyncio.sleep(0.10)
        assert len(transports) == 2
        assert orch2.state == AssistantState.LISTENING
        assert orch2.metrics["resumptions_completed"] == 1
        assert audio2.flushed_count >= 1
        assert len(transports[1].sent_text_turns) == 1
        assert "说话中途重连" in transports[1].sent_text_turns[0]
        await orch2.shutdown()

        # --- Part 3: #4b (close_session while goAway connect() is slow MUST NOT block on _session_lock or spawn zombies!) ---
        connect_started = asyncio.Event()
        release_connect = asyncio.Event()

        class _SlowReconnectTransport(FakeVoiceTransport):
            async def connect(self, **kwargs: Any) -> None:
                connect_started.set()
                await release_connect.wait()
                await super().connect(**kwargs)

        t_init = FakeVoiceTransport()
        t_slow = _SlowReconnectTransport()
        seq_n = 0

        def _f_slow() -> FakeVoiceTransport:
            nonlocal seq_n
            seq_n += 1
            return t_init if seq_n == 1 else t_slow

        orch3 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null"),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=_f_slow,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch3.start()
        await orch3.open_session(start_capture=False, start_vision=False)
        t_init.push_event(VoiceEvent(kind="session_resumption_update", detail={"handle": "h_slow", "resumable": True}))
        t_init.push_event(VoiceEvent(kind="go_away", detail={"timeLeft": "5s"}))
        await asyncio.wait_for(connect_started.wait(), timeout=1.0)
        # close_session MUST complete promptly without waiting for release_connect!
        await asyncio.wait_for(orch3.close_session(reason="fast_close_during_goaway"), timeout=1.0)
        release_connect.set()
        await asyncio.sleep(0.05)
        assert orch3.is_session_active is False
        assert orch3.state == AssistantState.SLEEP_KWS
        await orch3.shutdown()

        # --- Part 4: end_voice_session racing with in-flight goAway connect MUST close stale new_transport (zero socket leak!) ---
        connect_started4 = asyncio.Event()
        release_connect4 = asyncio.Event()

        class _SlowReconnectTransport4(FakeVoiceTransport):
            async def connect(self, **kwargs: Any) -> None:
                connect_started4.set()
                await release_connect4.wait()
                await super().connect(**kwargs)

        t_init4 = FakeVoiceTransport()
        t_stale4 = _SlowReconnectTransport4()
        seq4 = 0

        def _f_slow4() -> FakeVoiceTransport:
            nonlocal seq4
            seq4 += 1
            return t_init4 if seq4 == 1 else t_stale4

        orch4 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0, enable_session_resumption=True),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null"),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=_f_slow4,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch4.start()
        await orch4.open_session(start_capture=False, start_vision=False)
        t_init4.push_event(VoiceEvent(kind="session_resumption_update", detail={"handle": "h_end_race", "resumable": True}))
        t_init4.push_event(VoiceEvent(kind="go_away", detail={"timeLeft": "5s"}))
        await asyncio.wait_for(connect_started4.wait(), timeout=1.0)
        # end_voice_session arrives while connect() is in flight -> sets _ending_session = True
        t_init4.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_end_race", name="end_voice_session", args={"reason": "bye"}),),
            )
        )
        await asyncio.sleep(0.05)
        assert orch4._ending_session is True
        release_connect4.set()
        await asyncio.sleep(0.08)
        assert t_stale4.close_called >= 1
        assert t_stale4.is_connected is False
        await orch4.shutdown()

    asyncio.run(_run())


def test_orchestrator_bt_hfp_auto_lock_reconnect_and_live_capture_recovery() -> None:
    """PR #2: BT HFP mSBC auto-lock on wake, resilient live capture recovery on BT drop, and stop_playback on standby."""
    import json
    from tspi_live.audio_io import AudioIO
    from tspi_live.bluetooth_audio import BluetoothAudioManager

    class _FakeLiveAudioIO(AudioIO):
        def __init__(self) -> None:
            super().__init__(AudioConfig(backend="pipewire"))
            self.rebinds: list[tuple[str | None, str | None, bool]] = []
            self.warmups = 0
            self.stops = 0
            self.capture_opens = 0
            self._drop_first_stream = True
            self._release_second = asyncio.Event()

        @property
        def is_live_stream(self) -> bool:
            return True

        async def warm_up_playback(self) -> None:
            self.warmups += 1

        async def stop_playback(self) -> None:
            self.stops += 1

        async def rebind_devices(
            self,
            *,
            capture_device: str | None = None,
            playback_device: str | None = None,
            force_restart: bool = False,
        ) -> None:
            self.rebinds.append((capture_device, playback_device, force_restart))
            if force_restart:
                self._release_second.set()

        async def capture_frames(self) -> AsyncIterator[bytes]:
            self.capture_opens += 1
            yield b"\x10\x00" * 640
            if self._drop_first_stream:
                self._drop_first_stream = False
                return  # Simulate sudden BT HFP stream drop!
            await self._release_second.wait()
            yield b"\x20\x00" * 640
            await asyncio.sleep(5.0)

        async def play_chunk(self, pcm_24k: bytes) -> None:
            return None

        async def flush_playback(self) -> int:
            return 0

        async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
            return True

        async def close(self) -> None:
            return None

    async def _run() -> None:
        bt_state = {"connected": True, "hfp": False}

        def _dump() -> str:
            if not bt_state["connected"]:
                return json.dumps([])
            prof = {"index": 261, "name": "headset-head-unit-msbc"} if bt_state["hfp"] else {"index": 5, "name": "a2dp-sink-sbc"}
            objs: list[dict[str, Any]] = [
                {
                    "id": 91,
                    "type": "PipeWire:Interface:Device",
                    "info": {
                        "props": {
                            "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                            "device.description": "Arctis Nova 3P Wireless",
                            "api.bluez5.address": "20:AF:1B:4D:42:DC",
                        },
                        "params": {
                            "Profile": [prof],
                            "EnumProfile": [
                                {"index": 5, "name": "a2dp-sink-sbc", "available": "yes"},
                                {"index": 261, "name": "headset-head-unit-msbc", "available": "yes"},
                            ],
                        },
                    },
                },
                {
                    "id": 96,
                    "type": "PipeWire:Interface:Node",
                    "info": {"props": {"node.name": "bluez_output.20_AF_1B_4D_42_DC.1", "media.class": "Audio/Sink", "device.id": 91, "api.bluez5.codec": "msbc" if bt_state["hfp"] else "sbc"}},
                },
            ]
            if bt_state["hfp"]:
                objs.append(
                    {
                        "id": 95,
                        "type": "PipeWire:Interface:Node",
                        "info": {"props": {"node.name": "bluez_input.20_AF_1B_4D_42_DC.0", "media.class": "Audio/Source", "device.id": 91, "api.bluez5.codec": "msbc"}},
                    }
                )
            return json.dumps(objs)

        async def _fake_bt_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd == ["pw-dump"]:
                return (0, _dump(), "")
            if cmd[:2] == ["wpctl", "set-profile"]:
                bt_state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["wpctl", "set-default"]:
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                bt_state["connected"] = True
                bt_state["hfp"] = False
                return (0, "Connection successful", "")
            return (1, "", "err")

        tr = FakeVoiceTransport()
        audio = _FakeLiveAudioIO()
        bt_mgr = BluetoothAudioManager(reconnect_interval_sec=0.2, cmd_runner=_fake_bt_cmd)
        ev_types: list[str] = []
        cfg = AppConfig(
            live=LiveConfig(token="fake", idle_timeout_sec=60.0),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", bt_auto_hfp=True, bt_auto_reconnect=True),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(
            cfg,
            transport_factory=lambda: tr,
            audio_io=audio,
            bt_audio=bt_mgr,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
            event_listener=lambda e: ev_types.append(e.type),
        )
        await orch.start()
        await orch.open_session(start_capture=True, start_vision=False)

        assert "bt_audio_ready" in ev_types
        assert audio.warmups >= 1
        assert audio.rebinds[0] == ("bluez_input.20_AF_1B_4D_42_DC.0", "bluez_output.20_AF_1B_4D_42_DC.1", False)

        # Simulate BT headset disconnecting mid-session -> monitor reconnects & capture loop recovers without closing session!
        bt_state["connected"] = False
        bt_state["hfp"] = False
        await asyncio.sleep(0.85)
        assert orch.is_session_active is True
        assert "bt_audio_disconnected" in ev_types
        assert "bt_audio_reconnected" in ev_types
        assert orch.metrics["bt_disconnects"] >= 1
        assert orch.metrics["bt_reconnects"] >= 1
        assert orch.metrics["audio_capture_restarts"] >= 1
        assert audio.capture_opens >= 2
        assert audio.rebinds[-1][2] is True  # force_restart=True on reconnect!

        # Closing session stops persistent playback & BT monitor cleanly
        await orch.close_session(reason="test_done")
        assert audio.stops >= 1
        assert bt_mgr._monitor_task is None
        await orch.shutdown()

    asyncio.run(_run())


def test_orchestrator_pr2_r1_regressions_aclosing_lock_free_bt_prep_and_device_reset() -> None:
    """Regressions for Reviewer 1 #1 (aclosing awaits capture_frames finally on close_session), #4 (BT prep does not hold _session_lock), #7 (BT absent resets devices to config defaults), #8d (BT reconnect during goAway)."""
    from tspi_live.audio_io import AudioIO, _UNSET
    from tspi_live.bluetooth_audio import BluetoothAudioDevice, BluetoothAudioManager

    class _SlowFinallyAudioIO(AudioIO):
        def __init__(self) -> None:
            super().__init__(AudioConfig(backend="pipewire"))
            self.finally_done = False
            self.rebinds: list[tuple[Any, Any, bool]] = []
            self.stop_capture_calls = 0

        @property
        def is_live_stream(self) -> bool:
            return True

        async def stop_capture(self) -> None:
            self.stop_capture_calls += 1

        async def rebind_devices(
            self,
            *,
            capture_device: str | None = _UNSET,
            playback_device: str | None = _UNSET,
            force_restart: bool = False,
        ) -> None:
            self.rebinds.append((capture_device, playback_device, force_restart))

        async def capture_frames(self) -> AsyncIterator[bytes]:
            try:
                while True:
                    yield b"\x00\x00" * 320
                    await asyncio.sleep(0.02)
            finally:
                await asyncio.sleep(0.08)
                self.finally_done = True

        async def play_chunk(self, pcm_24k: bytes) -> None:
            return None

        async def flush_playback(self) -> int:
            return 0

        async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
            return True

        async def close(self) -> None:
            return None

    async def _run() -> None:
        # #1 + #7 + #8d: Slow capture_frames finally MUST finish before close_session returns;
        # absent BT resets devices to None; BT reconnect during _reconnecting=True still rebinds!
        audio = _SlowFinallyAudioIO()

        async def _empty_bt(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            return (0, "[]", "")

        bt_mgr = BluetoothAudioManager(cmd_runner=_empty_bt)
        tr = FakeVoiceTransport()
        orch = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="pipewire", bt_auto_hfp=True),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: tr,
            audio_io=audio,
            bt_audio=bt_mgr,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch.start()
        await orch.open_session(start_capture=True, start_vision=False)
        # #7: No BT headset found -> explicitly reset capture/playback devices to config defaults (None, None)
        assert audio.rebinds[-1] == (None, None, False)
        await asyncio.sleep(0.05)

        # #8d: BT reconnect arriving while goAway `_reconnecting=True` still rebinds!
        orch._reconnecting = True
        fake_dev = BluetoothAudioDevice(
            card_id=91,
            card_name="bluez_card.20_AF_1B_4D_42_DC",
            mac="20:AF:1B:4D:42:DC",
            description="Nova 3P",
            active_profile="headset-head-unit-msbc",
            sink_id=96,
            sink_name="bluez_output.20_AF_1B_4D_42_DC.1",
            sink_codec="msbc",
            source_id=95,
            source_name="bluez_input.20_AF_1B_4D_42_DC.0",
            source_codec="msbc",
        )
        await orch._on_bt_audio_reconnected(fake_dev)
        assert audio.rebinds[-1] == ("bluez_input.20_AF_1B_4D_42_DC.0", "bluez_output.20_AF_1B_4D_42_DC.1", True)
        orch._reconnecting = False

        # #1: close_session() MUST synchronously await capture_frames() async finally + stop_capture()
        await orch.close_session(reason="test_aclosing")
        assert audio.finally_done is True
        assert audio.stop_capture_calls >= 1
        await orch.shutdown()

        # #4: Slow BT ensure_hfp_duplex() during open_session MUST NOT block shutdown() on _session_lock!
        bt_started = asyncio.Event()
        bt_release = asyncio.Event()

        async def _slow_bt(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            bt_started.set()
            await bt_release.wait()
            return (0, "[]", "")

        orch2 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="pipewire", bt_auto_hfp=True),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: FakeVoiceTransport(),
            audio_io=NullAudioIO(),
            bt_audio=BluetoothAudioManager(cmd_runner=_slow_bt),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch2.start()
        t_open = asyncio.create_task(orch2.open_session(start_capture=True, start_vision=False))
        await asyncio.wait_for(bt_started.wait(), timeout=1.0)
        # shutdown() MUST complete immediately without waiting for bt_release!
        await asyncio.wait_for(orch2.shutdown(), timeout=1.0)
        bt_release.set()
        await t_open
        assert orch2.is_session_active is False

        # Activation rollback: failure after warm_up_playback & transport.connect cleans up playback, transport, and state
        class _TrackWarmAudioIO(NullAudioIO):
            def __init__(self) -> None:
                super().__init__()
                self.warmed = 0
                self.stopped_playback = 0

            async def warm_up_playback(self) -> None:
                self.warmed += 1

            async def stop_playback(self) -> None:
                self.stopped_playback += 1

        class _ExplodingVision:
            def __init__(self) -> None:
                self.stopped = 0

            async def start(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("vision init failed")

            async def stop(self) -> None:
                self.stopped += 1

        tr_boom = FakeVoiceTransport()
        audio_boom = _TrackWarmAudioIO()
        vis_boom = _ExplodingVision()
        orch3 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null", bt_auto_hfp=False),
                vision=VisionConfig(enabled=True),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: tr_boom,
            audio_io=audio_boom,
            vision_streamer=vis_boom,  # type: ignore[arg-type]
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch3.start()
        try:
            await orch3.open_session(start_capture=True, start_vision=True)
            raise AssertionError("expected RuntimeError from vision.start")
        except RuntimeError as exc:
            assert "vision init failed" in str(exc)
        assert audio_boom.warmed == 1
        assert audio_boom.stopped_playback >= 1
        assert tr_boom.is_connected is False
        assert orch3.is_session_active is False
        assert orch3.state == AssistantState.SLEEP_KWS
        assert vis_boom.stopped >= 1
        await orch3.shutdown()

        # R2-2a: Cancelling open_session() while waiting on _session_lock MUST close connected transport!
        tr_cancel_created: list[FakeVoiceTransport] = []
        connect_enter = asyncio.Event()
        connect_release = asyncio.Event()

        class _GatedConnectTransport(FakeVoiceTransport):
            async def connect(self, **kwargs: Any) -> None:
                connect_enter.set()
                await connect_release.wait()
                await super().connect(**kwargs)

        def _factory_gated() -> FakeVoiceTransport:
            t = _GatedConnectTransport()
            tr_cancel_created.append(t)
            return t

        orch4 = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null", bt_auto_hfp=False),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=_factory_gated,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch4.start()
        t_open_lock = asyncio.create_task(orch4.open_session(start_capture=False, start_vision=False))
        await asyncio.wait_for(connect_enter.wait(), timeout=1.0)
        async with orch4._session_lock:
            connect_release.set()
            await asyncio.sleep(0.03)
            # Now transport.connect() succeeded and t_open_lock is waiting on _session_lock!
            assert len(tr_cancel_created) == 1
            assert tr_cancel_created[0].is_connected is True
            t_open_lock.cancel()
            await asyncio.sleep(0.02)
        try:
            await t_open_lock
        except asyncio.CancelledError:
            pass
        assert tr_cancel_created[0].is_connected is False
        assert orch4.is_session_active is False

        # R2-2b: close_session() during open_session() Phase 1 MUST abort Phase 2 (no zombie session!)
        tr_cancel_created.clear()
        connect_enter.clear()
        connect_release.clear()
        t_open_zombie = asyncio.create_task(orch4.open_session(start_capture=False, start_vision=False))
        await asyncio.wait_for(connect_enter.wait(), timeout=1.0)
        await orch4.close_session(reason="ui_sleep_during_open")
        connect_release.set()
        await t_open_zombie
        assert len(tr_cancel_created) == 1
        assert tr_cancel_created[0].is_connected is False
        assert orch4.is_session_active is False
        assert orch4.state == AssistantState.SLEEP_KWS
        await orch4.shutdown()

        # R2v2-#3a: Failed open_session rollback MUST restore _session_closed_evt so wait_session_closed() returns!
        assert await asyncio.wait_for(orch3.wait_session_closed(timeout_sec=0.5), timeout=0.6) is True

        # R2v2-#3b: Cancellation mid-warm_up_playback() MUST still call stop_playback()!
        warm_entered = asyncio.Event()
        warm_stopped = {"n": 0}

        class _SlowWarmAudioIO(NullAudioIO):
            async def warm_up_playback(self) -> None:
                warm_entered.set()
                await asyncio.sleep(5.0)

            async def stop_playback(self) -> None:
                warm_stopped["n"] += 1

        orch_w = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null", bt_auto_hfp=False),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: FakeVoiceTransport(),
            audio_io=_SlowWarmAudioIO(),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch_w.start()
        t_ow = asyncio.create_task(orch_w.open_session(start_capture=True, start_vision=False))
        await asyncio.wait_for(warm_entered.wait(), timeout=1.0)
        t_ow.cancel()
        try:
            await t_ow
        except asyncio.CancelledError:
            pass
        assert warm_stopped["n"] >= 1
        await orch_w.shutdown()

        # R2v2-#2: Concurrent open_session() calls serialize on _open_lock (1 connect, no second rebind!)
        conc_connects = {"n": 0}
        conc_rebinds: list[tuple[Any, Any]] = []
        c_enter = asyncio.Event()
        c_release = asyncio.Event()

        class _TrackRebindAudio(NullAudioIO):
            async def rebind_devices(
                self,
                *,
                capture_device: str | None = None,
                playback_device: str | None = None,
                force_restart: bool = False,
            ) -> None:
                conc_rebinds.append((capture_device, playback_device))

        class _SlowConcTransport(FakeVoiceTransport):
            async def connect(self, **kwargs: Any) -> None:
                conc_connects["n"] += 1
                c_enter.set()
                await c_release.wait()
                await super().connect(**kwargs)

        orch_conc = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="pipewire", bt_auto_hfp=True),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: _SlowConcTransport(),
            audio_io=_TrackRebindAudio(),
            bt_audio=BluetoothAudioManager(cmd_runner=_empty_bt),
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch_conc.start()
        t_a = asyncio.create_task(orch_conc.open_session(start_capture=True, start_vision=False))
        await asyncio.wait_for(c_enter.wait(), timeout=1.0)
        t_b = asyncio.create_task(orch_conc.open_session(start_capture=True, start_vision=False))
        await asyncio.sleep(0.03)
        c_release.set()
        await asyncio.gather(t_a, t_b)
        assert conc_connects["n"] == 1
        assert len(conc_rebinds) == 1
        await orch_conc.shutdown()

        # R2v2-#1 E2E: close_session() cancelling BT monitor mid-flush_playback(terminate=True) MUST NOT deadlock!
        from tspi_live.audio_io import PipeWireAudioIO

        rebind_entered = asyncio.Event()
        spawned_e2e = {"n": 0}

        class _E2EStdin:
            def write(self, data: bytes) -> None:
                return None

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                return None

            async def wait_closed(self) -> None:
                return None

        class _E2EProc:
            def __init__(self) -> None:
                self.stdin = _E2EStdin()
                self.returncode: int | None = None

            def terminate(self) -> None:
                return None

            def kill(self) -> None:
                self.returncode = -9

            async def wait(self) -> int:
                rebind_entered.set()
                await asyncio.sleep(0.12)
                self.returncode = 0
                return 0

        pw_e2e = PipeWireAudioIO(AudioConfig(backend="pipewire", persistent_playback=True))

        async def _spawn_e2e() -> Any:
            spawned_e2e["n"] += 1
            p = _E2EProc()
            pw_e2e._play_proc = p  # type: ignore[assignment]
            return p

        pw_e2e._spawn_play_proc = _spawn_e2e  # type: ignore[method-assign]

        async def _cmd_e2e(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            return (0, "[]", "")

        bt_e2e = BluetoothAudioManager(target_mac="20:AF:1B:4D:42:DC", reconnect_interval_sec=0.05, cmd_runner=_cmd_e2e)
        orch_e2e = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="pipewire", bt_auto_hfp=True, bt_device_mac="20:AF:1B:4D:42:DC"),
                vision=VisionConfig(enabled=False),
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: FakeVoiceTransport(),
            audio_io=pw_e2e,
            bt_audio=bt_e2e,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch_e2e.start()
        await orch_e2e.open_session(start_capture=False, start_vision=False)
        await pw_e2e.warm_up_playback()
        await asyncio.sleep(0.03)
        assert spawned_e2e["n"] == 1

        # Simulate monitor task mid-_on_bt_audio_reconnected -> rebind_devices(force_restart=True) -> flush_playback(terminate=True)
        async def _mon_rebind_loop() -> None:
            while True:
                await orch_e2e._on_bt_audio_reconnected(fake_dev)
                await asyncio.sleep(1.0)

        bt_e2e._monitor_task = asyncio.create_task(_mon_rebind_loop())
        await asyncio.wait_for(rebind_entered.wait(), timeout=1.0)
        # close_session() MUST stop_monitor without deadlocking & without warm_up_playback spawning a 2nd pw-play!
        await asyncio.wait_for(orch_e2e.close_session(reason="e2e_cancel_test"), timeout=1.5)
        assert orch_e2e._session_lock.locked() is False
        assert spawned_e2e["n"] == 1
        await orch_e2e.shutdown()

        # QoS: Successful phone_swipe while model already spoke returns SILENT (no duplicate chatter!),
        # and model audio start/turn_complete toggles vision.set_model_speaking cleanly!
        tr_qos = FakeVoiceTransport()
        vsrc_qos = _FakeVideoSource()
        vcfg_qos = VisionConfig(enabled=True, idle_fps=0.0, active_fps=2.0, pause_active_while_speaking=True)
        streamer_qos = PhoneScreenStreamer(VideoSourceMux(vsrc_qos), vcfg_qos)
        orch_qos = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null", bt_auto_hfp=False),
                vision=vcfg_qos,
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: tr_qos,
            audio_io=NullAudioIO(),
            vision_streamer=streamer_qos,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        await orch_qos.start()
        await orch_qos.open_session(start_capture=False, start_vision=True)
        # Model begins speaking -> vision speaking gate activates
        tr_qos.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 40))
        await asyncio.sleep(0.03)
        assert streamer_qos._model_speaking is True
        # Gesture called while speaking -> phone_swipe is SILENT, explicit silent=False & phone_tap stay WHEN_IDLE!
        tr_qos.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_swipe_silent", name="phone_swipe", args={"direction": "down"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert len(tr_qos.sent_tool_responses) >= 1
        resp_item = tr_qos.sent_tool_responses[-1][0]
        assert resp_item["id"] == "c_swipe_silent"
        assert resp_item.get("scheduling") == "SILENT"

        # MEDIUM-2a: Explicit silent=False on phone_swipe and speak-then-inspect phone_tap MUST stay WHEN_IDLE!
        tr_qos.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(
                    ToolCallItem(call_id="c_swipe_loud", name="phone_swipe", args={"direction": "up", "silent": False}),
                ),
            )
        )
        await asyncio.sleep(0.06)
        assert tr_qos.sent_tool_responses[-1][0]["id"] == "c_swipe_loud"
        assert tr_qos.sent_tool_responses[-1][0].get("scheduling") == "WHEN_IDLE"

        tr_qos.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_tap_inspect", name="phone_tap", args={"ref": 1}),),
            )
        )
        await asyncio.sleep(0.06)
        assert tr_qos.sent_tool_responses[-1][0]["id"] == "c_tap_inspect"
        assert tr_qos.sent_tool_responses[-1][0].get("scheduling") == "WHEN_IDLE"

        # HIGH-2: interrupt_all() MUST clear vision._model_speaking and _turn_saw_audio!
        assert streamer_qos._model_speaking is True
        assert orch_qos._turn_saw_audio is True
        await orch_qos.interrupt_all(reason="asr_barge_in_stop")
        assert streamer_qos._model_speaking is False
        assert orch_qos._turn_saw_audio is False
        # Next turn's silent-start phone_swipe MUST NOT inherit stale _turn_saw_audio=True!
        tr_qos.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_swipe_post_int", name="phone_swipe", args={"direction": "down"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert tr_qos.sent_tool_responses[-1][0]["id"] == "c_swipe_post_int"
        assert tr_qos.sent_tool_responses[-1][0].get("scheduling") == "WHEN_IDLE"

        # MEDIUM-2b: phone_quick_action MUST invoke vision begin_action / end_action!
        qa_actions = {"begin": 0, "end": 0}
        orig_begin = streamer_qos.begin_action
        orig_end = streamer_qos.end_action

        def _spy_begin() -> None:
            qa_actions["begin"] += 1
            orig_begin()

        def _spy_end() -> None:
            qa_actions["end"] += 1
            orig_end()

        streamer_qos.begin_action = _spy_begin  # type: ignore[method-assign]
        streamer_qos.end_action = _spy_end  # type: ignore[method-assign]
        tr_qos.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_qa_vis", name="phone_quick_action", args={"command": "返回"}),),
            )
        )
        await asyncio.sleep(0.06)
        assert qa_actions["begin"] >= 1 and qa_actions["end"] >= 1

        # turn_complete clears vision speaking gate AND notifies audio.mark_turn_complete()
        # (while suppressed 0-audio sub-turn turn_complete after tool_call does NOT!)
        turn_complete_marks = {"n": 0}
        orig_mark = orch_qos.audio.mark_turn_complete

        async def _spy_mark_turn_complete() -> None:
            turn_complete_marks["n"] += 1
            await orig_mark()

        orch_qos.audio.mark_turn_complete = _spy_mark_turn_complete  # type: ignore[method-assign]
        tr_qos.push_event(VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x02" * 40))
        await asyncio.sleep(0.03)
        assert streamer_qos._model_speaking is True
        tr_qos.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.03)
        assert streamer_qos._model_speaking is False
        assert turn_complete_marks["n"] == 1
        # Suppressed sub-turn turn_complete (0 audio after tool_call) MUST NOT call mark_turn_complete()
        orch_qos._awaiting_tool_followup = True
        orch_qos._saw_post_tool_content = False
        orch_qos._model_speaking = False
        tr_qos.push_event(VoiceEvent(kind="turn_complete"))
        await asyncio.sleep(0.03)
        assert turn_complete_marks["n"] == 1
        await orch_qos.shutdown()

        # PR3-R2-M1: With a yielding UIEventBus client connected, _vision_end_action() MUST run AFTER
        # _set_state() & notify_action_completed() so _adaptive_loop never fires premature active_stream!
        class _YieldingUIClient:
            async def send_obj(self, obj: dict[str, Any]) -> bool:
                await asyncio.sleep(0.0)
                return True

            async def close(self) -> None:
                return None

        tr_coal = FakeVoiceTransport()
        vsrc_coal = _FakeVideoSource()
        vcfg_coal = VisionConfig(
            enabled=True,
            idle_fps=0.0,
            active_fps=2.0,  # 0.5s interval -> 0.75*interval = 0.375s
            active_burst_sec=3.0,
            post_swipe_delay_sec=0.10,
            post_action_cooldown_sec=0.80,
            dedup_identical_frames=False,
        )
        push_reasons: list[str] = []
        streamer_coal = PhoneScreenStreamer(VideoSourceMux(vsrc_coal), vcfg_coal)
        orig_push_coal = streamer_coal.push_now

        async def _spy_push_coal(*args: Any, **kwargs: Any) -> bool:
            push_reasons.append(str(kwargs.get("reason", "")))
            return await orig_push_coal(*args, **kwargs)

        streamer_coal.push_now = _spy_push_coal  # type: ignore[method-assign]
        orch_coal = DualBrainOrchestrator(
            AppConfig(
                live=LiveConfig(token="fake", idle_timeout_sec=60.0),
                slow_brain=SlowBrainConfig(api_key="fake"),
                audio=AudioConfig(backend="null", bt_auto_hfp=False),
                vision=vcfg_coal,
                ui_bus=UIBusConfig(enabled=False),
            ),
            transport_factory=lambda: tr_coal,
            audio_io=NullAudioIO(),
            vision_streamer=streamer_coal,
            phone_bridge=PhoneBridge(controller=FakePhoneCtrl(), fastpath=FakeFastPath()),
        )
        orch_coal.ui_bus._clients.add(_YieldingUIClient())  # type: ignore[arg-type]
        await orch_coal.start()
        await orch_coal.open_session(start_capture=False, start_vision=True)
        push_reasons.clear()
        streamer_coal.notify_user_speech()
        # Advance into the [0.75*interval, 1.0*interval] early-wake window (0.40s of 0.50s)
        await asyncio.sleep(0.40)
        tr_coal.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c_coal_swipe", name="phone_swipe", args={"direction": "down"}),),
            )
        )
        await asyncio.sleep(0.25)
        assert push_reasons == ["post_action:phone_swipe"], f"premature active_stream leaked: {push_reasons}"
        await orch_coal.shutdown()

    asyncio.run(_run())
