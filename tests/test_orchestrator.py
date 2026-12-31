"""End-to-end unit tests for `DualBrainOrchestrator` dual-loop, barge-in, guard confirm, hangup, and idle timeout."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Sequence

from tspi_live.audio_io import NullAudioIO
from tspi_live.config import AppConfig, AudioConfig, LiveConfig, SlowBrainConfig, UIBusConfig
from tspi_live.events import AssistantState, PendingConfirmation, ToolCallItem, UIEvent, VoiceEvent
from tspi_live.orchestrator import DualBrainOrchestrator
from tspi_live.phone_bridge import PhoneBridge
from tspi_live.slow_brain import HeliumSlowBrain, SlowBrainResult
from tspi_live.voice_transport import VoiceTransport


class FakeVoiceTransport(VoiceTransport):
    """Scriptable fake full-duplex `VoiceTransport` for deterministic orchestrator testing."""

    def __init__(self) -> None:
        self._connected = False
        self._queue: asyncio.Queue[VoiceEvent | None] = asyncio.Queue()
        self.sent_text_turns: list[str] = []
        self.sent_tool_responses: list[list[dict[str, Any]]] = []
        self.sent_audio_bytes: int = 0
        self.close_called: int = 0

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
    ) -> None:
        self._connected = True

    async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
        self.sent_audio_bytes += len(pcm_16k)

    async def send_audio_stream_end(self) -> None:
        return None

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
