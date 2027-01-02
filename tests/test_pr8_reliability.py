"""PR #8 regression tests: app alias resolution, TapAgent fail-fast, audio reliability, and slow-task correction guard."""

from __future__ import annotations

import asyncio
import struct
import time
from dataclasses import dataclass
from typing import Any

from tspi_live.audio_io import NullAudioIO, pcm16_peak_and_clips
from tspi_live.bluetooth_audio import (
    DEFAULT_AEC_SINK_NAME,
    DEFAULT_AEC_SOURCE_NAME,
    BluetoothAudioDevice,
    BluetoothAudioManager,
)
from tspi_live.cli import build_parser
from tspi_live.config import AppConfig, AudioConfig, LiveConfig, SlowBrainConfig, UIBusConfig, VisionConfig
from tspi_live.events import AssistantState, ToolCallItem, UIEvent, VoiceEvent
from tspi_live.execution_agents import TapAgent
from tspi_live.orchestrator import DualBrainOrchestrator
from tspi_live.phone_bridge import PhoneBridge, resolve_app_alias_candidates
from tspi_live.slow_brain import SlowBrainResult
from tspi_live.working_memory import SessionWorkingMemory


@dataclass
class _El:
    ref: int
    text: str = ""
    desc: str = ""
    res_id: str = ""
    cls: str = "android.widget.TextView"
    clickable: bool = True
    scrollable: bool = False
    editable: bool = False
    focused: bool = False
    password: bool = False
    bounds: tuple[int, int, int, int] = (100, 500, 900, 620)


@dataclass
class _State:
    package: str = "com.android.launcher"
    activity: str = ".Launcher"
    width: int = 1264
    height: int = 2780
    ime_visible: bool = False
    flag_secure: bool = False


@dataclass
class _Ui:
    elements: tuple[_El, ...]
    ui_epoch: int = 1
    ui_hash: str = "h1"


@dataclass
class _Shot:
    inline_base64: str = "AQID"
    width: int = 480
    height: int = 1056
    orig_width: int = 1264
    orig_height: int = 2780


@dataclass
class _Obs:
    state: _State
    ui: _Ui
    screenshot: _Shot | None = None


class _NoopFastPath:
    def match(self, text: str) -> Any:
        return None


class _FakeCtrl:
    def __init__(self, *, installed: list[str] | None = None) -> None:
        self.installed = list(installed or ["com.coloros.weather2", "com.android.settings", "com.xingin.xhs"])
        self.cur_state = _State()
        self.cur_elements: tuple[_El, ...] = (
            _El(ref=1, text="天气", bounds=(100, 400, 260, 560)),
            _El(ref=2, text="校园卡", bounds=(300, 400, 460, 560)),
            _El(ref=3, text="发布", bounds=(900, 2400, 1180, 2520)),
        )
        self.launched: list[str] = []
        self.stopped: list[str] = []
        self.tap_calls: list[dict[str, Any]] = []
        self.plan_calls: list[list[dict[str, Any]]] = []
        self.fail_launch_for: set[str] = set()
        self.fail_tap: bool = False
        self.epoch = 1

    def list_apps(self, **kw: Any) -> dict[str, Any]:
        return {"ok": True, "packages": list(self.installed)}

    def launch_app(self, app: str, **kw: Any) -> dict[str, Any]:
        self.launched.append(app)
        if app in self.fail_launch_for:
            return {"ok": False, "error": "launch_failed", "message": f"No activities found for {app}"}
        self.cur_state = _State(package=app)
        return {"ok": True, "package": app}

    def stop_app(self, app: str, **kw: Any) -> dict[str, Any]:
        self.stopped.append(app)
        return {"ok": True, "package": app}

    def run_plan(self, steps: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        self.plan_calls.append(steps)
        return {"ok": True, "steps": len(steps)}

    def tap(self, **kw: Any) -> dict[str, Any]:
        self.tap_calls.append(kw)
        if self.fail_tap:
            return {"ok": False, "error": "stale_epoch", "message": "ui_epoch changed"}
        self.epoch += 1
        return {"ok": True, "tap_xy": [200, 480], "screen_changed": True}

    def observe(self, **kw: Any) -> _Obs:
        self.epoch += 1
        shot = _Shot() if kw.get("include_screenshot", True) else None
        return _Obs(
            state=self.cur_state,
            ui=_Ui(elements=self.cur_elements, ui_epoch=self.epoch, ui_hash=f"h{self.epoch}"),
            screenshot=shot,
        )


class _RecordingSlowBrain:
    def __init__(self, summary: str = "已完成") -> None:
        self.summary = summary
        self.calls: list[dict[str, Any]] = []

    def run_task_sync(self, goal: str, **kw: Any) -> SlowBrainResult:
        self.calls.append({"goal": goal, **kw})
        return SlowBrainResult(
            status="completed",
            task_id="t_rec",
            goal=goal,
            model="gemini-helium-low",
            summary=self.summary,
            steps=1,
            elapsed_ms=10.0,
        )


def test_extended_app_alias_resolution_and_launcher_fallback() -> None:
    assert resolve_app_alias_candidates("天气")[0] == "com.coloros.weather2"
    assert resolve_app_alias_candidates("打开天气应用")[0] == "com.coloros.weather2"
    assert resolve_app_alias_candidates("小红书") == ("com.xingin.xhs",)
    assert resolve_app_alias_candidates("com.coloros.weather2") == ()

    # 1) Multi-candidate OEM alias selects actually installed package (MIUI vs ColorOS)
    ctrl_miui = _FakeCtrl(installed=["com.miui.weather2", "com.android.settings"])
    bridge_miui = PhoneBridge(controller=ctrl_miui, fastpath=_NoopFastPath())
    res_m = bridge_miui.execute_direct_tool_sync("phone_open_app", {"app": "天气"}, capture_post_screen=False)
    assert res_m["ok"] is True
    assert ctrl_miui.launched[-1] == "com.miui.weather2"

    # 2) ColorOS phone_open_app, phone_app(launch/stop), and phone_plan(op=launch) all resolve Chinese alias
    ctrl_co = _FakeCtrl(installed=["com.coloros.weather2", "com.xingin.xhs"])
    bridge_co = PhoneBridge(controller=ctrl_co, fastpath=_NoopFastPath())
    res_c = bridge_co.execute_direct_tool_sync("phone_open_app", {"app": "天气预报"}, capture_post_screen=False)
    assert res_c["ok"] is True and ctrl_co.launched[-1] == "com.coloros.weather2"
    bridge_co.execute_phone_tool_sync("phone_app", {"action": "stop", "app": "小红书"})
    assert ctrl_co.stopped[-1] == "com.xingin.xhs"
    bridge_co.execute_phone_tool_sync("phone_plan", {"steps": [{"op": "launch", "app": "天气"}]})
    assert ctrl_co.plan_calls[-1][0]["app"] == "com.coloros.weather2"

    # 3) Unlisted Chinese app falls back to tapping matching icon on current screen (<1s)
    ctrl_fb = _FakeCtrl()
    ctrl_fb.fail_launch_for.add("校园卡")
    bridge_fb = PhoneBridge(controller=ctrl_fb, fastpath=_NoopFastPath())
    mem_fb = SessionWorkingMemory()
    tap_fb = TapAgent(bridge_fb, mem_fb, slow_brain=_RecordingSlowBrain())
    cb_fb, _ = tap_fb.quick_tap_sync(app="校园卡")
    assert cb_fb.ok is True and cb_fb.agent == "fast_reflex"
    assert len(ctrl_fb.tap_calls) == 1 and ctrl_fb.tap_calls[0]["ref"] == 2

    # 4) Outbound-submit safety guard STILL protects launcher fallback (app="发布" without send intent MUST pause!)
    ctrl_fb.fail_launch_for.add("发布")
    cb_guard, _ = tap_fb.quick_tap_sync(app="发布", allow_outbound_submit=False)
    assert cb_guard.status == "need_user_input"
    assert len(ctrl_fb.tap_calls) == 1  # did NOT tap 发布!


def test_quick_tap_not_found_and_tap_failure_fail_fast_without_helium_stall() -> None:
    ctrl = _FakeCtrl()
    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
    mem = SessionWorkingMemory()
    sb = _RecordingSlowBrain()
    agent = TapAgent(bridge, mem, slow_brain=sb)

    # 1) Missing target ("湘潭" not on screen) MUST fail fast in 0 LLM calls and suggest phone_execute_task!
    cb_miss, raw_miss = agent.quick_tap_sync("湘潭")
    assert cb_miss.status == "failed"
    assert cb_miss.agent == "fast_reflex"
    assert cb_miss.extra.get("not_found_on_screen") is True
    assert cb_miss.extra.get("suggest_delegate") is True
    assert "phone_execute_task" in cb_miss.suggestion
    assert raw_miss is not None
    assert len(sb.calls) == 0  # ZERO 22-second Helium stall!

    # 2) Matched element whose phone_tap fails (stale epoch) MUST ALSO fail fast in 0 LLM calls!
    ctrl.fail_tap = True
    cb_stale, _ = agent.quick_tap_sync("天气")
    assert cb_stale.status == "failed"
    assert cb_stale.extra.get("suggest_delegate") is True
    assert len(sb.calls) == 0

    # 3) General interact_sync defaults to tighter max_steps_override=3 (not 4)
    ctrl.fail_tap = False
    cb_int, _ = agent.interact_sync("long_press", "长按刚才那条评论")
    assert cb_int.ok is True
    assert len(sb.calls) == 1
    assert sb.calls[0]["max_steps_override"] == 3


def test_audio_clipping_detector_bt_mic_volume_and_jitter_cli_bounds() -> None:
    # 1) pcm16_peak_and_clips fast path & exact clipping count (including -32768 & odd length)
    clean_pcm = struct.pack("<6h", -12000, -500, 0, 500, 12000, 28000)
    assert pcm16_peak_and_clips(clean_pcm) == (28000, 0)
    clipped_pcm = struct.pack("<6h", -32768, -32000, 1000, 32000, 32767, 15000) + b"\xff"
    pk, clips = pcm16_peak_and_clips(clipped_pcm)
    assert pk == 32768 and clips == 4

    # 2) AudioConfig.from_env & CLI bounds for bt_mic_volume and jitter_buffer_ms
    acfg = AudioConfig.from_env(environ={"TSPI_BT_MIC_VOLUME": "0.60", "TSPI_AUDIO_JITTER_BUFFER_MS": "650"})
    assert acfg.bt_mic_volume == 0.60
    assert acfg.jitter_buffer_ms == 650
    acfg_clamped = AudioConfig.from_env(environ={"TSPI_BT_MIC_VOLUME": "2.5", "TSPI_AUDIO_JITTER_BUFFER_MS": "9999"})
    assert acfg_clamped.bt_mic_volume == 1.00
    assert acfg_clamped.jitter_buffer_ms == 800

    parser = build_parser()
    ns = parser.parse_args(["run", "--bt-mic-volume", "0.60", "--jitter-buffer-ms", "600"])
    assert ns.bt_mic_volume == 0.60
    assert ns.jitter_buffer_ms == 600

    # 3) BluetoothAudioManager applies wpctl set-mute 0 + set-volume when mic_volume is configured
    cmds: list[list[str]] = []

    async def _runner(argv: Any, timeout: float) -> tuple[int, str, str]:
        cmds.append(list(argv))
        if argv[0] == "pw-dump":
            import json
            payload = [
                {
                    "id": 104,
                    "type": "PipeWire:Interface:Device",
                    "info": {
                        "props": {
                            "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                            "device.description": "Arctis Nova 3P Wireless",
                            "api.bluez5.address": "20:AF:1B:4D:42:DC",
                        },
                        "params": {
                            "Profile": [{"index": 261, "name": "headset-head-unit-msbc"}],
                            "EnumProfile": [{"index": 261, "name": "headset-head-unit-msbc"}],
                        },
                    },
                },
                {
                    "id": 106,
                    "type": "PipeWire:Interface:Node",
                    "info": {
                        "props": {
                            "media.class": "Audio/Sink",
                            "node.name": "bluez_output.20_AF_1B_4D_42_DC.1",
                            "device.id": 104,
                            "api.bluez5.codec": "msbc",
                        }
                    },
                },
                {
                    "id": 118,
                    "type": "PipeWire:Interface:Node",
                    "info": {
                        "props": {
                            "media.class": "Audio/Source",
                            "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                            "device.id": 104,
                            "api.bluez5.codec": "msbc",
                        }
                    },
                },
            ]
            return 0, json.dumps(payload), ""
        return 0, "", ""

    async def _run_bt() -> None:
        mgr = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            mic_volume=0.60,
            use_event_monitor=False,
            cmd_runner=_runner,
        )
        dev = await mgr.ensure_hfp_duplex(set_default=True, reconnect_if_missing=False)
        assert dev is not None and dev.source_id == 118
        assert ["wpctl", "set-mute", "118", "0"] in cmds
        assert ["wpctl", "set-volume", "118", "0.60"] in cmds
        # Missing source node in pw-dump MUST return None immediately (never fall back to ALSA mic!)
        assert await mgr.probe_raw_source_is_zero("nonexistent_bt_source_xyz") is None

    asyncio.run(_run_bt())


def test_aec_dither_masked_silent_mic_clipping_and_wan_stall_telemetry() -> None:
    bt_dev = BluetoothAudioDevice(
        card_id=104,
        card_name="bluez_card.20_AF_1B_4D_42_DC",
        mac="20:AF:1B:4D:42:DC",
        description="Arctis Nova 3P Wireless",
        active_profile="headset-head-unit-msbc",
        available_profiles=((261, "headset-head-unit-msbc"),),
        sink_id=106,
        sink_name="bluez_output.20_AF_1B_4D_42_DC.1",
        sink_codec="msbc",
        source_id=118,
        source_name="bluez_input.20_AF_1B_4D_42_DC.0",
        source_codec="msbc",
    )

    class _LiveAudio(NullAudioIO):
        def __init__(self, streams: list[list[bytes]]) -> None:
            super().__init__(AudioConfig(backend="pipewire"))
            self._streams = [list(s) for s in streams]
            self.active_capture_device = DEFAULT_AEC_SOURCE_NAME

        @property
        def is_live_stream(self) -> bool:
            return True

        async def stop_capture(self) -> None:
            pass

        async def stop_playback(self) -> None:
            pass

        async def warm_up_playback(self) -> None:
            pass

        async def rebind_devices(self, **kw: Any) -> None:
            pass

        async def capture_frames(self):
            if not self._streams:
                return
            for c in self._streams.pop(0):
                yield c

    class _FakeBT(BluetoothAudioManager):
        def __init__(self, raw_zero: bool) -> None:
            super().__init__(target_mac=bt_dev.mac, use_event_monitor=False)
            self._last_device = bt_dev
            self.raw_zero = raw_zero
            self.probe_calls = 0
            self.reset_calls = 0

        async def detect_aec_nodes(self, **kw: Any) -> dict[str, Any]:
            return {"available": True, "source_name": DEFAULT_AEC_SOURCE_NAME, "sink_name": DEFAULT_AEC_SINK_NAME}

        async def probe_raw_source_is_zero(self, source_name: str, *, duration_sec: float = 0.50) -> bool | None:
            self.probe_calls += 1
            return self.raw_zero

        async def reset_hfp_connection(self, **kw: Any) -> BluetoothAudioDevice | None:
            self.reset_calls += 1
            return bt_dev

    class _FakeTr:
        def __init__(self, stop_bytes: int) -> None:
            self.is_connected = True
            self.sent = 0
            self.stop_bytes = stop_bytes

        async def send_audio_pcm16(self, pcm: bytes) -> None:
            self.sent += len(pcm)
            if self.sent >= self.stop_bytes:
                self.is_connected = False

    async def _run() -> None:
        # WebRTC AEC comfort-noise dither chunk: peak=15 (~0.00046 RMS), non-zero bytes!
        dither_chunk = struct.pack("<640h", *([15, -15] * 320))
        live_chunk = struct.pack("<640h", *([1200, -1200] * 320))
        clipped_chunk = struct.pack("<640h", *([32767, -32768] * 320))

        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True, bt_auto_reconnect=True),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )

        # Case A: Dead raw eSCO masked by WebRTC AEC dither -> probe returns True -> resets HFP once!
        ev_a: list[UIEvent] = []
        bt_a = _FakeBT(raw_zero=True)
        orch_a = DualBrainOrchestrator(
            cfg,
            audio_io=_LiveAudio([[dither_chunk] * 8, [live_chunk] * 2]),
            bt_audio=bt_a,
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            event_listener=ev_a.append,
        )
        orch_a._aec_active = True
        orch_a._silent_mic_threshold_sec = 0.12
        tr_a = _FakeTr(stop_bytes=1280 * 4)
        orch_a._transport = tr_a
        await orch_a._capture_loop(tr_a)
        assert bt_a.probe_calls == 1 and bt_a.reset_calls == 1
        assert any(
            e.type == "audio_silent_mic_detected" and e.payload.get("aec_dither_masked") is True
            for e in ev_a
        )

        # Case B: Quiet room where raw bluez_input IS alive -> probe returns False -> ZERO resets!
        ev_b: list[UIEvent] = []
        bt_b = _FakeBT(raw_zero=False)
        orch_b = DualBrainOrchestrator(
            cfg,
            audio_io=_LiveAudio([[dither_chunk] * 8]),
            bt_audio=bt_b,
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            event_listener=ev_b.append,
        )
        orch_b._aec_active = True
        orch_b._silent_mic_threshold_sec = 0.12
        tr_b = _FakeTr(stop_bytes=1280 * 8)
        orch_b._transport = tr_b
        await orch_b._capture_loop(tr_b)
        assert bt_b.probe_calls == 1 and bt_b.reset_calls == 0
        assert orch_b.metrics["silent_mic_alerts"] == 0

        # Case C: Sustained digital clipping emits rate-limited audio_mic_clipping telemetry!
        ev_c: list[UIEvent] = []
        orch_c = DualBrainOrchestrator(
            cfg,
            audio_io=_LiveAudio([[clipped_chunk] * 4]),
            bt_audio=_FakeBT(raw_zero=False),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            event_listener=ev_c.append,
        )
        tr_c = _FakeTr(stop_bytes=1280 * 4)
        orch_c._transport = tr_c
        await orch_c._capture_loop(tr_c)
        assert orch_c.metrics["mic_clipping_alerts"] == 1
        assert any(e.type == "audio_mic_clipping" and e.payload["peak"] == 32768 for e in ev_c)

        # Case D: Mid-turn cloud WAN stall (>= 1.5s gap between audio chunks) emits audio_wan_stall!
        ev_d: list[UIEvent] = []
        orch_d = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            event_listener=ev_d.append,
        )
        tr_d = _FakeTr(stop_bytes=999999)
        orch_d._transport = tr_d
        await orch_d._handle_voice_event(tr_d, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480))  # type: ignore[arg-type]
        orch_d._last_audio_chunk_mono = time.monotonic() - 2.3
        await orch_d._handle_voice_event(tr_d, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480))  # type: ignore[arg-type]
        assert orch_d.metrics["playback_wan_stalls"] == 1
        assert any(e.type == "audio_wan_stall" and e.payload["gap_sec"] >= 2.0 for e in ev_d)

    asyncio.run(_run())


def test_empty_promise_slow_task_correction_guardrail() -> None:
    class _FakeVoiceTransport:
        def __init__(self) -> None:
            self.is_connected = True
            self.non_blocking_supported = True
            self.sent_turns: list[str] = []
            self.tool_responses: list[list[dict[str, Any]]] = []

        async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
            self.sent_turns.append(text)

        async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
            self.tool_responses.append(responses)

        async def close(self) -> None:
            self.is_connected = False

    async def _run() -> None:
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        events: list[UIEvent] = []
        tr = _FakeVoiceTransport()
        orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            event_listener=events.append,
        )
        orch._transport = tr
        orch._state = AssistantState.EXECUTING_PHONE

        # Simulate an active background slow task searching the wrong city ("湘潭")
        blocker = asyncio.Event()
        bg_task = asyncio.create_task(blocker.wait())
        orch._slow_bg_task = bg_task
        orch._active_slow_goal = "查询明天长沙和湘潭的天气"
        orch._active_slow_task_id = "task_wrong_city"

        try:
            # 1) User corrects goal while slow task runs
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭，是西安", detail={"finished": True})  # type: ignore[arg-type]
            )
            # 2) Fast Brain only calls read-only phone_look_screen — should NOT clear pending correction!
            await orch._handle_tool_calls(
                tr, (ToolCallItem(call_id="look1", name="phone_look_screen", args={}),)  # type: ignore[arg-type]
            )
            assert orch._pending_slow_correction_text != ""

            # 3) Fast Brain speaks empty promise ("收到我这就重新查") WITHOUT calling phone_execute_task
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="收到，我这就重新帮你查长沙和西安的天气。")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]

            assert orch.metrics["slow_correction_nudges"] == 1
            assert any(e.type == "slow_correction_nudge" for e in events)
            assert any("查询明天长沙和湘潭的天气" in msg and "phone_execute_task" in msg for msg in tr.sent_turns)

            # 4) Repeating exact same correction on same task does NOT spam duplicate nudges!
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭，是西安", detail={"finished": True})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="好的马上")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 1

            # 5) Different correction where Fast Brain DOES invoke phone_execute_task triggers ZERO nudge!
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="改查北京的天气", detail={"finished": True})  # type: ignore[arg-type]
            )
            await orch._handle_tool_calls(
                tr, (ToolCallItem(call_id="exec1", name="phone_execute_task", args={"goal": "查北京天气"}),)  # type: ignore[arg-type]
            )
            assert orch._pending_slow_correction_text == ""
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="好的改查北京")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 1
        finally:
            blocker.set()
            await asyncio.gather(bg_task, *list(orch._direct_tool_tasks), return_exceptions=True)

    asyncio.run(_run())


def test_stage1_audit_regressions_h1_to_l2() -> None:
    """Regression coverage for Stage-1 Reviewer 1 findings H1-H3, M1-M3, L1-L2."""

    # H1: >300 installed packages truncated in global list_apps STILL resolves via per-candidate query!
    class _TruncatedListCtrl(_FakeCtrl):
        def __init__(self) -> None:
            super().__init__(installed=[f"com.aaa.pkg{i:03d}" for i in range(350)] + ["com.miui.weather2", "com.xiaomi.market"])
            self.queries: list[str | None] = []

        def list_apps(self, **kw: Any) -> dict[str, Any]:
            q = kw.get("query")
            self.queries.append(q)
            pkgs = [p for p in self.installed if (not q or q.lower() in p.lower())]
            cap = min(300, int(kw.get("limit") or 300))
            return {"ok": True, "packages": pkgs[:cap], "truncated": len(pkgs) > cap}

    tr_ctrl = _TruncatedListCtrl()
    tr_bridge = PhoneBridge(controller=tr_ctrl, fastpath=_NoopFastPath())
    r_w = tr_bridge.execute_direct_tool_sync("phone_open_app", {"app": "天气"}, capture_post_screen=False)
    assert r_w["ok"] is True and tr_ctrl.launched[-1] == "com.miui.weather2"
    r_m = tr_bridge.execute_direct_tool_sync("phone_open_app", {"app": "应用商店"}, capture_post_screen=False)
    assert r_m["ok"] is True and tr_ctrl.launched[-1] == "com.xiaomi.market"
    assert "com.miui.weather2" in tr_ctrl.queries and "com.xiaomi.market" in tr_ctrl.queries
    tr_bridge.close()
    assert tr_bridge._pkg_installed_cache == {}

    # H2 + L1: Non-launcher foreground MUST NOT tap matching Settings rows; substring/non-clickable rejected;
    #          privacy_redacted & ambiguous (no slow_brain) emit distinct labels (not not_found_on_screen).
    ctrl_set = _FakeCtrl()
    ctrl_set.cur_state = _State(package="com.android.settings", activity=".homepage.SettingsHomepageActivity")
    ctrl_set.cur_elements = (
        _El(ref=10, text="显示与亮度", clickable=True),
        _El(ref=11, text="回复", clickable=True),
        _El(ref=12, text="回复", clickable=True),
    )
    ctrl_set.fail_launch_for.add("显示与亮度")
    br_set = PhoneBridge(controller=ctrl_set, fastpath=_NoopFastPath())
    tap_set = TapAgent(br_set, SessionWorkingMemory(), slow_brain=None)
    cb_no_fb, _ = tap_set.quick_tap_sync(app="显示与亮度")
    assert cb_no_fb.status == "failed" and len(ctrl_set.tap_calls) == 0

    # Launcher screen with ONLY substring match or non-clickable label MUST NOT mis-tap!
    ctrl_sub = _FakeCtrl()
    ctrl_sub.cur_state = _State(package="com.android.launcher", activity=".Launcher")
    ctrl_sub.cur_elements = (
        _El(ref=20, text="我的拼多多消息", clickable=True),
        _El(ref=21, text="拼多多", clickable=False),
    )
    ctrl_sub.fail_launch_for.add("com.xunmeng.pinduoduo")
    br_sub = PhoneBridge(controller=ctrl_sub, fastpath=_NoopFastPath())
    tap_sub = TapAgent(br_sub, SessionWorkingMemory(), slow_brain=None)
    cb_sub, _ = tap_sub.quick_tap_sync(app="拼多多")
    assert cb_sub.status == "failed" and len(ctrl_sub.tap_calls) == 0

    # L1: ambiguous without slow_brain -> ambiguous_on_screen (NOT not_found_on_screen)
    cb_amb, _ = tap_set.quick_tap_sync(target="回复")
    assert cb_amb.status == "failed" and cb_amb.extra.get("ambiguous_on_screen") is True
    assert cb_amb.extra.get("not_found_on_screen") is None

    # L1: privacy_redacted screen -> privacy_redacted (NOT not_found_on_screen)
    ctrl_sec = _FakeCtrl()
    ctrl_sec.cur_state = _State(package="com.bank.app", flag_secure=True)
    br_sec = PhoneBridge(controller=ctrl_sec, fastpath=_NoopFastPath())
    cb_sec, _ = TapAgent(br_sec, SessionWorkingMemory(), slow_brain=None).quick_tap_sync(target="确认")
    assert cb_sec.status == "failed" and cb_sec.extra.get("privacy_redacted") is True
    assert cb_sec.extra.get("not_found_on_screen") is None

    # M1: GuardBlockedError on phone_open_app pins resolved package into replay_args!
    class GuardBlockedError(RuntimeError):
        code = "confirmation_required"

        def __init__(self, target: str) -> None:
            super().__init__(f"blocked:{target}")
            self.confirmation = {
                "confirm_token": "tok_pin_1",
                "action_summary": f"launch_app:{target}",
                "reasons": ["sensitive"],
                "expires_in_sec": 30,
            }

    class _GuardCtrl(_FakeCtrl):
        def launch_app(self, app: str, **kw: Any) -> dict[str, Any]:
            if not kw.get("confirm_token"):
                raise GuardBlockedError(app)
            return super().launch_app(app, **kw)

        def run_plan(self, steps: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
            err = GuardBlockedError(str(steps[0].get("app")))
            err.confirmation["failed_step_index"] = 0
            raise err

    g_br = PhoneBridge(controller=_GuardCtrl(installed=["com.miui.weather2"]), fastpath=_NoopFastPath())
    g_res = g_br.execute_direct_tool_sync("phone_open_app", {"app": "天气"}, capture_post_screen=False)
    assert g_res["need_confirm"] is True
    assert g_br.pending_confirmation is not None
    assert g_br.pending_confirmation.replay_args["app"] == "com.miui.weather2"

    # M1 (phone_app & phone_plan): GuardBlockedError carries resolved target / steps for HeliumSlowBrain replay!
    try:
        g_br.execute_phone_tool_sync("phone_app", {"action": "launch", "app": "天气"})
    except GuardBlockedError as exc:
        assert getattr(exc, "_tspi_live_resume_app", None) == "com.miui.weather2"
    else:
        raise AssertionError("Expected GuardBlockedError on phone_app launch")
    try:
        g_br.execute_phone_tool_sync("phone_plan", {"steps": [{"op": "launch", "app": "天气"}]})
    except GuardBlockedError as exc:
        pinned_steps = getattr(exc, "_tspi_live_resume_steps", None)
        assert isinstance(pinned_steps, list) and pinned_steps[0]["app"] == "com.miui.weather2"
    else:
        raise AssertionError("Expected GuardBlockedError on phone_plan launch")

    # L2: Non-finite bt_mic_volume rejected / treated as None
    acfg_nan = AudioConfig.from_env(environ={"TSPI_BT_MIC_VOLUME": "nan"})
    assert acfg_nan.bt_mic_volume is None
    acfg_inf = AudioConfig.from_env(environ={"TSPI_BT_MIC_VOLUME": "inf"})
    assert acfg_inf.bt_mic_volume is None
    for bad_vol in (float("nan"), float("inf"), float("-inf")):
        try:
            BluetoothAudioManager(mic_volume=bad_vol)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for mic_volume={bad_vol!r}")

    # H3 + M2 (null props) + M3 (no false audio_wan_stall across mid-turn tool call)
    async def _run_async_regressions() -> None:
        # M2: pw-dump with `"props": null` must NOT crash probe_raw_source_is_zero
        async def _null_props_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            return 0, '[{"id": 1, "type": "PipeWire:Interface:Node", "info": {"props": null}}]', ""

        mgr_null = BluetoothAudioManager(use_event_monitor=False, cmd_runner=_null_props_runner)
        assert await mgr_null.probe_raw_source_is_zero("bluez_input.any") is None

        # H3 Case 1 (immediate correction right after launch) + Case 2 (old turn_complete during speech)
        # + M3 (no false audio_wan_stall across mid-turn tool call)
        class _Tr:
            def __init__(self) -> None:
                self.is_connected = True
                self.non_blocking_supported = True
                self.sent_turns: list[str] = []

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.sent_turns.append(text)

            async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
                pass

            async def close(self) -> None:
                self.is_connected = False

        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        tr = _Tr()
        orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
        )
        orch._transport = tr
        blocker = asyncio.Event()
        bg_task = asyncio.create_task(blocker.wait())
        orch._slow_bg_task = bg_task
        orch._active_slow_goal = "查长沙和湘潭天气"
        orch._active_slow_task_id = "t_h3"
        try:
            # H3 Case 1: launch tool just fired (0.01s ago), user corrects IMMEDIATELY while idle!
            orch._action_tool_call_seq = 5
            orch._last_tool_call_mono = time.monotonic()
            orch._model_speaking = False
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭是西安", detail={"finished": False})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="收到这就改查西安")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 1

            # H3 Case 2: User starts correcting WHILE assistant is still speaking previous turn ->
            #            old turn's turn_complete MUST NOT fire premature nudge!
            orch._model_speaking = True
            orch._last_assistant_speech_mono = time.monotonic()
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不对换个", detail={"finished": False})  # type: ignore[arg-type]
            )
            assert orch._pending_slow_correction_wait_new_turn is True
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 1  # NO premature nudge!
            assert orch._pending_slow_correction_text != ""

            # M3: Mid-turn tool call taking 2s MUST NOT trigger false audio_wan_stall!
            await orch._handle_voice_event(tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480))  # type: ignore[arg-type]
            orch._last_audio_chunk_mono = time.monotonic() - 2.5
            await orch._handle_tool_calls(tr, (ToolCallItem(call_id="m3_1", name="phone_look_screen", args={}),))  # type: ignore[arg-type]
            await orch._handle_voice_event(tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480))  # type: ignore[arg-type]
            assert orch.metrics["playback_wan_stalls"] == 0

            # R2-M1 (1): Streaming ASR wire overlap: input_transcript(finished=False) -> audio onset ->
            #            trailing input_transcript(finished=True) -> output_transcript -> turn_complete -> MUST nudge!
            orch._clear_pending_slow_correction()
            orch._model_speaking = False
            orch._turn_saw_audio = False
            orch._active_slow_task_id = "t_wire"
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭，是西安", detail={"finished": False})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480)  # type: ignore[arg-type]
            )
            assert orch._model_speaking is True and orch._saw_assistant_reply_after_correction is True
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="明天天气", detail={"finished": True})  # type: ignore[arg-type]
            )
            assert orch._pending_slow_correction_wait_new_turn is False
            assert orch._saw_assistant_reply_after_correction is True
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="好的我这就帮你查长沙和西安明天的天气")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 2

            # R2-M1 (2): interrupt_all clears stale wait_new_turn & saw_assistant_reply flags completely!
            orch._pending_slow_correction_text = "改查杭州"
            orch._pending_slow_correction_wait_new_turn = True
            orch._saw_assistant_reply_after_correction = True
            await orch.interrupt_all(reason="test_clear")
            assert orch._pending_slow_correction_text == ""
            assert orch._pending_slow_correction_wait_new_turn is False
            assert orch._saw_assistant_reply_after_correction is False
            assert orch._pending_slow_correction_action_seq == 0
        finally:
            blocker.set()
            await asyncio.gather(bg_task, *list(orch._direct_tool_tasks), return_exceptions=True)

    asyncio.run(_run_async_regressions())


def test_stage2_audit_regressions_m1_m2_l1() -> None:
    """Regression coverage for Stage-2 Reviewer 2 findings M1 (A/B + send_text), M2 (fast-path reconnect vol), L1."""
    import json
    from unittest import mock

    async def _run() -> None:
        # M2: Fast-path BT HFP reconnect with new source_id MUST re-apply wpctl mic_volume!
        cmds: list[list[str]] = []
        cur_src_id = [118]

        async def _runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmds.append(list(argv))
            if argv[0] == "pw-dump":
                payload = [
                    {
                        "id": 104,
                        "type": "PipeWire:Interface:Device",
                        "info": {
                            "props": {
                                "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                                "device.description": "Arctis Nova 3P Wireless",
                                "api.bluez5.address": "20:AF:1B:4D_42:DC".replace("_", ":"),
                            },
                            "params": {
                                "Profile": [{"index": 261, "name": "headset-head-unit-msbc"}],
                                "EnumProfile": [{"index": 261, "name": "headset-head-unit-msbc"}],
                            },
                        },
                    },
                    {
                        "id": 106,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "props": {
                                "media.class": "Audio/Sink",
                                "node.name": "bluez_output.20_AF_1B_4D_42_DC.1",
                                "device.id": 104,
                                "api.bluez5.codec": "msbc",
                            }
                        },
                    },
                    {
                        "id": cur_src_id[0],
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "props": {
                                "media.class": "Audio/Source",
                                "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                                "device.id": 104,
                                "api.bluez5.codec": "msbc",
                            }
                        },
                    },
                ]
                return 0, json.dumps(payload), ""
            return 0, "", ""

        mgr = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            mic_volume=0.60,
            use_event_monitor=False,
            cmd_runner=_runner,
        )
        dev1 = await mgr.ensure_hfp_duplex(set_default=True, reconnect_if_missing=False)
        assert dev1 is not None and dev1.source_id == 118
        cmds.clear()

        # Simulate fast-path HFP reconnect where PipeWire recreates bluez_input with new source_id=142
        cur_src_id[0] = 142
        reconn_ids: list[int | None] = []

        async def _on_reconn(d: BluetoothAudioDevice) -> None:
            reconn_ids.append(d.source_id)

        state: dict[str, Any] = {"disconnected_notified": False, "failed_upgrade_target": None}
        tracked: set[int] = set()
        ok_mon = await mgr._monitor_check_once(
            state=state,
            tracked_ids=tracked,
            on_reconnected=_on_reconn,
            on_disconnected=None,
            on_error=None,
        )
        assert ok_mon is True and reconn_ids == [142]
        assert ["wpctl", "set-mute", "142", "0"] in cmds
        assert ["wpctl", "set-volume", "142", "0.60"] in cmds

        # M1-A, M1-B, and send_text slow-correction guardrail tests
        class _Tr:
            def __init__(self) -> None:
                self.is_connected = True
                self.non_blocking_supported = True
                self.sent_turns: list[str] = []

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.sent_turns.append(text)

            async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
                pass

            async def close(self) -> None:
                self.is_connected = False

        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        tr = _Tr()
        orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
        )
        orch._transport = tr
        blocker = asyncio.Event()
        bg_task = asyncio.create_task(blocker.wait())
        orch._slow_bg_task = bg_task
        orch._active_slow_goal = "查长沙和湘潭天气"
        orch._active_slow_task_id = "t_m1_a"
        try:
            # M1-A: output_transcript interleaved BEFORE trailing correction ASR fragment
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭，是西安", detail={"finished": False})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480)  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="好的，我这就帮你")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="，不要查湘潭", detail={"finished": True})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 1
            assert "是西安" in tr.sent_turns[-1] and "不要查湘潭" in tr.sent_turns[-1]
            assert orch._pending_slow_correction_text == ""

            # M1-B (1): Fresh-turn audio onset beats input_transcript right after user spoke!
            orch._active_slow_task_id = "t_m1_b"
            orch._last_user_speech_mono = time.monotonic() - 0.2
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480)  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不是湘潭，改查西安", detail={"finished": True})  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 2
            assert orch._pending_slow_correction_text == ""

            # M1-B (2): send_text() correction while slow brain is running MUST also arm guardrail!
            orch._active_slow_task_id = "t_m1_txt"
            await orch.send_text("不对，改查成都的天气")
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="收到马上改查成都")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 3
            assert "成都" in tr.sent_turns[-1]

            # R2-M1: Prior utterance + tool launch -> old ack audio -> mid-ack partial correction ->
            #        old ack turn_complete MUST NOT fire premature nudge; nudge fires ONLY after new reply!
            orch._active_slow_task_id = "t_r2_m1"
            orch._last_user_speech_mono = time.monotonic() - 0.4
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="查长沙和湘潭天气", detail={"finished": True})  # type: ignore[arg-type]
            )
            assert orch._last_user_speech_mono == 0.0  # consumed!
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="audio", audio_pcm24k=b"\x01\x00" * 480)  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="input_transcript", text="不对，不是湘潭", detail={"finished": False})  # type: ignore[arg-type]
            )
            assert orch._pending_slow_correction_wait_new_turn is True
            assert orch._saw_assistant_reply_after_correction is False
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 3  # ZERO premature nudge on old ack!
            assert orch._pending_slow_correction_wait_new_turn is False
            # Now assistant speaks empty-promise reply on the new turn -> turn_complete fires exact 1 nudge!
            await orch._handle_voice_event(
                tr, VoiceEvent(kind="output_transcript", text="好的这就重新查")  # type: ignore[arg-type]
            )
            await orch._handle_voice_event(tr, VoiceEvent(kind="turn_complete"))  # type: ignore[arg-type]
            assert orch.metrics["slow_correction_nudges"] == 4
        finally:
            blocker.set()
            await asyncio.gather(bg_task, *list(orch._direct_tool_tasks), return_exceptions=True)

        # L1: First audio_mic_clipping alert fires even when monotonic uptime < 15s (e.g. 5.0s after boot)!
        class _ClipAudio(NullAudioIO):
            @property
            def is_live_stream(self) -> bool:
                return True

            async def capture_frames(self):
                chunk = struct.pack("<640h", *([32767, -32768] * 320))
                for _ in range(2):
                    yield chunk

        class _ClipTr:
            def __init__(self) -> None:
                self.is_connected = True
                self.sent = 0

            async def send_audio_pcm16(self, pcm: bytes) -> None:
                self.sent += len(pcm)
                if self.sent >= 2560:
                    self.is_connected = False

        orch_l1 = DualBrainOrchestrator(
            cfg,
            audio_io=_ClipAudio(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
        )
        tr_l1 = _ClipTr()
        orch_l1._transport = tr_l1
        with mock.patch("tspi_live.orchestrator.time.monotonic", return_value=5.0):
            await orch_l1._capture_loop(tr_l1)  # type: ignore[arg-type]
        assert orch_l1.metrics["mic_clipping_alerts"] == 1

    asyncio.run(_run())


