"""Unit tests for PR #5: Hand-eye closed-loop grounding, 0..1000 coords, submit verification, and PipeWire WebRTC AEC."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import io
import json
import time
from typing import Any

from PIL import Image

from tspi_live.audio_io import NullAudioIO
from tspi_live.bluetooth_audio import (
    BluetoothAudioManager,
    DEFAULT_AEC_SINK_NAME,
    DEFAULT_AEC_SOURCE_NAME,
    parse_pw_dump_aec_nodes,
)
from tspi_live.config import AppConfig, AudioConfig, LiveConfig, SlowBrainConfig, UIBusConfig, VisionConfig
from tspi_live.events import AssistantState, ToolCallItem, UIEvent, VoiceEvent
from tspi_live.orchestrator import DualBrainOrchestrator, build_fast_brain_tool_declarations
from tspi_live.phone_bridge import (
    PhoneBridge,
    _find_submit_buttons,
    _format_compact_element,
    _normalize_grid_point,
    _normalize_grid_segment,
    build_post_screen_summary,
)
from tspi_live.vision_stream import PhoneScreenSource, PhoneScreenStreamer, VideoSourceMux


def _make_jpeg_b64(color: tuple[int, int, int] = (40, 80, 120), size: tuple[int, int] = (120, 260)) -> str:
    im = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class _MockUiElement:
    ref: int
    text: str = ""
    desc: str = ""
    res_id: str = ""
    cls: str = "android.widget.TextView"
    bounds: tuple[int, int, int, int] = (0, 0, 100, 100)
    clickable: bool = False
    long_clickable: bool = False
    editable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    focused: bool = False
    password: bool = False


@dataclass
class _MockState:
    package: str = "com.ss.android.ugc.aweme"
    activity: str = ".main.MainActivity"
    focused_window: str = "com.ss.android.ugc.aweme/.main.MainActivity"
    flag_secure: bool = False
    ime_visible: bool = False
    width: int = 1264
    height: int = 2780

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "activity": self.activity,
            "flag_secure": self.flag_secure,
            "ime_visible": self.ime_visible,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class _MockUiSnapshot:
    elements: tuple[_MockUiElement, ...]
    ui_epoch: int = 1
    ui_hash: str = "h1"
    text_omitted: bool = False
    is_sparse: bool = False

    def has_password_field(self) -> bool:
        return any(el.password for el in self.elements)


@dataclass
class _MockScreenshot:
    inline_base64: str
    width: int = 120
    height: int = 260
    orig_width: int = 1264
    orig_height: int = 2780


@dataclass
class _MockObs:
    state: _MockState
    ui: _MockUiSnapshot
    screenshot: _MockScreenshot | None


class _FakeGuardError(RuntimeError):
    code = "confirmation_required"

    def __init__(self, message: str, confirmation: dict[str, Any]) -> None:
        super().__init__(message)
        self.confirmation = confirmation


class _RichPhoneCtrl:
    """In-memory Stage-1 PhoneController test double supporting observe/state/tap/swipe/input_text."""

    is_open = True
    serial = "3B157Q00CAX00000"

    def __init__(self) -> None:
        self.cur_state = _MockState()
        self.cur_elements: tuple[_MockUiElement, ...] = ()
        self.cur_hash = "hash_1"
        self.cur_epoch = 1
        self.cur_color = (40, 80, 120)
        self.observe_calls = 0
        self.tap_calls: list[dict[str, Any]] = []
        self.swipe_calls: list[dict[str, Any]] = []
        self.input_calls: list[dict[str, Any]] = []
        self.on_tap: Any = None
        self.on_swipe: Any = None
        self.on_input: Any = None

    def open(self) -> "_RichPhoneCtrl":
        return self

    def close(self, *, remove_auto_temps: bool = False) -> None:
        return None

    def state(self, *, cancel_token: Any = None) -> _MockState:
        return self.cur_state

    def ime_state(self, *, cancel_token: Any = None) -> Any:
        return type("_Ime", (), {"is_password_input": False})()

    def observe(self, **kwargs: Any) -> _MockObs:
        self.observe_calls += 1
        ss = _MockScreenshot(inline_base64=_make_jpeg_b64(self.cur_color)) if kwargs.get("include_screenshot") else None
        return _MockObs(
            state=self.cur_state,
            ui=_MockUiSnapshot(elements=self.cur_elements, ui_epoch=self.cur_epoch, ui_hash=self.cur_hash),
            screenshot=ss,
        )

    def tap(self, **kwargs: Any) -> dict[str, Any]:
        self.tap_calls.append(dict(kwargs))
        if callable(self.on_tap):
            return self.on_tap(kwargs)
        return {"ok": True, "action": "tap", "point": [632, 1390], "ref": kwargs.get("ref")}

    def swipe(self, **kwargs: Any) -> dict[str, Any]:
        self.swipe_calls.append(dict(kwargs))
        if callable(self.on_swipe):
            return self.on_swipe(kwargs)
        return {"ok": True, "action": "swipe", "direction": kwargs.get("direction")}

    def input_text(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.input_calls.append({"text": text, **kwargs})
        if callable(self.on_input):
            return self.on_input(text, kwargs)
        return {"ok": True, "strategy": "tspi_ctrl_set_text", "char_count": len(text), "submitted": bool(kwargs.get("submit"))}


class _NoopFastPath:
    def execute(self, command: str, **kwargs: Any) -> Any:
        return type("_FP", (), {"as_dict": lambda self: {"matched": False, "executed": False}})()


def test_normalize_grid_point_and_out_of_range_rejection() -> None:
    assert _normalize_grid_point(500, 800) == (0.5, 0.8, True)
    assert _normalize_grid_point(0, 1000) == (0.0, 1.0, True)
    assert _normalize_grid_point(0.25, 0.75) == (0.25, 0.75, True)
    assert _normalize_grid_point(950, 960, normalized_flag=True) == (0.95, 0.96, True)
    assert _normalize_grid_point(500, 1200, normalized_flag=False) == (500.0, 1200.0, False)

    for bad_x, bad_y in ((925, 2627), (1001, 500), (-10, 500), (float("nan"), 500), ("abc", 500)):
        try:
            _normalize_grid_point(bad_x, bad_y)
            assert False, f"expected ValueError for ({bad_x}, {bad_y})"
        except ValueError:
            pass

    ctrl = _RichPhoneCtrl()
    ctrl.cur_elements = (
        _MockUiElement(ref=15, text="发送", res_id="com.ss.android.ugc.aweme:id/btn_send", bounds=(1100, 2500, 1240, 2660), clickable=True),
    )
    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())

    # Out-of-range raw pixel guess MUST be rejected without tapping hardware, returning fresh post_screen
    bad_tap = bridge.execute_direct_tool_sync("phone_tap", {"x": 925, "y": 2627}, post_settle_sec=0.0)
    assert bad_tap["ok"] is False
    assert bad_tap["error"] == "coordinates_out_of_range"
    assert bad_tap["needs_frame_refresh"] is True
    assert len(ctrl.tap_calls) == 0
    assert bad_tap["post_screen"]["elements"][0]["ref"] == 15
    assert bad_tap["post_screen"]["elements"][0]["text"] == "发送"

    # Valid 0..1000 tap converts cleanly to [0..1] normalized for Stage-1
    ok_tap = bridge.execute_direct_tool_sync("phone_tap", {"x": 925, "y": 930}, post_settle_sec=0.0)
    assert ok_tap["ok"] is True
    assert len(ctrl.tap_calls) == 1
    assert ctrl.tap_calls[0]["x"] == 0.925
    assert ctrl.tap_calls[0]["y"] == 0.93
    assert ctrl.tap_calls[0]["normalized"] is True

    # Explicit 0..1000 swipe endpoints convert cleanly and reject raw pixels
    bad_sw = bridge.execute_direct_tool_sync("phone_swipe", {"x1": 500, "y1": 2400, "x2": 500, "y2": 400}, post_settle_sec=0.0)
    assert bad_sw["ok"] is False and bad_sw["error"] == "coordinates_out_of_range"
    assert len(ctrl.swipe_calls) == 0

    ok_sw = bridge.execute_direct_tool_sync("phone_swipe", {"x1": 500, "y1": 800, "x2": 500, "y2": 200}, post_settle_sec=0.0)
    assert ok_sw["ok"] is True
    assert ctrl.swipe_calls[0]["x1"] == 0.5 and ctrl.swipe_calls[0]["y1"] == 0.8
    assert ctrl.swipe_calls[0]["x2"] == 0.5 and ctrl.swipe_calls[0]["y2"] == 0.2
    assert ctrl.swipe_calls[0]["normalized"] is True
    bridge.close()


def test_post_screen_summary_privacy_redaction_and_tapped_element() -> None:
    # 1) Normal screen: skips giant container & password element, preserves role/id/box in 0..1000
    raw = {
        "package": "com.ss.android.ugc.aweme",
        "activity": ".CommentActivity",
        "ui_epoch": 5,
        "ui_hash": "h_after",
        "ime_visible": True,
        "orig_width": 1000,
        "orig_height": 2000,
        "flag_secure": False,
        "has_password": False,
        "elements": (
            _MockUiElement(ref=1, bounds=(0, 0, 1000, 1950), clickable=True),  # >65% container -> skipped
            _MockUiElement(ref=99, text="无服务丨中国电信", res_id="com.android.systemui:id/carrier", bounds=(20, 10, 240, 75)),  # status bar -> skipped
            _MockUiElement(ref=2, text="secret123", bounds=(100, 200, 900, 300), editable=True, password=True),  # password -> skipped
            _MockUiElement(ref=13, desc="用户头像", res_id="com.ss:id/iv_avatar", bounds=(50, 900, 150, 1000), clickable=True),
            _MockUiElement(ref=14, text="太优雅了", res_id="com.ss:id/comment_content", bounds=(180, 900, 800, 1000), long_clickable=True),
            _MockUiElement(ref=15, text="发送", res_id="com.ss:id/btn_send", bounds=(850, 1800, 980, 1920), clickable=True),
        ),
    }
    before_meta = {
        "package": "com.ss.android.ugc.aweme",
        "activity": ".CommentActivity",
        "ime_visible": False,
        "ui_hash": "h_before",
        "visible_texts": ["旧评论"],
        "privacy_redacted": False,
    }
    summary = build_post_screen_summary(raw, before_meta=before_meta)
    assert summary is not None
    assert summary["screen_changed"] is True
    assert summary["ime_visible"] is True
    refs = [e["ref"] for e in summary["elements"]]
    assert refs == [13, 14, 15]
    assert summary["elements"][0]["id"] == "iv_avatar"
    assert summary["elements"][0]["role"] == "button"
    assert summary["elements"][1]["text"] == "太优雅了"
    assert summary["elements"][2]["box"] == [850, 900, 980, 960]
    assert "太优雅了" in summary["diff_summary"]["added_texts"]

    # 2) Privacy fail-closed on FLAG_SECURE or password screen (preserving non-sensitive `locked` flag)
    sec = build_post_screen_summary({**raw, "flag_secure": True, "locked": True})
    assert sec is not None and sec["privacy_redacted"] is True and sec["elements"] == [] and sec["locked"] is True
    pwd = build_post_screen_summary({**raw, "has_password": True})
    assert pwd is not None and pwd["privacy_redacted"] is True and pwd["elements"] == []


def test_phone_type_text_submit_verification_auto_send_and_guard_safety() -> None:
    # Case A: Douyin comment box where Enter leaves draft and safe "发送" button auto-taps & verifies cleared
    ctrl = _RichPhoneCtrl()
    draft_el = _MockUiElement(
        ref=10,
        text="太优雅了",
        cls="android.widget.EditText",
        bounds=(40, 2500, 1020, 2650),
        editable=True,
        focused=True,
    )
    send_el = _MockUiElement(
        ref=15,
        text="发送",
        res_id="com.ss:id/btn_send",
        bounds=(1060, 2500, 1230, 2650),
        clickable=True,
    )
    posted_el = _MockUiElement(
        ref=20,
        text="太优雅了",
        cls="android.widget.TextView",
        bounds=(180, 1200, 800, 1300),
        long_clickable=True,
    )

    def _on_input_a(text: str, kw: dict[str, Any]) -> dict[str, Any]:
        ctrl.cur_state = _MockState(ime_visible=True)
        ctrl.cur_elements = (draft_el, send_el)
        ctrl.cur_epoch = 2
        ctrl.cur_hash = "h_draft"
        return {"ok": True, "strategy": "tspi_ctrl_set_text", "char_count": len(text), "submitted": True}

    def _on_tap_a(kw: dict[str, Any]) -> dict[str, Any]:
        assert kw.get("ref") == 15
        assert kw.get("expected_epoch") == 2
        ctrl.cur_state = _MockState(ime_visible=False)
        ctrl.cur_elements = (posted_el,)
        ctrl.cur_epoch = 3
        ctrl.cur_hash = "h_posted"
        return {"ok": True, "action": "tap", "point": [1145, 2575], "ref": 15}

    ctrl.on_input = _on_input_a
    ctrl.on_tap = _on_tap_a
    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
    res_a = bridge.execute_direct_tool_sync("phone_type_text", {"text": "太优雅了", "submit": True}, post_settle_sec=0.0)
    assert res_a["ok"] is True
    assert res_a["typed"] is True
    assert res_a["submitted"] is True
    assert res_a["submit_method"] == "send_button"
    assert res_a["send_button_tapped"]["ref"] == 15
    assert res_a["post_screen"]["ime_visible"] is False
    assert len(ctrl.tap_calls) == 1

    # Case B: Draft remains, ONLY dangerous button ("确认付款") exists -> MUST NOT auto-tap, returns submitted=False
    ctrl_b = _RichPhoneCtrl()
    pay_btn = _MockUiElement(ref=18, text="确认付款", res_id="com.pay:id/btn_send", bounds=(900, 2500, 1200, 2650), clickable=True)
    ctrl_b.on_input = lambda t, kw: (
        setattr(ctrl_b, "cur_elements", (draft_el, pay_btn)) or {"ok": True, "submitted": True}
    )
    bridge_b = PhoneBridge(controller=ctrl_b, fastpath=_NoopFastPath())
    res_b = bridge_b.execute_direct_tool_sync("phone_type_text", {"text": "太优雅了", "submit": True}, post_settle_sec=0.0)
    assert res_b["typed"] is True
    assert res_b["submitted"] is False
    assert res_b["needs_send_tap"] is True
    assert len(ctrl_b.tap_calls) == 0

    # Case C: ActionGuard blocks auto-tap of send button -> replay_kind="phone_tap" (never re-types!) & no leaked post_screen
    ctrl_c = _RichPhoneCtrl()
    ctrl_c.on_input = lambda t, kw: (
        setattr(ctrl_c, "cur_elements", (draft_el, send_el))
        or setattr(ctrl_c, "cur_epoch", 9)
        or {"ok": True, "submitted": True}
    )

    def _on_tap_guard(kw: dict[str, Any]) -> dict[str, Any]:
        raise _FakeGuardError(
            "Sensitive send blocked",
            {"confirm_token": "tok_send_15", "action_summary": "tap:ref:15", "reasons": ["sensitive_screen"], "risk_level": "high"},
        )

    ctrl_c.on_tap = _on_tap_guard
    bridge_c = PhoneBridge(controller=ctrl_c, fastpath=_NoopFastPath())
    res_c = bridge_c.execute_direct_tool_sync("phone_type_text", {"text": "太优雅了", "submit": True}, post_settle_sec=0.0)
    assert res_c["need_confirm"] is True
    assert res_c["typed"] is True
    assert res_c["submitted"] is False
    assert "post_screen" not in res_c
    assert "_raw_vision_frame" not in res_c
    pending = bridge_c.pending_confirmation
    assert pending is not None and pending.replay_kind == "phone_tap" and pending.replay_args == {"ref": 15, "expected_epoch": 9}

    # Case D: Search box where Enter submits cleanly -> zero extra taps, submit_method="enter"
    ctrl_d = _RichPhoneCtrl()
    ctrl_d.on_input = lambda t, kw: (
        setattr(ctrl_d, "cur_elements", (posted_el,)) or {"ok": True, "submitted": True}
    )
    bridge_d = PhoneBridge(controller=ctrl_d, fastpath=_NoopFastPath())
    res_d = bridge_d.execute_direct_tool_sync("phone_type_text", {"text": "泰山派", "submit": True}, post_settle_sec=0.0)
    assert res_d["submitted"] is True and res_d["submit_method"] == "enter"
    assert len(ctrl_d.tap_calls) == 0


def test_orchestrator_sync_single_observe_ordering_and_no_duplicate_dump() -> None:
    """Verify video frame is pushed BEFORE toolResponse using the single post-action observe (0 duplicate dumps)."""

    class _OrderedTransport:
        non_blocking_supported = True

        def __init__(self) -> None:
            self._connected = False
            self._queue: asyncio.Queue[VoiceEvent | None] = asyncio.Queue()
            self.order: list[str] = []
            self.sent_tool_responses: list[list[dict[str, Any]]] = []
            self.sent_frames: list[bytes] = []

        @property
        def is_connected(self) -> bool:
            return self._connected

        @property
        def active_model(self) -> str:
            return "models/gemini-4-live"

        async def connect(self, *, system_instruction: str, tool_declarations: list[dict[str, Any]], resumption_handle: str | None = None) -> None:
            self._connected = True

        async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
            return None

        async def send_audio_stream_end(self) -> None:
            return None

        async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
            self.sent_frames.append(jpeg_bytes)
            self.order.append("video")

        async def send_text_turn(self, text: str, *, end_of_turn: bool = True) -> None:
            return None

        async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
            # Verify payload is strictly JSON-serializable (no binary _raw_vision_frame leakage!)
            json.dumps(responses, ensure_ascii=False)
            self.sent_tool_responses.append(responses)
            self.order.append("tool_response")

        def push_event(self, ev: VoiceEvent) -> None:
            self._queue.put_nowait(ev)

        async def events(self):
            while True:
                ev = await self._queue.get()
                if ev is None:
                    break
                yield ev

        async def close(self) -> None:
            self._connected = False
            self._queue.put_nowait(None)

    async def _run() -> None:
        ctrl = _RichPhoneCtrl()
        ctrl.cur_elements = (
            _MockUiElement(ref=1, text="打开评论", bounds=(900, 1400, 1100, 1600), clickable=True),
        )
        ctrl.cur_epoch = 1
        ctrl.cur_hash = "h1"

        def _on_tap(kw: dict[str, Any]) -> dict[str, Any]:
            ctrl.cur_elements = (
                _MockUiElement(ref=14, text="太优雅了", res_id="com.ss:id/comment_content", bounds=(180, 1200, 800, 1300), long_clickable=True),
            )
            ctrl.cur_epoch = 2
            ctrl.cur_hash = "h2"
            ctrl.cur_color = (90, 40, 150)
            return {"ok": True, "action": "tap", "point": [1000, 1500], "ref": 1}

        ctrl.on_tap = _on_tap

        tr = _OrderedTransport()
        bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
        vcfg = VisionConfig(
            enabled=True,
            idle_fps=0.0,
            active_fps=2.0,
            post_action_delay_sec=0.01,
            post_swipe_delay_sec=0.01,
            post_action_cooldown_sec=0.8,
        )
        src = PhoneScreenSource(bridge, vcfg)
        mux = VideoSourceMux(src)
        streamer = PhoneScreenStreamer(mux, vcfg)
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
            audio_io=NullAudioIO(),
            phone_bridge=bridge,
            video_mux=mux,
            vision_streamer=streamer,
        )
        await orch.start()
        await orch.open_session(start_capture=False, start_vision=True)
        assert ctrl.observe_calls == 1
        assert tr.order == ["video"]

        # Direct phone_tap -> single observe + synchronous video push BEFORE tool_response
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c1", name="phone_tap", args={"text": "打开评论"}),),
            )
        )
        await asyncio.sleep(0.12)
        assert ctrl.observe_calls == 2  # 1 initial + 1 single post-action observe (ZERO duplicate dump!)
        assert tr.order == ["video", "video", "tool_response"]
        resp = tr.sent_tool_responses[-1][0]["response"]
        assert "_raw_vision_frame" not in resp
        assert resp["screen_changed"] is True
        assert resp["tapped_element"]["ref"] == 1
        assert resp["post_screen"]["elements"][0]["text"] == "太优雅了"
        assert orch.metrics["sync_vision_pushes"] == 1

        # phone_read_screen -> read-only fresh observe + video push BEFORE tool_response
        tr.push_event(
            VoiceEvent(
                kind="tool_call",
                tool_calls=(ToolCallItem(call_id="c2", name="phone_read_screen", args={}),),
            )
        )
        await asyncio.sleep(0.10)
        assert ctrl.observe_calls == 3
        assert tr.order[-2:] == ["video", "tool_response"]
        assert tr.sent_tool_responses[-1][0]["response"]["post_screen"]["elements"][0]["ref"] == 14

        # Privacy gate on push_raw_frame: flag_secure raw frame suppresses JPEG
        suppressed_ok = await streamer.push_raw_frame(
            {"package": "com.bank", "activity": ".Pay", "flag_secure": True, "has_password": False, "jpeg_bytes": b"FAKE"},
            reason="post_action:phone_tap",
        )
        assert suppressed_ok is False
        assert streamer.metrics["frames_suppressed"] == 1

        await orch.shutdown()

    asyncio.run(_run())


def test_pipewire_aec_parsing_loop_guard_and_orchestrator_binding() -> None:
    def _pw_dump_with_aec(*, default_sink: str = "bluez_output.20_AF_1B_4D_42_DC.1", aec_state: str = "suspended") -> list[dict[str, Any]]:
        return [
            {
                "id": 33,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": aec_state,
                    "props": {"node.name": DEFAULT_AEC_SOURCE_NAME, "media.class": "Audio/Source"},
                },
            },
            {
                "id": 34,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "suspended",
                    "props": {"node.name": DEFAULT_AEC_SINK_NAME, "media.class": "Audio/Sink"},
                },
            },
            {
                "id": 50,
                "type": "PipeWire:Interface:Metadata",
                "metadata": [
                    {"key": "default.audio.sink", "value": {"name": default_sink}},
                    {"key": "default.audio.source", "value": {"name": "bluez_input.20_AF_1B_4D_42_DC.0"}},
                ],
            },
            {
                "id": 60,
                "type": "PipeWire:Interface:Device",
                "info": {
                    "props": {
                        "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                        "api.bluez5.address": "20:AF:1B:4D:42:DC",
                        "device.description": "Arctis Nova 3P Wireless",
                    },
                    "params": {
                        "Profile": [{"name": "headset-head-unit-msbc"}],
                        "EnumProfile": [{"index": 2, "name": "headset-head-unit-msbc", "available": "yes"}],
                    },
                },
            },
            {
                "id": 61,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "idle",
                    "props": {
                        "node.name": "bluez_output.20_AF_1B_4D_42_DC.1",
                        "media.class": "Audio/Sink",
                        "device.id": 60,
                        "api.bluez5.codec": "msbc",
                    },
                },
            },
            {
                "id": 62,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "idle",
                    "props": {
                        "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                        "media.class": "Audio/Source",
                        "device.id": 60,
                        "api.bluez5.codec": "msbc",
                    },
                },
            },
        ]

    # Healthy AEC -> available=True
    ok_info = parse_pw_dump_aec_nodes(_pw_dump_with_aec())
    assert ok_info["available"] is True
    assert ok_info["source_name"] == DEFAULT_AEC_SOURCE_NAME
    assert ok_info["sink_name"] == DEFAULT_AEC_SINK_NAME
    assert ok_info["loop_warning"] is False

    # Feedback-loop guard: if user set tspi_aec_sink as system default -> available=False, loop_warning=True
    loop_info = parse_pw_dump_aec_nodes(_pw_dump_with_aec(default_sink=DEFAULT_AEC_SINK_NAME))
    assert loop_info["available"] is False and loop_info["loop_warning"] is True

    # Error-state guard
    err_info = parse_pw_dump_aec_nodes(_pw_dump_with_aec(aec_state="error"))
    assert err_info["available"] is False

    # Orchestrator BT HFP + AEC auto-routing
    async def _run() -> None:
        dump_json = json.dumps(_pw_dump_with_aec())
        wpctl_calls: list[list[str]] = []

        async def _fake_run(argv: Any, timeout: float) -> tuple[int, str, str]:
            if argv[0] == "pw-dump":
                return (0, dump_json, "")
            wpctl_calls.append(list(argv))
            return (0, "", "")

        class _RecAudio(NullAudioIO):
            def __init__(self) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=True))
                self.rebinds: list[tuple[Any, Any]] = []

            async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
                self.rebinds.append((capture_device, playback_device))

        bt = BluetoothAudioManager(cmd_runner=_fake_run, use_event_monitor=False)
        audio = _RecAudio()
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(cfg, audio_io=audio, bt_audio=bt, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        dev = await orch._prepare_bluetooth_hfp_audio(start_monitor=False)
        assert dev is not None and dev.is_hfp_duplex_ready
        # Physical BT sink/source set as PipeWire default so tspi_aec_playback/capture link to BT headset,
        # while tspi-live streams target tspi_aec_source / tspi_aec_sink!
        assert ["wpctl", "set-default", "61"] in wpctl_calls
        assert ["wpctl", "set-default", "62"] in wpctl_calls
        assert audio.rebinds[-1] == (DEFAULT_AEC_SOURCE_NAME, DEFAULT_AEC_SINK_NAME)
        assert orch.metrics["aec_active"] is True

    asyncio.run(_run())


def test_echo_duplicate_swipe_suppression_and_consecutive_failure_escalation() -> None:
    # Verify decoupled intent-level tool declarations expose clean Voice Copilot surface
    decls = {d["name"]: d for d in build_fast_brain_tool_declarations()}
    assert "phone_look_screen" in decls
    assert "phone_quick_tap" in decls
    assert "phone_scroll" in decls
    assert "phone_interact" in decls
    assert "phone_execute_task" in decls

    async def _run() -> None:
        ctrl = _RichPhoneCtrl()
        ctrl.cur_elements = (_MockUiElement(ref=1, text="视频A", bounds=(100, 200, 500, 300)),)
        bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
        events: list[UIEvent] = []
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False, post_action_delay_sec=0.0, post_swipe_delay_sec=0.0),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=bridge, event_listener=events.append)

        # 1) First swipe executes normally
        res1, _ = await orch._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="s1")
        assert res1["ok"] is True
        assert len(ctrl.swipe_calls) == 1

        # 2) Assistant says "马上。" and headset mic echoes "马上。" immediately -> flagged as suspected echo
        class _DummyTr:
            is_connected = True

        await orch._handle_voice_event(_DummyTr(), VoiceEvent(kind="output_transcript", text="马上。", detail={"finished": True}))
        await orch._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="马上。", detail={"finished": True}))
        assert orch.metrics["suspected_echo_count"] == 1
        assert any(ev.type == "echo_suspected" for ev in events)

        # 3) Ghost duplicate phone_swipe("down") triggered by echo -> suppressed cleanly!
        res2, sched2 = await orch._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="s2")
        assert res2["ok"] is False and res2["error"] == "duplicate_echo_suppressed"
        assert sched2 == "SILENT"
        assert len(ctrl.swipe_calls) == 1
        assert orch.metrics["echo_suppressed_actions"] == 1

        # 4) Genuine user utterance "再往下滑" clears echo gate -> next swipe executes!
        await orch._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="再往下滑", detail={"finished": True}))
        res3, _ = await orch._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="s3")
        assert res3["ok"] is True
        assert len(ctrl.swipe_calls) == 2

        # 5) Genuine user reply arriving >1.0s after assistant question is NOT flagged as echo
        orch._model_speaking = False
        orch._last_assistant_speech_mono = time.monotonic() - 1.5
        assert orch._is_likely_self_echo("往下滑", time.monotonic()) is False

        # 6) Two consecutive failures attach escalation_hint recommending delegate_deep_task
        orch._consecutive_direct_failures = 0
        fail1, _ = await orch._dispatch_direct_hand_eye_tool("phone_tap", {"x": 925, "y": 2627}, call_id="f1")
        assert fail1["ok"] is False and "escalation_hint" not in fail1
        fail2, _ = await orch._dispatch_direct_hand_eye_tool("phone_tap", {"x": 925, "y": 2627}, call_id="f2")
        assert fail2["ok"] is False and "delegate_deep_task" in fail2["escalation_hint"]

    asyncio.run(_run())


def test_pr5_stage1_regressions_h1_h2_h3_m4_l1_l3() -> None:
    """Regressions for Stage-1 Reviewer 1 findings H1, H2, H3, M4, L1, L3."""
    # H1a: Android SearchView (e.g. ColorOS Settings search) retains query text AFTER Enter submits
    # (ime_visible=False, focused=False, screen_changed=True) -> MUST report submitted=True with 0 extra taps!
    ctrl_s = _RichPhoneCtrl()
    ctrl_s.cur_state = _MockState(package="com.android.settings", ime_visible=True)
    ctrl_s.cur_elements = (
        _MockUiElement(ref=20, text="", res_id="com.android.settings:id/search_src_text", cls="android.widget.EditText", bounds=(100, 180, 950, 260), editable=True, focused=True),
        _MockUiElement(ref=21, text="搜索", bounds=(980, 180, 1180, 260), clickable=True),
    )
    ctrl_s.cur_hash = "search_before"
    bridge_s = PhoneBridge(controller=ctrl_s, fastpath=_NoopFastPath())
    bridge_s.capture_vision_frame_sync()  # seed before_meta

    def _on_search_input(text: str, kw: dict[str, Any]) -> dict[str, Any]:
        ctrl_s.cur_state = _MockState(package="com.android.settings", ime_visible=False)
        ctrl_s.cur_elements = (
            _MockUiElement(ref=16, text="蓝牙", res_id="com.android.settings:id/search_src_text", cls="android.widget.EditText", bounds=(100, 180, 950, 260), editable=True, focused=False),
            _MockUiElement(ref=21, text="搜索", bounds=(980, 180, 1180, 260), clickable=True),
            _MockUiElement(ref=30, text="AI 搜索更多结果", bounds=(100, 400, 900, 500), clickable=True),
        )
        ctrl_s.cur_hash = "search_results"
        return {"ok": True, "submitted": True}

    ctrl_s.on_input = _on_search_input
    res_s = bridge_s.execute_direct_tool_sync("phone_type_text", {"text": "蓝牙", "submit": True}, post_settle_sec=0.0)
    # L1: default return MUST be strictly JSON-serializable with no `_raw_vision_frame`
    assert "_raw_vision_frame" not in res_s
    json.dumps(res_s, ensure_ascii=False)
    assert res_s["submitted"] is True
    assert res_s["submit_verified"] is True
    assert res_s["submit_method"] == "enter"
    assert len(ctrl_s.tap_calls) == 0

    # H1b: Unchanged screen (draft missing & screen_changed=False) MUST NOT claim submitted=True
    ctrl_u = _RichPhoneCtrl()
    ctrl_u.cur_elements = (_MockUiElement(ref=1, text="首页", bounds=(100, 300, 400, 400)),)
    ctrl_u.cur_hash = "static_h"
    bridge_u = PhoneBridge(controller=ctrl_u, fastpath=_NoopFastPath())
    bridge_u.capture_vision_frame_sync()
    res_u = bridge_u.execute_direct_tool_sync("phone_type_text", {"text": "test", "submit": True}, post_settle_sec=0.0)
    assert res_u["submitted"] is False and res_u["submit_verified"] is False

    # H1c: Redacted post_screen MUST report submitted=None, submit_verified=False
    ctrl_r = _RichPhoneCtrl()
    ctrl_r.cur_state = _MockState(flag_secure=True)
    bridge_r = PhoneBridge(controller=ctrl_r, fastpath=_NoopFastPath())
    res_r = bridge_r.execute_direct_tool_sync("phone_type_text", {"text": "test", "submit": True}, post_settle_sec=0.0)
    assert res_r["submitted"] is None and res_r["submit_verified"] is False

    # H2: Strict _find_submit_buttons safety: reject loose res_id with conflicting text, reject non-clickable
    # TextView, reject comment-row "回复", and pick adjacent unlabeled `iv_send` icon
    draft_box = _MockUiElement(ref=10, text="太优雅了", cls="android.widget.EditText", bounds=(40, 2500, 1020, 2640), editable=True, focused=True)
    els_h2 = (
        draft_box,
        _MockUiElement(ref=11, text="提交订单", res_id="com.shop:id/btn_submit_order", bounds=(900, 2500, 1200, 2640), clickable=True),
        _MockUiElement(ref=12, text="获取验证码", res_id="com.auth:id/btn_send_code", bounds=(900, 2500, 1200, 2640), clickable=True),
        _MockUiElement(ref=13, text="搜索", cls="android.widget.TextView", bounds=(900, 2500, 1200, 2640), clickable=False),
        _MockUiElement(ref=14, text="回复", bounds=(900, 1800, 1100, 1900), clickable=True),
        _MockUiElement(ref=15, text="", desc="", res_id="com.ss:id/iv_send", bounds=(1060, 2510, 1220, 2630), clickable=True),
        _MockUiElement(ref=16, text="", desc="", res_id="com.ss:id/btn_send", bounds=(1060, 300, 1220, 400), clickable=True),  # far from draft -> skipped
    )
    cands_h2 = _find_submit_buttons(els_h2, 1264, 2780, draft_el=draft_box)
    assert [el.ref for el, _ in cands_h2] == [15]

    # H3: Secondary auto-tap MUST receive confirm_token=None (NEVER the consumed input_text token!)
    ctrl_h3 = _RichPhoneCtrl()
    send_ok = _MockUiElement(ref=15, text="发送", bounds=(1060, 2510, 1220, 2630), clickable=True)
    ctrl_h3.on_input = lambda t, kw: (
        setattr(ctrl_h3, "cur_state", _MockState(ime_visible=True))
        or setattr(ctrl_h3, "cur_elements", (draft_box, send_ok))
        or {"ok": True, "submitted": True}
    )
    ctrl_h3.on_tap = lambda kw: (
        setattr(ctrl_h3, "cur_state", _MockState(ime_visible=False))
        or setattr(ctrl_h3, "cur_elements", ())
        or {"ok": True, "point": [1140, 2570], "ref": kw.get("ref")}
    )
    bridge_h3 = PhoneBridge(controller=ctrl_h3, fastpath=_NoopFastPath())
    bridge_h3.execute_direct_tool_sync(
        "phone_type_text", {"text": "太优雅了", "submit": True}, confirm_token="tok_consumed_1", post_settle_sec=0.0
    )
    assert ctrl_h3.input_calls[-1]["confirm_token"] == "tok_consumed_1"
    assert ctrl_h3.tap_calls[-1]["confirm_token"] is None

    # M4: Status-bar clock tick does NOT flip screen_changed; bool & partial coords rejected; joint segment scale
    raw_t1 = {
        "package": "com.app",
        "activity": ".Main",
        "ui_epoch": 1,
        "ui_hash": "same_h",
        "ime_visible": False,
        "orig_width": 1000,
        "orig_height": 2000,
        "elements": (
            _MockUiElement(ref=1, text="12:01", res_id="com.android.systemui:id/clock", bounds=(20, 10, 150, 70)),
            _MockUiElement(ref=2, text="正文内容", bounds=(100, 400, 800, 500)),
        ),
    }
    raw_t2 = {
        **raw_t1,
        "ui_epoch": 2,
        "elements": (
            _MockUiElement(ref=1, text="12:02", res_id="com.android.systemui:id/clock", bounds=(20, 10, 150, 70)),
            _MockUiElement(ref=2, text="正文内容", bounds=(100, 400, 800, 500)),
        ),
    }
    before_t1 = {
        "package": "com.app",
        "activity": ".Main",
        "ime_visible": False,
        "ui_hash": "same_h",
        "visible_texts": ["正文内容"],
        "privacy_redacted": False,
    }
    sum_t2 = build_post_screen_summary(raw_t2, before_meta=before_t1)
    assert sum_t2 is not None and sum_t2["screen_changed"] is False

    # Bool rejected, joint legacy [0,1] corner segment preserves consistent scale
    for bx, by in ((True, 500), (500, False)):
        try:
            _normalize_grid_point(bx, by)
            assert False, "expected bool coordinate rejection"
        except ValueError:
            pass
    assert _normalize_grid_segment(0.0, 1.0, 0.5, 0.2) == (0.0, 1.0, 0.5, 0.2, True)
    assert _normalize_grid_segment(0, 1000, 500, 200) == (0.0, 1.0, 0.5, 0.2, True)

    partial_sw = bridge_u.execute_direct_tool_sync("phone_swipe", {"x1": 500, "y1": 2600}, post_settle_sec=0.0)
    assert partial_sw["ok"] is False and partial_sw["error"] == "coordinates_out_of_range"

    # L3: _format_compact_element dict branch includes role
    el_dict_fmt = _format_compact_element({"ref": 5, "text": "发送", "flags": ["click"], "bounds": [0, 0, 100, 100]}, 1000, 1000)
    assert el_dict_fmt is not None and el_dict_fmt["role"] == "button"


def test_pr5_stage1_regressions_h4_m1_m2_m3_m5() -> None:
    """Regressions for Stage-1 Reviewer 1 findings H4, M1, M2, M3, M5."""
    # M2c: default.configured.audio.sink loop warning detection
    cfg_loop_dump = [
        {"id": 33, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SOURCE_NAME, "media.class": "Audio/Source"}}},
        {"id": 34, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SINK_NAME, "media.class": "Audio/Sink"}}},
        {"id": 50, "type": "PipeWire:Interface:Metadata", "props": {"metadata.name": "default"}, "metadata": [
            {"key": "default.configured.audio.sink", "value": {"name": DEFAULT_AEC_SINK_NAME}},
        ]},
    ]
    info_loop = parse_pw_dump_aec_nodes(cfg_loop_dump)
    assert info_loop["available"] is False and info_loop["loop_warning"] is True

    async def _run() -> None:
        # M2a: Partial device pin disables AEC (never split capture/playback!)
        healthy_dump = json.dumps([
            {"id": 33, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SOURCE_NAME, "media.class": "Audio/Source"}}},
            {"id": 34, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SINK_NAME, "media.class": "Audio/Sink"}}},
        ])

        async def _dump_ok(argv: Any, timeout: float) -> tuple[int, str, str]:
            return (0, healthy_dump, "")

        bt_half = BluetoothAudioManager(cmd_runner=_dump_ok, use_event_monitor=False)
        cfg_half = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True, capture_device="hw_mic", playback_device=None),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch_half = DualBrainOrchestrator(cfg_half, audio_io=NullAudioIO(cfg_half.audio), bt_audio=bt_half, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        assert await orch_half._detect_pipewire_aec_pair() == (None, None)

        # M2b: When bt_audio is None and AEC was active then disappears, audio unbinds back to (None, None)
        class _RebindTrackAudio(NullAudioIO):
            def __init__(self) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=True))
                self.rebinds: list[tuple[Any, Any]] = []

            async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
                self.rebinds.append((capture_device, playback_device))

        au_unbind = _RebindTrackAudio()
        cfg_nobt = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True, bt_auto_hfp=False),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch_nobt = DualBrainOrchestrator(cfg_nobt, audio_io=au_unbind, bt_audio=None, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch_nobt._aec_active = True
        await orch_nobt._prepare_bluetooth_hfp_audio(start_monitor=False)
        assert au_unbind.rebinds[-1] == (None, None)
        assert orch_nobt._aec_active is False

        # Main orchestrator for H4, M1, M3, M5
        ctrl = _RichPhoneCtrl()
        ctrl.cur_elements = (_MockUiElement(ref=1, text="视频", bounds=(100, 300, 500, 400)),)
        bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
        vcfg = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.0, post_swipe_delay_sec=0.0, post_action_cooldown_sec=1.0)
        streamer = PhoneScreenStreamer(VideoSourceMux(PhoneScreenSource(bridge, vcfg)), vcfg)
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=vcfg,
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=bridge, vision_streamer=streamer)

        class _DummyTr:
            is_connected = True

        # M5: phone_read_screen during SPEAKING preserves AssistantState.SPEAKING
        orch._state = AssistantState.SPEAKING
        orch._model_speaking = True
        r_read, _ = await orch._dispatch_direct_hand_eye_tool("phone_read_screen", {}, call_id="rd1")
        assert r_read["ok"] is True
        assert orch.state == AssistantState.SPEAKING

        # M1: Two normal phone_type_text(submit=False) calls do NOT increment failure counter or escalate
        orch._consecutive_direct_failures = 0
        t1, _ = await orch._dispatch_direct_hand_eye_tool("phone_type_text", {"text": "你好", "submit": False}, call_id="t1")
        t2, _ = await orch._dispatch_direct_hand_eye_tool("phone_type_text", {"text": "世界", "submit": False}, call_id="t2")
        assert t1["ok"] is True and t2["ok"] is True
        assert orch._consecutive_direct_failures == 0
        assert "escalation_hint" not in t2

        # H4a: Emergency stop word while model speaking is NEVER suppressed even if assistant spoke it
        interrupted = []
        orig_interrupt = orch.interrupt_all

        async def _spy_interrupt(*, reason: str = "") -> dict[str, Any]:
            interrupted.append(reason)
            return await orig_interrupt(reason=reason)

        orch.interrupt_all = _spy_interrupt  # type: ignore[method-assign]
        orch._model_speaking = True
        orch._direct_actions_in_flight = 1
        await orch._handle_voice_event(_DummyTr(), VoiceEvent(kind="output_transcript", text="停下", detail={"finished": True}))
        await orch._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="停下", detail={"finished": True}))
        assert "asr_barge_in_stop" in interrupted
        orch._direct_actions_in_flight = 0

        # H4b: Echo arriving DURING swipe #1 execution still suppresses ghost swipe #2 (action start stamp!)
        orch._last_genuine_user_mono = 0.0
        orch._last_echo_mono = 0.0
        orch._last_direct_action_sig = None

        def _slow_swipe(kw: dict[str, Any]) -> dict[str, Any]:
            # Simulate assistant speaking + acoustic echo arriving mid-swipe BEFORE swipe returns
            now_mid = time.monotonic()
            orch._last_echo_mono = now_mid
            return {"ok": True, "action": "swipe", "direction": kw.get("direction")}

        ctrl.on_swipe = _slow_swipe
        sw1, _ = await orch._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="sw_mid1")
        assert sw1["ok"] is True
        sw2, sched2 = await orch._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="sw_mid2")
        assert sw2["ok"] is False and sw2["error"] == "duplicate_echo_suppressed" and sched2 == "SILENT"

        # M3: push_raw_frame on suppressed frame sets cooldown without extending _active_until
        streamer._running = True
        streamer._paused = False
        streamer._transport = _DummyTr()  # type: ignore[assignment]
        streamer._active_until = 0.0
        streamer._post_action_cooldown_until = 0.0
        sup = await streamer.push_raw_frame(
            {"package": "com.bank", "activity": ".Pin", "flag_secure": True, "jpeg_bytes": b""},
            reason="post_action:phone_tap",
        )
        assert sup is False
        assert streamer._active_until == 0.0
        assert streamer._post_action_cooldown_until > time.monotonic()

    asyncio.run(_run())


def test_pr5_stage2_regressions_h1_h2_h3_m1_m2_l1_l2() -> None:
    """Regressions for Stage-2 Reviewer 2 findings H1, H2, H3, M1, M2, L1, L2."""
    # L2a: parse_pw_dump_aec_nodes handles JSON-encoded string values like '"tspi_aec_sink"'
    str_meta_dump = [
        {"id": 33, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SOURCE_NAME, "media.class": "Audio/Source"}}},
        {"id": 34, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SINK_NAME, "media.class": "Audio/Sink"}}},
        {"id": 50, "type": "PipeWire:Interface:Metadata", "props": {"metadata.name": "default"}, "metadata": [
            {"key": "default.audio.sink", "value": json.dumps(DEFAULT_AEC_SINK_NAME)},
        ]},
    ]
    str_info = parse_pw_dump_aec_nodes(str_meta_dump)
    assert str_info["available"] is False and str_info["loop_warning"] is True

    # H3a: _find_submit_buttons rejects zero-area bounds, far-away top-bar "搜索", and far-away bottom-tab "发布"
    # on a single-line comment bar; allows top-right "发布" on a multi-line compose area.
    comment_bar = _MockUiElement(ref=10, text="太优雅了", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=True)
    els_far = (
        comment_bar,
        _MockUiElement(ref=11, text="搜索", bounds=(1050, 180, 1220, 280), clickable=True),  # far top-bar search -> reject!
        _MockUiElement(ref=12, text="发布", bounds=(500, 1400, 760, 1500), clickable=True),  # far mid/tab button -> reject!
        _MockUiElement(ref=13, text="发送", bounds=(0, 0, 0, 0), clickable=True),  # zero-area -> reject!
        _MockUiElement(ref=14, text="提交", bounds=(900, 400, 1180, 500), clickable=True),  # far submit -> reject!
    )
    assert _find_submit_buttons(els_far, 1264, 2780, draft_el=comment_bar) == []

    # Multi-line compose area (height >= 20% screen) DOES allow right-aligned toolbar "发布"
    compose_box = _MockUiElement(ref=20, text="长文内容", cls="android.widget.EditText", bounds=(40, 400, 1220, 1400), editable=True, focused=True)
    top_right_pub = _MockUiElement(ref=21, text="发布", bounds=(1020, 160, 1220, 260), clickable=True)
    assert [el.ref for el, _ in _find_submit_buttons((compose_box, top_right_pub), 1264, 2780, draft_el=compose_box)] == [21]

    # H3b: Non-submitting Enter that merely dismisses IME/focus while leaving draft in non-search EditText
    # MUST NOT false-positive submitted=True!
    ctrl_h3b = _RichPhoneCtrl()
    ctrl_h3b.cur_elements = (
        _MockUiElement(ref=10, text="", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=True),
    )
    ctrl_h3b.cur_hash = "pre_type"
    bridge_h3b = PhoneBridge(controller=ctrl_h3b, fastpath=_NoopFastPath())
    bridge_h3b.capture_vision_frame_sync()
    ctrl_h3b.on_input = lambda t, kw: (
        setattr(ctrl_h3b, "cur_state", _MockState(ime_visible=False))
        or setattr(
            ctrl_h3b,
            "cur_elements",
            (_MockUiElement(ref=10, text="太优雅了", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=False),),
        )
        or setattr(ctrl_h3b, "cur_hash", "post_type_unsent")
        or {"ok": True, "submitted": True}
    )
    res_h3b = bridge_h3b.execute_direct_tool_sync("phone_type_text", {"text": "太优雅了", "submit": True}, post_settle_sec=0.0)
    assert res_h3b["submitted"] is False and res_h3b["needs_send_tap"] is True

    # H3c: Step-2 Send tap that merely dismisses IME/focus while leaving draft MUST NOT false-positive submitted=True
    ctrl_h3c = _RichPhoneCtrl()
    ctrl_h3c.cur_elements = (
        _MockUiElement(ref=10, text="", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=True),
    )
    ctrl_h3c.cur_hash = "pre_type_c"
    bridge_h3c = PhoneBridge(controller=ctrl_h3c, fastpath=_NoopFastPath())
    bridge_h3c.capture_vision_frame_sync()
    send_btn_c = _MockUiElement(ref=15, text="发送", bounds=(1050, 2480, 1230, 2600), clickable=True)
    ctrl_h3c.on_input = lambda t, kw: (
        setattr(ctrl_h3c, "cur_state", _MockState(ime_visible=True))
        or setattr(
            ctrl_h3c,
            "cur_elements",
            (_MockUiElement(ref=10, text="太优雅了", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=True), send_btn_c),
        )
        or setattr(ctrl_h3c, "cur_hash", "post_type_c")
        or {"ok": True, "submitted": True}
    )
    ctrl_h3c.on_tap = lambda kw: (
        setattr(ctrl_h3c, "cur_state", _MockState(ime_visible=False))
        or setattr(
            ctrl_h3c,
            "cur_elements",
            (_MockUiElement(ref=10, text="太优雅了", cls="android.widget.EditText", bounds=(40, 2480, 1020, 2600), editable=True, focused=False), send_btn_c),
        )
        or setattr(ctrl_h3c, "cur_hash", "post_tap_still_unsent_c")
        or {"ok": True, "point": [1140, 2540], "ref": 15}
    )
    res_h3c = bridge_h3c.execute_direct_tool_sync("phone_type_text", {"text": "太优雅了", "submit": True}, post_settle_sec=0.0)
    assert res_h3c["submitted"] is False and res_h3c["needs_send_tap"] is True

    # M2: TaskCancelledError during stale-element post-observe returns task_cancelled instead of escaping
    class _CancelOnStaleCtrl(_RichPhoneCtrl):
        def tap(self, **kwargs: Any) -> dict[str, Any]:
            class _Stale(RuntimeError):
                code = "stale_element"

            raise _Stale("stale ref #7")

        def observe(self, **kwargs: Any) -> _MockObs:
            class _Cancelled(RuntimeError):
                code = "task_cancelled"

            raise _Cancelled("barge_in")

    bridge_m2 = PhoneBridge(controller=_CancelOnStaleCtrl(), fastpath=_NoopFastPath())
    res_m2 = bridge_m2.execute_direct_tool_sync("phone_tap", {"ref": 7}, post_settle_sec=0.0)
    assert res_m2["ok"] is False and res_m2["error"] == "task_cancelled"
    # L2b: PhoneBridge.close() clears cached screen meta
    bridge_h3c.close()
    assert bridge_h3c._get_cached_screen_meta() is None

    async def _run() -> None:
        # H1: Privacy-suppressed post-action raw_frame MUST NOT fall through to notify_action_completed() or push_now()
        class _TrackTransport:
            non_blocking_supported = True

            def __init__(self) -> None:
                self._connected = True
                self._queue: asyncio.Queue[VoiceEvent | None] = asyncio.Queue()
                self.sent_tool_responses: list[list[dict[str, Any]]] = []
                self.sent_frames: list[bytes] = []

            @property
            def is_connected(self) -> bool:
                return self._connected

            @property
            def active_model(self) -> str:
                return "models/gemini-4-live"

            async def connect(self, **kwargs: Any) -> None:
                self._connected = True

            async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
                return None

            async def send_audio_stream_end(self) -> None:
                return None

            async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
                self.sent_frames.append(jpeg_bytes)

            async def send_text_turn(self, text: str, *, end_of_turn: bool = True) -> None:
                return None

            async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
                self.sent_tool_responses.append(responses)

            def push_event(self, ev: VoiceEvent) -> None:
                self._queue.put_nowait(ev)

            async def events(self):
                while True:
                    ev = await self._queue.get()
                    if ev is None:
                        break
                    yield ev

            async def close(self) -> None:
                self._connected = False
                self._queue.put_nowait(None)

        ctrl_h1 = _RichPhoneCtrl()
        ctrl_h1.cur_elements = (_MockUiElement(ref=1, text="去支付", bounds=(100, 400, 400, 500), clickable=True),)
        ctrl_h1.on_tap = lambda kw: (
            setattr(ctrl_h1, "cur_state", _MockState(package="com.bank", flag_secure=True))
            or {"ok": True, "point": [250, 450], "ref": 1}
        )
        tr_h1 = _TrackTransport()
        bridge_h1 = PhoneBridge(controller=ctrl_h1, fastpath=_NoopFastPath())
        vcfg_h1 = VisionConfig(enabled=True, idle_fps=0.0, post_action_delay_sec=0.01, post_action_cooldown_sec=1.0)
        streamer_h1 = PhoneScreenStreamer(VideoSourceMux(PhoneScreenSource(bridge_h1, vcfg_h1)), vcfg_h1)
        cfg_h1 = AppConfig(
            live=LiveConfig(token="fake", idle_timeout_sec=60.0),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=vcfg_h1,
            ui_bus=UIBusConfig(enabled=False),
        )
        orch_h1 = DualBrainOrchestrator(cfg_h1, transport_factory=lambda: tr_h1, audio_io=NullAudioIO(), phone_bridge=bridge_h1, vision_streamer=streamer_h1)
        await orch_h1.start()
        await orch_h1.open_session(start_capture=False, start_vision=True)
        obs_after_start = ctrl_h1.observe_calls
        streamer_h1._active_until = 0.0

        tr_h1.push_event(VoiceEvent(kind="tool_call", tool_calls=(ToolCallItem(call_id="c_sec", name="phone_tap", args={"text": "去支付"}),)))
        await asyncio.sleep(0.12)
        # Pre-state `flag_secure=True` short-circuits observe() completely (0 extra observe calls),
        # and orchestrator MUST NOT fall through to notify_action_completed() or push_now()!
        assert ctrl_h1.observe_calls == obs_after_start
        assert streamer_h1.metrics["frames_suppressed"] == 1
        assert streamer_h1._active_until == 0.0  # active burst NOT extended on sensitive screen!
        assert len(tr_h1.sent_tool_responses) == 1

        # Also test `has_password=True` (runs observe() once inside tool, ZERO duplicate observe afterwards!)
        ctrl_h1.on_tap = lambda kw: (
            setattr(ctrl_h1, "cur_state", _MockState(package="com.login", flag_secure=False))
            or setattr(ctrl_h1, "cur_elements", (_MockUiElement(ref=2, text="", bounds=(100, 400, 900, 500), editable=True, password=True),))
            or {"ok": True, "point": [250, 450], "ref": 1}
        )
        tr_h1.push_event(VoiceEvent(kind="tool_call", tool_calls=(ToolCallItem(call_id="c_pwd", name="phone_tap", args={"text": "密码登录"}),)))
        await asyncio.sleep(0.12)
        assert ctrl_h1.observe_calls == obs_after_start + 1
        assert streamer_h1.metrics["frames_suppressed"] == 2
        assert streamer_h1._active_until == 0.0
        assert len(tr_h1.sent_tool_responses) == 2

        # H2: Exception inside process_raw_frame MUST be caught in push_raw_frame so tool_response still delivers!
        class _BoomSource(PhoneScreenSource):
            async def process_raw_frame(self, raw: Any, **kwargs: Any) -> Any:
                raise RuntimeError("pillow_encode_boom")

        ctrl_h2 = _RichPhoneCtrl()
        ctrl_h2.cur_elements = (_MockUiElement(ref=1, text="继续", bounds=(100, 400, 400, 500), clickable=True),)
        tr_h2 = _TrackTransport()
        bridge_h2 = PhoneBridge(controller=ctrl_h2, fastpath=_NoopFastPath())
        streamer_h2 = PhoneScreenStreamer(VideoSourceMux(_BoomSource(bridge_h2, vcfg_h1)), vcfg_h1)
        orch_h2 = DualBrainOrchestrator(cfg_h1, transport_factory=lambda: tr_h2, audio_io=NullAudioIO(), phone_bridge=bridge_h2, vision_streamer=streamer_h2)
        await orch_h2.start()
        await orch_h2.open_session(start_capture=False, start_vision=True)
        tr_h2.push_event(VoiceEvent(kind="tool_call", tool_calls=(ToolCallItem(call_id="c_boom", name="phone_tap", args={"text": "继续"}),)))
        await asyncio.sleep(0.10)
        assert len(tr_h2.sent_tool_responses) == 1
        assert tr_h2.sent_tool_responses[0][0]["response"]["ok"] is True
        assert streamer_h2.metrics["frames_errors"] >= 1

        # M1: Streamed 1-char echo chunks ("马" + "上") detected as echo and trailing 1-char chunk does NOT disarm gate,
        # while genuine 1-char-streamed user utterance ("再" + "往") DOES disarm gate!
        class _DummyTr:
            is_connected = True

        ctrl_m1 = _RichPhoneCtrl()
        orch_m1 = DualBrainOrchestrator(
            AppConfig(live=LiveConfig(token="fake"), slow_brain=SlowBrainConfig(api_key="fake"), audio=AudioConfig(backend="null"), vision=VisionConfig(enabled=False, post_swipe_delay_sec=0.0), ui_bus=UIBusConfig(enabled=False)),
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=ctrl_m1, fastpath=_NoopFastPath()),
        )
        r_sw1, _ = await orch_m1._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="m1_1")
        assert r_sw1["ok"] is True
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="output_transcript", text="马", detail={"finished": False}))
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="output_transcript", text="上。", detail={"finished": True}))
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="马", detail={"finished": False}))
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="上", detail={"finished": True}))
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="啊", detail={"finished": True}))  # isolated 1-char trailing fragment
        assert orch_m1.metrics["suspected_echo_count"] == 1
        r_sw2, sched_m1 = await orch_m1._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="m1_2")
        assert r_sw2["error"] == "duplicate_echo_suppressed" and sched_m1 == "SILENT"
        # Genuine user streamed as two 1-char chunks ("再", "往") disarms echo gate cleanly
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="再", detail={"finished": False}))
        await orch_m1._handle_voice_event(_DummyTr(), VoiceEvent(kind="input_transcript", text="往", detail={"finished": True}))
        r_sw3, _ = await orch_m1._dispatch_direct_hand_eye_tool("phone_swipe", {"direction": "down"}, call_id="m1_3")
        assert r_sw3["ok"] is True

        # L1: When ensure_hfp_duplex() raises, _prepare_bluetooth_hfp_audio still falls through to AEC + rebind!
        healthy_dump = json.dumps([
            {"id": 33, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SOURCE_NAME, "media.class": "Audio/Source"}}},
            {"id": 34, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {"node.name": DEFAULT_AEC_SINK_NAME, "media.class": "Audio/Sink"}}},
        ])

        class _ErrBT(BluetoothAudioManager):
            async def ensure_hfp_duplex(self, **kwargs: Any) -> Any:
                raise RuntimeError("bt_probe_failed")

        async def _dump_l1(argv: Any, timeout: float) -> tuple[int, str, str]:
            return (0, healthy_dump, "")

        class _TrackRebind(NullAudioIO):
            def __init__(self) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=True))
                self.rebinds: list[tuple[Any, Any]] = []

            async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
                self.rebinds.append((capture_device, playback_device))

        au_l1 = _TrackRebind()
        orch_l1 = DualBrainOrchestrator(
            AppConfig(live=LiveConfig(token="fake"), slow_brain=SlowBrainConfig(api_key="fake"), audio=AudioConfig(backend="pipewire", enable_aec=True), vision=VisionConfig(enabled=False), ui_bus=UIBusConfig(enabled=False)),
            audio_io=au_l1,
            bt_audio=_ErrBT(cmd_runner=_dump_l1, use_event_monitor=False),
            phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()),
        )
        dev_l1 = await orch_l1._prepare_bluetooth_hfp_audio(start_monitor=False)
        assert dev_l1 is None
        assert au_l1.rebinds[-1] == (DEFAULT_AEC_SOURCE_NAME, DEFAULT_AEC_SINK_NAME)
        assert orch_l1.metrics["aec_active"] is True

        await orch_h1.shutdown()
        await orch_h2.shutdown()

    asyncio.run(_run())


def test_pr6_tune_script_quantum_aec_latency_and_bt_bounce() -> None:
    """PR #6: Verify tune_rk3576_audio.sh enforces 30 ms LCM(7.5ms mSBC, 10ms WebRTC) & audio-only BT bounce."""
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "tune_rk3576_audio.sh"
    text = script.read_text(encoding="utf-8")
    assert "default.clock.quantum       = 1440" in text
    assert "default.clock.min-quantum   = 1440" in text
    assert "default.clock.max-quantum   = 2880" in text
    assert "node.latency   = 480/16000" in text
    assert "240/16000" not in text
    assert "collect_connected_bt_audio_macs" in text
    assert 'bluetoothctl disconnect "$mac"' in text
    assert 'bluetoothctl connect "$mac"' in text
    assert "^[[:space:]]*UUID:[[:space:]]" in text
    assert "WARN: Failed to reconnect Bluetooth audio device" in text
    assert '("tspi_aec_source", src_lat), ("tspi_aec_sink", sink_lat)' in text


def test_pr6_bluetooth_reset_hfp_connection_and_monitor_suppression() -> None:
    """PR #6: `reset_hfp_connection` atomically bounces BT HFP mSBC and suppresses spurious monitor checks."""
    mac = "20:AF:1B:4D:42:DC"

    def _dump(card_id: int | None, active_profile: str = "headset-head-unit-msbc") -> str:
        if card_id is None:
            return "[]"
        objs: list[dict[str, Any]] = [
            {
                "id": card_id,
                "type": "PipeWire:Interface:Device",
                "info": {
                    "props": {
                        "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                        "api.bluez5.address": mac,
                        "device.description": "Arctis Nova 3P Wireless",
                    },
                    "params": {
                        "Profile": [{"index": 2, "name": active_profile}],
                        "EnumProfile": [
                            {"index": 0, "name": "off"},
                            {"index": 1, "name": "a2dp-sink"},
                            {"index": 2, "name": "headset-head-unit-msbc"},
                        ],
                    },
                },
            }
        ]
        if active_profile == "headset-head-unit-msbc":
            objs.extend(
                [
                    {
                        "id": card_id + 1,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_output.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Sink",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                    {
                        "id": card_id + 2,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Source",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                ]
            )
        return json.dumps(objs)

    async def _run() -> None:
        calls: list[list[str]] = []
        stage = {"card_id": 60, "profile": "headset-head-unit-msbc"}

        async def _fake_run(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmd = list(argv)
            calls.append(cmd)
            if cmd[:2] == ["bluetoothctl", "disconnect"]:
                stage["card_id"] = None
                return (0, "Successful disconnected", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                stage["card_id"] = 90
                stage["profile"] = "a2dp-sink"
                return (0, "Connection successful", "")
            if cmd[:2] == ["wpctl", "set-profile"]:
                stage["profile"] = "headset-head-unit-msbc"
                return (0, "", "")
            if cmd[0] == "pw-dump":
                return (0, _dump(stage["card_id"], stage["profile"]), "")
            return (0, "", "")

        bt = BluetoothAudioManager(target_mac=mac, cmd_runner=_fake_run, use_event_monitor=False)
        initial = await bt.ensure_hfp_duplex(set_default=True)
        assert initial is not None and initial.card_id == 60

        # While _resetting is True, _monitor_check_once MUST bail early without calling on_disconnected
        bt._resetting = True
        disc_calls: list[str] = []

        async def _on_disc(m: str) -> None:
            disc_calls.append(m)

        async def _on_reconn(d: Any) -> None:
            return None

        mon_ok = await bt._monitor_check_once(
            state={"disconnected_notified": False, "failed_upgrade_target": None},
            tracked_ids={60},
            on_reconnected=_on_reconn,
            on_disconnected=_on_disc,
        )
        assert mon_ok is False and disc_calls == []
        bt._resetting = False

        recovered = await bt.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=1.0)
        assert recovered is not None
        assert recovered.card_id == 90
        assert recovered.is_hfp_duplex_ready is True
        assert bt.is_resetting is False
        assert ["bluetoothctl", "disconnect", mac] in calls
        assert ["bluetoothctl", "connect", mac] in calls
        assert ["wpctl", "set-profile", "90", "2"] in calls
        assert ["wpctl", "set-default", "91"] in calls
        assert ["wpctl", "set-default", "92"] in calls

    asyncio.run(_run())


def test_pr6_capture_loop_silent_bt_mic_one_shot_auto_recovery() -> None:
    """PR #6: Dead-from-birth all-zero BT HFP PCM triggers one-shot HFP reset; never loops or resets non-BT mic."""
    from tspi_live.bluetooth_audio import BluetoothAudioDevice

    mac = "20:AF:1B:4D:42:DC"
    bt_dev = BluetoothAudioDevice(
        card_id=60,
        card_name="bluez_card.20_AF_1B_4D_42_DC",
        mac=mac,
        description="Arctis Nova 3P Wireless",
        active_profile="headset-head-unit-msbc",
        available_profiles=((0, "off"), (2, "headset-head-unit-msbc")),
        sink_id=61,
        sink_name="bluez_output.20_AF_1B_4D_42_DC.0",
        sink_codec="msbc",
        source_id=62,
        source_name="bluez_input.20_AF_1B_4D_42_DC.0",
        source_codec="msbc",
    )

    class _FakeLiveAudio(NullAudioIO):
        def __init__(self, streams: list[list[bytes]], *, active_cap: str | None = DEFAULT_AEC_SOURCE_NAME) -> None:
            super().__init__(AudioConfig(backend="pipewire", enable_aec=True))
            self._streams = list(streams)
            self._active_cap = active_cap
            self.rebinds: list[tuple[Any, Any, bool]] = []
            self.warmups = 0
            self.stop_captures = 0
            self.flushes = 0

        @property
        def is_live_stream(self) -> bool:
            return True

        @property
        def active_capture_device(self) -> str | None:
            return self._active_cap

        async def stop_capture(self) -> None:
            self.stop_captures += 1

        async def stop_playback(self) -> None:
            self.flushes += 1

        async def warm_up_playback(self) -> None:
            self.warmups += 1

        async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
            self._active_cap = capture_device
            self.rebinds.append((capture_device, playback_device, force_restart))

        async def capture_frames(self):
            if not self._streams:
                return
            chunks = self._streams.pop(0)
            for c in chunks:
                yield c

    class _FakeBT(BluetoothAudioManager):
        def __init__(self, dev: BluetoothAudioDevice) -> None:
            super().__init__(target_mac=dev.mac, use_event_monitor=False)
            self._last_device = dev
            self.reset_calls = 0

        async def detect_aec_nodes(self, **kwargs: Any) -> dict[str, Any]:
            return {"available": True, "source_name": DEFAULT_AEC_SOURCE_NAME, "sink_name": DEFAULT_AEC_SINK_NAME}

        async def reset_hfp_connection(self, **kwargs: Any) -> BluetoothAudioDevice | None:
            self.reset_calls += 1
            return self._last_device

    class _FakeTr:
        def __init__(self, stop_after_bytes: int) -> None:
            self.is_connected = True
            self.sent_bytes = 0
            self.stop_after_bytes = stop_after_bytes

        async def send_audio_pcm16(self, pcm: bytes) -> None:
            self.sent_bytes += len(pcm)
            if self.sent_bytes >= self.stop_after_bytes:
                self.is_connected = False

    async def _run() -> None:
        zero_chunk = b"\x00" * 1280  # 40ms @ 16kHz mono PCM16
        live_chunk = (b"\x20\x01") * 640

        # Case 1: Dead-from-birth stream (6 zero chunks = 240ms > 0.12s threshold) -> auto-resets HFP once,
        #         then second stream delivers live non-zero PCM!
        events1: list[UIEvent] = []
        audio1 = _FakeLiveAudio([[zero_chunk] * 8, [live_chunk] * 2])
        bt1 = _FakeBT(bt_dev)
        cfg1 = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True, bt_auto_reconnect=True),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch1 = DualBrainOrchestrator(cfg1, audio_io=audio1, bt_audio=bt1, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()), event_listener=events1.append)
        orch1._aec_active = True
        orch1._silent_mic_threshold_sec = 0.12
        tr1 = _FakeTr(stop_after_bytes=1280 * 4)
        orch1._transport = tr1
        await orch1._capture_loop(tr1)
        assert bt1.reset_calls == 1
        assert orch1.metrics["silent_mic_alerts"] == 1
        assert orch1.metrics["bt_hfp_resets"] == 1
        assert audio1.stop_captures >= 1 and audio1.flushes >= 1 and audio1.warmups == 1
        assert any(e.type == "audio_silent_mic_detected" and e.payload["auto_reset"] is True for e in events1)
        assert any(e.type == "bt_audio_hfp_reset" and e.payload["ok"] is True for e in events1)

        # Case 2: Headset physically muted (still all-zero AFTER 1 reset) -> second alert sets auto_reset=False, NO loop!
        events2: list[UIEvent] = []
        audio2 = _FakeLiveAudio([[zero_chunk] * 6, [zero_chunk] * 6])
        bt2 = _FakeBT(bt_dev)
        orch2 = DualBrainOrchestrator(cfg1, audio_io=audio2, bt_audio=bt2, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()), event_listener=events2.append)
        orch2._aec_active = True
        orch2._silent_mic_threshold_sec = 0.12
        tr2 = _FakeTr(stop_after_bytes=1280 * 7)
        orch2._transport = tr2
        await orch2._capture_loop(tr2)
        assert bt2.reset_calls == 1
        assert orch2.metrics["silent_mic_alerts"] == 2
        alerts2 = [e.payload for e in events2 if e.type == "audio_silent_mic_detected"]
        assert alerts2[0]["auto_reset"] is True and alerts2[1]["auto_reset"] is False

        # Case 3: Healthy mic that produced a non-zero frame then quiet zeros OR manually pinned ALSA -> NEVER resets BT!
        audio3 = _FakeLiveAudio([[live_chunk] + [zero_chunk] * 8])
        bt3 = _FakeBT(bt_dev)
        orch3 = DualBrainOrchestrator(cfg1, audio_io=audio3, bt_audio=bt3, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch3._aec_active = True
        orch3._silent_mic_threshold_sec = 0.12
        tr3 = _FakeTr(stop_after_bytes=1280 * 9)
        orch3._transport = tr3
        await orch3._capture_loop(tr3)
        assert bt3.reset_calls == 0 and orch3.metrics["silent_mic_alerts"] == 0

        audio4 = _FakeLiveAudio([[zero_chunk] * 8], active_cap="alsa_input.es8388")
        bt4 = _FakeBT(bt_dev)
        orch4 = DualBrainOrchestrator(cfg1, audio_io=audio4, bt_audio=bt4, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch4._aec_active = False
        orch4._silent_mic_threshold_sec = 0.12
        tr4 = _FakeTr(stop_after_bytes=1280 * 8)
        orch4._transport = tr4
        await orch4._capture_loop(tr4)
        assert bt4.reset_calls == 0 and orch4.metrics["silent_mic_alerts"] == 0

    asyncio.run(_run())


def test_pr6_stage1_regressions_h1_h2_h3_m1_m2_l2() -> None:
    """Regressions for Stage-1 Reviewer 1 findings H1, H2, H3, M1, M2, L2."""
    from tspi_live.bluetooth_audio import BluetoothAudioDevice

    mac = "20:AF:1B:4D:42:DC"

    # L2: Whitespace-only capture/playback device names normalize to None in AudioConfig
    norm_cfg = AudioConfig(capture_device="   ", playback_device="\t\n")
    assert norm_cfg.capture_device is None and norm_cfg.playback_device is None

    def _dump(card_id: int | None, active_profile: str = "headset-head-unit-msbc") -> str:
        if card_id is None:
            return "[]"
        objs: list[dict[str, Any]] = [
            {
                "id": card_id,
                "type": "PipeWire:Interface:Device",
                "info": {
                    "props": {
                        "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                        "api.bluez5.address": mac,
                        "device.description": "Arctis Nova 3P Wireless",
                    },
                    "params": {
                        "Profile": [{"index": 2, "name": active_profile}],
                        "EnumProfile": [
                            {"index": 0, "name": "off"},
                            {"index": 1, "name": "a2dp-sink"},
                            {"index": 2, "name": "headset-head-unit-msbc"},
                        ],
                    },
                },
            }
        ]
        if active_profile == "headset-head-unit-msbc":
            objs.extend(
                [
                    {
                        "id": card_id + 1,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_output.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Sink",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                    {
                        "id": card_id + 2,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Source",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                ]
            )
        return json.dumps(objs)

    async def _run() -> None:
        # H1: TOCTOU overlap between `_monitor_check_once` (mid `discover_devices`) and `reset_hfp_connection`
        # MUST NOT emit spurious `on_disconnected` or duplicate `on_reconnected` callbacks!
        stage = {"card_id": 60, "profile": "headset-head-unit-msbc", "gate_open": False}
        mon_in_dump = asyncio.Event()
        release_mon_dump = asyncio.Event()
        first_mon_dump = {"used": False}

        async def _h1_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd[:2] == ["bluetoothctl", "disconnect"]:
                stage["card_id"] = None
                return (0, "Successful disconnected", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                stage["card_id"] = 90
                stage["profile"] = "headset-head-unit-msbc"
                return (0, "Connection successful", "")
            if cmd[0] == "pw-dump":
                if stage["gate_open"] and not first_mon_dump["used"]:
                    first_mon_dump["used"] = True
                    mon_in_dump.set()
                    await release_mon_dump.wait()
                    return (0, "[]", "")
                return (0, _dump(stage["card_id"], stage["profile"]), "")
            return (0, "", "")

        bt_h1 = BluetoothAudioManager(target_mac=mac, cmd_runner=_h1_runner, use_event_monitor=False)
        assert await bt_h1.ensure_hfp_duplex(set_default=True) is not None
        stage["gate_open"] = True
        spurious_disc: list[str] = []
        spurious_reconn: list[int] = []

        async def _on_disc(m: str) -> None:
            spurious_disc.append(m)

        async def _on_reconn(d: Any) -> None:
            spurious_reconn.append(d.card_id)

        mon_task = asyncio.create_task(
            bt_h1._monitor_check_once(
                state={"disconnected_notified": False, "failed_upgrade_target": None},
                tracked_ids={60, 61, 62},
                on_reconnected=_on_reconn,
                on_disconnected=_on_disc,
            )
        )
        await mon_in_dump.wait()
        reset_dev = await bt_h1.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=1.0)
        release_mon_dump.set()
        mon_res = await mon_task
        assert reset_dev is not None and reset_dev.card_id == 90
        assert mon_res is False
        assert spurious_disc == [] and spurious_reconn == []

        # H2: `reset_hfp_connection` recovers when headset auto-reconnects concurrently with `bluetoothctl connect`
        # causing BlueZ `InProgress` OR non-zero connect error while fresh card 95 is already live in `pw-dump`!
        for err_rc, err_out, err_err in (
            (1, "Failed to connect: org.bluez.Error.InProgress", ""),
            (1, "", "Failed to connect: timeout"),
        ):
            st2 = {"card_id": 70, "profile": "headset-head-unit-msbc"}

            async def _h2_runner(argv: Any, timeout: float, _rc=err_rc, _out=err_out, _err=err_err, _st=st2) -> tuple[int, str, str]:
                cmd = list(argv)
                if cmd[:2] == ["bluetoothctl", "disconnect"]:
                    _st["card_id"] = None
                    return (0, "Successful disconnected", "")
                if cmd[:2] == ["bluetoothctl", "connect"]:
                    _st["card_id"] = 95
                    _st["profile"] = "headset-head-unit-msbc"
                    return (_rc, _out, _err)
                if cmd[0] == "pw-dump":
                    return (0, _dump(_st["card_id"], _st["profile"]), "")
                return (0, "", "")

            bt_h2 = BluetoothAudioManager(cmd_runner=_h2_runner, use_event_monitor=False)
            rec_h2 = await bt_h2.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=0.8)
            assert rec_h2 is not None and rec_h2.card_id == 95

        # H3: Zero frames received while `_model_speaking=True` MUST NOT accumulate toward silent-mic reset!
        bt_dev = BluetoothAudioDevice(
            card_id=60,
            card_name="bluez_card.20_AF_1B_4D_42_DC",
            mac=mac,
            description="Arctis Nova 3P Wireless",
            active_profile="headset-head-unit-msbc",
            available_profiles=((0, "off"), (2, "headset-head-unit-msbc")),
            sink_id=61,
            sink_name="bluez_output.20_AF_1B_4D_42_DC.0",
            sink_codec="msbc",
            source_id=62,
            source_name="bluez_input.20_AF_1B_4D_42_DC.0",
            source_codec="msbc",
        )
        zero_chunk = b"\x00" * 1280

        class _SpeakingFlipAudio(NullAudioIO):
            def __init__(self, orch_ref: list[Any]) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=True))
                self._orch_ref = orch_ref

            @property
            def is_live_stream(self) -> bool:
                return True

            @property
            def active_capture_device(self) -> str | None:
                return DEFAULT_AEC_SOURCE_NAME

            async def capture_frames(self):
                # 10 zero frames (0.40s > 0.12s threshold) while model speaking, then 1 frame (0.04s < 0.12s) after
                for _ in range(10):
                    yield zero_chunk
                self._orch_ref[0]._model_speaking = False
                yield zero_chunk

        class _NoResetBT(BluetoothAudioManager):
            def __init__(self) -> None:
                super().__init__(target_mac=mac, use_event_monitor=False)
                self._last_device = bt_dev
                self.reset_calls = 0

            async def reset_hfp_connection(self, **kwargs: Any) -> BluetoothAudioDevice | None:
                self.reset_calls += 1
                return bt_dev

        class _CountTr:
            def __init__(self, limit: int) -> None:
                self.is_connected = True
                self.count = 0
                self.limit = limit

            async def send_audio_pcm16(self, pcm: bytes) -> None:
                self.count += 1
                if self.count >= self.limit:
                    self.is_connected = False

        orch_box: list[Any] = []
        audio_h3 = _SpeakingFlipAudio(orch_box)
        bt_h3 = _NoResetBT()
        cfg_h3 = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=True, bt_auto_reconnect=True),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch_h3 = DualBrainOrchestrator(cfg_h3, audio_io=audio_h3, bt_audio=bt_h3, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch_box.append(orch_h3)
        orch_h3._aec_active = True
        orch_h3._model_speaking = True
        orch_h3._silent_mic_threshold_sec = 0.12
        tr_h3 = _CountTr(limit=11)
        orch_h3._transport = tr_h3
        await orch_h3._capture_loop(tr_h3)
        assert bt_h3.reset_calls == 0 and orch_h3.metrics["silent_mic_alerts"] == 0

        # M1: `_on_bt_audio_disconnected` rebinds ephemeral `bluez_*` targets back to default (ES8388)
        # when AEC is disabled, so streams never wedge on BT disconnect!
        class _TrackAudio(NullAudioIO):
            def __init__(self, cap: str | None, play: str | None) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=False))
                self._cap = cap
                self._play = play
                self.rebinds: list[tuple[Any, Any]] = []
                self.warmups = 0
                self.stop_playbacks = 0

            @property
            def active_capture_device(self) -> str | None:
                return self._cap

            @property
            def active_playback_device(self) -> str | None:
                return self._play

            async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
                self._cap = capture_device
                self._play = playback_device
                self.rebinds.append((capture_device, playback_device))

            async def warm_up_playback(self) -> None:
                self.warmups += 1

            async def stop_playback(self) -> None:
                self.stop_playbacks += 1

        au_m1 = _TrackAudio("bluez_input.20_AF_1B_4D_42_DC.0", "bluez_output.20_AF_1B_4D_42_DC.0")
        cfg_m1 = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=False),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch_m1 = DualBrainOrchestrator(cfg_m1, audio_io=au_m1, bt_audio=bt_h3, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch_m1._transport = _CountTr(limit=1)
        await orch_m1._on_bt_audio_disconnected(mac)
        assert au_m1.rebinds == [(None, None)] and au_m1.warmups == 1

        # M2: `_recover_silent_bt_mic` calls ABC `stop_playback()` and aborts BEFORE `rebind_devices()`
        # if `_ending_session` flips to True while `_detect_pipewire_aec_pair()` is awaiting `pw-dump`!
        au_m2 = _TrackAudio(DEFAULT_AEC_SOURCE_NAME, DEFAULT_AEC_SINK_NAME)
        orch_m2 = DualBrainOrchestrator(cfg_h3, audio_io=au_m2, bt_audio=bt_h3, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch_m2._transport = _CountTr(limit=1)

        async def _ending_during_aec_probe() -> tuple[str | None, str | None]:
            orch_m2._ending_session = True
            return (DEFAULT_AEC_SOURCE_NAME, DEFAULT_AEC_SINK_NAME)

        orch_m2._detect_pipewire_aec_pair = _ending_during_aec_probe  # type: ignore[method-assign]
        await orch_m2._recover_silent_bt_mic()
        assert au_m2.stop_playbacks == 1
        assert au_m2.rebinds == [] and au_m2.warmups == 0

    asyncio.run(_run())


def test_pr6_stage2_regressions_name_hint_stale_bt_and_on_disconnected_overlap() -> None:
    """Regressions for Stage-2 Reviewer 2 findings 1 (HIGH), 2 (HIGH), and 3 (MEDIUM)."""
    mac = "20:AF:1B:4D:42:DC"

    def _dump(card_id: int | None, active_profile: str = "headset-head-unit-msbc") -> str:
        if card_id is None:
            return "[]"
        objs: list[dict[str, Any]] = [
            {
                "id": card_id,
                "type": "PipeWire:Interface:Device",
                "info": {
                    "props": {
                        "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                        "api.bluez5.address": mac,
                        "device.description": "Arctis Nova 3P Wireless",
                    },
                    "params": {
                        "Profile": [{"index": 2, "name": active_profile}],
                        "EnumProfile": [
                            {"index": 0, "name": "off"},
                            {"index": 1, "name": "a2dp-sink"},
                            {"index": 2, "name": "headset-head-unit-msbc"},
                        ],
                    },
                },
            }
        ]
        if active_profile == "headset-head-unit-msbc":
            objs.extend(
                [
                    {
                        "id": card_id + 1,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_output.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Sink",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                    {
                        "id": card_id + 2,
                        "type": "PipeWire:Interface:Node",
                        "info": {
                            "state": "idle",
                            "props": {
                                "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                                "media.class": "Audio/Source",
                                "device.id": card_id,
                                "api.bluez5.codec": "msbc",
                            },
                        },
                    },
                ]
            )
        return json.dumps(objs)

    async def _run() -> None:
        # Finding 1 (HIGH): `--bt-name` (`name_hint`-only, no `target_mac`) MUST keep auto-reconnecting
        # even after a failed `reset_hfp_connection()` clears `_last_device = None`!
        st1 = {"card_id": 60, "allow_connect": False, "connect_calls": 0}

        async def _f1_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd[:2] == ["bluetoothctl", "disconnect"]:
                st1["card_id"] = None
                return (0, "Successful disconnected", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                st1["connect_calls"] += 1
                if st1["allow_connect"]:
                    st1["card_id"] = 88
                    return (0, "Connection successful", "")
                return (1, "", "Failed to connect: timeout")
            if cmd[0] == "pw-dump":
                return (0, _dump(st1["card_id"]), "")
            return (0, "", "")

        bt1 = BluetoothAudioManager(name_hint="Arctis", cmd_runner=_f1_runner, use_event_monitor=False)
        d0 = await bt1.ensure_hfp_duplex(set_default=False)
        assert d0 is not None and d0.card_id == 60
        r_fail = await bt1.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=0.5)
        assert r_fail is None and bt1.last_device is None
        # Later, headset becomes reachable again -> name_hint-only reconnect MUST succeed!
        st1["allow_connect"] = True
        before_calls = st1["connect_calls"]
        d_rec = await bt1.ensure_hfp_duplex(target_mac=None, name_hint="Arctis", set_default=False, reconnect_if_missing=True)
        assert st1["connect_calls"] == before_calls + 1
        assert d_rec is not None and d_rec.card_id == 88

        # Finding 2 (HIGH): `_is_capture_backed_by_bt_hfp()` MUST return None after BOTH in-session
        # `_on_bt_audio_disconnected` AND cross-session standby disconnect (clearing `last_device`).
        st2 = {"card_id": 60}

        async def _f2_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd[0] == "pw-dump":
                return (0, _dump(st2["card_id"]), "")
            return (1, "", "not reachable")

        bt2 = BluetoothAudioManager(target_mac=mac, cmd_runner=_f2_runner, use_event_monitor=False)
        assert await bt2.ensure_hfp_duplex(set_default=False) is not None
        assert bt2.last_device is not None

        class _LiveAudioF2(NullAudioIO):
            def __init__(self) -> None:
                super().__init__(AudioConfig(backend="pipewire", enable_aec=False))
                self._cap: str | None = "bluez_input.20_AF_1B_4D_42_DC.0"
                self._play: str | None = "bluez_output.20_AF_1B_4D_42_DC.0"

            @property
            def is_live_stream(self) -> bool:
                return True

            @property
            def active_capture_device(self) -> str | None:
                return self._cap

            @property
            def active_playback_device(self) -> str | None:
                return self._play

            async def rebind_devices(self, *, capture_device=None, playback_device=None, force_restart=False) -> None:
                self._cap = capture_device
                self._play = playback_device

        class _LiveTr:
            is_connected = True

        au2 = _LiveAudioF2()
        cfg2 = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="pipewire", enable_aec=False),
            vision=VisionConfig(enabled=False),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch2 = DualBrainOrchestrator(cfg2, audio_io=au2, bt_audio=bt2, phone_bridge=PhoneBridge(controller=_RichPhoneCtrl(), fastpath=_NoopFastPath()))
        orch2._transport = _LiveTr()
        assert orch2._is_capture_backed_by_bt_hfp() is not None
        # Case A: in-session disconnect -> rebinds to None AND `_is_capture_backed_by_bt_hfp()` returns None
        await orch2._on_bt_audio_disconnected(mac)
        assert au2.active_capture_device is None
        assert orch2._is_capture_backed_by_bt_hfp() is None
        # Case B: cross-session standby disconnect -> `ensure_hfp_duplex()` returns None and clears `bt2.last_device`
        st2["card_id"] = None
        assert await bt2.ensure_hfp_duplex(set_default=False, reconnect_if_missing=False) is None
        assert bt2.last_device is None
        # Even if reconnected in session 1 and then vanished in monitor, `_monitor_check_once` clears `last_device` BEFORE `on_disconnected`
        st2["card_id"] = 60
        assert await bt2.ensure_hfp_duplex(set_default=False) is not None
        st2["card_id"] = None
        seen_last_in_disc: list[Any] = []

        async def _check_last_on_disc(m: str) -> None:
            seen_last_in_disc.append(bt2.last_device)

        async def _noop_reconn(d: Any) -> None:
            return None

        await bt2._monitor_check_once(
            state={"disconnected_notified": False, "failed_upgrade_target": None, "seen_reset_gen": bt2._reset_gen},
            tracked_ids={60, 61, 62},
            on_reconnected=_noop_reconn,
            on_disconnected=_check_last_on_disc,
        )
        assert seen_last_in_disc == [None] and bt2.last_device is None

        # Finding 3 (MEDIUM): `reset_hfp_connection()` overlapping `await on_disconnected(...)` MUST clear
        # `disconnected_notified`, repopulate `tracked_ids`, and emit ZERO spurious `on_reconnected` on next tick!
        st3 = {"card_id": 60}

        async def _f3_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd[:2] == ["bluetoothctl", "disconnect"]:
                st3["card_id"] = None
                return (0, "Successful disconnected", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                st3["card_id"] = 90
                return (0, "Connection successful", "")
            if cmd[0] == "pw-dump":
                return (0, _dump(st3["card_id"]), "")
            return (0, "", "")

        bt3 = BluetoothAudioManager(target_mac=mac, cmd_runner=_f3_runner, use_event_monitor=False)
        assert await bt3.ensure_hfp_duplex(set_default=False) is not None
        # Simulate card vanishing during monitor check, while `reset_hfp_connection()` finishes inside `on_disconnected`
        st3["card_id"] = None
        mon_state: dict[str, Any] = {
            "disconnected_notified": False,
            "failed_upgrade_target": None,
            "seen_reset_gen": bt3._reset_gen,
        }
        tracked3: set[int] = {60, 61, 62}
        spurious_reconn3: list[int] = []

        async def _on_disc_triggers_reset(m: str) -> None:
            rec = await bt3.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=0.8)
            assert rec is not None and rec.card_id == 90

        async def _on_reconn3(d: Any) -> None:
            spurious_reconn3.append(d.card_id)

        ok1 = await bt3._monitor_check_once(
            state=mon_state,
            tracked_ids=tracked3,
            on_reconnected=_on_reconn3,
            on_disconnected=_on_disc_triggers_reset,
        )
        assert ok1 is False
        assert mon_state["disconnected_notified"] is False
        assert {90, 91, 92}.issubset(tracked3)
        # Next monitor tick MUST observe healthy card 90 with ZERO spurious `on_reconnected`!
        ok2 = await bt3._monitor_check_once(
            state=mon_state,
            tracked_ids=tracked3,
            on_reconnected=_on_reconn3,
            on_disconnected=_on_disc_triggers_reset,
        )
        assert ok2 is True
        assert spurious_reconn3 == []

        # Also verify Case 3b: `reset_hfp_connection()` STILL IN PROGRESS when `on_disconnected` returns,
        # finishing BEFORE the next monitor tick -> next tick still emits ZERO spurious `on_reconnected`!
        st3["card_id"] = None
        in_flight_reset: list[asyncio.Task[Any]] = []
        connect_gate = asyncio.Event()
        orig_f3 = bt3._run

        async def _gated_f3(argv: Any, timeout: float) -> tuple[int, str, str]:
            if list(argv)[:2] == ["bluetoothctl", "connect"]:
                await connect_gate.wait()
            return await orig_f3(argv, timeout)

        bt3._run = _gated_f3

        async def _on_disc_starts_reset(m: str) -> None:
            in_flight_reset.append(
                asyncio.create_task(bt3.reset_hfp_connection(disconnect_wait_sec=0.05, profile_wait_sec=0.8))
            )
            while not bt3.is_resetting:
                await asyncio.sleep(0.005)

        ok3 = await bt3._monitor_check_once(
            state=mon_state,
            tracked_ids=tracked3,
            on_reconnected=_on_reconn3,
            on_disconnected=_on_disc_starts_reset,
        )
        assert ok3 is False
        connect_gate.set()
        rec_b = await in_flight_reset[0]
        assert rec_b is not None and rec_b.card_id == 90
        ok4 = await bt3._monitor_check_once(
            state=mon_state,
            tracked_ids=tracked3,
            on_reconnected=_on_reconn3,
            on_disconnected=_on_disc_starts_reset,
        )
        assert ok4 is True
        assert spurious_reconn3 == []

    asyncio.run(_run())
