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
from tspi_live.events import ToolCallItem, UIEvent, VoiceEvent
from tspi_live.orchestrator import DualBrainOrchestrator, build_fast_brain_tool_declarations
from tspi_live.phone_bridge import PhoneBridge, _normalize_grid_point, build_post_screen_summary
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
    # Verify tool declarations advertise phone_read_screen and 0..1000 coordinate grid
    decls = {d["name"]: d for d in build_fast_brain_tool_declarations()}
    assert "phone_read_screen" in decls
    assert "0..1000" in decls["phone_tap"]["description"]
    assert "0..1000" in decls["phone_swipe"]["description"]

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
