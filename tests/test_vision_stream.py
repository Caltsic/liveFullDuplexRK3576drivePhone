"""Unit tests for `vision_stream`: `VideoSourceMux`, SoM + click-echo overlay, adaptive FPS, dedup, and privacy gate."""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from typing import Any

from tspi_live.config import VisionConfig
from tspi_live.events import VoiceEvent
from tspi_live.vision_stream import (
    PhoneScreenSource,
    PhoneScreenStreamer,
    VideoFrame,
    VideoSource,
    VideoSourceMux,
    render_som_and_click_echo,
)
from tspi_live.voice_transport import VoiceTransport

try:
    from PIL import Image  # type: ignore[import-not-found]
except Exception:
    Image = None


def _make_jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (270, 594)) -> bytes:
    if Image is None:
        return b"\xff\xd8\xff" + bytes(rgb) * 128 + b"\xff\xd9"
    im = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


@dataclass
class _DummyEl:
    ref: int
    bounds: tuple[int, int, int, int]


class _FakeTransport(VoiceTransport):
    def __init__(self) -> None:
        self._connected = True
        self.frames: list[bytes] = []

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def active_model(self) -> str:
        return "models/gemini-4-live"

    async def connect(self, *, system_instruction=None, tool_declarations=None, resumption_handle=None) -> None:
        self._connected = True

    async def send_audio_pcm16(self, pcm_16k: bytes) -> None:
        return None

    async def send_audio_stream_end(self) -> None:
        return None

    async def send_video_jpeg(self, jpeg_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        self.frames.append(jpeg_bytes)

    async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
        return None

    async def send_tool_responses(self, responses) -> None:
        return None

    async def events(self):
        if False:
            yield VoiceEvent(kind="closed")

    async def close(self) -> None:
        self._connected = False


class _StaticSource(VideoSource):
    def __init__(self, source_name: str, payload: bytes) -> None:
        self._name = source_name
        self._payload = payload
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    async def capture_frame(self, **kwargs: Any) -> VideoFrame | None:
        self.calls += 1
        return VideoFrame(jpeg_bytes=self._payload, source_name=self._name, frame_hash=f"{self._name}_{self.calls}")


class _FakePhoneBridgeForVision:
    def __init__(self) -> None:
        self.mode = "normal"
        self.jpeg = _make_jpeg((30, 60, 120))
        self.epoch = 1
        self.calls = 0

    async def capture_vision_frame(self, **kwargs: Any) -> dict[str, Any] | None:
        self.calls += 1
        if self.mode == "flag_secure":
            return {"jpeg_bytes": b"", "package": "com.bank.app", "activity": "Pay", "flag_secure": True, "has_password": False, "ui_epoch": self.epoch}
        if self.mode == "password":
            return {"jpeg_bytes": b"", "package": "com.android.settings", "activity": "Pin", "flag_secure": False, "has_password": True, "ui_epoch": self.epoch}
        return {
            "jpeg_bytes": self.jpeg,
            "width": 270,
            "height": 594,
            "orig_width": 1264,
            "orig_height": 2780,
            "elements": (
                _DummyEl(ref=1, bounds=(0, 0, 1264, 2780)),  # giant container -> must be skipped!
                _DummyEl(ref=5, bounds=(60, 400, 1200, 560)),
            ),
            "ui_epoch": self.epoch,
            "package": "com.android.settings",
            "activity": "Settings",
            "flag_secure": False,
            "has_password": False,
            "capture_ms": 12.0,
        }


def test_video_source_mux_register_switch_and_peek_once() -> None:
    async def _run() -> None:
        s_phone = _StaticSource("phone", b"phone_jpg")
        s_cam = _StaticSource("camera", b"cam_jpg")
        mux = VideoSourceMux(s_phone)
        mux.register(s_cam)
        assert mux.active_source_name == "phone"
        assert set(mux.source_names) == {"phone", "camera"}

        f1 = await mux.capture_active()
        assert f1 is not None and f1.jpeg_bytes == b"phone_jpg"

        # peek_once grabs camera frame without switching default active source!
        f_cam = await mux.peek_once("camera")
        assert f_cam is not None and f_cam.jpeg_bytes == b"cam_jpg"
        assert mux.active_source_name == "phone"

        mux.switch("camera")
        assert mux.active_source_name == "camera"
        f2 = await mux.capture_active()
        assert f2 is not None and f2.jpeg_bytes == b"cam_jpg"
        await mux.close()

    asyncio.run(_run())


def test_render_som_and_click_echo_filters_containers_and_respects_budget() -> None:
    raw = _make_jpeg((40, 40, 40))
    els = [
        _DummyEl(ref=1, bounds=(0, 0, 1264, 2780)),  # >60% viewport container -> skipped
        _DummyEl(ref=8, bounds=(40, 300, 1220, 460)),
    ]
    out, elapsed_ms, drew = render_som_and_click_echo(
        raw,
        els,
        1264,
        2780,
        enable_som=True,
        click_echo_xy=(600, 380),
        max_jpeg_bytes=98304,
    )
    assert len(out) > 0
    assert len(out) <= 98304
    assert elapsed_ms >= 0.0
    if Image is not None:
        assert drew is True
        assert out != raw

    # Only giant container + no echo -> nothing drawn, returns original bytes
    out2, _, drew2 = render_som_and_click_echo(
        raw,
        [_DummyEl(ref=1, bounds=(0, 0, 1264, 2780))],
        1264,
        2780,
        enable_som=True,
        click_echo_xy=None,
    )
    assert drew2 is False
    assert out2 == raw


def test_phone_screen_streamer_adaptive_fps_dedup_post_action_and_privacy_gate() -> None:
    async def _run() -> None:
        bridge = _FakePhoneBridgeForVision()
        cfg = VisionConfig(
            enabled=True,
            idle_fps=0.0,
            active_fps=8.0,  # fast for unit test
            active_burst_sec=0.35,
            post_action_delay_sec=0.05,
            post_swipe_delay_sec=0.08,
            dedup_identical_frames=True,
        )
        events: list[tuple[str, dict[str, Any]]] = []

        async def _on_ev(etype: str, payload: dict[str, Any]) -> None:
            events.append((etype, payload))

        mux = VideoSourceMux(PhoneScreenSource(bridge, cfg))
        streamer = PhoneScreenStreamer(mux, cfg, on_event=_on_ev)
        tr = _FakeTransport()

        await streamer.start(tr, push_initial=True)
        assert streamer.metrics["frames_sent"] == 1
        assert len(tr.frames) == 1

        # Idle 0 FPS: waiting quietly sends ZERO additional frames
        await asyncio.sleep(0.18)
        assert streamer.metrics["frames_sent"] == 1
        assert bridge.calls == 1

        # Speech wakes active stream -> identical screen frames MUST be deduped even when ui_epoch increments!
        bridge.epoch = 99
        streamer.notify_user_speech()
        await asyncio.sleep(0.22)
        assert streamer.metrics["frames_deduped"] >= 1
        assert streamer.metrics["frames_sent"] == 1

        # Screen visually changes -> active stream pushes immediately!
        bridge.jpeg = _make_jpeg((220, 220, 40))
        bridge.epoch = 100
        streamer.notify_user_speech()
        await asyncio.sleep(0.22)
        assert streamer.metrics["frames_sent"] >= 2

        # Post-action Push-on-Change coalesces and draws click-echo ring
        sent_before = streamer.metrics["frames_sent"]
        streamer.notify_action_completed("phone_tap", tap_xy=(500, 900))
        streamer.notify_action_completed("phone_tap", tap_xy=(520, 910))
        await asyncio.sleep(0.12)
        assert streamer.metrics["frames_sent"] == sent_before + 1
        last_vis = [p for t, p in events if t == "vision_frame"][-1]
        assert last_vis["click_echo"] == [520, 910]

        # Privacy gate: FLAG_SECURE and password_field MUST suppress streaming!
        sent_before_sec = len(tr.frames)
        bridge.mode = "flag_secure"
        ok_sec = await streamer.push_now(force=True, reason="sec_test")
        assert ok_sec is False
        bridge.mode = "password"
        ok_pwd = await streamer.push_now(force=True, reason="pwd_test")
        assert ok_pwd is False
        assert len(tr.frames) == sent_before_sec
        assert streamer.metrics["frames_suppressed"] == 2
        suppressed_reasons = [p["reason"] for t, p in events if t == "vision_suppressed"]
        assert suppressed_reasons == ["flag_secure", "password_field"]

        await streamer.stop()
        assert streamer.is_running is False

    asyncio.run(_run())


def test_phone_screen_streamer_pause_race_and_static_pacing_regressions() -> None:
    """Regressions for H3 (mid-capture pause leaks 0 frames) and H4 (no 50ms busy-spin on deduped static screens)."""

    class _SlowCaptureBridge(_FakePhoneBridgeForVision):
        def __init__(self) -> None:
            super().__init__()
            self.capture_started = asyncio.Event()
            self.release_capture = asyncio.Event()

        async def capture_vision_frame(self, **kwargs: Any) -> dict[str, Any] | None:
            self.calls += 1
            if not self.release_capture.is_set():
                self.capture_started.set()
                await self.release_capture.wait()
            return await super().capture_vision_frame(**kwargs)

    async def _run() -> None:
        # H3: pause() while push_now() is mid-capture MUST prevent sending the captured frame
        bridge_race = _SlowCaptureBridge()
        cfg_race = VisionConfig(enabled=True, idle_fps=0.0, active_fps=2.0)
        streamer_race = PhoneScreenStreamer(VideoSourceMux(PhoneScreenSource(bridge_race, cfg_race)), cfg_race)
        tr_race = _FakeTransport()
        await streamer_race.start(tr_race, push_initial=False)

        push_task = asyncio.create_task(streamer_race.push_now(force=True, reason="race_test"))
        await asyncio.wait_for(bridge_race.capture_started.wait(), timeout=1.0)
        streamer_race.pause()
        bridge_race.release_capture.set()
        sent = await push_task
        assert sent is False
        assert len(tr_race.frames) == 0
        await streamer_race.stop()

        # H4: Active burst on static screen MUST pace at active_fps (no 50ms busy-spin!)
        bridge_pace = _FakePhoneBridgeForVision()
        cfg_pace = VisionConfig(
            enabled=True,
            idle_fps=0.0,
            active_fps=4.0,  # 250ms per poll
            active_burst_sec=0.45,
            dedup_identical_frames=True,
        )
        streamer_pace = PhoneScreenStreamer(VideoSourceMux(PhoneScreenSource(bridge_pace, cfg_pace)), cfg_pace)
        tr_pace = _FakeTransport()
        await streamer_pace.start(tr_pace, push_initial=True)
        calls_after_init = bridge_pace.calls
        streamer_pace.notify_user_speech()
        await asyncio.sleep(0.36)
        extra_calls = bridge_pace.calls - calls_after_init
        # At 4 FPS over 0.36s, should be 1-2 polls (never ~7 polls from 50ms busy-spin)
        assert 1 <= extra_calls <= 3
        assert streamer_pace.metrics["frames_deduped"] >= 1
        assert len(tr_pace.frames) == 1
        await streamer_pace.stop()

        # QoS: Speaking pauses background active_stream (no mid-sentence WebSocket flood),
        # while post_action still sends once and applies cooldown; begin_action preempts in-flight capture!
        class _CancellableBridge(_FakePhoneBridgeForVision):
            def __init__(self) -> None:
                super().__init__()
                self.captured_tokens: list[Any] = []
                self.in_cap = asyncio.Event()
                self.rel_cap = asyncio.Event()
                self.block_next = False

            async def capture_vision_frame(self, **kwargs: Any) -> dict[str, Any] | None:
                tok = kwargs.get("cancel_token")
                self.captured_tokens.append(tok)
                if self.block_next:
                    self.block_next = False
                    self.in_cap.set()
                    await self.rel_cap.wait()
                return await super().capture_vision_frame(**kwargs)

        class _Tok:
            def __init__(self, name: str) -> None:
                self.name = name
                self.is_cancelled = False

            def cancel(self, reason: str = "") -> None:
                self.is_cancelled = True

        bridge_qos = _CancellableBridge()
        cfg_qos = VisionConfig(
            enabled=True,
            idle_fps=0.0,
            active_fps=5.0,
            active_burst_sec=2.0,
            post_action_delay_sec=0.03,
            post_action_cooldown_sec=0.6,
            pause_active_while_speaking=True,
            dedup_identical_frames=False,
        )
        streamer_qos = PhoneScreenStreamer(
            VideoSourceMux(PhoneScreenSource(bridge_qos, cfg_qos)),
            cfg_qos,
            cancel_token_factory=lambda lbl: _Tok(lbl),
        )
        tr_qos = _FakeTransport()
        await streamer_qos.start(tr_qos, push_initial=False)

        # While model_speaking=True, active_stream MUST NOT push any frames!
        streamer_qos.set_model_speaking(True)
        streamer_qos.notify_user_speech()
        await asyncio.sleep(0.28)
        assert len(tr_qos.frames) == 0

        # Explicit post_action still pushes once cleanly even during speaking, and starts cooldown
        streamer_qos.notify_action_completed("phone_tap", tap_xy=(100, 200), delay_sec=0.02)
        await asyncio.sleep(0.08)
        assert len(tr_qos.frames) == 1

        # begin_action() preempts in-flight active_stream capture token cleanly (no vision_error!)
        streamer_qos.set_model_speaking(False)
        bridge_qos.block_next = True
        t_bg = asyncio.create_task(streamer_qos.push_now(force=True, reason="active_stream"))
        await asyncio.wait_for(bridge_qos.in_cap.wait(), timeout=1.0)
        streamer_qos.begin_action()
        bridge_qos.rel_cap.set()
        sent_bg = await t_bg
        streamer_qos.end_action()
        assert sent_bg is False
        assert streamer_qos.metrics["frames_preempted_by_action"] >= 1
        assert streamer_qos.metrics["frames_errors"] == 0

        # MEDIUM-1: Consecutive begin_action() MUST cancel/gate Action 1's pending post_action_task!
        calls_before_m1 = bridge_qos.calls
        frames_before_m1 = len(tr_qos.frames)
        streamer_qos.notify_action_completed("phone_tap", tap_xy=(50, 50), delay_sec=0.05)
        await asyncio.sleep(0.015)
        streamer_qos.begin_action()
        await asyncio.sleep(0.08)
        assert bridge_qos.calls == calls_before_m1
        assert len(tr_qos.frames) == frames_before_m1
        streamer_qos.end_action()
        await streamer_qos.stop()

        # LOW-1: render_som_and_click_echo with jpeg_quality=46 MUST NOT encode quality=46 twice!
        if Image is not None:
            seen_qualities: list[int] = []
            orig_save = Image.Image.save

            def _spy_save(self: Any, fp: Any, format: Any = None, **params: Any) -> Any:
                if "quality" in params:
                    seen_qualities.append(int(params["quality"]))
                return orig_save(self, fp, format=format, **params)

            raw_img = _make_jpeg((100, 120, 140))
            Image.Image.save = _spy_save  # type: ignore[method-assign]
            try:
                render_som_and_click_echo(
                    raw_img,
                    elements=None,
                    orig_width=270,
                    orig_height=594,
                    enable_som=False,
                    click_echo_xy=(100, 200),
                    jpeg_quality=46,
                    max_jpeg_bytes=1,
                )
            finally:
                Image.Image.save = orig_save  # type: ignore[method-assign]
            assert seen_qualities == [46, 36]

    asyncio.run(_run())
