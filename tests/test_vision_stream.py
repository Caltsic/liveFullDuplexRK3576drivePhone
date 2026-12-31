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
