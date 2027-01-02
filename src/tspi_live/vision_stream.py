"""Adaptive Live Vision Stream: `VideoSourceMux`, fast SoM + click-echo overlay, and `PhoneScreenStreamer`.

Key architectural invariants:
- Event-driven adaptive FPS: `0 FPS` when screen is static and user is quiet (zero idle token burn),
  elevating to `1-2 FPS` on user speech/activity, plus `+120 ms` (`+420 ms` post-swipe) async
  Push-on-Change frames with leaf-only right-aligned `#ref` SoM badges and faint click-echo rings.
- Mandatory privacy gate: frames from `FLAG_SECURE` windows or screens containing focused/visible
  password inputs are NEVER streamed to the cloud model (`suppressed=True`).
- Decoupled `VideoSource` / `VideoSourceMux`: streams `PhoneScreenSource` by default while reserving
  clean switch / one-shot peek slots for optional `tspi-cam` (IMX415) in PR #4.
- Zero mandatory external dependencies: Pillow accelerates fast RGB SoM/echo drawing and content-region
  perceptual dedup, with clean stdlib SHA-1 fallback when Pillow is unavailable.
"""

from __future__ import annotations

import abc
import asyncio
import hashlib
import io
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence

from .config import VisionConfig
from .voice_transport import VoiceTransport

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    Image = None
    ImageDraw = None
    ImageFont = None

_SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),
    (37, 99, 235),
    (5, 150, 105),
    (217, 119, 6),
    (147, 51, 234),
    (219, 39, 119),
    (8, 145, 178),
)

_FONT_CACHE: dict[int, Any] = {}


def _load_som_font(px: int) -> Any:
    if ImageFont is None:
        return None
    size = max(10, min(32, int(px)))
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = font
            return font
        except Exception:
            continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def compute_content_luma_grid(jpeg_bytes: bytes) -> tuple[bytes | None, str]:
    """Compute a 16x16 luma grid over the content viewport (ignoring status/nav bars) + SHA-1 digest."""
    sha1 = hashlib.sha1(jpeg_bytes).hexdigest()
    if Image is None or not jpeg_bytes:
        return None, sha1
    try:
        im = Image.open(io.BytesIO(jpeg_bytes))
        w, h = im.size
        if w < 16 or h < 16:
            return None, sha1
        # Crop out top ~6% status bar (clock/battery ticks) and bottom ~5% gesture pill
        top = int(h * 0.06)
        bottom = max(top + 8, int(h * 0.95))
        crop = im.crop((0, top, w, bottom)).convert("L").resize((16, 16))
        return crop.tobytes(), sha1
    except Exception:
        return None, sha1


def mean_luma_diff(grid_a: bytes | None, grid_b: bytes | None) -> float:
    """Mean absolute per-cell luminance difference in `[0.0, 255.0]`."""
    if not grid_a or not grid_b or len(grid_a) != len(grid_b):
        return 255.0
    total = 0
    for a, b in zip(grid_a, grid_b):
        total += abs(a - b)
    return total / float(len(grid_a))


def render_som_and_click_echo(
    raw_jpeg_bytes: bytes,
    elements: Sequence[Any] | None,
    orig_width: int,
    orig_height: int,
    *,
    enable_som: bool = True,
    click_echo_xy: tuple[int, int] | None = None,
    font_size: int = 16,
    skip_container_area_ratio: float = 0.60,
    jpeg_quality: int = 56,
    max_jpeg_bytes: int = 53248,
    max_badges: int = 45,
) -> tuple[bytes, float, bool]:
    """Overlay leaf-only right-aligned `#ref` badges and localized faint click-echo ring onto JPEG.

    Uses direct RGB drawing plus a tiny localized 52x52 RGBA composite for the click-echo ring
    (avoiding expensive full-frame RGBA conversion on RK3576 ARM64). Gracefully returns original
    JPEG bytes unchanged when Pillow is unavailable or nothing is drawn.

    Returns `(output_jpeg_bytes, overlay_elapsed_ms, did_draw)`.
    """
    if not raw_jpeg_bytes:
        return raw_jpeg_bytes, 0.0, False
    want_som = bool(enable_som and elements)
    want_echo = click_echo_xy is not None
    if Image is None or ImageDraw is None or (not want_som and not want_echo):
        return raw_jpeg_bytes, 0.0, False

    t0 = time.perf_counter()
    try:
        im = Image.open(io.BytesIO(raw_jpeg_bytes))
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception:
        return raw_jpeg_bytes, 0.0, False

    w, h = im.size
    if w <= 0 or h <= 0:
        return raw_jpeg_bytes, 0.0, False
    ow = orig_width if orig_width > 0 else w
    oh = orig_height if orig_height > 0 else h
    sx = w / float(ow)
    sy = h / float(oh)
    screen_area = float(max(1, ow * oh))
    did_draw = False

    # 1) Localized alpha composite for faint click-echo circle (52x52 crop only, <0.5ms)
    if click_echo_xy is not None:
        cx = max(0, min(w - 1, int(round(click_echo_xy[0] * sx))))
        cy = max(0, min(h - 1, int(round(click_echo_xy[1] * sy))))
        r_out = 22
        x0, y0 = max(0, cx - r_out - 2), max(0, cy - r_out - 2)
        x1, y1 = min(w, cx + r_out + 3), min(h, cy + r_out + 3)
        if x1 > x0 and y1 > y0:
            crop = im.crop((x0, y0, x1, y1)).convert("RGBA")
            ov = Image.new("RGBA", crop.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            lx, ly = cx - x0, cy - y0
            od.ellipse(
                [lx - r_out, ly - r_out, lx + r_out, ly + r_out],
                fill=(255, 59, 48, 60),
                outline=(255, 59, 48, 190),
                width=3,
            )
            od.ellipse([lx - 5, ly - 5, lx + 5, ly + 5], fill=(255, 255, 255, 220))
            im.paste(Image.alpha_composite(crop, ov).convert("RGB"), (x0, y0))
            did_draw = True

    # 2) Direct RGB draw for leaf-only `#ref` badges (skip viewport-covering scroll containers)
    if want_som:
        draw = ImageDraw.Draw(im)
        font = _load_som_font(font_size)
        drawn = 0
        for el in elements or ():
            if drawn >= max_badges:
                break
            bounds = getattr(el, "bounds", None)
            ref = getattr(el, "ref", None)
            if not bounds or ref is None or len(bounds) != 4:
                continue
            l, t, r, b = bounds
            if r <= l or b <= t:
                continue
            if ((r - l) * (b - t)) / screen_area > skip_container_area_ratio:
                continue
            x1 = max(0, min(w - 1, int(round(l * sx))))
            y1 = max(0, min(h - 1, int(round(t * sy))))
            x2 = max(0, min(w - 1, int(round(r * sx))))
            y2 = max(0, min(h - 1, int(round(b * sy))))
            if x2 <= x1 + 6 or y2 <= y1 + 6:
                continue

            col = _SOM_PALETTE[drawn % len(_SOM_PALETTE)]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
            label = str(ref)
            if hasattr(draw, "textbbox"):
                tb = draw.textbbox((0, 0), label, font=font)
                tw, th = max(1, tb[2] - tb[0]), max(1, tb[3] - tb[1])
                y_off = tb[1]
            else:
                tw, th = 8 * len(label), 14
                y_off = 0
            pad_x, pad_y = 4, 2
            bw, bh = tw + pad_x * 2, th + pad_y * 2
            # Right-align badges on wide rows so left-aligned Chinese labels are never occluded
            if (x2 - x1) >= w * 0.55:
                bx1 = max(0, min(w - 1 - bw, x2 - bw - 4))
            else:
                bx1 = max(0, min(w - 1 - bw, x1))
            by1 = max(0, min(h - 1 - bh, y1 + 2))
            draw.rectangle([bx1, by1, bx1 + bw, by1 + bh], fill=col)
            draw.text((bx1 + pad_x, by1 + pad_y - y_off), label, fill=(255, 255, 255), font=font)
            drawn += 1
            did_draw = True

    if not did_draw:
        return raw_jpeg_bytes, round((time.perf_counter() - t0) * 1000.0, 2), False

    out_bytes = b""
    qualities = list(dict.fromkeys(q for q in (jpeg_quality, 46, 36) if q <= jpeg_quality)) or [jpeg_quality]
    for q in qualities:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q, subsampling=2, optimize=True)
        out_bytes = buf.getvalue()
        if max_jpeg_bytes <= 0 or len(out_bytes) <= max_jpeg_bytes:
            break
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return out_bytes, elapsed, True


@dataclass(frozen=True)
class VideoFrame:
    """Single captured frame ready for `realtimeInput.video` streaming."""

    jpeg_bytes: bytes
    width: int = 0
    height: int = 0
    orig_width: int = 0
    orig_height: int = 0
    source_name: str = "phone"
    timestamp: float = field(default_factory=time.time)
    ui_epoch: int | None = None
    frame_hash: str = ""
    luma_grid: bytes | None = field(default=None, repr=False)
    annotated_som: bool = False
    click_echo_xy: tuple[int, int] | None = None
    capture_ms: float = 0.0
    overlay_ms: float = 0.0
    screen_package: str = ""
    screen_activity: str = ""
    suppressed: bool = False
    suppress_reason: str = ""


class VideoSource(abc.ABC):
    """Abstract video frame source (e.g. `PhoneScreenSource`, future `Imx415CameraSource`)."""

    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    async def capture_frame(
        self,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
        cancel_token: Any | None = None,
    ) -> VideoFrame | None: ...

    async def close(self) -> None:
        return None


class VideoSourceMux:
    """Decoupled multiplexer routing active video frames across phone screen & optional cameras."""

    def __init__(self, initial_source: VideoSource | None = None) -> None:
        self._sources: dict[str, VideoSource] = {}
        self._active_name: str | None = None
        if initial_source is not None:
            self.register(initial_source, make_active=True)

    @property
    def active_source_name(self) -> str | None:
        return self._active_name

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(self._sources.keys())

    def register(self, source: VideoSource, *, make_active: bool = False) -> None:
        self._sources[source.name] = source
        if make_active or self._active_name is None:
            self._active_name = source.name

    def unregister(self, name: str) -> VideoSource | None:
        removed = self._sources.pop(name, None)
        if self._active_name == name:
            self._active_name = next(iter(self._sources), None)
        return removed

    def get_active_source(self) -> VideoSource | None:
        if self._active_name is None:
            return None
        return self._sources.get(self._active_name)

    def switch(self, name: str) -> None:
        if name not in self._sources:
            raise KeyError(f"Unknown video source: {name!r} (registered: {sorted(self._sources)})")
        self._active_name = name

    async def capture_active(
        self,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
        cancel_token: Any | None = None,
    ) -> VideoFrame | None:
        if self._active_name is None:
            return None
        src = self._sources.get(self._active_name)
        if src is None:
            return None
        return await src.capture_frame(
            annotate_som=annotate_som,
            click_echo_xy=click_echo_xy,
            fast_screenshot_only=fast_screenshot_only,
            cancel_token=cancel_token,
        )

    async def peek_once(
        self,
        name: str,
        *,
        annotate_som: bool = False,
        cancel_token: Any | None = None,
    ) -> VideoFrame | None:
        """Capture one frame from a specific source (e.g. `tspi-cam`) without changing active source."""
        src = self._sources.get(name)
        if src is None:
            raise KeyError(f"Unknown video source: {name!r}")
        return await src.capture_frame(
            annotate_som=annotate_som,
            click_echo_xy=None,
            fast_screenshot_only=True,
            cancel_token=cancel_token,
        )

    async def close(self) -> None:
        for src in list(self._sources.values()):
            try:
                await src.close()
            except Exception:
                pass


class PhoneScreenSource(VideoSource):
    """`VideoSource` backed by `PhoneBridge.capture_vision_frame` with SoM + `FLAG_SECURE` gate."""

    def __init__(self, phone_bridge: Any, config: VisionConfig | None = None) -> None:
        self._phone = phone_bridge
        self._config = config or VisionConfig()

    @property
    def name(self) -> str:
        return "phone"

    async def process_raw_frame(
        self,
        raw: dict[str, Any] | None,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
    ) -> VideoFrame | None:
        """Convert an already-captured raw `PhoneBridge` vision dict into a rendered `VideoFrame`.

        Enforces the exact same `flag_secure` / `has_password` fail-closed privacy gate and off-loop
        Pillow SoM + click-echo rendering as `capture_frame()`, avoiding redundant ADB dumps when
        a post-action observe already captured both UI tree and screenshot concurrently.
        """
        if not raw:
            return None

        pkg = str(raw.get("package") or "")
        act = str(raw.get("activity") or "")
        if raw.get("flag_secure"):
            return VideoFrame(
                jpeg_bytes=b"",
                source_name=self.name,
                screen_package=pkg,
                screen_activity=act,
                ui_epoch=raw.get("ui_epoch"),
                suppressed=True,
                suppress_reason="flag_secure",
            )
        if raw.get("has_password"):
            return VideoFrame(
                jpeg_bytes=b"",
                source_name=self.name,
                screen_package=pkg,
                screen_activity=act,
                ui_epoch=raw.get("ui_epoch"),
                suppressed=True,
                suppress_reason="password_field",
            )

        raw_jpeg = raw.get("jpeg_bytes") or b""
        if not raw_jpeg:
            return None

        want_som = bool(annotate_som and self._config.enable_som_overlay and not fast_screenshot_only)
        eff_echo = click_echo_xy if self._config.enable_click_echo else None
        elements = raw.get("elements") if want_som else None
        orig_w = int(raw.get("orig_width") or raw.get("width") or 0)
        orig_h = int(raw.get("orig_height") or raw.get("height") or 0)

        def _process_frame_cpu() -> tuple[bytes | None, str, bytes, float, bool]:
            # Compute perceptual grid on clean raw frame BEFORE drawing click-echo/SoM overlays.
            # Runs inside a worker thread so Pillow decode/draw/encode (45-85ms on RK3576)
            # NEVER freezes the asyncio event loop or starves PipeWire audio playback!
            grid, sha1 = compute_content_luma_grid(raw_jpeg)
            rendered, ov_ms_local, drew = render_som_and_click_echo(
                raw_jpeg,
                elements,
                orig_w,
                orig_h,
                enable_som=want_som,
                click_echo_xy=eff_echo,
                font_size=self._config.som_font_size,
                skip_container_area_ratio=self._config.skip_container_area_ratio,
                jpeg_quality=self._config.jpeg_quality,
                max_jpeg_bytes=self._config.max_jpeg_bytes,
            )
            return grid, sha1, rendered, ov_ms_local, drew

        luma_grid, raw_sha1, out_jpeg, ov_ms, did_draw = await asyncio.to_thread(_process_frame_cpu)
        return VideoFrame(
            jpeg_bytes=out_jpeg,
            width=int(raw.get("width") or 0),
            height=int(raw.get("height") or 0),
            orig_width=int(raw.get("orig_width") or 0),
            orig_height=int(raw.get("orig_height") or 0),
            source_name=self.name,
            ui_epoch=raw.get("ui_epoch"),
            frame_hash=raw_sha1,
            luma_grid=luma_grid,
            annotated_som=bool(want_som and did_draw),
            click_echo_xy=eff_echo,
            capture_ms=float(raw.get("capture_ms") or 0.0),
            overlay_ms=ov_ms,
            screen_package=pkg,
            screen_activity=act,
        )

    async def capture_frame(
        self,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
        cancel_token: Any | None = None,
    ) -> VideoFrame | None:
        raw = await self._phone.capture_vision_frame(
            max_width=self._config.max_width,
            max_inline_bytes=self._config.max_jpeg_bytes,
            fast_screenshot_only=fast_screenshot_only,
            cancel_token=cancel_token,
        )
        return await self.process_raw_frame(
            raw,
            annotate_som=annotate_som,
            click_echo_xy=click_echo_xy,
            fast_screenshot_only=fast_screenshot_only,
        )


EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class PhoneScreenStreamer:
    """Event-driven adaptive video frame pump feeding `VideoSourceMux` into `VoiceTransport`.

    - Idle & silent: `0 FPS` (sleeps on an `asyncio.Event` — zero ADB polling & zero token burn).
    - Active window (speech / window change / steering): elevates to `active_fps` (`1-2 FPS`) with
      content-region luma deduplication so static frames are skipped automatically.
    - Post-action Push-on-Change: coalesced async one-shot push `+120 ms` after tap/type/key
      (`+420 ms` after swipe) with crisp `#ref` SoM and faint click-echo ring.
    """

    def __init__(
        self,
        mux: VideoSourceMux,
        config: VisionConfig | None = None,
        *,
        on_event: EventCallback | None = None,
        cancel_token_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.mux = mux
        self.config = config or VisionConfig()
        self._on_event = on_event
        self._cancel_token_factory = cancel_token_factory

        self._transport: VoiceTransport | None = None
        self._running = False
        self._paused = False
        self._model_speaking = False
        self._actions_in_flight = 0
        self._active_capture_token: Any | None = None
        self._post_action_cooldown_until: float = 0.0
        self._generation = 0
        self._send_lock = asyncio.Lock()
        self._wake_evt = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._post_action_task: asyncio.Task[None] | None = None
        self._active_until: float = 0.0
        self._speech_snapshot_pending: bool = False

        self._last_frame_hash: str = ""
        self._last_luma_grid: bytes | None = None
        self._last_window_key: tuple[str, str] | None = None
        self._last_sent_mono: float = 0.0
        self._last_poll_mono: float = 0.0

        self.metrics: dict[str, Any] = {
            "frames_sent": 0,
            "frames_deduped": 0,
            "frames_suppressed": 0,
            "frames_errors": 0,
            "frames_deferred_speaking": 0,
            "frames_preempted_by_action": 0,
            "last_capture_ms": 0.0,
            "last_overlay_ms": 0.0,
            "last_jpeg_bytes": 0,
        }

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            await self._on_event(event_type, payload)
        except Exception:
            pass

    async def start(self, transport: VoiceTransport, *, push_initial: bool = True) -> None:
        if not self.config.enabled:
            return
        await self.stop()
        self._generation += 1
        self._transport = transport
        self._running = True
        self._paused = False
        self._model_speaking = False
        self._actions_in_flight = 0
        self._active_capture_token = None
        self._post_action_cooldown_until = 0.0
        self._last_frame_hash = ""
        self._last_luma_grid = None
        self._last_window_key = None
        self._last_sent_mono = 0.0
        self._last_poll_mono = 0.0
        self._active_until = 0.0
        self._speech_snapshot_pending = False
        self._wake_evt.clear()

        if push_initial:
            await self.push_now(force=True, reason="session_start")

        gen = self._generation
        self._loop_task = asyncio.create_task(self._adaptive_loop(gen), name="tspi-vision-loop")

    def rebind_transport(self, transport: VoiceTransport) -> None:
        """Swap underlying transport cleanly during `goAway` `sessionResumption` reconnect."""
        self._transport = transport

    def pause(self) -> None:
        """Pause background video streaming (e.g. during `NEED_CONFIRM` sensitive flow)."""
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        self._wake_evt.set()

    def set_model_speaking(self, speaking: bool) -> None:
        """Gate background `active_stream` frames while model is speaking to protect audio fluidity."""
        flag = bool(speaking)
        if flag == self._model_speaking:
            return
        self._model_speaking = flag
        if not flag:
            self._wake_evt.set()

    def begin_action(self) -> None:
        """Yield ADB / UI-tree capture immediately to an in-flight hand-eye gesture."""
        self._actions_in_flight += 1
        # Cancel any queued post_action push from a prior consecutive gesture so it never collides mid-action
        post_task = self._post_action_task
        self._post_action_task = None
        if post_task is not None and not post_task.done():
            post_task.cancel()
        tok = self._active_capture_token
        if tok is not None:
            cancel_fn = getattr(tok, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn("preempted_by_direct_action")
                except Exception:
                    pass

    def end_action(self) -> None:
        self._actions_in_flight = max(0, self._actions_in_flight - 1)
        if self._actions_in_flight == 0:
            self._wake_evt.set()

    def _should_gate_background_poll(self) -> bool:
        if self._paused or self._actions_in_flight > 0:
            return True
        if self.config.pause_active_while_speaking and self._model_speaking:
            return True
        return False

    def notify_user_speech(self) -> None:
        """Schedule either a debounced 1-shot speech snapshot (`active_fps <= 0`) or periodic burst (`active_fps > 0`)."""
        if not self._running or not self.config.enabled:
            return
        if float(self.config.active_fps) > 0.0:
            self._active_until = max(self._active_until, time.monotonic() + self.config.active_burst_sec)
            self._wake_evt.set()
            return
        now = time.monotonic()
        min_gap = max(0.0, float(getattr(self.config, "speech_snapshot_min_interval_sec", 2.5)))
        if (now - self._last_poll_mono) >= min_gap and now >= self._post_action_cooldown_until:
            self._speech_snapshot_pending = True
            self._wake_evt.set()

    def notify_activity(self, *, burst_sec: float | None = None) -> None:
        if not self._running or not self.config.enabled:
            return
        if float(self.config.active_fps) <= 0.0:
            return
        dur = self.config.active_burst_sec if burst_sec is None else max(0.2, float(burst_sec))
        self._active_until = max(self._active_until, time.monotonic() + dur)
        self._wake_evt.set()

    def notify_action_completed(
        self,
        action_kind: str,
        *,
        tap_xy: tuple[int, int] | None = None,
        delay_sec: float | None = None,
    ) -> None:
        """Schedule a coalesced async Push-on-Change frame after a mutating phone action."""
        if not self._running or not self.config.enabled:
            return
        self.notify_activity()
        if delay_sec is None:
            low = (action_kind or "").lower()
            if "swipe" in low or "scroll" in low:
                delay_sec = self.config.post_swipe_delay_sec
            else:
                delay_sec = self.config.post_action_delay_sec

        # Coalesce `active_stream` around scheduled `post_action` pushes to avoid back-to-back captures
        cooldown = max(0.0, float(self.config.post_action_cooldown_sec))
        self._post_action_cooldown_until = max(
            self._post_action_cooldown_until,
            time.monotonic() + float(delay_sec or 0.0) + cooldown,
        )

        if self._post_action_task is not None and not self._post_action_task.done():
            self._post_action_task.cancel()

        gen = self._generation

        async def _delayed_push() -> None:
            try:
                if delay_sec and delay_sec > 0:
                    await asyncio.sleep(delay_sec)
                if not self._running or gen != self._generation or self._paused or self._actions_in_flight > 0:
                    return
                await self.push_now(
                    force=True,
                    annotate_som=True,
                    click_echo_xy=tap_xy,
                    reason=f"post_action:{action_kind}",
                    expected_gen=gen,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                return

        self._post_action_task = asyncio.create_task(_delayed_push(), name="tspi-vision-post-action")

    async def push_raw_frame(
        self,
        raw: dict[str, Any] | None,
        *,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        reason: str = "post_action",
        force: bool = True,
    ) -> bool:
        """Render and synchronously push an already-captured raw `PhoneBridge` vision frame.

        Used by direct hand-eye tools so the exact JPEG + `#ref` SoM + click-echo matching
        `toolResponse.post_screen` reaches Gemini Live immediately with ZERO duplicate ADB dump
        and arms `post_action_cooldown_sec` to suppress redundant background polling.
        """
        if not self.config.enabled or not raw:
            return False
        # Cancel any older delayed post-action push so it can never overwrite this fresher frame
        old_task = self._post_action_task
        self._post_action_task = None
        if old_task is not None and not old_task.done():
            old_task.cancel()

        async with self._send_lock:
            eff_gen = self._generation
            if not self._running or self._paused:
                return False
            transport = self._transport
            if transport is None or not transport.is_connected:
                return False

            active_src = self.mux.get_active_source()
            process_fn = getattr(active_src, "process_raw_frame", None)
            try:
                if callable(process_fn):
                    frame = await process_fn(
                        raw,
                        annotate_som=annotate_som,
                        click_echo_xy=click_echo_xy,
                        fast_screenshot_only=False,
                    )
                else:
                    helper = PhoneScreenSource(None, self.config)
                    frame = await helper.process_raw_frame(
                        raw,
                        annotate_som=annotate_som,
                        click_echo_xy=click_echo_xy,
                        fast_screenshot_only=False,
                    )
            except Exception as exc:
                self._last_poll_mono = time.monotonic()
                self.metrics["frames_errors"] += 1
                await self._emit("vision_error", {"reason": reason, "error": str(exc)})
                return False

            if frame is None:
                return False
            if frame.suppressed:
                now_sup = time.monotonic()
                self._last_poll_mono = now_sup
                cooldown = max(0.0, float(self.config.post_action_cooldown_sec))
                self._post_action_cooldown_until = max(
                    self._post_action_cooldown_until,
                    now_sup + cooldown,
                )
                self.metrics["frames_suppressed"] += 1
                await self._emit(
                    "vision_suppressed",
                    {
                        "source": frame.source_name,
                        "reason": frame.suppress_reason,
                        "package": frame.screen_package,
                    },
                )
                return False
            if not frame.jpeg_bytes:
                return False
            if not force and click_echo_xy is None and self._is_duplicate_frame(frame):
                self.metrics["frames_deduped"] += 1
                return False
            if not self._running or self._paused or eff_gen != self._generation:
                return False
            transport = self._transport
            if transport is None or not transport.is_connected:
                return False

            try:
                await transport.send_video_jpeg(frame.jpeg_bytes, mime_type="image/jpeg")
            except Exception as exc:
                self.metrics["frames_errors"] += 1
                await self._emit("vision_error", {"reason": reason, "error": str(exc)})
                return False

            now_sent = time.monotonic()
            self._last_frame_hash = frame.frame_hash
            self._last_luma_grid = frame.luma_grid
            self._last_window_key = (frame.screen_package, frame.screen_activity)
            self._last_sent_mono = now_sent
            self._last_poll_mono = now_sent
            self._speech_snapshot_pending = False
            cooldown = max(0.0, float(self.config.post_action_cooldown_sec))
            self._post_action_cooldown_until = max(
                self._post_action_cooldown_until,
                now_sent + cooldown,
            )
            # Only extend active burst AFTER a non-suppressed frame actually sent
            self.notify_activity()

            self.metrics["frames_sent"] += 1
            self.metrics["last_capture_ms"] = frame.capture_ms
            self.metrics["last_overlay_ms"] = frame.overlay_ms
            self.metrics["last_jpeg_bytes"] = len(frame.jpeg_bytes)
            await self._emit(
                "vision_frame",
                {
                    "source": frame.source_name,
                    "reason": reason,
                    "bytes": len(frame.jpeg_bytes),
                    "som": frame.annotated_som,
                    "click_echo": list(frame.click_echo_xy) if frame.click_echo_xy else None,
                    "package": frame.screen_package,
                    "ui_epoch": frame.ui_epoch,
                    "capture_ms": frame.capture_ms,
                    "overlay_ms": frame.overlay_ms,
                },
            )
            return True

    def _is_duplicate_frame(self, frame: VideoFrame) -> bool:
        if not self.config.dedup_identical_frames:
            return False
        # Compare foreground (package, activity) only — NOT `ui_epoch`, which increments on every
        # `force_refresh=True` observe even when the screen pixels are 100% static.
        win_key = (frame.screen_package, frame.screen_activity)
        if self._last_window_key is not None and win_key != self._last_window_key:
            return False
        if frame.luma_grid is not None and self._last_luma_grid is not None:
            diff = mean_luma_diff(frame.luma_grid, self._last_luma_grid)
            return diff < self.config.dedup_luma_threshold
        if frame.frame_hash and self._last_frame_hash:
            return frame.frame_hash == self._last_frame_hash
        return False

    async def push_now(
        self,
        *,
        force: bool = True,
        annotate_som: bool = True,
        click_echo_xy: tuple[int, int] | None = None,
        fast_screenshot_only: bool = False,
        reason: str = "manual",
        expected_gen: int | None = None,
    ) -> bool:
        """Capture and push one frame (serialized under `_send_lock`, respecting privacy gate & dedup)."""
        if not self.config.enabled:
            return False
        async with self._send_lock:
            eff_gen = self._generation if expected_gen is None else expected_gen
            if not self._running or self._paused:
                return False
            if eff_gen != self._generation:
                return False
            transport = self._transport
            if transport is None or not transport.is_connected:
                return False
            is_bg_poll = reason in ("active_stream", "idle_keepalive", "speech_snapshot")
            is_post_action = reason.startswith("post_action:")
            if is_bg_poll and self._should_gate_background_poll():
                if self.config.pause_active_while_speaking and self._model_speaking:
                    self.metrics["frames_deferred_speaking"] += 1
                return False
            if is_post_action and self._actions_in_flight > 0:
                return False

            cap_tok: Any | None = None
            if (is_bg_poll or is_post_action) and self._cancel_token_factory is not None:
                try:
                    cap_tok = self._cancel_token_factory(f"vision:{reason}")
                except Exception:
                    cap_tok = None
                self._active_capture_token = cap_tok

            try:
                frame = await self.mux.capture_active(
                    annotate_som=annotate_som,
                    click_echo_xy=click_echo_xy,
                    fast_screenshot_only=fast_screenshot_only,
                    cancel_token=cap_tok,
                )
            except Exception as exc:
                self._last_poll_mono = time.monotonic()
                if (is_bg_poll or is_post_action) and (
                    (cap_tok is not None and bool(getattr(cap_tok, "is_cancelled", False)))
                    or type(exc).__name__ == "TaskCancelledError"
                    or getattr(exc, "code", None) == "task_cancelled"
                ):
                    self.metrics["frames_preempted_by_action"] += 1
                    return False
                self.metrics["frames_errors"] += 1
                await self._emit("vision_error", {"reason": reason, "error": str(exc)})
                return False
            finally:
                if cap_tok is not None and self._active_capture_token is cap_tok:
                    self._active_capture_token = None

            self._last_poll_mono = time.monotonic()
            if cap_tok is not None and bool(getattr(cap_tok, "is_cancelled", False)):
                self.metrics["frames_preempted_by_action"] += 1
                return False
            if frame is None:
                return False

            if frame.suppressed:
                self.metrics["frames_suppressed"] += 1
                await self._emit(
                    "vision_suppressed",
                    {
                        "source": frame.source_name,
                        "reason": frame.suppress_reason,
                        "package": frame.screen_package,
                    },
                )
                return False

            if not frame.jpeg_bytes:
                return False

            if not force and click_echo_xy is None and self._is_duplicate_frame(frame):
                self.metrics["frames_deduped"] += 1
                return False

            # Re-verify running, NOT paused (privacy gate!), generation, audio/action QoS, and transport after capture
            if not self._running or self._paused or eff_gen != self._generation:
                return False
            if is_bg_poll and self._should_gate_background_poll():
                if self.config.pause_active_while_speaking and self._model_speaking:
                    self.metrics["frames_deferred_speaking"] += 1
                return False
            if is_post_action and self._actions_in_flight > 0:
                return False
            transport = self._transport
            if transport is None or not transport.is_connected:
                return False

            try:
                await transport.send_video_jpeg(frame.jpeg_bytes, mime_type="image/jpeg")
            except Exception as exc:
                self.metrics["frames_errors"] += 1
                await self._emit("vision_error", {"reason": reason, "error": str(exc)})
                return False

            self._last_frame_hash = frame.frame_hash
            self._last_luma_grid = frame.luma_grid
            self._last_window_key = (frame.screen_package, frame.screen_activity)
            self._last_sent_mono = time.monotonic()
            self._last_poll_mono = self._last_sent_mono
            self._speech_snapshot_pending = False
            if reason.startswith("post_action:"):
                cooldown = max(0.0, float(self.config.post_action_cooldown_sec))
                self._post_action_cooldown_until = max(
                    self._post_action_cooldown_until,
                    self._last_sent_mono + cooldown,
                )

            self.metrics["frames_sent"] += 1
            self.metrics["last_capture_ms"] = frame.capture_ms
            self.metrics["last_overlay_ms"] = frame.overlay_ms
            self.metrics["last_jpeg_bytes"] = len(frame.jpeg_bytes)
            await self._emit(
                "vision_frame",
                {
                    "source": frame.source_name,
                    "reason": reason,
                    "bytes": len(frame.jpeg_bytes),
                    "som": frame.annotated_som,
                    "click_echo": list(frame.click_echo_xy) if frame.click_echo_xy else None,
                    "package": frame.screen_package,
                    "ui_epoch": frame.ui_epoch,
                    "capture_ms": frame.capture_ms,
                    "overlay_ms": frame.overlay_ms,
                },
            )
            return True

    async def _adaptive_loop(self, gen: int) -> None:
        try:
            while self._running and gen == self._generation:
                now = time.monotonic()
                if self._should_gate_background_poll():
                    self._wake_evt.clear()
                    await self._wake_evt.wait()
                    continue

                if self._speech_snapshot_pending and float(self.config.active_fps) <= 0.0:
                    self._speech_snapshot_pending = False
                    min_gap = max(0.0, float(getattr(self.config, "speech_snapshot_min_interval_sec", 2.5)))
                    if (now - self._last_poll_mono) >= min_gap and now >= self._post_action_cooldown_until:
                        await self.push_now(
                            force=False,
                            annotate_som=True,
                            click_echo_xy=None,
                            fast_screenshot_only=False,
                            reason="speech_snapshot",
                            expected_gen=gen,
                        )
                    continue

                if float(self.config.active_fps) > 0.0 and now < self._active_until:
                    interval = 1.0 / max(0.2, float(self.config.active_fps))
                    elapsed = now - self._last_poll_mono
                    cooldown_rem = max(0.0, self._post_action_cooldown_until - now)
                    wait_sec = max(0.05, interval - elapsed, cooldown_rem)
                    self._wake_evt.clear()
                    try:
                        await asyncio.wait_for(self._wake_evt.wait(), timeout=wait_sec)
                        # Woken early (e.g. speech/activity); obey active_fps & post_action cooldown strictly
                        now2 = time.monotonic()
                        if now2 < self._post_action_cooldown_until or (now2 - self._last_poll_mono) < interval * 0.75:
                            continue
                    except asyncio.TimeoutError:
                        pass
                    if not self._running or gen != self._generation or self._should_gate_background_poll():
                        continue
                    if time.monotonic() < self._post_action_cooldown_until:
                        continue
                    await self.push_now(
                        force=False,
                        annotate_som=True,
                        click_echo_xy=None,
                        fast_screenshot_only=False,
                        reason="active_stream",
                        expected_gen=gen,
                    )
                    continue

                # Idle regime: 0 FPS when idle_fps <= 0 (sleep until event wakes us!)
                if self.config.idle_fps <= 0.0:
                    self._wake_evt.clear()
                    await self._wake_evt.wait()
                    continue

                idle_interval = 1.0 / float(self.config.idle_fps)
                self._wake_evt.clear()
                try:
                    await asyncio.wait_for(self._wake_evt.wait(), timeout=idle_interval)
                except asyncio.TimeoutError:
                    if self._running and gen == self._generation and not self._should_gate_background_poll():
                        await self.push_now(
                            force=False,
                            annotate_som=True,
                            reason="idle_keepalive",
                            expected_gen=gen,
                        )
        except asyncio.CancelledError:
            raise

    async def stop(self) -> None:
        self._running = False
        self._paused = False
        self._model_speaking = False
        self._actions_in_flight = 0
        tok = self._active_capture_token
        self._active_capture_token = None
        if tok is not None:
            cancel_fn = getattr(tok, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn("vision_stopped")
                except Exception:
                    pass
        self._generation += 1
        self._transport = None
        self._wake_evt.set()

        cur = asyncio.current_task()
        for attr in ("_post_action_task", "_loop_task"):
            task: asyncio.Task[None] | None = getattr(self, attr)
            setattr(self, attr, None)
            if task is not None and task is not cur and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
