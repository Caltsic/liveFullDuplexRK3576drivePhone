"""Configuration & secret-safe .env loading for `tspi_live`.

Credentials are loaded strictly from user-owned 0600 env files or environment
variables and are NEVER exposed in `repr()`, `as_safe_dict()`, or logs.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .exceptions import AuthConfigError

PACKAGE_VERSION = "0.1.0"

DEFAULT_LIVE_ENV_PATH = Path.home() / ".config" / "tspi-live" / ".env"
DEFAULT_AGY_ENV_PATH = Path.home() / ".gemini" / "antigravity-cli" / ".env"

DEFAULT_LIVE_WS_URL = (
    "wss://live.aiourstory.top/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_LIVE_REST_URL = "https://live.aiourstory.top/v1beta/models"
DEFAULT_LIVE_MODEL = "models/gemini-4-live"
DEFAULT_LIVE_FALLBACK_MODEL = "models/gemini-3.1-flash-live-preview"

DEFAULT_SLOW_BASE_URL = "https://api.aiourstory.top"
DEFAULT_SLOW_MODEL_LOW = "gemini-helium-low"
DEFAULT_SLOW_MODEL_MEDIUM = "gemini-helium-medium"

DEFAULT_INPUT_SAMPLE_RATE = 16000
DEFAULT_OUTPUT_SAMPLE_RATE = 24000
DEFAULT_FRAME_MS = 40  # 40ms @ 16kHz PCM16 mono = 1280 bytes/frame

_ENV_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_SECRET_KEY_RE = re.compile(r"(TOKEN|KEY|SECRET|PASS|AUTH)", re.IGNORECASE)


def redact_secret(value: str) -> str:
    """Return a non-reversible placeholder for logs and diagnostics."""
    if not value:
        return "<EMPTY>"
    return f"<REDACTED len={len(value)}>"


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse a POSIX/dotenv file (supporting optional leading `export ` and quotes)."""
    p = Path(path).expanduser()
    if not p.is_file():
        return {}
    result: dict[str, str] = {}
    with p.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            m = _ENV_LINE_RE.match(line)
            if not m:
                continue
            key, val = m.group(1), m.group(2).strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            else:
                # Strip unquoted trailing inline comments preceded by whitespace
                val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
            result[key] = val
    return result


def get_runtime_dir(explicit: str | None = None) -> Path:
    """Return a private user-writable runtime directory (mode 0700 on POSIX)."""
    if explicit:
        base = Path(explicit).expanduser()
    else:
        xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if xdg and Path(xdg).is_dir():
            base = Path(xdg) / "tspi-live"
        else:
            uid = os.getuid() if hasattr(os, "getuid") else "user"
            base = Path(tempfile.gettempdir()) / f"tspi-live-{uid}"
    base.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(base, 0o700)
        except OSError:
            pass
    return base


def normalize_model_name(name: str, *, with_models_prefix: bool) -> str:
    """Normalize a Gemini model name with or without the `models/` prefix."""
    clean = (name or "").strip()
    if not clean:
        raise ValueError("Model name must not be empty")
    bare = clean[len("models/") :] if clean.startswith("models/") else clean
    return f"models/{bare}" if with_models_prefix else bare


def _parse_bool_env(raw: str, default: bool) -> bool:
    low = (raw or "").strip().lower()
    if not low:
        return default
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


def _parse_optional_enum(raw: str, default: str | None) -> str | None:
    clean = (raw or "").strip().upper()
    if not clean:
        return default
    if clean in ("NONE", "OFF", "NULL", "DISABLE", "DISABLED"):
        return None
    return clean


@dataclass(frozen=True)
class LiveConfig:
    """Configuration for the fast-brain Gemini Live WebSocket channel."""

    ws_url: str = DEFAULT_LIVE_WS_URL
    ws_url_alpha: str = ""
    rest_url: str = DEFAULT_LIVE_REST_URL
    token: str = field(default="", repr=False)
    model: str = DEFAULT_LIVE_MODEL
    fallback_model: str = DEFAULT_LIVE_FALLBACK_MODEL
    response_modalities: tuple[str, ...] = ("AUDIO",)
    voice_name: str = "Aoede"
    thinking_level: str | None = "MINIMAL"
    media_resolution: str | None = None
    enable_non_blocking_tools: bool = True
    enable_session_resumption: bool = True
    enable_context_compression: bool = True
    enable_input_transcription: bool = True
    enable_output_transcription: bool = True
    enable_server_vad_tuning: bool = True
    vad_start_sensitivity: str | None = "START_SENSITIVITY_HIGH"
    vad_end_sensitivity: str | None = "END_SENSITIVITY_HIGH"
    vad_prefix_padding_ms: int = 120
    vad_silence_duration_ms: int = 320
    vad_activity_handling: str | None = "START_OF_ACTIVITY_INTERRUPTS"
    connect_timeout_sec: float = 15.0
    setup_timeout_sec: float = 15.0
    ping_interval_sec: float = 20.0
    idle_timeout_sec: float = 60.0
    farewell_timeout_sec: float = 12.0
    system_instruction: str = ""

    def require_token(self) -> str:
        if not self.token.strip():
            raise AuthConfigError(
                "Missing TSPI_LIVE_TOKEN (configure /home/lckfb/.config/tspi-live/.env or env var)."
            )
        return self.token.strip()

    def as_safe_dict(self) -> dict[str, Any]:
        return {
            "ws_url": self.ws_url,
            "rest_url": self.rest_url,
            "token": redact_secret(self.token),
            "model": self.model,
            "fallback_model": self.fallback_model,
            "response_modalities": list(self.response_modalities),
            "voice_name": self.voice_name,
            "thinking_level": self.thinking_level,
            "media_resolution": self.media_resolution,
            "enable_non_blocking_tools": self.enable_non_blocking_tools,
            "enable_session_resumption": self.enable_session_resumption,
            "enable_context_compression": self.enable_context_compression,
            "enable_input_transcription": self.enable_input_transcription,
            "enable_output_transcription": self.enable_output_transcription,
            "enable_server_vad_tuning": self.enable_server_vad_tuning,
            "vad_start_sensitivity": self.vad_start_sensitivity,
            "vad_end_sensitivity": self.vad_end_sensitivity,
            "vad_prefix_padding_ms": self.vad_prefix_padding_ms,
            "vad_silence_duration_ms": self.vad_silence_duration_ms,
            "vad_activity_handling": self.vad_activity_handling,
            "idle_timeout_sec": self.idle_timeout_sec,
            "farewell_timeout_sec": self.farewell_timeout_sec,
        }

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "LiveConfig":
        src_env = os.environ if environ is None else environ
        file_path = Path(env_file) if env_file is not None else Path(
            src_env.get("TSPI_LIVE_ENV_FILE", str(DEFAULT_LIVE_ENV_PATH))
        )
        file_vals = parse_env_file(file_path)

        def _get(key: str, default: str = "") -> str:
            val = src_env.get(key)
            if val is not None and val.strip():
                return val.strip()
            return file_vals.get(key, default).strip()

        raw_mods = _get("TSPI_LIVE_MODALITIES", "AUDIO")
        mods = tuple(m.strip().upper() for m in raw_mods.split(",") if m.strip()) or ("AUDIO",)

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = int(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        return cls(
            ws_url=_get("TSPI_LIVE_WS_URL", DEFAULT_LIVE_WS_URL),
            ws_url_alpha=_get("TSPI_LIVE_WS_URL_ALPHA", ""),
            rest_url=_get("TSPI_LIVE_REST_URL", DEFAULT_LIVE_REST_URL),
            token=_get("TSPI_LIVE_TOKEN", ""),
            model=normalize_model_name(_get("TSPI_LIVE_MODEL", DEFAULT_LIVE_MODEL), with_models_prefix=True),
            fallback_model=normalize_model_name(
                _get("TSPI_LIVE_FALLBACK_MODEL", DEFAULT_LIVE_FALLBACK_MODEL),
                with_models_prefix=True,
            ),
            response_modalities=mods,
            voice_name=_get("TSPI_LIVE_VOICE", "Aoede"),
            thinking_level=_parse_optional_enum(_get("TSPI_LIVE_THINKING_LEVEL", ""), "MINIMAL"),
            media_resolution=_parse_optional_enum(_get("TSPI_LIVE_MEDIA_RESOLUTION", ""), None),
            enable_non_blocking_tools=_parse_bool_env(_get("TSPI_LIVE_NON_BLOCKING_TOOLS", ""), True),
            enable_session_resumption=_parse_bool_env(_get("TSPI_LIVE_SESSION_RESUMPTION", ""), True),
            enable_context_compression=_parse_bool_env(_get("TSPI_LIVE_CONTEXT_COMPRESSION", ""), True),
            enable_server_vad_tuning=_parse_bool_env(_get("TSPI_LIVE_VAD_TUNING", ""), True),
            vad_start_sensitivity=_parse_optional_enum(
                _get("TSPI_LIVE_VAD_START_SENSITIVITY", ""), "START_SENSITIVITY_HIGH"
            ),
            vad_end_sensitivity=_parse_optional_enum(
                _get("TSPI_LIVE_VAD_END_SENSITIVITY", ""), "END_SENSITIVITY_HIGH"
            ),
            vad_prefix_padding_ms=_int("TSPI_LIVE_VAD_PREFIX_PADDING_MS", 120, 0, 1000),
            vad_silence_duration_ms=_int("TSPI_LIVE_VAD_SILENCE_DURATION_MS", 320, 100, 2000),
            vad_activity_handling=_parse_optional_enum(
                _get("TSPI_LIVE_VAD_ACTIVITY_HANDLING", ""), "START_OF_ACTIVITY_INTERRUPTS"
            ),
            idle_timeout_sec=_float("TSPI_LIVE_IDLE_TIMEOUT_SEC", 60.0, 5.0, 600.0),
            farewell_timeout_sec=_float("TSPI_LIVE_FAREWELL_TIMEOUT_SEC", 12.0, 2.0, 60.0),
        )


@dataclass(frozen=True)
class SlowBrainConfig:
    """Configuration for the persistent direct-HTTP Helium slow-brain planner."""

    base_url: str = DEFAULT_SLOW_BASE_URL
    api_key: str = field(default="", repr=False)
    model_low: str = DEFAULT_SLOW_MODEL_LOW
    model_medium: str = DEFAULT_SLOW_MODEL_MEDIUM
    request_timeout_sec: float = 45.0
    max_steps: int = 12
    max_inline_image_bytes: int = 98304
    screenshot_max_width: int = 540
    temperature: float = 0.2

    def require_api_key(self) -> str:
        if not self.api_key.strip():
            raise AuthConfigError(
                "Missing GEMINI_API_KEY / TSPI_SLOW_API_KEY (configure ~/.gemini/antigravity-cli/.env or env var)."
            )
        return self.api_key.strip()

    def model_for_complexity(self, complexity: str = "normal") -> str:
        low = (complexity or "normal").strip().lower()
        target = self.model_medium if low in ("complex", "high", "medium", "deep") else self.model_low
        return normalize_model_name(target, with_models_prefix=False)

    def as_safe_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "api_key": redact_secret(self.api_key),
            "model_low": self.model_low,
            "model_medium": self.model_medium,
            "request_timeout_sec": self.request_timeout_sec,
            "max_steps": self.max_steps,
            "max_inline_image_bytes": self.max_inline_image_bytes,
            "screenshot_max_width": self.screenshot_max_width,
        }

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "SlowBrainConfig":
        src_env = os.environ if environ is None else environ
        file_path = Path(env_file) if env_file is not None else Path(
            src_env.get("TSPI_SLOW_ENV_FILE", str(DEFAULT_AGY_ENV_PATH))
        )
        file_vals = parse_env_file(file_path)

        def _get_any(*keys: str, default: str = "") -> str:
            for k in keys:
                val = src_env.get(k)
                if val is not None and val.strip():
                    return val.strip()
            for k in keys:
                val = file_vals.get(k)
                if val is not None and val.strip():
                    return val.strip()
            return default

        # Prefer explicit TSPI_SLOW_BASE_URL, else direct https://api.aiourstory.top (avoids extra local shim hop)
        explicit_base = _get_any("TSPI_SLOW_BASE_URL", default="")
        base_url = explicit_base or DEFAULT_SLOW_BASE_URL
        api_key = _get_any("TSPI_SLOW_API_KEY", "GEMINI_API_KEY", default="")

        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model_low=normalize_model_name(
                _get_any("TSPI_SLOW_MODEL_LOW", default=DEFAULT_SLOW_MODEL_LOW),
                with_models_prefix=False,
            ),
            model_medium=normalize_model_name(
                _get_any("TSPI_SLOW_MODEL_MEDIUM", default=DEFAULT_SLOW_MODEL_MEDIUM),
                with_models_prefix=False,
            ),
        )


@dataclass(frozen=True)
class AudioConfig:
    """Audio I/O configuration (16kHz PCM16 capture, 24kHz PCM16 playback)."""

    backend: str = "pipewire"  # pipewire | alsa | wav | null
    input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE
    output_sample_rate: int = DEFAULT_OUTPUT_SAMPLE_RATE
    channels: int = 1
    frame_ms: int = DEFAULT_FRAME_MS
    capture_device: str | None = None
    playback_device: str | None = None
    max_playback_queue_chunks: int = 256
    latency_ms: int = 60
    resample_quality: int = 4
    jitter_buffer_ms: int = 70
    speech_end_hold_ms: int = 260
    persistent_playback: bool = True
    keepalive_interval_sec: float = 0.04
    bt_auto_hfp: bool = True
    bt_device_mac: str | None = None
    bt_name_hint: str | None = None
    bt_auto_reconnect: bool = True
    bt_reconnect_interval_sec: float = 3.0
    bt_fallback_poll_sec: float = 30.0
    bt_mic_volume: float | None = None
    enable_aec: bool = True
    aec_source_name: str = "tspi_aec_source"
    aec_sink_name: str = "tspi_aec_sink"

    def __post_init__(self) -> None:
        if isinstance(self.capture_device, str):
            object.__setattr__(self, "capture_device", self.capture_device.strip() or None)
        if isinstance(self.playback_device, str):
            object.__setattr__(self, "playback_device", self.playback_device.strip() or None)

    @property
    def input_frame_bytes(self) -> int:
        return int(self.input_sample_rate * self.channels * 2 * (self.frame_ms / 1000.0))

    def as_safe_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "input_sample_rate": self.input_sample_rate,
            "output_sample_rate": self.output_sample_rate,
            "frame_ms": self.frame_ms,
            "capture_device": self.capture_device,
            "playback_device": self.playback_device,
            "latency_ms": self.latency_ms,
            "resample_quality": self.resample_quality,
            "jitter_buffer_ms": self.jitter_buffer_ms,
            "speech_end_hold_ms": self.speech_end_hold_ms,
            "persistent_playback": self.persistent_playback,
            "bt_auto_hfp": self.bt_auto_hfp,
            "bt_device_mac": self.bt_device_mac,
            "bt_name_hint": self.bt_name_hint,
            "bt_auto_reconnect": self.bt_auto_reconnect,
            "bt_fallback_poll_sec": self.bt_fallback_poll_sec,
            "bt_mic_volume": self.bt_mic_volume,
            "enable_aec": self.enable_aec,
            "aec_source_name": self.aec_source_name,
            "aec_sink_name": self.aec_sink_name,
        }

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "AudioConfig":
        src_env = os.environ if environ is None else environ
        file_path = Path(env_file) if env_file is not None else Path(
            src_env.get("TSPI_LIVE_ENV_FILE", str(DEFAULT_LIVE_ENV_PATH))
        )
        file_vals = parse_env_file(file_path)

        def _get(key: str, default: str = "") -> str:
            val = src_env.get(key)
            if val is not None and val.strip():
                return val.strip()
            return file_vals.get(key, default).strip()

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = int(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        backend = (_get("TSPI_AUDIO_BACKEND", "pipewire") or "pipewire").lower()
        if backend not in ("pipewire", "alsa", "wav", "null"):
            backend = "pipewire"
        raw_bt_mac = _get("TSPI_BT_MAC", "")
        norm_bt_mac: str | None = None
        if raw_bt_mac:
            if not re.match(r"^[0-9A-Fa-f]{2}(?:[:_-][0-9A-Fa-f]{2}){5}$", raw_bt_mac):
                raise ValueError(f"Invalid TSPI_BT_MAC address: {raw_bt_mac!r}")
            norm_bt_mac = ":".join(p.upper() for p in re.split(r"[:_-]", raw_bt_mac))
        raw_bt_mic_vol = _get("TSPI_BT_MIC_VOLUME", "")
        bt_mic_vol: float | None = None
        if raw_bt_mic_vol:
            try:
                parsed_vol = float(raw_bt_mic_vol)
                if math.isfinite(parsed_vol):
                    bt_mic_vol = max(0.10, min(1.00, parsed_vol))
            except ValueError:
                bt_mic_vol = None
        return cls(
            backend=backend,
            frame_ms=_int("TSPI_AUDIO_FRAME_MS", DEFAULT_FRAME_MS, 10, 60),
            capture_device=_get("TSPI_AUDIO_CAPTURE_DEVICE", "") or None,
            playback_device=_get("TSPI_AUDIO_PLAYBACK_DEVICE", "") or None,
            latency_ms=_int("TSPI_AUDIO_LATENCY_MS", 60, 10, 200),
            resample_quality=_int("TSPI_AUDIO_RESAMPLE_QUALITY", 4, 0, 15),
            jitter_buffer_ms=_int("TSPI_AUDIO_JITTER_BUFFER_MS", 70, 0, 800),
            speech_end_hold_ms=_int("TSPI_AUDIO_SPEECH_END_HOLD_MS", 260, 0, 1500),
            persistent_playback=_parse_bool_env(_get("TSPI_AUDIO_PERSISTENT_PLAYBACK", ""), True),
            keepalive_interval_sec=_float("TSPI_AUDIO_KEEPALIVE_SEC", 0.04, 0.02, 1.0),
            bt_auto_hfp=_parse_bool_env(_get("TSPI_BT_AUTO_HFP", ""), True),
            bt_device_mac=norm_bt_mac,
            bt_name_hint=_get("TSPI_BT_NAME", "") or None,
            bt_auto_reconnect=_parse_bool_env(_get("TSPI_BT_AUTO_RECONNECT", ""), True),
            bt_reconnect_interval_sec=_float("TSPI_BT_RECONNECT_INTERVAL_SEC", 3.0, 0.5, 30.0),
            bt_fallback_poll_sec=_float("TSPI_BT_FALLBACK_POLL_SEC", 30.0, 5.0, 120.0),
            bt_mic_volume=bt_mic_vol,
            enable_aec=_parse_bool_env(_get("TSPI_AUDIO_AEC", ""), True),
            aec_source_name=_get("TSPI_AUDIO_AEC_SOURCE", "tspi_aec_source") or "tspi_aec_source",
            aec_sink_name=_get("TSPI_AUDIO_AEC_SINK", "tspi_aec_sink") or "tspi_aec_sink",
        )


@dataclass(frozen=True)
class UIBusConfig:
    """Local UI Event Bus configuration for future 3.1-inch MIPI display & local clients."""

    enabled: bool = True
    unix_socket_path: str | None = None
    tcp_host: str = "127.0.0.1"
    tcp_port: int | None = None  # None = disabled, 0 = ephemeral OS port
    ws_host: str = "127.0.0.1"
    ws_port: int | None = None  # None = disabled, 0 = ephemeral OS port
    max_clients: int = 16


@dataclass(frozen=True)
class VisionConfig:
    """Event-driven adaptive Live Vision Stream configuration (0 FPS default -> crisp on-demand frames)."""

    enabled: bool = True
    max_width: int = 480
    jpeg_quality: int = 62
    max_jpeg_bytes: int = 65536
    idle_fps: float = 0.0
    active_fps: float = 0.0
    active_burst_sec: float = 4.0
    speech_snapshot_min_interval_sec: float = 2.5
    post_action_delay_sec: float = 0.12
    post_swipe_delay_sec: float = 0.42
    post_action_cooldown_sec: float = 1.2
    pause_active_while_speaking: bool = True
    enable_som_overlay: bool = True
    enable_click_echo: bool = True
    som_font_size: int = 16
    skip_container_area_ratio: float = 0.60
    dedup_identical_frames: bool = True
    dedup_luma_threshold: float = 2.0

    def as_safe_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_width": self.max_width,
            "jpeg_quality": self.jpeg_quality,
            "max_jpeg_bytes": self.max_jpeg_bytes,
            "idle_fps": self.idle_fps,
            "active_fps": self.active_fps,
            "active_burst_sec": self.active_burst_sec,
            "speech_snapshot_min_interval_sec": self.speech_snapshot_min_interval_sec,
            "post_action_delay_sec": self.post_action_delay_sec,
            "post_swipe_delay_sec": self.post_swipe_delay_sec,
            "post_action_cooldown_sec": self.post_action_cooldown_sec,
            "pause_active_while_speaking": self.pause_active_while_speaking,
            "enable_som_overlay": self.enable_som_overlay,
            "enable_click_echo": self.enable_click_echo,
            "som_font_size": self.som_font_size,
            "dedup_identical_frames": self.dedup_identical_frames,
        }

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "VisionConfig":
        src_env = os.environ if environ is None else environ
        file_path = Path(env_file) if env_file is not None else Path(
            src_env.get("TSPI_LIVE_ENV_FILE", str(DEFAULT_LIVE_ENV_PATH))
        )
        file_vals = parse_env_file(file_path)

        def _get(key: str, default: str = "") -> str:
            val = src_env.get(key)
            if val is not None and val.strip():
                return val.strip()
            return file_vals.get(key, default).strip()

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = int(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            raw = _get(key, "")
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                return default
            return max(lo, min(hi, v))

        return cls(
            enabled=_parse_bool_env(_get("TSPI_VISION_ENABLED", ""), True),
            max_width=_int("TSPI_VISION_MAX_WIDTH", 480, 240, 1080),
            jpeg_quality=_int("TSPI_VISION_JPEG_QUALITY", 62, 25, 95),
            max_jpeg_bytes=_int("TSPI_VISION_MAX_BYTES", 65536, 8192, 262144),
            active_fps=_float("TSPI_VISION_ACTIVE_FPS", 0.0, 0.0, 4.0),
            idle_fps=_float("TSPI_VISION_IDLE_FPS", 0.0, 0.0, 1.0),
            active_burst_sec=_float("TSPI_VISION_ACTIVE_BURST_SEC", 4.0, 0.5, 30.0),
            speech_snapshot_min_interval_sec=_float("TSPI_VISION_SPEECH_SNAPSHOT_SEC", 2.5, 0.5, 30.0),
            post_action_delay_sec=_float("TSPI_VISION_POST_ACTION_DELAY_SEC", 0.12, 0.02, 2.0),
            post_swipe_delay_sec=_float("TSPI_VISION_POST_SWIPE_DELAY_SEC", 0.42, 0.05, 2.5),
            post_action_cooldown_sec=_float("TSPI_VISION_POST_ACTION_COOLDOWN_SEC", 1.2, 0.0, 5.0),
            pause_active_while_speaking=_parse_bool_env(_get("TSPI_VISION_PAUSE_WHILE_SPEAKING", ""), True),
            enable_som_overlay=_parse_bool_env(_get("TSPI_VISION_SOM", ""), True),
            enable_click_echo=_parse_bool_env(_get("TSPI_VISION_CLICK_ECHO", ""), True),
        )


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration bundle for `DualBrainOrchestrator`."""

    live: LiveConfig = field(default_factory=LiveConfig)
    slow_brain: SlowBrainConfig = field(default_factory=SlowBrainConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    ui_bus: UIBusConfig = field(default_factory=UIBusConfig)
    phone_serial: str | None = None
    enable_camera: bool = False
    runtime_dir: str | None = None

    def as_safe_dict(self) -> dict[str, Any]:
        return {
            "version": PACKAGE_VERSION,
            "live": self.live.as_safe_dict(),
            "slow_brain": self.slow_brain.as_safe_dict(),
            "audio": self.audio.as_safe_dict(),
            "vision": self.vision.as_safe_dict(),
            "ui_bus": {
                "enabled": self.ui_bus.enabled,
                "unix_socket_path": self.ui_bus.unix_socket_path,
                "tcp_port": self.ui_bus.tcp_port,
                "ws_port": self.ui_bus.ws_port,
            },
            "phone_serial": self.phone_serial,
            "enable_camera": self.enable_camera,
        }

    @classmethod
    def from_env(
        cls,
        *,
        live_env_file: str | Path | None = None,
        slow_env_file: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "AppConfig":
        src_env = os.environ if environ is None else environ
        return cls(
            live=LiveConfig.from_env(env_file=live_env_file, environ=src_env),
            slow_brain=SlowBrainConfig.from_env(env_file=slow_env_file, environ=src_env),
            audio=AudioConfig.from_env(env_file=live_env_file, environ=src_env),
            vision=VisionConfig.from_env(env_file=live_env_file, environ=src_env),
            phone_serial=src_env.get("TSPI_PHONE_SERIAL", "").strip() or None,
        )


def sanitize_mapping_for_log(data: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively redact any keys that look like tokens, keys, passwords, or auth headers."""
    out: dict[str, Any] = {}
    for k, v in data.items():
        ks = str(k)
        if _SECRET_KEY_RE.search(ks):
            out[ks] = redact_secret(str(v) if v is not None else "")
        elif isinstance(v, Mapping):
            out[ks] = sanitize_mapping_for_log(v)
        else:
            out[ks] = v
    return out
