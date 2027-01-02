"""Audio I/O abstraction & implementations (PipeWire BT HFP/ES8388, ALSA, WAV, Null).

All subprocess backends (`pw-record`, `pw-play`, `arecord`, `aplay`) enforce:
- `stdin=DEVNULL` for capture processes; bounded pipes for playback.
- Non-blocking instant playback flush on full-duplex barge-in (`interrupted`).
- Clean drain for graceful farewell playback before disconnecting.
- Unconditional process termination & reaping on `close()`.
"""

from __future__ import annotations

import abc
import array
import asyncio
import ctypes
import functools
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
import wave
from pathlib import Path
from typing import Any, AsyncIterator

from .config import AudioConfig
from .exceptions import AudioIOError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    try:
        import audioop as _audioop  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover - Python 3.13+ fallback
        _audioop = None

_PW_RAW_SUPPORT_CACHE: dict[str, bool] = {}
_UNSET: Any = object()
_SOXR_LIB: Any = _UNSET


class _SoxrIoSpec(ctypes.Structure):
    """ABI-stable `soxr_io_spec_t` (libsoxr 0.1.x SONAME 0)."""

    _fields_ = [
        ("itype", ctypes.c_int),
        ("otype", ctypes.c_int),
        ("scale", ctypes.c_double),
        ("e", ctypes.c_void_p),
        ("flags", ctypes.c_ulong),
    ]


_SOXR_INT16_I = 3


def _get_soxr_lib() -> Any:
    """Lazily load system `libsoxr.so.0` (if present) for anti-aliased mono PCM16 resampling."""
    global _SOXR_LIB
    if _SOXR_LIB is not _UNSET:
        return _SOXR_LIB
    if os.name != "posix" or sys.byteorder != "little":
        _SOXR_LIB = None
        return None
    for name in ("libsoxr.so.0", "libsoxr.so"):
        try:
            lib = ctypes.CDLL(name)
            fn = lib.soxr_oneshot
            fn.argtypes = [
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(_SoxrIoSpec),
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_char_p
            _SOXR_LIB = lib
            return lib
        except (OSError, AttributeError):
            continue
    _SOXR_LIB = None
    return None


def detect_pw_cat_supports_raw(binary: str = "pw-play") -> bool:
    """Detect whether `pw-play`/`pw-record` supports `--raw` (PipeWire 1.x yes; Debian 12 0.3.65 no)."""
    resolved = shutil.which(binary)
    if not resolved:
        return False
    cached = _PW_RAW_SUPPORT_CACHE.get(resolved)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [resolved, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=2.0,
            env=_build_posix_audio_env(),
        )
        supported = "--raw" in (proc.stdout + proc.stderr)
        _PW_RAW_SUPPORT_CACHE[resolved] = supported
        return supported
    except Exception:
        # Never cache transient subprocess timeouts/errors permanently
        return False


def _last_pcm16_sample(pcm: bytes) -> int:
    if len(pcm) < 2:
        return 0
    return int.from_bytes(pcm[-2:], byteorder="little", signed=True)


@functools.lru_cache(maxsize=32)
def _fade_in_lut(n_fade: int) -> tuple[float, ...]:
    return tuple(0.5 * (1.0 - math.cos(math.pi * i / n_fade)) for i in range(n_fade))


@functools.lru_cache(maxsize=32)
def _fade_out_lut(n_fade: int) -> tuple[float, ...]:
    return tuple(0.5 * (1.0 + math.cos(math.pi * (i + 1) / n_fade)) for i in range(n_fade))


def apply_fade_in_pcm16(pcm: bytes, *, fade_ms: float = 3.0, sample_rate: int = 24000) -> bytes:
    """Apply a short half-cosine fade-in to eliminate start-of-speech clicks (head-slice LUT)."""
    n_total = len(pcm) // 2
    n_fade = min(n_total, max(0, int(round(sample_rate * (fade_ms / 1000.0)))))
    if n_fade <= 1:
        return pcm
    head_bytes = n_fade * 2
    samples = array.array("h")
    samples.frombytes(pcm[:head_bytes])
    if sys.byteorder != "little":
        samples.byteswap()
    lut = _fade_in_lut(n_fade)
    for i in range(n_fade):
        samples[i] = int(round(samples[i] * lut[i]))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes() + pcm[head_bytes:]


def make_fade_ramp_from_sample(last_sample: int, *, fade_ms: float = 5.0, sample_rate: int = 24000) -> bytes:
    """Generate a smooth cosine fade-out ramp from `last_sample` down to 0 (pop-free barge-in)."""
    if last_sample == 0:
        return b""
    n_fade = max(2, int(round(sample_rate * (fade_ms / 1000.0))))
    out = array.array("h", [0]) * n_fade
    lut = _fade_out_lut(n_fade)
    for i in range(n_fade):
        val = int(round(last_sample * lut[i]))
        out[i] = -32768 if val < -32768 else (32767 if val > 32767 else val)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def pcm16_rms(pcm: bytes) -> float:
    """Compute normalized RMS amplitude in `[0.0, 1.0]` for signed 16-bit LE PCM."""
    n_bytes = len(pcm) - (len(pcm) % 2)
    if n_bytes <= 0:
        return 0.0
    if _audioop is not None and sys.byteorder == "little":
        aligned = pcm if n_bytes == len(pcm) else pcm[:n_bytes]
        return min(1.0, _audioop.rms(aligned, 2) / 32768.0)
    n_samples = n_bytes // 2
    samples = array.array("h")
    samples.frombytes(pcm[:n_bytes])
    if sys.byteorder != "little":
        samples.byteswap()
    acc = 0.0
    for s in samples:
        acc += float(s) * float(s)
    return min(1.0, math.sqrt(acc / n_samples) / 32768.0)


def pcm16_peak_and_clips(pcm: bytes, *, clip_threshold: int = 32000) -> tuple[int, int]:
    """Return `(peak_abs_sample, clipped_sample_count)` for signed 16-bit LE PCM.

    Uses C-speed `audioop.max` fast path so non-clipping frames incur near-zero Python overhead.
    """
    n_bytes = len(pcm) - (len(pcm) % 2)
    if n_bytes <= 0:
        return 0, 0
    thr = max(1, min(32768, int(clip_threshold)))
    aligned = pcm if n_bytes == len(pcm) else pcm[:n_bytes]
    if _audioop is not None and sys.byteorder == "little":
        peak = int(_audioop.max(aligned, 2))
        if peak < thr:
            return peak, 0
    samples = array.array("h")
    samples.frombytes(aligned)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = 0
    clips = 0
    neg_thr = -thr
    for s in samples:
        mag = -s if s < 0 else s
        if mag > peak:
            peak = mag
        if s >= thr or s <= neg_thr:
            clips += 1
    return peak, clips


def _resample_pcm16_mono_python(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    n_in = len(pcm) // 2
    src = array.array("h")
    src.frombytes(pcm[: n_in * 2])
    if sys.byteorder != "little":
        src.byteswap()

    n_out = max(1, int(round(n_in * dst_rate / src_rate)))
    ratio = (n_in - 1) / max(1, n_out - 1) if n_out > 1 else 0.0
    out = array.array("h", [0]) * n_out
    for i in range(n_out):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = src[idx]
        s1 = src[idx + 1] if idx + 1 < n_in else s0
        val = int(round(s0 + (s1 - s0) * frac))
        out[i] = max(-32768, min(32767, val))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def resample_pcm16_mono(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono signed 16-bit LE PCM (preferring system `libsoxr`, then `audioop`, then pure Python)."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
    n_in = len(pcm) // 2
    aligned = pcm if len(pcm) == n_in * 2 else pcm[: n_in * 2]

    lib = _get_soxr_lib()
    if lib is not None:
        n_out_est = max(1, int(math.ceil(n_in * dst_rate / src_rate)) + 16)
        out_buf = ctypes.create_string_buffer(n_out_est * 2)
        in_buf = ctypes.create_string_buffer(aligned, len(aligned))
        idone = ctypes.c_size_t(0)
        odone = ctypes.c_size_t(0)
        io_spec = _SoxrIoSpec(
            itype=_SOXR_INT16_I,
            otype=_SOXR_INT16_I,
            scale=1.0,
            e=None,
            flags=0,
        )
        err = lib.soxr_oneshot(
            float(src_rate),
            float(dst_rate),
            1,
            in_buf,
            n_in,
            ctypes.byref(idone),
            out_buf,
            n_out_est,
            ctypes.byref(odone),
            ctypes.byref(io_spec),
            None,
            None,
        )
        if not err and odone.value > 0:
            return out_buf.raw[: odone.value * 2]

    if _audioop is not None and sys.byteorder == "little":
        try:
            converted, _ = _audioop.ratecv(aligned, 2, 1, int(src_rate), int(dst_rate), None)
            if converted:
                return converted
        except Exception:
            pass

    return _resample_pcm16_mono_python(aligned, src_rate, dst_rate)


def downmix_pcm16_to_mono(pcm: bytes, channels: int) -> bytes:
    """Average multi-channel interleaved signed 16-bit LE PCM to mono."""
    if channels <= 1:
        return pcm
    n_total = len(pcm) // 2
    n_frames = n_total // channels
    if n_frames <= 0:
        return b""
    src = array.array("h")
    src.frombytes(pcm[: n_frames * channels * 2])
    if sys.byteorder != "little":
        src.byteswap()
    out = array.array("h", [0]) * n_frames
    for f in range(n_frames):
        base = f * channels
        acc = 0
        for ch in range(channels):
            acc += src[base + ch]
        out[f] = max(-32768, min(32767, int(round(acc / channels))))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def read_wav_as_pcm16_mono(path: str | Path, *, target_rate: int = 16000) -> bytes:
    """Load a WAV file and convert to mono signed 16-bit LE PCM at `target_rate`."""
    p = Path(path)
    if not p.is_file():
        raise AudioIOError(f"Input WAV file not found: {p}")
    with wave.open(str(p), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise AudioIOError(f"Only 16-bit PCM WAV is supported (got sampwidth={sw})")
    mono = downmix_pcm16_to_mono(raw, ch)
    return resample_pcm16_mono(mono, rate, target_rate)


def write_pcm16_to_wav(path: str | Path, pcm: bytes, *, sample_rate: int = 24000, channels: int = 1) -> Path:
    """Write raw signed 16-bit LE PCM bytes to a WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return p


def generate_sine_pcm16(
    freq_hz: float = 440.0,
    duration_sec: float = 0.5,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
) -> bytes:
    """Generate a clean test sine wave as mono signed 16-bit LE PCM."""
    n = max(1, int(sample_rate * duration_sec))
    amp = max(0.0, min(1.0, amplitude)) * 32767.0
    out = array.array("h", [0]) * n
    w = 2.0 * math.pi * freq_hz / sample_rate
    for i in range(n):
        out[i] = int(round(amp * math.sin(w * i)))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


class AudioIO(abc.ABC):
    """Abstract full-duplex audio interface (16kHz PCM16 capture, 24kHz PCM16 playback)."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()

    @property
    def is_live_stream(self) -> bool:
        """True for live hardware mic backends (`pipewire`/`alsa`), False for finite/mock sources."""
        return False

    async def warm_up_playback(self) -> None:
        """Optional no-op hook to pre-warm persistent playback streams (e.g. Bluetooth HFP SCO)."""
        return None

    async def stop_playback(self) -> None:
        """Stop playback and release any persistent playback subprocess (called on session standby)."""
        return None

    async def stop_capture(self) -> None:
        """Terminate and reap any active hardware capture subprocess (called on session standby)."""
        return None

    async def mark_turn_complete(self) -> None:
        """Signal end of a model speech turn so playback exits mid-turn underrun hold cleanly."""
        return None

    async def rebind_devices(
        self,
        *,
        capture_device: str | None = _UNSET,
        playback_device: str | None = _UNSET,
        force_restart: bool = False,
    ) -> None:
        """Dynamically rebind capture/playback target devices (explicit `None` resets to system default)."""
        return None

    @abc.abstractmethod
    def capture_frames(self) -> AsyncIterator[bytes]:
        """Yield 16kHz mono PCM16 capture frames."""
        ...

    @abc.abstractmethod
    async def play_chunk(self, pcm_24k: bytes) -> None:
        """Enqueue a 24kHz mono PCM16 playback chunk."""
        ...

    @abc.abstractmethod
    async def flush_playback(self) -> int:
        """Immediately drop queued/buffered playback audio on barge-in. Returns dropped bytes."""
        ...

    @abc.abstractmethod
    async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
        """Wait for all queued playback chunks to finish playing cleanly."""
        ...

    @abc.abstractmethod
    async def close(self) -> None:
        """Release all audio streams/subprocesses cleanly with zero residue."""
        ...


class NullAudioIO(AudioIO):
    """Silent in-memory AudioIO for text-only interactive mode, CI, and unit tests."""

    def __init__(self, config: AudioConfig | None = None, *, record_playback: bool = True) -> None:
        super().__init__(config)
        self._record = record_playback
        self._playback_buf = bytearray()
        self.flushed_count: int = 0
        self.total_played_bytes: int = 0
        self.drained_count: int = 0
        self._closed = False

    @property
    def recorded_pcm24k(self) -> bytes:
        return bytes(self._playback_buf)

    async def capture_frames(self) -> AsyncIterator[bytes]:
        if False:
            yield b""
        return

    async def play_chunk(self, pcm_24k: bytes) -> None:
        if not pcm_24k or self._closed:
            return
        self.total_played_bytes += len(pcm_24k)
        if self._record:
            self._playback_buf.extend(pcm_24k)

    async def flush_playback(self) -> int:
        self.flushed_count += 1
        return 0

    async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
        self.drained_count += 1
        return True

    async def close(self) -> None:
        self._closed = True


class WavFileAudioIO(AudioIO):
    """File-backed full-duplex AudioIO for headless end-to-end audio tests before headset pairing."""

    def __init__(
        self,
        *,
        input_wav: str | Path | None = None,
        input_pcm16: bytes | None = None,
        output_wav: str | Path | None = None,
        config: AudioConfig | None = None,
        realtime_pacing: bool = True,
        trailing_silence_sec: float = 1.2,
    ) -> None:
        super().__init__(config or AudioConfig(backend="wav"))
        self.input_wav = Path(input_wav) if input_wav is not None else None
        self.output_wav = Path(output_wav) if output_wav is not None else None
        self._input_pcm16 = input_pcm16
        self.realtime_pacing = realtime_pacing
        self.trailing_silence_sec = max(0.0, trailing_silence_sec)

        self._output_chunks: list[bytes] = []
        self.total_played_bytes: int = 0
        self.dropped_bytes: int = 0
        self.flush_count: int = 0
        self._closed = False

    def _load_input_bytes(self) -> bytes:
        if self._input_pcm16 is not None:
            pcm = self._input_pcm16
        elif self.input_wav is not None:
            pcm = read_wav_as_pcm16_mono(self.input_wav, target_rate=self.config.input_sample_rate)
        else:
            pcm = b""
        if pcm and self.trailing_silence_sec > 0:
            sil_bytes = int(self.config.input_sample_rate * 2 * self.trailing_silence_sec)
            pcm = pcm + (b"\x00" * sil_bytes)
        return pcm

    async def capture_frames(self) -> AsyncIterator[bytes]:
        pcm = self._load_input_bytes()
        frame_bytes = max(320, self.config.input_frame_bytes)
        frame_sec = self.config.frame_ms / 1000.0
        for offset in range(0, len(pcm), frame_bytes):
            if self._closed:
                break
            chunk = pcm[offset : offset + frame_bytes]
            yield chunk
            if self.realtime_pacing:
                await asyncio.sleep(frame_sec)

    async def play_chunk(self, pcm_24k: bytes) -> None:
        if not pcm_24k or self._closed:
            return
        self._output_chunks.append(pcm_24k)
        self.total_played_bytes += len(pcm_24k)

    async def flush_playback(self) -> int:
        self.flush_count += 1
        return 0

    async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
        return True

    @property
    def recorded_pcm24k(self) -> bytes:
        return b"".join(self._output_chunks)

    def save_output_wav(self, path: str | Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self.output_wav
        if target is None:
            return None
        return write_pcm16_to_wav(target, self.recorded_pcm24k, sample_rate=self.config.output_sample_rate)

    async def close(self) -> None:
        self._closed = True
        if self.output_wav is not None and self._output_chunks:
            self.save_output_wav(self.output_wav)


def _build_posix_audio_env() -> dict[str, str]:
    env = dict(os.environ)
    if os.name == "posix" and not env.get("XDG_RUNTIME_DIR"):
        uid = os.getuid()
        candidate = f"/run/user/{uid}"
        if os.path.isdir(candidate):
            env["XDG_RUNTIME_DIR"] = candidate
    return env


async def _terminate_process(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None:
        return
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.5)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except Exception:
            pass


class _SubprocessAudioIO(AudioIO):
    """Shared async subprocess audio engine for PipeWire (`pw-record`/`pw-play`) and ALSA (`arecord`/`aplay`)."""

    _supports_persistent_playback: bool = False

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._capture_proc: asyncio.subprocess.Process | None = None
        self._play_proc: asyncio.subprocess.Process | None = None
        self._play_queue: asyncio.Queue[tuple[str, int, bytes] | None] = asyncio.Queue(
            maxsize=max(16, config.max_playback_queue_chunks)
        )
        self._play_task: asyncio.Task[None] | None = None
        self._play_lock = asyncio.Lock()
        self._flush_event = asyncio.Event()
        self._queue_activity_evt = asyncio.Event()
        self._queued_pcm_bytes = 0
        self._drain_waiters = 0
        self._turn_end_waiters = 0
        self._flush_gen = 0
        self._in_turn_speech = False
        self._stream_audible = False
        self._underrun_since_mono: float | None = None
        self._last_output_sample = 0
        self._active_capture_device: str | None = (
            (config.capture_device.strip() or None) if isinstance(config.capture_device, str) else config.capture_device
        )
        self._active_playback_device: str | None = (
            (config.playback_device.strip() or None)
            if isinstance(config.playback_device, str)
            else config.playback_device
        )
        self._closed = False
        self._generation = 0
        self._capture_gen = 0

    @property
    def is_live_stream(self) -> bool:
        return True

    @property
    def _use_persistent_playback(self) -> bool:
        return bool(self.config.persistent_playback and self._supports_persistent_playback)

    @property
    def active_capture_device(self) -> str | None:
        return self._active_capture_device

    @property
    def active_playback_device(self) -> str | None:
        return self._active_playback_device

    @abc.abstractmethod
    def _capture_argv(self) -> list[str]: ...

    @abc.abstractmethod
    def _playback_argv(self) -> list[str]: ...

    def _capture_binary_name(self) -> str:
        argv = self._capture_argv()
        return argv[0] if argv else ""

    def _playback_binary_name(self) -> str:
        argv = self._playback_argv()
        return argv[0] if argv else ""

    def _drain_queue_nowait(self) -> int:
        dropped = 0
        while True:
            try:
                item = self._play_queue.get_nowait()
                if item is None:
                    self._drain_waiters = max(0, self._drain_waiters - 1)
                elif isinstance(item, tuple):
                    if item[0] == "pcm":
                        dropped += len(item[2])
                        self._queued_pcm_bytes = max(0, self._queued_pcm_bytes - len(item[2]))
                    elif item[0] == "turn_end":
                        self._turn_end_waiters = max(0, self._turn_end_waiters - 1)
                self._play_queue.task_done()
            except asyncio.QueueEmpty:
                break
        self._queued_pcm_bytes = 0
        self._drain_waiters = 0
        self._turn_end_waiters = 0
        return dropped

    async def rebind_devices(
        self,
        *,
        capture_device: str | None = _UNSET,
        playback_device: str | None = _UNSET,
        force_restart: bool = False,
    ) -> None:
        """Update target PipeWire/ALSA devices (explicit `None` resets to default) and restart streams cleanly."""
        norm_cap = (
            (capture_device.strip() or None) if isinstance(capture_device, str) else capture_device
        )
        norm_play = (
            (playback_device.strip() or None) if isinstance(playback_device, str) else playback_device
        )
        cap_changed = force_restart or (norm_cap is not _UNSET and norm_cap != self._active_capture_device)
        play_changed = force_restart or (
            norm_play is not _UNSET and norm_play != self._active_playback_device
        )
        if norm_cap is not _UNSET:
            self._active_capture_device = norm_cap
        if norm_play is not _UNSET:
            self._active_playback_device = norm_play
        if cap_changed:
            await self.stop_capture()
        if play_changed:
            await self.flush_playback(terminate=True)

    async def stop_capture(self) -> None:
        """Terminate and reap any active capture subprocess synchronously."""
        self._capture_gen += 1
        cap = self._capture_proc
        self._capture_proc = None
        await _terminate_process(cap)

    async def warm_up_playback(self) -> None:
        """Pre-spawn persistent playback process and prime silence so Bluetooth HFP eSCO is hot & XRUN-free."""
        if self._closed or not self._use_persistent_playback:
            return
        bytes_per_sample = 2 * max(1, int(self.config.channels))
        bytes_160ms = max(bytes_per_sample * 160, int(self.config.output_sample_rate * bytes_per_sample * 0.16))
        bytes_160ms -= bytes_160ms % bytes_per_sample
        async with self._play_lock:
            await self._ensure_player()
            if self._play_queue.empty():
                await self._play_queue.put(("pcm", self._flush_gen, b"\x00" * bytes_160ms))
                self._queued_pcm_bytes += bytes_160ms
                self._queue_activity_evt.set()

    async def capture_frames(self) -> AsyncIterator[bytes]:
        if self._closed:
            return
        cap_gen = self._capture_gen
        cap_bin = self._capture_binary_name()
        if not cap_bin or not shutil.which(cap_bin):
            raise AudioIOError(f"Audio capture binary not found: {cap_bin}")
        argv = self._capture_argv()
        if not argv or not shutil.which(argv[0]):
            raise AudioIOError(f"Audio capture binary not found: {argv[0] if argv else ''}")
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_build_posix_audio_env(),
        )
        if self._closed or cap_gen != self._capture_gen:
            await _terminate_process(proc)
            return
        self._capture_proc = proc
        bytes_per_sample = 2 * max(1, int(self.config.channels))
        frame_bytes = max(bytes_per_sample * 160, self.config.input_frame_bytes)
        frame_bytes -= frame_bytes % bytes_per_sample
        buf = bytearray()
        try:
            assert proc.stdout is not None
            while not self._closed and cap_gen == self._capture_gen:
                need = frame_bytes - len(buf)
                chunk = await proc.stdout.read(need)
                if not chunk:
                    break
                buf.extend(chunk)
                while len(buf) >= frame_bytes:
                    yield bytes(buf[:frame_bytes])
                    del buf[:frame_bytes]
            if not self._closed and cap_gen == self._capture_gen and len(buf) >= bytes_per_sample:
                rem_aligned = len(buf) - (len(buf) % bytes_per_sample)
                if rem_aligned > 0:
                    yield bytes(buf[:rem_aligned])
        finally:
            if self._capture_proc is proc:
                self._capture_proc = None
            await _terminate_process(proc)

    async def _ensure_player(self) -> None:
        if self._play_task is None or self._play_task.done():
            self._flush_event.clear()
            self._play_task = asyncio.create_task(self._playback_loop(self._generation), name="tspi-audio-play")

    async def _spawn_play_proc(self) -> asyncio.subprocess.Process:
        play_bin = self._playback_binary_name()
        if not play_bin or not shutil.which(play_bin):
            raise AudioIOError(f"Audio playback binary not found: {play_bin}")
        argv = self._playback_argv()
        if not argv or not shutil.which(argv[0]):
            raise AudioIOError(f"Audio playback binary not found: {argv[0] if argv else ''}")
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_build_posix_audio_env(),
        )
        self._play_proc = proc
        return proc

    async def _write_pcm(self, proc: asyncio.subprocess.Process, data: bytes) -> None:
        if not data or proc.stdin is None:
            return
        proc.stdin.write(data)
        await proc.stdin.drain()

    async def _playback_loop(self, gen: int) -> None:
        proc: asyncio.subprocess.Process | None = None
        rate = max(8000, int(self.config.output_sample_rate))
        channels = max(1, int(self.config.channels))
        bytes_per_sample = 2 * channels
        bytes_per_sec = float(rate * bytes_per_sample)
        slice_ms = max(20, min(60, int(self.config.frame_ms)))
        slice_bytes = max(bytes_per_sample * 160, int(round(bytes_per_sec * (slice_ms / 1000.0))))
        slice_bytes -= slice_bytes % bytes_per_sample
        silence_slice = b"\x00" * slice_bytes
        lead_sec = max(0.03, min(0.16, float(self.config.latency_ms) / 1000.0))
        slice_sec = slice_bytes / bytes_per_sec
        keepalive_sec = max(0.02, min(float(self.config.keepalive_interval_sec), slice_sec))
        keepalive_bytes = max(bytes_per_sample * 160, int(round(bytes_per_sec * keepalive_sec)))
        keepalive_bytes -= keepalive_bytes % bytes_per_sample
        keepalive_silence = b"\x00" * keepalive_bytes
        # Shorter 20ms pad during onset pre-buffer & mid-turn underrun minimizes recovery latency
        short_bytes = max(bytes_per_sample * 160, int(round(bytes_per_sec * 0.02)))
        short_bytes -= short_bytes % bytes_per_sample
        short_silence = b"\x00" * short_bytes
        jitter_sec = max(0.0, min(0.80, float(self.config.jitter_buffer_ms) / 1000.0))
        jitter_target_bytes = int(round(bytes_per_sec * jitter_sec))
        jitter_target_bytes -= jitter_target_bytes % bytes_per_sample
        jitter_max_wait_sec = min(0.90, jitter_sec + 0.05) if jitter_sec > 0.0 else 0.0
        speech_end_hold_sec = max(0.0, min(1.5, float(self.config.speech_end_hold_ms) / 1000.0))
        next_write_mono = time.monotonic()
        applied_flush_gen = self._flush_gen

        async def _reset_dead_proc(dead_proc: asyncio.subprocess.Process | None) -> None:
            if dead_proc is not None:
                await _terminate_process(dead_proc)
                if self._play_proc is dead_proc:
                    self._play_proc = None

        async def _emit_soft_cut() -> None:
            nonlocal proc, next_write_mono
            if proc is not None and proc.returncode is None and proc.stdin is not None:
                try:
                    now_c = time.monotonic()
                    # Only emit fade-out ramp if stream is still continuous (not already underrun!)
                    ramp = (
                        make_fade_ramp_from_sample(self._last_output_sample, fade_ms=5.0, sample_rate=rate)
                        if (self._stream_audible and self._last_output_sample != 0 and now_c <= next_write_mono + lead_sec)
                        else b""
                    )
                    payload = ramp + silence_slice
                    await self._write_pcm(proc, payload)
                    next_write_mono = max(now_c, next_write_mono) + len(payload) / bytes_per_sec
                except (BrokenPipeError, ConnectionResetError, OSError):
                    await _reset_dead_proc(proc)
                    proc = None
                    next_write_mono = time.monotonic()
            else:
                next_write_mono = time.monotonic()
            self._last_output_sample = 0
            self._stream_audible = False
            self._in_turn_speech = False
            self._underrun_since_mono = None

        try:
            while not self._closed and gen == self._generation:
                if applied_flush_gen < self._flush_gen:
                    applied_flush_gen = self._flush_gen
                    self._flush_event.clear()
                    await _emit_soft_cut()

                try:
                    if self._use_persistent_playback and proc is not None and proc.returncode is None:
                        # Pace keepalive strictly to wall-clock buffer drain (exact 1.0x realtime,
                        # never over-stuffing PipeWire's pipe regardless of keepalive_interval_sec/frame_ms!)
                        now_q = time.monotonic()
                        idle_wait = max(0.005, (next_write_mono - now_q) - lead_sec * 0.4)
                        item = await asyncio.wait_for(self._play_queue.get(), timeout=idle_wait)
                    else:
                        item = await self._play_queue.get()
                except asyncio.TimeoutError:
                    # Continuous zero-XRUN silence keepalive prevents Bluetooth HFP SCO XRUNs & first-word clipping!
                    # Decouple transient mid-sentence WAN underrun from turn-level speech end so a 50-150ms
                    # jitter spike NEVER re-enters the start-of-speech jitter pre-buffer mid-sentence!
                    if proc is not None and proc.returncode is None and proc.stdin is not None:
                        try:
                            now_k = time.monotonic()
                            tail = b""
                            if self._stream_audible and self._last_output_sample != 0:
                                if now_k <= next_write_mono + lead_sec:
                                    tail = make_fade_ramp_from_sample(
                                        self._last_output_sample, fade_ms=3.0, sample_rate=rate
                                    )
                            self._last_output_sample = 0
                            self._stream_audible = False
                            if self._in_turn_speech:
                                if self._underrun_since_mono is None:
                                    self._underrun_since_mono = now_k
                                pad = short_silence
                                if (now_k - self._underrun_since_mono) >= speech_end_hold_sec:
                                    self._in_turn_speech = False
                                    self._underrun_since_mono = None
                            else:
                                pad = keepalive_silence
                            payload = tail + pad
                            await self._write_pcm(proc, payload)
                            next_write_mono = max(next_write_mono, now_k) + len(payload) / bytes_per_sec
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            await _reset_dead_proc(proc)
                            proc = None
                            self._last_output_sample = 0
                            self._stream_audible = False
                            self._in_turn_speech = False
                            self._underrun_since_mono = None
                    continue

                if item is None:
                    self._drain_waiters = max(0, self._drain_waiters - 1)
                elif isinstance(item, tuple):
                    if item[0] == "pcm":
                        self._queued_pcm_bytes = max(0, self._queued_pcm_bytes - len(item[2]))
                    elif item[0] == "turn_end":
                        self._turn_end_waiters = max(0, self._turn_end_waiters - 1)

                try:
                    if item is None:
                        # End-of-drain sentinel (used for graceful farewell playback drain)
                        if proc is not None and proc.returncode is None and proc.stdin is not None:
                            if self._use_persistent_playback:
                                now_d = time.monotonic()
                                if (
                                    self._stream_audible
                                    and self._last_output_sample != 0
                                    and now_d <= next_write_mono + lead_sec
                                ):
                                    ramp = make_fade_ramp_from_sample(
                                        self._last_output_sample, fade_ms=5.0, sample_rate=rate
                                    )
                                    await self._write_pcm(proc, ramp)
                                    next_write_mono = max(next_write_mono, now_d) + len(ramp) / bytes_per_sec
                                self._last_output_sample = 0
                                self._stream_audible = False
                                self._in_turn_speech = False
                                self._underrun_since_mono = None
                                rem = max(0.0, next_write_mono - time.monotonic()) + lead_sec + 0.08
                                try:
                                    await asyncio.wait_for(self._flush_event.wait(), timeout=rem)
                                except asyncio.TimeoutError:
                                    pass
                            else:
                                try:
                                    proc.stdin.close()
                                    await proc.stdin.wait_closed()
                                except Exception:
                                    pass
                                try:
                                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                                except asyncio.TimeoutError:
                                    await _terminate_process(proc)
                                if self._play_proc is proc:
                                    self._play_proc = None
                                proc = None
                        continue

                    kind, item_gen, chunk = item
                    if kind == "flush":
                        if applied_flush_gen < self._flush_gen:
                            applied_flush_gen = self._flush_gen
                            self._flush_event.clear()
                            await _emit_soft_cut()
                        continue

                    if item_gen < self._flush_gen:
                        # Discard stale pre-barge-in audio/turn_end markers without touching fresh turns
                        continue

                    if kind == "turn_end":
                        if proc is not None and proc.returncode is None and proc.stdin is not None:
                            now_t = time.monotonic()
                            if (
                                self._stream_audible
                                and self._last_output_sample != 0
                                and now_t <= next_write_mono + lead_sec
                            ):
                                ramp = make_fade_ramp_from_sample(
                                    self._last_output_sample, fade_ms=3.0, sample_rate=rate
                                )
                                await self._write_pcm(proc, ramp)
                                next_write_mono = max(next_write_mono, now_t) + len(ramp) / bytes_per_sec
                        self._last_output_sample = 0
                        self._stream_audible = False
                        self._in_turn_speech = False
                        self._underrun_since_mono = None
                        continue

                    if applied_flush_gen < self._flush_gen:
                        applied_flush_gen = self._flush_gen
                        self._flush_event.clear()
                        await _emit_soft_cut()

                    # Enforce strict s16 sample-frame alignment so odd-byte chunks never corrupt framing
                    aligned_len = len(chunk) - (len(chunk) % bytes_per_sample)
                    if aligned_len <= 0:
                        continue
                    if aligned_len != len(chunk):
                        chunk = chunk[:aligned_len]

                    if proc is None or proc.returncode is not None:
                        proc = await self._spawn_play_proc()
                        self._in_turn_speech = False
                        self._stream_audible = False
                        self._underrun_since_mono = None
                        self._last_output_sample = 0
                        next_write_mono = time.monotonic()

                    if self._use_persistent_playback:
                        is_pure_silence = not any(chunk)
                        if not is_pure_silence:
                            self._underrun_since_mono = None
                        # Speech-onset jitter pre-buffer: build real lookahead headroom ONLY at the start
                        # of a new speech turn (NOT after a transient mid-sentence underrun!), while waking
                        # immediately on fast server bursts, turn_complete, drain_playback(), or barge-in!
                        if (
                            not is_pure_silence
                            and not self._in_turn_speech
                            and jitter_target_bytes > 0
                            and jitter_max_wait_sec > 0.0
                        ):
                            if len(chunk) < jitter_target_bytes:
                                target_bytes = jitter_target_bytes
                                wait_budget = jitter_max_wait_sec
                            else:
                                target_bytes = len(chunk) + jitter_target_bytes
                                wait_budget = jitter_sec
                            jitter_deadline = time.monotonic() + wait_budget
                            while (
                                (len(chunk) + self._queued_pcm_bytes) < target_bytes
                                and self._drain_waiters == 0
                                and self._turn_end_waiters == 0
                                and not self._closed
                                and gen == self._generation
                            ):
                                if item_gen < self._flush_gen:
                                    break
                                now_j = time.monotonic()
                                rem_jitter = jitter_deadline - now_j
                                if rem_jitter <= 0.002:
                                    break
                                rem_pipe = (next_write_mono - now_j) - lead_sec * 0.4
                                if rem_pipe <= 0.004 and proc.returncode is None and proc.stdin is not None:
                                    await self._write_pcm(proc, short_silence)
                                    next_write_mono = max(next_write_mono, now_j) + len(short_silence) / bytes_per_sec
                                    continue
                                self._queue_activity_evt.clear()
                                if (
                                    (len(chunk) + self._queued_pcm_bytes) >= target_bytes
                                    or self._drain_waiters > 0
                                    or self._turn_end_waiters > 0
                                    or item_gen < self._flush_gen
                                    or self._closed
                                    or gen != self._generation
                                ):
                                    break
                                wait_step = min(rem_jitter, max(0.005, rem_pipe))
                                try:
                                    await asyncio.wait_for(self._queue_activity_evt.wait(), timeout=wait_step)
                                except asyncio.TimeoutError:
                                    pass
                            if item_gen < self._flush_gen or self._closed or gen != self._generation:
                                continue

                        # Real-time paced slices keep PipeWire ring buffer smoothly filled (~latency_ms)
                        # while still allowing pop-free instant barge-in flush without killing `pw-play`!
                        offset = 0
                        chunk_len = len(chunk)
                        while offset < chunk_len and not self._closed and gen == self._generation:
                            if item_gen < self._flush_gen:
                                break
                            part = chunk[offset : offset + slice_bytes]
                            offset += len(part)
                            if not is_pure_silence:
                                self._in_turn_speech = True
                                if not self._stream_audible:
                                    part = apply_fade_in_pcm16(part, fade_ms=3.0, sample_rate=rate)
                                    self._stream_audible = True
                            now_m = time.monotonic()
                            # Always clamp before advancing so pauses never trigger unpaced bursts (6a)
                            if next_write_mono < now_m:
                                next_write_mono = now_m
                            await self._write_pcm(proc, part)
                            self._last_output_sample = _last_pcm16_sample(part)
                            next_write_mono += len(part) / bytes_per_sec
                            wait_sec = (next_write_mono - time.monotonic()) - lead_sec
                            if wait_sec > 0.002:
                                try:
                                    await asyncio.wait_for(self._flush_event.wait(), timeout=wait_sec)
                                except asyncio.TimeoutError:
                                    pass
                    else:
                        await self._write_pcm(proc, chunk)
                except (BrokenPipeError, ConnectionResetError, OSError, AudioIOError):
                    await _reset_dead_proc(proc)
                    proc = None
                    self._in_turn_speech = False
                    self._stream_audible = False
                    self._underrun_since_mono = None
                    self._last_output_sample = 0
                finally:
                    self._play_queue.task_done()
        except asyncio.CancelledError:
            raise
        finally:
            self._in_turn_speech = False
            self._stream_audible = False
            self._underrun_since_mono = None
            self._last_output_sample = 0
            # Drain any remaining queued items on loop exit so `drain_playback()` never hangs (6c)
            self._drain_queue_nowait()
            await _reset_dead_proc(proc)

    async def mark_turn_complete(self) -> None:
        """Enqueue an in-order end-of-turn marker so mid-turn jitter hold closes right after turn audio."""
        if self._closed or not self._use_persistent_playback:
            return
        async with self._play_lock:
            if self._play_task is None or self._play_task.done():
                return
            try:
                self._play_queue.put_nowait(("turn_end", self._flush_gen, b""))
                self._turn_end_waiters += 1
                self._queue_activity_evt.set()
            except asyncio.QueueFull:
                pass

    async def play_chunk(self, pcm_24k: bytes) -> None:
        if not pcm_24k or self._closed:
            return
        async with self._play_lock:
            await self._ensure_player()
            if self._play_queue.full():
                try:
                    old = self._play_queue.get_nowait()
                    if old is None:
                        self._drain_waiters = max(0, self._drain_waiters - 1)
                    elif isinstance(old, tuple):
                        if old[0] == "pcm":
                            self._queued_pcm_bytes = max(0, self._queued_pcm_bytes - len(old[2]))
                        elif old[0] == "turn_end":
                            self._turn_end_waiters = max(0, self._turn_end_waiters - 1)
                    self._play_queue.task_done()
                except asyncio.QueueEmpty:
                    pass
            await self._play_queue.put(("pcm", self._flush_gen, pcm_24k))
            self._queued_pcm_bytes += len(pcm_24k)
            self._queue_activity_evt.set()

    async def flush_playback(self, *, terminate: bool = False) -> int:
        """Immediately stop ongoing playback and discard all queued PCM chunks.

        When `persistent_playback` is active and `terminate=False`, performs an in-place
        generation-tagged pop-free cosine fade-out + queue drop without killing `pw-play`.
        When `terminate=True`, holds `_play_lock` through task cancellation & process reaping
        so concurrent `play_chunk()` calls can never spawn overlapping `pw-play` processes.
        """
        async with self._play_lock:
            dropped = self._drain_queue_nowait()
            self._flush_gen += 1
            self._queue_activity_evt.set()
            if (
                not terminate
                and self._use_persistent_playback
                and self._play_task is not None
                and not self._play_task.done()
                and self._play_proc is not None
                and self._play_proc.returncode is None
            ):
                self._flush_event.set()
                try:
                    self._play_queue.put_nowait(("flush", self._flush_gen, b""))
                except asyncio.QueueFull:
                    pass
                return dropped

            self._generation += 1
            self._flush_event.set()
            proc = self._play_proc
            self._play_proc = None
            task = self._play_task
            self._play_task = None

            try:
                if task is not None and not task.done():
                    task.cancel()
                    # Use gather(return_exceptions=True) so inner task cancellation is absorbed
                    # while outer caller cancellation still propagates (no teardown deadlock!).
                    await asyncio.gather(task, return_exceptions=True)
            finally:
                await _terminate_process(proc)
            return dropped

    async def stop_playback(self) -> None:
        """Terminate any persistent playback subprocess (zero idle processes in SLEEP_KWS)."""
        await self.flush_playback(terminate=True)

    async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.05, timeout_sec)
        try:
            async with self._play_lock:
                if self._play_task is None or self._play_task.done():
                    return True
                rem1 = max(0.01, deadline - time.monotonic())
                await asyncio.wait_for(self._play_queue.put(None), timeout=rem1)
                self._drain_waiters += 1
                self._queue_activity_evt.set()
            rem2 = max(0.01, deadline - time.monotonic())
            await asyncio.wait_for(self._play_queue.join(), timeout=rem2)
            return True
        except asyncio.TimeoutError:
            return False

    async def close(self) -> None:
        self._closed = True
        self._capture_gen += 1
        await self.flush_playback(terminate=True)
        cap = self._capture_proc
        self._capture_proc = None
        await _terminate_process(cap)


class PipeWireAudioIO(_SubprocessAudioIO):
    """PipeWire native audio backend supporting Bluetooth HFP mSBC (16kHz) and onboard ES8388."""

    _supports_persistent_playback: bool = True

    def __init__(self, config: AudioConfig | None = None) -> None:
        super().__init__(config or AudioConfig(backend="pipewire"))

    def _capture_binary_name(self) -> str:
        return "pw-record"

    def _playback_binary_name(self) -> str:
        return "pw-play"

    @staticmethod
    def _should_lock_target_reconnect(target: str) -> bool:
        """Pin persistent virtual/ALSA targets (`tspi_aec_*`, `alsa_*`) with `node.dont-reconnect=true`,
        while letting ephemeral `bluez_*` targets fall back cleanly instead of wedging if BT vanishes."""
        return bool(target) and not target.startswith("bluez_")

    def _capture_argv(self) -> list[str]:
        supports_raw = detect_pw_cat_supports_raw("pw-record")
        target = (self._active_capture_device or "").strip()
        argv = ["pw-record"]
        # CRITICAL (WirePlumber 0.4.13 on Debian 12): passing `--media-role Communication` alongside
        # an explicit `--target` (e.g. `tspi_aec_source` or `bluez_input.*`) causes WirePlumber's
        # Communication policy to ignore `--target` and hijack capture onto onboard ALSA/bluez directly
        # (bypassing WebRTC AEC). Omit `--media-role` on explicit targets and lock persistent targets
        # (`tspi_aec_*`, `alsa_*`) with `node.dont-reconnect=true`.
        if not target:
            argv.extend(["--media-role", "Communication"])
        argv.extend(
            [
                "--rate",
                str(self.config.input_sample_rate),
                "--channels",
                str(self.config.channels),
                "--format",
                "s16",
            ]
        )
        if self.config.latency_ms > 0:
            argv.extend(["--latency", f"{self.config.latency_ms}ms"])
        rq = max(0, min(15, int(self.config.resample_quality)))
        argv.extend(["--quality", str(rq)])
        if supports_raw:
            argv.append("--raw")
        if target:
            argv.extend(["--target", target])
            if self._should_lock_target_reconnect(target):
                argv.extend(["--properties", "node.dont-reconnect=true"])
        argv.append("-")
        # PipeWire 0.3.x without --raw buffers stdout/stdin via libsndfile FILE* (4096 B = 128 ms @ 16 kHz);
        # wrapping with `stdbuf -i0 -o0` eliminates the 128 ms stdio burst immediately!
        if not supports_raw and shutil.which("stdbuf"):
            argv = ["stdbuf", "-i0", "-o0", *argv]
        return argv

    def _playback_argv(self) -> list[str]:
        supports_raw = detect_pw_cat_supports_raw("pw-play")
        target = (self._active_playback_device or "").strip()
        argv = ["pw-play"]
        if not target:
            argv.extend(["--media-role", "Communication"])
        argv.extend(
            [
                "--rate",
                str(self.config.output_sample_rate),
                "--channels",
                str(self.config.channels),
                "--format",
                "s16",
            ]
        )
        if self.config.latency_ms > 0:
            argv.extend(["--latency", f"{self.config.latency_ms}ms"])
        rq = max(0, min(15, int(self.config.resample_quality)))
        argv.extend(["--quality", str(rq)])
        if supports_raw:
            argv.append("--raw")
        if target:
            argv.extend(["--target", target])
            if self._should_lock_target_reconnect(target):
                argv.extend(["--properties", "node.dont-reconnect=true"])
        argv.append("-")
        if not supports_raw and shutil.which("stdbuf"):
            argv = ["stdbuf", "-i0", "-o0", *argv]
        return argv


class AlsaAudioIO(_SubprocessAudioIO):
    """Direct ALSA fallback backend (`arecord` / `aplay`) for ES8388 (`card 0`) or plug devices."""

    _supports_persistent_playback: bool = False

    def __init__(self, config: AudioConfig | None = None) -> None:
        super().__init__(config or AudioConfig(backend="alsa"))

    def _capture_argv(self) -> list[str]:
        argv = [
            "arecord",
            "-q",
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(self.config.channels),
            "-r",
            str(self.config.input_sample_rate),
        ]
        if self._active_capture_device:
            argv.extend(["-D", self._active_capture_device])
        return argv

    def _playback_argv(self) -> list[str]:
        argv = [
            "aplay",
            "-q",
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(self.config.channels),
            "-r",
            str(self.config.output_sample_rate),
        ]
        if self._active_playback_device:
            argv.extend(["-D", self._active_playback_device])
        return argv


def create_audio_io(config: AudioConfig) -> AudioIO:
    """Factory creating the configured `AudioIO` implementation."""
    backend = (config.backend or "pipewire").strip().lower()
    if backend == "pipewire":
        return PipeWireAudioIO(config)
    if backend == "alsa":
        return AlsaAudioIO(config)
    if backend == "null":
        return NullAudioIO(config)
    if backend == "wav":
        return WavFileAudioIO(config=config)
    raise AudioIOError(f"Unknown audio backend: {backend!r}")
