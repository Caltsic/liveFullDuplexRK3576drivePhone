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
import math
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import AsyncIterator

from .config import AudioConfig
from .exceptions import AudioIOError


def pcm16_rms(pcm: bytes) -> float:
    """Compute normalized RMS amplitude in `[0.0, 1.0]` for signed 16-bit LE PCM."""
    n_samples = len(pcm) // 2
    if n_samples <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm[: n_samples * 2])
    if sys.byteorder != "little":
        samples.byteswap()
    acc = 0.0
    for s in samples:
        acc += float(s) * float(s)
    return min(1.0, math.sqrt(acc / n_samples) / 32768.0)


def resample_pcm16_mono(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Lightweight pure-Python linear resampler for mono signed 16-bit LE PCM."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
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

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._capture_proc: asyncio.subprocess.Process | None = None
        self._play_proc: asyncio.subprocess.Process | None = None
        self._play_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=max(16, config.max_playback_queue_chunks)
        )
        self._play_task: asyncio.Task[None] | None = None
        self._play_lock = asyncio.Lock()
        self._closed = False
        self._generation = 0

    @abc.abstractmethod
    def _capture_argv(self) -> list[str]: ...

    @abc.abstractmethod
    def _playback_argv(self) -> list[str]: ...

    async def capture_frames(self) -> AsyncIterator[bytes]:
        if self._closed:
            return
        argv = self._capture_argv()
        if not shutil.which(argv[0]):
            raise AudioIOError(f"Audio capture binary not found: {argv[0]}")
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_build_posix_audio_env(),
        )
        self._capture_proc = proc
        frame_bytes = max(320, self.config.input_frame_bytes)
        try:
            assert proc.stdout is not None
            while not self._closed:
                chunk = await proc.stdout.read(frame_bytes)
                if not chunk:
                    break
                yield chunk
        finally:
            if self._capture_proc is proc:
                self._capture_proc = None
            await _terminate_process(proc)

    async def _ensure_player(self) -> None:
        if self._play_task is None or self._play_task.done():
            self._play_task = asyncio.create_task(self._playback_loop(self._generation), name="tspi-audio-play")

    async def _spawn_play_proc(self) -> asyncio.subprocess.Process:
        argv = self._playback_argv()
        if not shutil.which(argv[0]):
            raise AudioIOError(f"Audio playback binary not found: {argv[0]}")
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_build_posix_audio_env(),
        )
        self._play_proc = proc
        return proc

    async def _playback_loop(self, gen: int) -> None:
        proc: asyncio.subprocess.Process | None = None
        try:
            while not self._closed and gen == self._generation:
                chunk = await self._play_queue.get()
                try:
                    if chunk is None:
                        # End-of-drain sentinel: close stdin and let process finish its internal audio buffer
                        if proc is not None and proc.stdin is not None:
                            try:
                                proc.stdin.close()
                                await proc.stdin.wait_closed()
                            except Exception:
                                pass
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=5.0)
                            except asyncio.TimeoutError:
                                await _terminate_process(proc)
                            proc = None
                            self._play_proc = None
                        continue

                    if proc is None or proc.returncode is not None:
                        proc = await self._spawn_play_proc()
                    assert proc.stdin is not None
                    proc.stdin.write(chunk)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    await _terminate_process(proc)
                    proc = None
                    self._play_proc = None
                finally:
                    self._play_queue.task_done()
        except asyncio.CancelledError:
            raise
        finally:
            if proc is not None:
                await _terminate_process(proc)
            if self._play_proc is proc:
                self._play_proc = None

    async def play_chunk(self, pcm_24k: bytes) -> None:
        if not pcm_24k or self._closed:
            return
        async with self._play_lock:
            await self._ensure_player()
            if self._play_queue.full():
                try:
                    self._play_queue.get_nowait()
                    self._play_queue.task_done()
                except asyncio.QueueEmpty:
                    pass
            await self._play_queue.put(pcm_24k)

    async def flush_playback(self) -> int:
        """Immediately stop ongoing playback and discard all queued PCM chunks."""
        dropped = 0
        async with self._play_lock:
            self._generation += 1
            while True:
                try:
                    item = self._play_queue.get_nowait()
                    if isinstance(item, bytes):
                        dropped += len(item)
                    self._play_queue.task_done()
                except asyncio.QueueEmpty:
                    break
            proc = self._play_proc
            self._play_proc = None
            task = self._play_task
            self._play_task = None

        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        await _terminate_process(proc)
        return dropped

    async def drain_playback(self, timeout_sec: float = 10.0) -> bool:
        if self._play_task is None or self._play_task.done():
            return True
        try:
            await self._play_queue.put(None)
            await asyncio.wait_for(self._play_queue.join(), timeout=timeout_sec)
            return True
        except asyncio.TimeoutError:
            return False

    async def close(self) -> None:
        self._closed = True
        await self.flush_playback()
        cap = self._capture_proc
        self._capture_proc = None
        await _terminate_process(cap)


class PipeWireAudioIO(_SubprocessAudioIO):
    """PipeWire native audio backend supporting Bluetooth HFP mSBC (16kHz) and onboard ES8388."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        super().__init__(config or AudioConfig(backend="pipewire"))

    def _capture_argv(self) -> list[str]:
        argv = [
            "pw-record",
            "--rate",
            str(self.config.input_sample_rate),
            "--channels",
            str(self.config.channels),
            "--format",
            "s16",
            "--raw",
        ]
        if self.config.capture_device:
            argv.extend(["--target", self.config.capture_device])
        argv.append("-")
        return argv

    def _playback_argv(self) -> list[str]:
        argv = [
            "pw-play",
            "--rate",
            str(self.config.output_sample_rate),
            "--channels",
            str(self.config.channels),
            "--format",
            "s16",
            "--raw",
        ]
        if self.config.playback_device:
            argv.extend(["--target", self.config.playback_device])
        argv.append("-")
        return argv


class AlsaAudioIO(_SubprocessAudioIO):
    """Direct ALSA fallback backend (`arecord` / `aplay`) for ES8388 (`card 0`) or plug devices."""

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
        if self.config.capture_device:
            argv.extend(["-D", self.config.capture_device])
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
        if self.config.playback_device:
            argv.extend(["-D", self.config.playback_device])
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
