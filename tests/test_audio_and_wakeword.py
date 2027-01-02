"""Unit tests for AudioIO (PCM/WAV utilities, WavFileAudioIO, NullAudioIO) and WakeWord seams."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from tspi_live.audio_io import (
    PipeWireAudioIO,
    WavFileAudioIO,
    apply_fade_in_pcm16,
    downmix_pcm16_to_mono,
    generate_sine_pcm16,
    make_fade_ramp_from_sample,
    pcm16_rms,
    read_wav_as_pcm16_mono,
    resample_pcm16_mono,
    write_pcm16_to_wav,
)
from tspi_live.config import AudioConfig
from tspi_live.wakeword import EnergyVadDetector, ManualWakeWordDetector, RknnWakeWordDetector, probe_rk3576_npu


def test_pcm_rms_resample_downmix_and_wav_roundtrip(tmp_path: Path) -> None:
    silence = b"\x00\x00" * 160
    assert pcm16_rms(silence) == 0.0

    tone = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.1, sample_rate=48000, amplitude=0.5)
    assert 0.30 < pcm16_rms(tone) < 0.40

    # Duplicate mono -> stereo, save as 48kHz stereo WAV, reload as 16kHz mono PCM16
    stereo = bytearray()
    for i in range(0, len(tone), 2):
        sample = tone[i : i + 2]
        stereo.extend(sample)
        stereo.extend(sample)
    wav_in = tmp_path / "stereo_48k.wav"
    write_pcm16_to_wav(wav_in, bytes(stereo), sample_rate=48000, channels=2)

    mono_16k = read_wav_as_pcm16_mono(wav_in, target_rate=16000)
    # 0.1s @ 16kHz * 2 bytes = 3200 bytes
    assert abs(len(mono_16k) - 3200) <= 4
    assert 0.25 < pcm16_rms(mono_16k) < 0.45

    assert len(downmix_pcm16_to_mono(bytes(stereo), 2)) == len(tone)
    assert len(resample_pcm16_mono(tone, 48000, 16000)) == len(mono_16k)


def test_wav_file_audio_io_capture_and_playback_export(tmp_path: Path) -> None:
    async def _run() -> None:
        in_wav = tmp_path / "in.wav"
        out_wav = tmp_path / "out.wav"
        write_pcm16_to_wav(in_wav, generate_sine_pcm16(duration_sec=0.12, sample_rate=16000), sample_rate=16000)

        audio = WavFileAudioIO(
            input_wav=in_wav,
            output_wav=out_wav,
            realtime_pacing=False,
            trailing_silence_sec=0.08,
        )
        frames = [f async for f in audio.capture_frames()]
        total_in = sum(len(f) for f in frames)
        # 0.12s + 0.08s = 0.20s @ 16kHz * 2B = 6400 bytes
        assert total_in == 6400

        reply_pcm = generate_sine_pcm16(freq_hz=880.0, duration_sec=0.1, sample_rate=24000)
        await audio.play_chunk(reply_pcm)
        assert await audio.drain_playback() is True
        await audio.close()

        assert out_wav.is_file()
        assert out_wav.stat().st_size == 44 + len(reply_pcm)

    asyncio.run(_run())


def test_wakeword_detectors_and_rknn_seam() -> None:
    manual = ManualWakeWordDetector("hey_taishan")
    assert manual.process_frame(b"\x00\x00" * 160) is None
    manual.trigger()
    hit = manual.process_frame(b"\x00\x00" * 160)
    assert hit is not None and hit.keyword == "hey_taishan" and hit.confidence == 1.0
    assert manual.process_frame(b"\x00\x00" * 160) is None

    vad = EnergyVadDetector(rms_threshold=0.05, consecutive_frames=2, cooldown_sec=0.0)
    silent = b"\x00\x00" * 320
    loud = generate_sine_pcm16(duration_sec=0.02, sample_rate=16000, amplitude=0.4)
    assert vad.process_frame(silent) is None
    assert vad.process_frame(loud) is None
    vad_hit = vad.process_frame(loud)
    assert vad_hit is not None and vad_hit.detector == "energy_vad"

    npu = probe_rk3576_npu()
    assert "ready" in npu and "render_node" in npu
    rknn = RknnWakeWordDetector(model_path=None)
    assert rknn.process_frame(loud) is None
    with pytest.raises((RuntimeError, FileNotFoundError)):
        rknn.load()


def test_fade_helpers_pipewire_argv_and_persistent_pop_free_barge_in(monkeypatch: pytest.MonkeyPatch) -> None:
    import tspi_live.audio_io as aio_mod

    # 1) Cosine fade-in and fade-out ramp continuity (pop-free transitions)
    tone = generate_sine_pcm16(freq_hz=500.0, duration_sec=0.05, sample_rate=24000, amplitude=0.5)
    faded_in = apply_fade_in_pcm16(tone, fade_ms=3.0, sample_rate=24000)
    assert len(faded_in) == len(tone)
    assert int.from_bytes(faded_in[:2], "little", signed=True) == 0

    ramp = make_fade_ramp_from_sample(12000, fade_ms=5.0, sample_rate=24000)
    assert len(ramp) == 240  # 120 samples * 2B
    assert abs(int.from_bytes(ramp[-2:], "little", signed=True)) == 0
    assert abs(int.from_bytes(ramp[:2], "little", signed=True)) < 12000
    assert make_fade_ramp_from_sample(0) == b""

    # 2) PipeWire argv omits --raw & prepends stdbuf on Debian 12 PipeWire 0.3.65, uses --raw on PipeWire 1.x;
    #    explicit --target omits --media-role Communication (WirePlumber 0.4.13 hijack fix) and adds
    #    --properties node.dont-reconnect=true, while untargeted default streams keep --media-role Communication.
    monkeypatch.setattr(aio_mod, "detect_pw_cat_supports_raw", lambda binary="pw-play": False)
    monkeypatch.setattr(aio_mod.shutil, "which", lambda b: f"/usr/bin/{b}")
    pw_old = PipeWireAudioIO(AudioConfig(backend="pipewire", latency_ms=60, capture_device="tspi_aec_source", playback_device="tspi_aec_sink"))
    cap_argv_old = pw_old._capture_argv()
    play_argv_old = pw_old._playback_argv()
    assert cap_argv_old[:3] == ["stdbuf", "-i0", "-o0"]
    assert play_argv_old[:3] == ["stdbuf", "-i0", "-o0"]
    assert "--raw" not in cap_argv_old and "--raw" not in play_argv_old
    assert "--media-role" not in cap_argv_old and "--media-role" not in play_argv_old
    assert "--latency" in play_argv_old and "60ms" in play_argv_old
    assert "--quality" in cap_argv_old and "--quality" in play_argv_old
    assert cap_argv_old[cap_argv_old.index("--quality") + 1] == "4"
    assert play_argv_old[play_argv_old.index("--quality") + 1] == "4"
    assert "--target" in cap_argv_old and cap_argv_old[cap_argv_old.index("--target") + 1] == "tspi_aec_source"
    assert "--target" in play_argv_old and play_argv_old[play_argv_old.index("--target") + 1] == "tspi_aec_sink"
    assert "--properties" in cap_argv_old and cap_argv_old[cap_argv_old.index("--properties") + 1] == "node.dont-reconnect=true"
    assert "--properties" in play_argv_old and play_argv_old[play_argv_old.index("--properties") + 1] == "node.dont-reconnect=true"
    assert cap_argv_old[-1] == "-" and play_argv_old[-1] == "-"

    pw_default = PipeWireAudioIO(AudioConfig(backend="pipewire", latency_ms=60))
    cap_argv_def = pw_default._capture_argv()
    play_argv_def = pw_default._playback_argv()
    assert "--media-role" in cap_argv_def and "Communication" in cap_argv_def
    assert "--media-role" in play_argv_def and "Communication" in play_argv_def
    assert "--target" not in cap_argv_def and "--properties" not in cap_argv_def
    assert "--target" not in play_argv_def and "--properties" not in play_argv_def

    # Ephemeral bluez_* targets omit BOTH --media-role and node.dont-reconnect=true (M1)
    pw_bt = PipeWireAudioIO(AudioConfig(backend="pipewire", latency_ms=60, capture_device="bluez_input.20_AF.0", playback_device="bluez_output.20_AF.0"))
    cap_argv_bt = pw_bt._capture_argv()
    play_argv_bt = pw_bt._playback_argv()
    assert "--target" in cap_argv_bt and "bluez_input.20_AF.0" in cap_argv_bt
    assert "--target" in play_argv_bt and "bluez_output.20_AF.0" in play_argv_bt
    assert "--media-role" not in cap_argv_bt and "--properties" not in cap_argv_bt
    assert "--media-role" not in play_argv_bt and "--properties" not in play_argv_bt

    monkeypatch.setattr(aio_mod, "detect_pw_cat_supports_raw", lambda binary="pw-play": True)
    cap_argv_new = pw_old._capture_argv()
    play_argv_new = pw_old._playback_argv()
    assert cap_argv_new[0] == "pw-record" and "--raw" in cap_argv_new
    assert play_argv_new[0] == "pw-play" and "--raw" in play_argv_new
    assert "--media-role" not in cap_argv_new and "--properties" in cap_argv_new

    # 3) Persistent PipeWireAudioIO keeps single playback process alive across in-place barge-in flush
    #    and plays Turn 2 audio immediately without dropping post-flush chunks!
    class _FakeStdin:
        def __init__(self) -> None:
            self.writes: list[bytes] = []
            self.closed = False

        def write(self, data: bytes) -> None:
            self.writes.append(bytes(data))

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            return None

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.returncode: int | None = None
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def kill(self) -> None:
            self.terminated = True
            self.returncode = -9

        async def wait(self) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    async def _run() -> None:
        spawned: list[_FakeProc] = []
        audio = PipeWireAudioIO(
            AudioConfig(
                backend="pipewire",
                latency_ms=40,
                frame_ms=40,
                persistent_playback=True,
                keepalive_interval_sec=0.15,
            )
        )

        async def _fake_spawn() -> Any:
            p = _FakeProc()
            spawned.append(p)
            audio._play_proc = p  # type: ignore[assignment]
            return p

        monkeypatch.setattr(audio, "_spawn_play_proc", _fake_spawn)

        await audio.warm_up_playback()
        await asyncio.sleep(0.04)
        assert len(spawned) == 1

        # Enqueue Turn 1 (200ms) + extra queued chunk, then barge-in flush in-place
        turn1 = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.20, sample_rate=24000, amplitude=0.3)
        await audio.play_chunk(turn1)
        await audio.play_chunk(turn1)
        await asyncio.sleep(0.03)
        dropped = await audio.flush_playback()
        assert dropped > 0
        # Persistent process MUST still be alive (zero kill/respawn!)
        assert len(spawned) == 1
        assert spawned[0].terminated is False

        # Immediately enqueue Turn 2 -> MUST play on same process and NOT be dropped by flush!
        writes_before_t2 = len(spawned[0].stdin.writes)
        turn2 = generate_sine_pcm16(freq_hz=880.0, duration_sec=0.04, sample_rate=24000, amplitude=0.3)
        await audio.play_chunk(turn2)
        assert await audio.drain_playback(timeout_sec=1.5) is True
        assert len(spawned) == 1
        assert len(spawned[0].stdin.writes) > writes_before_t2
        # Post-flush writes must contain non-zero Turn 2 audio (not dropped!)
        assert any(any(w) for w in spawned[0].stdin.writes[writes_before_t2:])

        # Standby stop_playback() MUST terminate persistent process cleanly (zero idle processes)
        await audio.stop_playback()
        assert spawned[0].terminated is True
        await audio.close()

    asyncio.run(_run())


def test_audio_r1_regressions_lock_overlap_rebind_reset_pacing_alignment_and_raw_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for Reviewer 1 #2 (no overlapping pw-play on terminate), #3a/#7 (base rebind force_restart & None reset), #6a/c/d (pacing clamp, spawn error no drain hang, odd-byte alignment), #10 (no caching transient raw probe errors)."""
    import subprocess
    import time
    import tspi_live.audio_io as aio_mod
    from tspi_live.audio_io import NullAudioIO
    from tspi_live.exceptions import AudioIOError

    # #10: Transient subprocess timeout MUST NOT be permanently cached as False
    aio_mod._PW_RAW_SUPPORT_CACHE.clear()
    monkeypatch.setattr(aio_mod.shutil, "which", lambda b: "/usr/bin/fake-pw-play")
    probe_calls = {"n": 0}

    def _flaky_run(*args: Any, **kwargs: Any) -> Any:
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd="fake-pw-play", timeout=2.0)
        return type("_P", (), {"stdout": "  --raw  raw pcm", "stderr": ""})()

    monkeypatch.setattr(aio_mod.subprocess, "run", _flaky_run)
    assert aio_mod.detect_pw_cat_supports_raw("pw-play") is False
    assert aio_mod.detect_pw_cat_supports_raw("pw-play") is True  # recovered on next call!
    aio_mod._PW_RAW_SUPPORT_CACHE.clear()

    async def _run() -> None:
        # #3a: Base AudioIO ABC accepts force_restart=True cleanly
        null_io = NullAudioIO()
        await null_io.rebind_devices(capture_device=None, playback_device=None, force_restart=True)
        await null_io.stop_capture()

        # #7: Explicit None in rebind_devices resets active devices back to system default
        pw = PipeWireAudioIO(AudioConfig(backend="pipewire", capture_device=None, playback_device=None))
        await pw.rebind_devices(capture_device="bluez_input.x", playback_device="bluez_output.x")
        assert pw.active_capture_device == "bluez_input.x"
        assert pw.active_playback_device == "bluez_output.x"
        await pw.rebind_devices(capture_device=None, playback_device=None)
        assert pw.active_capture_device is None
        assert pw.active_playback_device is None

        # #2 + #6a + #6d: Hold _play_lock across slow terminate (zero overlapping procs!), clamp pacing after pause,
        # and align odd-byte chunks!
        active_procs = 0
        max_concurrent = 0
        written_chunks: list[bytes] = []

        class _SlowExitProc:
            def __init__(self) -> None:
                nonlocal active_procs, max_concurrent
                active_procs += 1
                max_concurrent = max(max_concurrent, active_procs)
                self.returncode: int | None = None
                self._counted_down = False
                self.stdin = self

            def write(self, data: bytes) -> None:
                written_chunks.append(bytes(data))

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                return None

            async def wait_closed(self) -> None:
                return None

            def terminate(self) -> None:
                return None

            def kill(self) -> None:
                return None

            async def wait(self) -> int:
                nonlocal active_procs
                await asyncio.sleep(0.10)
                if not self._counted_down:
                    self._counted_down = True
                    active_procs -= 1
                self.returncode = 0
                return 0

        audio = PipeWireAudioIO(AudioConfig(backend="pipewire", latency_ms=40, frame_ms=40, persistent_playback=True))

        async def _spawn_slow() -> Any:
            p = _SlowExitProc()
            audio._play_proc = p  # type: ignore[assignment]
            return p

        monkeypatch.setattr(audio, "_spawn_play_proc", _spawn_slow)
        await audio.warm_up_playback()
        await asyncio.sleep(0.03)

        # Trigger terminate=True concurrently with play_chunk -> max_concurrent MUST stay 1!
        t_flush = asyncio.create_task(audio.flush_playback(terminate=True))
        await asyncio.sleep(0.02)
        t_play = asyncio.create_task(audio.play_chunk(b"\x01\x02" * 960 + b"\xff"))  # odd-byte 1921B!
        await asyncio.gather(t_flush, t_play)
        await asyncio.sleep(0.08)
        assert max_concurrent == 1
        # Every written chunk MUST be even-byte s16 aligned!
        assert all(len(w) % 2 == 0 for w in written_chunks)

        # #6a: After a 200ms pause, writing 240ms of audio MUST be paced (not burst-dumped in <30ms!)
        await asyncio.sleep(0.22)
        t0 = time.monotonic()
        await audio.play_chunk(generate_sine_pcm16(duration_sec=0.24, sample_rate=24000, amplitude=0.2))
        assert await audio.drain_playback(timeout_sec=2.0) is True
        assert (time.monotonic() - t0) >= 0.12  # paced instead of instant burst!
        await audio.close()

        # #6c: Spawn failure raising AudioIOError MUST NOT hang drain_playback()!
        audio_err = PipeWireAudioIO(AudioConfig(backend="pipewire", persistent_playback=True))

        async def _spawn_boom() -> Any:
            raise AudioIOError("pw-play missing")

        monkeypatch.setattr(audio_err, "_spawn_play_proc", _spawn_boom)
        await audio_err.play_chunk(b"\x01\x02" * 960)
        assert await audio_err.drain_playback(timeout_sec=1.0) is True
        await audio_err.close()

        # R2-1: Keepalive silence pacing MUST stay ~1.0x realtime when keepalive_interval_sec < frame_ms
        for ka_sec, fr_ms in ((0.02, 40), (0.04, 60)):
            ka_bytes_list: list[int] = []

            class _CountStdin:
                def write(self, data: bytes) -> None:
                    ka_bytes_list.append(len(data))

                async def drain(self) -> None:
                    return None

                def close(self) -> None:
                    return None

                async def wait_closed(self) -> None:
                    return None

            class _CountProc:
                def __init__(self) -> None:
                    self.stdin = _CountStdin()
                    self.returncode: int | None = None

                def terminate(self) -> None:
                    self.returncode = 0

                def kill(self) -> None:
                    self.returncode = -9

                async def wait(self) -> int:
                    self.returncode = 0
                    return 0

            ka_io = PipeWireAudioIO(
                AudioConfig(
                    backend="pipewire",
                    latency_ms=40,
                    frame_ms=fr_ms,
                    keepalive_interval_sec=ka_sec,
                    persistent_playback=True,
                )
            )

            async def _spawn_cnt(_io: PipeWireAudioIO = ka_io) -> Any:
                p = _CountProc()
                _io._play_proc = p  # type: ignore[assignment]
                return p

            monkeypatch.setattr(ka_io, "_spawn_play_proc", _spawn_cnt)
            await ka_io.warm_up_playback()
            # Wait for initial 160ms warm-up prime to settle, then measure steady-state 400ms keepalive rate
            await asyncio.sleep(0.22)
            baseline = sum(ka_bytes_list)
            t_start = time.monotonic()
            await asyncio.sleep(0.40)
            elapsed = max(0.05, time.monotonic() - t_start)
            steady_bytes = sum(ka_bytes_list) - baseline
            await ka_io.close()
            # 24kHz * 2B = 48000 B/s -> steady rate MUST be ~1.0x realtime (never 1.44x-1.92x runaway!)
            realtime_ratio = (steady_bytes / 48000.0) / elapsed
            assert 0.70 <= realtime_ratio <= 1.25, (
                f"keepalive runaway for ({ka_sec}, {fr_ms}): ratio={realtime_ratio:.2f}x"
            )

        # R2v2-#1: Cancelling caller inside flush_playback(terminate=True) MUST propagate CancelledError & reap proc
        class _SlowKillProc:
            def __init__(self) -> None:
                self.stdin = _CountStdin()
                self.returncode: int | None = None
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.terminated = True
                self.returncode = -9

            async def wait(self) -> int:
                await asyncio.sleep(0.08)
                self.returncode = 0
                return 0

        cancel_proc = _SlowKillProc()
        io_c = PipeWireAudioIO(AudioConfig(backend="pipewire", persistent_playback=True))

        async def _spawn_cancel_proc() -> Any:
            io_c._play_proc = cancel_proc  # type: ignore[assignment]
            return cancel_proc

        monkeypatch.setattr(io_c, "_spawn_play_proc", _spawn_cancel_proc)
        await io_c.warm_up_playback()
        await asyncio.sleep(0.03)
        outer_flush = asyncio.create_task(io_c.flush_playback(terminate=True))
        await asyncio.sleep(0.02)
        outer_flush.cancel()
        got_cancelled = False
        try:
            await asyncio.wait_for(outer_flush, timeout=1.0)
        except asyncio.CancelledError:
            got_cancelled = True
        assert got_cancelled is True
        assert cancel_proc.terminated is True
        assert cancel_proc.returncode is not None
        await io_c.close()

        # R2v2-#5a: drain_playback() racing with flush_playback(terminate=True) MUST NOT hang full timeout
        io_d = PipeWireAudioIO(AudioConfig(backend="pipewire", persistent_playback=True))

        async def _spawn_d() -> Any:
            p = _SlowKillProc()
            io_d._play_proc = p  # type: ignore[assignment]
            return p

        monkeypatch.setattr(io_d, "_spawn_play_proc", _spawn_d)
        await io_d.warm_up_playback()
        await asyncio.sleep(0.03)
        t_term = asyncio.create_task(io_d.flush_playback(terminate=True))
        t_drain = asyncio.create_task(io_d.drain_playback(timeout_sec=1.5))
        t0_d = time.monotonic()
        _, drain_ok = await asyncio.gather(t_term, t_drain)
        assert drain_ok is True
        assert (time.monotonic() - t0_d) < 0.6
        await io_d.close()

        # R2v2-#5b: stop_capture/rebind during capture_frames create_subprocess_exec MUST reap stale proc
        spawn_started = asyncio.Event()
        spawn_release = asyncio.Event()
        stale_cap_procs: list[Any] = []

        class _FakeCapStdout:
            async def read(self, n: int) -> bytes:
                return b"\x00\x00" * 160

        class _FakeCapProc:
            def __init__(self) -> None:
                self.stdout = _FakeCapStdout()
                self.returncode: int | None = None
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = 0

            def kill(self) -> None:
                self.terminated = True
                self.returncode = -9

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        async def _slow_create_subproc(*args: Any, **kwargs: Any) -> Any:
            spawn_started.set()
            await spawn_release.wait()
            p = _FakeCapProc()
            stale_cap_procs.append(p)
            return p

        io_cap = PipeWireAudioIO(AudioConfig(backend="pipewire", capture_device="old_src"))
        monkeypatch.setattr(aio_mod.shutil, "which", lambda b: "/usr/bin/fake-pw-record")
        monkeypatch.setattr(aio_mod.asyncio, "create_subprocess_exec", _slow_create_subproc)
        yielded_frames: list[bytes] = []

        async def _consume_cap() -> None:
            async for fr in io_cap.capture_frames():
                yielded_frames.append(fr)

        t_cap = asyncio.create_task(_consume_cap())
        await asyncio.wait_for(spawn_started.wait(), timeout=1.0)
        await io_cap.rebind_devices(capture_device="new_src", force_restart=True)
        spawn_release.set()
        await asyncio.wait_for(t_cap, timeout=1.0)
        assert len(stale_cap_procs) == 1
        assert stale_cap_procs[0].terminated is True
        assert io_cap._capture_proc is None
        assert yielded_frames == []
        await io_cap.close()

        # QoS: Speech-onset jitter pre-buffer accumulates chunks before first speech write,
        # absorbs WAN jitter without premature mid-speech fade-out/silence, and stays instant on barge-in!
        jb_writes: list[bytes] = []

        class _JbStdin:
            def write(self, data: bytes) -> None:
                jb_writes.append(bytes(data))

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                return None

            async def wait_closed(self) -> None:
                return None

        class _JbProc:
            def __init__(self) -> None:
                self.stdin = _JbStdin()
                self.returncode: int | None = None

            def terminate(self) -> None:
                self.returncode = 0

            def kill(self) -> None:
                self.returncode = -9

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        io_jb = PipeWireAudioIO(
            AudioConfig(
                backend="pipewire",
                latency_ms=80,
                frame_ms=40,
                jitter_buffer_ms=120,
                resample_quality=12,
                persistent_playback=True,
            )
        )
        assert "--quality" in io_jb._playback_argv()
        assert io_jb._playback_argv()[io_jb._playback_argv().index("--quality") + 1] == "12"

        async def _spawn_jb() -> Any:
            p = _JbProc()
            io_jb._play_proc = p  # type: ignore[assignment]
            return p

        monkeypatch.setattr(io_jb, "_spawn_play_proc", _spawn_jb)
        await io_jb.warm_up_playback()
        await asyncio.sleep(0.05)
        jb_writes.clear()

        # Send 3 x 40ms chunks spaced 25ms apart -> pre-buffer waits for 120ms before first non-zero write
        c40 = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.04, sample_rate=24000, amplitude=0.25)
        await io_jb.play_chunk(c40)
        await asyncio.sleep(0.025)
        # First chunk alone (40ms < 120ms) should still be pre-buffering (0 non-zero speech writes yet!)
        assert not any(any(w) for w in jb_writes)
        await io_jb.play_chunk(c40)
        await asyncio.sleep(0.025)
        await io_jb.play_chunk(c40)
        assert await io_jb.drain_playback(timeout_sec=2.0) is True
        non_zero_bytes = sum(len(w) for w in jb_writes if any(w))
        assert non_zero_bytes >= len(c40) * 3

        # Barge-in during jitter pre-buffer MUST discard buffered chunk immediately without playing it!
        await asyncio.sleep(0.18)  # let burst return to idle keepalive
        jb_writes.clear()
        await io_jb.play_chunk(c40)
        await asyncio.sleep(0.015)
        await io_jb.flush_playback(terminate=False)
        await asyncio.sleep(0.04)
        assert not any(any(w) for w in jb_writes)

        # HIGH-1: Real Gemini Live 120ms (5760B) chunks MUST still pre-buffer lookahead so +80ms WAN jitter
        # (200ms gap between two 120ms chunks) causes ZERO mid-speech fade-out or silence cuts!
        await asyncio.sleep(0.18)
        jb_writes.clear()
        c120 = generate_sine_pcm16(freq_hz=520.0, duration_sec=0.12, sample_rate=24000, amplitude=0.25)
        assert len(c120) == 5760
        await io_jb.play_chunk(c120)
        await asyncio.sleep(0.04)
        # Must still be pre-buffering (not started playing immediately with 0ms lookahead!)
        assert not any(any(w) for w in jb_writes)
        await asyncio.sleep(0.16)  # total 200ms gap (+80ms WAN jitter!)
        await io_jb.play_chunk(c120)
        assert await io_jb.drain_playback(timeout_sec=2.0) is True
        speech_indices = [i for i, w in enumerate(jb_writes) if any(w)]
        assert speech_indices
        first_sp, last_sp = speech_indices[0], speech_indices[-1]
        # Between first and last speech write (excluding trailing drain ramp), zero silence cuts!
        mid_writes = jb_writes[first_sp : last_sp + 1]
        mid_silences = [w for w in mid_writes if not any(w)]
        assert mid_silences == [], f"mid-speech silence gap on 120ms+80ms jitter: {[len(w) for w in mid_writes]}"

        # Barge-in during pre-buffer of a real 120ms chunk discards it with 0 non-zero bytes played!
        await asyncio.sleep(0.18)
        jb_writes.clear()
        await io_jb.play_chunk(c120)
        await asyncio.sleep(0.02)
        await io_jb.flush_playback(terminate=False)
        await asyncio.sleep(0.04)
        assert not any(any(w) for w in jb_writes)
        await io_jb.close()

    asyncio.run(_run())


def test_tier1_dsp_stdbuf_frame_aggregator_and_mid_sentence_jitter_decoupling(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR #4 Tier 1 tests: audioop/LUT DSP parity, missing binary guard under stdbuf, even-aligned capture aggregator, and mid-sentence underrun decoupling."""
    import time
    import tspi_live.audio_io as aio_mod
    from tspi_live.exceptions import AudioIOError

    # 1) Odd-byte pcm16_rms safety + parity between audioop fast path and pure Python fallback
    tone = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.04, sample_rate=16000, amplitude=0.45)
    rms_fast = pcm16_rms(tone + b"\x7f")
    orig_audioop = aio_mod._audioop
    monkeypatch.setattr(aio_mod, "_audioop", None)
    rms_py = pcm16_rms(tone + b"\x7f")
    monkeypatch.setattr(aio_mod, "_audioop", orig_audioop)
    assert abs(rms_fast - rms_py) < 1e-4

    # Head-slice fade-in MUST preserve tail bytes bit-for-bit
    faded = apply_fade_in_pcm16(tone, fade_ms=3.0, sample_rate=16000)
    n_fade_bytes = int(round(16000 * 0.003)) * 2
    assert faded[n_fade_bytes:] == tone[n_fade_bytes:]

    # _get_soxr_lib() MUST gracefully handle AttributeError (CDLL missing soxr_oneshot) and fall back cleanly
    with monkeypatch.context() as mp:
        mp.setattr(aio_mod, "_SOXR_LIB", aio_mod._UNSET)
        mp.setattr(aio_mod.os, "name", "posix")
        mp.setattr(aio_mod.ctypes, "CDLL", lambda name: object())
        assert aio_mod._get_soxr_lib() is None
        out_fb = resample_pcm16_mono(tone, 16000, 24000)
        assert len(out_fb) > len(tone) and len(out_fb) % 2 == 0

    async def _run() -> None:
        # 2) Even when stdbuf is installed, missing pw-record MUST still raise AudioIOError!
        monkeypatch.setattr(aio_mod, "detect_pw_cat_supports_raw", lambda binary="pw-play": False)
        monkeypatch.setattr(aio_mod.shutil, "which", lambda b: "/usr/bin/stdbuf" if b == "stdbuf" else None)
        io_missing = PipeWireAudioIO(AudioConfig(backend="pipewire"))
        with pytest.raises(AudioIOError, match="pw-record"):
            async for _ in io_missing.capture_frames():
                pass
        await io_missing.close()

        # 3) capture_frames() aggregates uneven/odd PipeWire stdout chunks into exact even-aligned frames
        monkeypatch.setattr(aio_mod.shutil, "which", lambda b: f"/usr/bin/{b}")
        pieces = [b"\x11\x22" * 342, b"\x33" + (b"\x44\x55" * 341), b"\x66\x77" * 128, b"\x88\x99" * 250 + b"\xaa"]
        raw_total = b"".join(pieces)

        class _FragStdout:
            def __init__(self) -> None:
                self._buf = bytearray(raw_total)
                self._reads = [684, 683, 256, 501]

            async def read(self, n: int) -> bytes:
                if not self._buf:
                    return b""
                step = self._reads.pop(0) if self._reads else n
                take = min(n, step, len(self._buf))
                out = bytes(self._buf[:take])
                del self._buf[:take]
                return out

        class _FragProc:
            def __init__(self) -> None:
                self.stdout = _FragStdout()
                self.returncode: int | None = None

            def terminate(self) -> None:
                self.returncode = 0

            def kill(self) -> None:
                self.returncode = -9

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        async def _fake_exec(*args: Any, **kwargs: Any) -> Any:
            return _FragProc()

        monkeypatch.setattr(aio_mod.asyncio, "create_subprocess_exec", _fake_exec)
        io_agg = PipeWireAudioIO(AudioConfig(backend="pipewire", frame_ms=40))  # 1280B/frame @ 16kHz
        frames = [f async for f in io_agg.capture_frames()]
        await io_agg.close()
        assert len(frames) == 2
        assert len(frames[0]) == 1280
        assert len(frames[1]) == (len(raw_total) - 1280) - ((len(raw_total) - 1280) % 2)
        assert all(len(f) % 2 == 0 for f in frames)
        assert b"".join(frames) == raw_total[: len(raw_total) - (len(raw_total) % 2)]

        # 4) Mid-sentence WAN underrun (< speech_end_hold_ms) MUST NOT re-enter onset jitter pre-buffer!
        write_events: list[tuple[float, bytes]] = []

        class _TimedStdin:
            def write(self, data: bytes) -> None:
                write_events.append((time.monotonic(), bytes(data)))

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                return None

            async def wait_closed(self) -> None:
                return None

        class _TimedProc:
            def __init__(self) -> None:
                self.stdin = _TimedStdin()
                self.returncode: int | None = None

            def terminate(self) -> None:
                self.returncode = 0

            def kill(self) -> None:
                self.returncode = -9

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        io_mid = PipeWireAudioIO(
            AudioConfig(
                backend="pipewire",
                latency_ms=50,
                frame_ms=40,
                jitter_buffer_ms=140,
                speech_end_hold_ms=260,
                persistent_playback=True,
            )
        )

        async def _spawn_mid() -> Any:
            p = _TimedProc()
            io_mid._play_proc = p  # type: ignore[assignment]
            return p

        monkeypatch.setattr(io_mid, "_spawn_play_proc", _spawn_mid)
        await io_mid.warm_up_playback()
        await asyncio.sleep(0.05)

        c40 = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.04, sample_rate=24000, amplitude=0.25)
        # Start Turn 1 with 4 chunks (160ms >= 140ms onset buffer -> starts playing right away)
        for _ in range(4):
            await io_mid.play_chunk(c40)
        await asyncio.sleep(0.18)  # let turn 1 chunks finish writing + trigger 1-2 brief underrun pads (< 260ms)

        # Inject delayed mid-sentence Chunk 5 after a 95ms gap -> MUST play IMMEDIATELY without 140ms re-buffer!
        write_events.clear()
        t_send = time.monotonic()
        await io_mid.play_chunk(c40)
        await asyncio.sleep(0.05)
        non_zero_after = [ts - t_send for ts, w in write_events if any(w)]
        assert non_zero_after, "Delayed mid-sentence chunk was stuck in re-buffering instead of playing immediately!"
        assert non_zero_after[0] < 0.045, f"Expected immediate recovery (<45ms), got {non_zero_after[0]*1000:.1f}ms"

        # Calling mark_turn_complete() closes Turn 1 cleanly so Turn 2's short 1-chunk reply wakes onset immediately!
        await io_mid.mark_turn_complete()
        await asyncio.sleep(0.06)
        assert io_mid._in_turn_speech is False

        # Turn 2: single 40ms chunk followed immediately by mark_turn_complete() MUST wake pre-buffer early (<50ms vs 140ms!)
        write_events.clear()
        t_short = time.monotonic()
        await io_mid.play_chunk(c40)
        await io_mid.mark_turn_complete()
        await asyncio.sleep(0.06)
        short_hits = [ts - t_short for ts, w in write_events if any(w)]
        assert short_hits and short_hits[0] < 0.055
        await io_mid.close()

    asyncio.run(_run())
