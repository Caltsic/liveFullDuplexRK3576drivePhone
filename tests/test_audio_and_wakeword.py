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

    # 2) PipeWire argv omits --raw on Debian 12 PipeWire 0.3.65, includes --raw on PipeWire 1.x
    monkeypatch.setattr(aio_mod, "detect_pw_cat_supports_raw", lambda binary="pw-play": False)
    pw_old = PipeWireAudioIO(AudioConfig(backend="pipewire", latency_ms=40, capture_device="bluez_input.x", playback_device="bluez_output.x"))
    cap_argv_old = pw_old._capture_argv()
    play_argv_old = pw_old._playback_argv()
    assert "--raw" not in cap_argv_old and "--raw" not in play_argv_old
    assert "--media-role" in cap_argv_old and "Communication" in cap_argv_old
    assert "--latency" in play_argv_old and "40ms" in play_argv_old
    assert "--target" in cap_argv_old and "bluez_input.x" in cap_argv_old

    monkeypatch.setattr(aio_mod, "detect_pw_cat_supports_raw", lambda binary="pw-play": True)
    assert "--raw" in pw_old._capture_argv()
    assert "--raw" in pw_old._playback_argv()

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
