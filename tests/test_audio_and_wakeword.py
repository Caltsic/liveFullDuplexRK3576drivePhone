"""Unit tests for AudioIO (PCM/WAV utilities, WavFileAudioIO, NullAudioIO) and WakeWord seams."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tspi_live.audio_io import (
    NullAudioIO,
    WavFileAudioIO,
    downmix_pcm16_to_mono,
    generate_sine_pcm16,
    pcm16_rms,
    read_wav_as_pcm16_mono,
    resample_pcm16_mono,
    write_pcm16_to_wav,
)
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
