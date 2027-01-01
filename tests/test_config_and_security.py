"""Unit tests for configuration loading and strict secret redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from tspi_live.config import (
    AppConfig,
    LiveConfig,
    SlowBrainConfig,
    normalize_model_name,
    parse_env_file,
    redact_secret,
    sanitize_mapping_for_log,
)
from tspi_live.exceptions import AuthConfigError


def test_parse_env_file_supports_export_quotes_and_comments(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "# comment\n"
        'export GEMINI_API_KEY="sk-secret-12345"\n'
        "TSPI_LIVE_TOKEN='tok-abcdef987654'\n"
        "TSPI_LIVE_MODEL=models/gemini-4-live # trailing comment\n"
        "EMPTY_LINE_BELOW=\n",
        encoding="utf-8",
    )
    parsed = parse_env_file(env_file)
    assert parsed["GEMINI_API_KEY"] == "sk-secret-12345"
    assert parsed["TSPI_LIVE_TOKEN"] == "tok-abcdef987654"
    assert parsed["TSPI_LIVE_MODEL"] == "models/gemini-4-live"
    assert parsed["EMPTY_LINE_BELOW"] == ""


def test_secrets_never_appear_in_repr_or_safe_dict(tmp_path: Path) -> None:
    live_env = tmp_path / "live.env"
    live_env.write_text(
        "TSPI_LIVE_WS_URL=wss://live.example.test/ws\n"
        "TSPI_LIVE_TOKEN=SUPER_SECRET_LIVE_TOKEN_999\n"
        "TSPI_LIVE_MODEL=gemini-4-live\n",
        encoding="utf-8",
    )
    slow_env = tmp_path / "slow.env"
    slow_env.write_text(
        'export GEMINI_API_KEY="SUPER_SECRET_GEMINI_KEY_888"\n'
        'export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:8787"\n',
        encoding="utf-8",
    )

    cfg = AppConfig.from_env(live_env_file=live_env, slow_env_file=slow_env, environ={})
    assert cfg.live.token == "SUPER_SECRET_LIVE_TOKEN_999"
    assert cfg.live.model == "models/gemini-4-live"
    assert cfg.slow_brain.api_key == "SUPER_SECRET_GEMINI_KEY_888"
    assert cfg.slow_brain.base_url == "https://api.aiourstory.top"

    # Secrets MUST NOT appear in repr() or as_safe_dict()
    assert "SUPER_SECRET_LIVE_TOKEN_999" not in repr(cfg)
    assert "SUPER_SECRET_GEMINI_KEY_888" not in repr(cfg)
    safe_str = str(cfg.as_safe_dict())
    assert "SUPER_SECRET_LIVE_TOKEN_999" not in safe_str
    assert "SUPER_SECRET_GEMINI_KEY_888" not in safe_str
    assert "<REDACTED len=" in safe_str


def test_missing_credentials_raise_auth_config_error() -> None:
    with pytest.raises(AuthConfigError):
        LiveConfig(token="").require_token()
    with pytest.raises(AuthConfigError):
        SlowBrainConfig(api_key="").require_api_key()


def test_model_normalization_and_log_sanitization() -> None:
    assert normalize_model_name("gemini-4-live", with_models_prefix=True) == "models/gemini-4-live"
    assert normalize_model_name("models/gemini-helium-low", with_models_prefix=False) == "gemini-helium-low"

    slow = SlowBrainConfig()
    assert slow.model_for_complexity("normal") == "gemini-helium-low"
    assert slow.model_for_complexity("complex") == "gemini-helium-medium"

    sanitized = sanitize_mapping_for_log(
        {
            "X-TSPI-Token": "abc123",
            "nested": {"x-goog-api-key": "xyz789", "model": "gemini-4-live"},
        }
    )
    assert sanitized["X-TSPI-Token"] == redact_secret("abc123")
    assert sanitized["nested"]["x-goog-api-key"] == redact_secret("xyz789")
    assert sanitized["nested"]["model"] == "gemini-4-live"


def test_vision_config_loads_from_live_env_file(tmp_path: Path) -> None:
    """Regression for M5: VisionConfig.from_env reads TSPI_VISION_* from the live env file."""
    live_env = tmp_path / "live.env"
    live_env.write_text(
        "TSPI_LIVE_TOKEN=tok-env-test\n"
        "TSPI_VISION_ENABLED=0\n"
        "TSPI_VISION_ACTIVE_FPS=2.5\n"
        "TSPI_VISION_IDLE_FPS=0.5\n"
        "TSPI_VISION_SOM=false\n"
        "TSPI_VISION_CLICK_ECHO=0\n",
        encoding="utf-8",
    )
    slow_env = tmp_path / "slow.env"
    slow_env.write_text("GEMINI_API_KEY=key-env-test\n", encoding="utf-8")

    cfg = AppConfig.from_env(live_env_file=live_env, slow_env_file=slow_env, environ={})
    assert cfg.vision.enabled is False
    assert cfg.vision.active_fps == 2.5
    assert cfg.vision.idle_fps == 0.5
    assert cfg.vision.enable_som_overlay is False
    assert cfg.vision.enable_click_echo is False


def test_cli_run_vision_flag_preserves_env_default() -> None:
    """Regression for Reviewer 2 #10 & PR #2: `tspi-live run` CLI defaults do not clobber `.env` AudioConfig/VisionConfig."""
    from tspi_live.cli import build_parser

    p = build_parser()
    ns = p.parse_args(["run"])
    assert ns.vision is None
    assert ns.audio_backend is None
    assert ns.bt_mac is None
    assert ns.bt_auto_hfp is None
    assert ns.latency_ms is None
    assert ns.persistent_playback is None

    assert p.parse_args(["run", "--no-vision"]).vision is False
    assert p.parse_args(["run", "--vision"]).vision is True
    ns2 = p.parse_args(["run", "--bt-mac", "20:AF:1B:4D:42:DC", "--no-bt-auto-hfp", "--latency-ms", "60", "--no-persistent-playback"])
    assert ns2.bt_mac == "20:AF:1B:4D:42:DC"
    assert ns2.bt_auto_hfp is False
    assert ns2.latency_ms == 60
    assert ns2.persistent_playback is False
    ns3 = p.parse_args(["run", "--audio-quality", "12", "--jitter-buffer-ms", "150", "--frame-ms", "20"])
    assert ns3.audio_quality == 12
    assert ns3.jitter_buffer_ms == 150
    assert ns3.frame_ms == 20


def test_audio_config_loads_from_live_env_file(tmp_path: Path) -> None:
    live_env = tmp_path / "live.env"
    live_env.write_text(
        "TSPI_LIVE_TOKEN=tok-audio-env\n"
        "TSPI_LIVE_VAD_TUNING=0\n"
        "TSPI_LIVE_VAD_PREFIX_PADDING_MS=80\n"
        "TSPI_LIVE_VAD_SILENCE_DURATION_MS=420\n"
        "TSPI_AUDIO_BACKEND=alsa\n"
        "TSPI_AUDIO_FRAME_MS=20\n"
        "TSPI_AUDIO_LATENCY_MS=60\n"
        "TSPI_AUDIO_RESAMPLE_QUALITY=12\n"
        "TSPI_AUDIO_JITTER_BUFFER_MS=160\n"
        "TSPI_AUDIO_SPEECH_END_HOLD_MS=320\n"
        "TSPI_AUDIO_PERSISTENT_PLAYBACK=0\n"
        "TSPI_BT_AUTO_HFP=false\n"
        "TSPI_BT_MAC=20:AF:1B:4D:42:DC\n"
        "TSPI_BT_NAME=Arctis Nova 3P\n"
        "TSPI_BT_FALLBACK_POLL_SEC=45\n"
        "TSPI_VISION_MAX_WIDTH=380\n"
        "TSPI_VISION_JPEG_QUALITY=50\n"
        "TSPI_VISION_MAX_BYTES=28000\n"
        "TSPI_VISION_POST_ACTION_COOLDOWN_SEC=1.5\n"
        "TSPI_VISION_PAUSE_WHILE_SPEAKING=0\n",
        encoding="utf-8",
    )
    slow_env = tmp_path / "slow.env"
    slow_env.write_text("GEMINI_API_KEY=key-audio-env\n", encoding="utf-8")

    cfg = AppConfig.from_env(live_env_file=live_env, slow_env_file=slow_env, environ={})
    assert cfg.live.enable_server_vad_tuning is False
    assert cfg.live.vad_prefix_padding_ms == 80
    assert cfg.live.vad_silence_duration_ms == 420
    assert cfg.audio.backend == "alsa"
    assert cfg.audio.frame_ms == 20
    assert cfg.audio.latency_ms == 60
    assert cfg.audio.resample_quality == 12
    assert cfg.audio.jitter_buffer_ms == 160
    assert cfg.audio.speech_end_hold_ms == 320
    assert cfg.audio.persistent_playback is False
    assert cfg.audio.bt_auto_hfp is False
    assert cfg.audio.bt_device_mac == "20:AF:1B:4D:42:DC"
    assert cfg.audio.bt_name_hint == "Arctis Nova 3P"
    assert cfg.audio.bt_fallback_poll_sec == 45.0
    assert cfg.vision.max_width == 380
    assert cfg.vision.jpeg_quality == 50
    assert cfg.vision.max_jpeg_bytes == 28000
    assert cfg.vision.post_action_cooldown_sec == 1.5
    assert cfg.vision.pause_active_while_speaking is False

    # Verify Tier-1 optimized defaults when env vars are unset
    min_env = tmp_path / "min.env"
    min_env.write_text("TSPI_LIVE_TOKEN=tok-defaults\n", encoding="utf-8")
    dcfg = AppConfig.from_env(live_env_file=min_env, slow_env_file=slow_env, environ={})
    assert dcfg.audio.latency_ms == 50
    assert dcfg.audio.resample_quality == 4
    assert dcfg.audio.jitter_buffer_ms == 70
    assert dcfg.audio.speech_end_hold_ms == 260
    assert dcfg.audio.bt_fallback_poll_sec == 30.0
    assert dcfg.live.enable_server_vad_tuning is True
    assert dcfg.live.vad_silence_duration_ms == 320

    # #9: Malformed TSPI_BT_MAC MUST raise ValueError instead of silently dropping MAC filter
    bad_env = tmp_path / "bad_bt.env"
    bad_env.write_text("TSPI_LIVE_TOKEN=tok\nTSPI_BT_MAC=20:AF:1B:4D:42:ZZ\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AppConfig.from_env(live_env_file=bad_env, slow_env_file=slow_env, environ={})
