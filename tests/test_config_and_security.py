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
