"""Structured exception hierarchy for `tspi_live`."""

from __future__ import annotations

from typing import Any


class LiveError(RuntimeError):
    """Base error for all Stage-2 live voice & dual-brain control failures."""

    code: str = "live_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": str(self)}
        if self.details:
            out["details"] = self.details
        return out


class AuthConfigError(LiveError):
    """Raised when required Live or Slow-Brain credentials/config are missing or invalid."""

    code = "auth_config_error"


class TransportError(LiveError):
    """Raised on WebSocket/HTTP transport, TLS, or network errors."""

    code = "transport_error"


class ProtocolError(LiveError):
    """Raised on malformed WebSocket frames or unexpected Gemini Live protocol messages."""

    code = "protocol_error"


class SlowBrainError(LiveError):
    """Raised on Helium slow-brain API or loop execution errors."""

    code = "slow_brain_error"


class AudioIOError(LiveError):
    """Raised on PipeWire/ALSA/WAV audio capture or playback failures."""

    code = "audio_io_error"


class ConfirmationError(LiveError):
    """Raised when a human confirmation token is missing, invalid, or expired."""

    code = "confirmation_error"
