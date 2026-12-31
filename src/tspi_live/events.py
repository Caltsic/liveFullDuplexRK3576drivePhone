"""Core state machine and typed event models for `tspi_live`."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AssistantState(str, Enum):
    """Top-level assistant lifecycle states broadcast to the Local UI Event Bus."""

    SLEEP_KWS = "SLEEP_KWS"
    LISTENING = "LISTENING"
    SPEAKING = "SPEAKING"
    THINKING = "THINKING"
    EXECUTING_PHONE = "EXECUTING_PHONE"
    NEED_CONFIRM = "NEED_CONFIRM"


@dataclass(frozen=True)
class ToolCallItem:
    """Single function call emitted by the Live voice model."""

    call_id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceEvent:
    """Normalized server event yielded by `VoiceTransport`."""

    kind: str
    # setup_complete | audio | text | input_transcript | output_transcript |
    # interrupted | turn_complete | generation_complete | tool_call |
    # tool_call_cancellation | session_resumption_update | go_away | usage |
    # closed | error
    audio_pcm24k: bytes = b""
    text: str = ""
    tool_calls: tuple[ToolCallItem, ...] = ()
    cancelled_ids: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class UIEvent:
    """JSON-serializable event published on the Local UI Event Bus."""

    type: str
    state: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "state": self.state,
            "ts": round(self.timestamp, 3),
        }
        if self.payload:
            out.update(self.payload)
        return out


@dataclass(frozen=True)
class PendingConfirmation:
    """Single-use pending ActionGuard human confirmation bound to an exact blocked action."""

    confirm_token: str
    action_summary: str
    reasons: tuple[str, ...]
    risk_level: str
    screen_context: dict[str, Any]
    source: str  # "fastpath" | "slow_brain" | "direct"
    replay_kind: str  # e.g. "fastpath" or slow-brain tool name
    replay_args: dict[str, Any]
    expires_at: float
    expires_in_sec: float
    task_id: str = ""
    goal: str = ""

    @property
    def is_expired(self) -> bool:
        return time.monotonic() >= self.expires_at

    @property
    def remaining_sec(self) -> float:
        return max(0.0, round(self.expires_at - time.monotonic(), 2))

    def to_public_dict(self) -> dict[str, Any]:
        """Safe structured summary exposed to Live model and Local UI Bus."""
        return {
            "confirm_token": self.confirm_token,
            "action_summary": self.action_summary,
            "reasons": list(self.reasons),
            "risk_level": self.risk_level,
            "screen_context": dict(self.screen_context),
            "source": self.source,
            "task_id": self.task_id,
            "expires_in_sec": self.remaining_sec,
        }
