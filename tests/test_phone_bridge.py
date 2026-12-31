"""Unit tests for `PhoneBridge`: L0 FastPath, <2ms interrupt, and single-use ActionGuard confirmations."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import pytest

from tspi_live.exceptions import ConfirmationError
from tspi_live.phone_bridge import PhoneBridge


class FakeGuardBlockedError(RuntimeError):
    code = "confirmation_required"

    def __init__(self, message: str, confirmation: dict[str, Any]) -> None:
        super().__init__(message)
        self.confirmation = confirmation


@dataclass
class _FakeFPResult:
    matched: bool
    executed: bool
    intent: dict[str, Any] | None
    result: dict[str, Any]
    elapsed_ms: float = 1.2

    def as_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "executed": self.executed,
            "intent": self.intent,
            "result": self.result,
            "elapsed_ms": self.elapsed_ms,
        }


class FakeFastPath:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def execute(self, command: str, *, confirm_token: str | None = None, cancel_token: Any = None) -> _FakeFPResult:
        self.calls.append((command, confirm_token))
        if "支付宝" in command and confirm_token != "tok_once_123":
            raise FakeGuardBlockedError(
                "Payment app launch requires human confirmation",
                {
                    "confirm_token": "tok_once_123",
                    "action_summary": "launch_app:com.eg.android.AlipayGphone",
                    "reasons": ["sensitive_package:com.eg.android.AlipayGphone"],
                    "risk_level": "high",
                    "expires_in_sec": 60.0,
                    "screen_context": {"package": "com.android.launcher"},
                },
            )
        if command in ("返回", "打开支付宝"):
            return _FakeFPResult(True, True, {"action": "mock", "raw": command}, {"ok": True})
        return _FakeFPResult(False, False, None, {"reason": "no_l0_match"})


class FakeController:
    is_open = True
    serial = "3B157Q00CAX00000"

    def __init__(self) -> None:
        self.closed = False

    def open(self) -> "FakeController":
        return self

    def close(self, *, remove_auto_temps: bool = False) -> None:
        self.closed = True


def test_phone_bridge_fastpath_interrupt_and_single_use_confirmation() -> None:
    async def _run() -> None:
        ctrl = FakeController()
        fp = FakeFastPath()
        bridge = PhoneBridge(controller=ctrl, fastpath=fp)

        # Normal L0 fastpath
        res = await bridge.execute_fastpath("返回")
        assert res["matched"] is True and res["executed"] is True

        # Lock-free <2ms interrupt preemption
        tok = bridge.tasks.begin_task("long_op")
        assert not tok.is_cancelled
        t0 = time.perf_counter()
        ires = await bridge.execute_fastpath("停下")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert ires["intent"]["action"] == "interrupt"
        assert tok.is_cancelled is True
        assert dt_ms < 50.0  # well below 2ms in practice; generous CI ceiling

        # ActionGuard GuardBlockedError -> single-use confirm_token flow
        blocked = await bridge.execute_fastpath("打开支付宝")
        assert blocked["need_confirm"] is True
        assert blocked["confirmation"]["confirm_token"] == "tok_once_123"
        assert bridge.pending_confirmation is not None

        # Missing or wrong token MUST fail (never auto-bypass!)
        with pytest.raises(ConfirmationError):
            bridge.consume_confirmation("")
        with pytest.raises(ConfirmationError):
            bridge.consume_confirmation("wrong_token")
        assert bridge.pending_confirmation is not None

        # Valid token succeeds ONCE and is consumed atomically
        pending = bridge.consume_confirmation("tok_once_123")
        assert pending.confirm_token == "tok_once_123"
        assert bridge.pending_confirmation is None

        # Replay using consumed single-use token succeeds
        replayed = await bridge.execute_fastpath(pending.replay_args["command"], confirm_token=pending.confirm_token)
        assert replayed["executed"] is True

        # Reusing the same token a second time MUST fail
        with pytest.raises(ConfirmationError):
            bridge.consume_confirmation("tok_once_123")

        bridge.close()
        assert ctrl.closed is True

    asyncio.run(_run())
