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


class _FakeElementNotFoundError(RuntimeError):
    code = "element_not_found"


class _FakeStaleElementError(RuntimeError):
    code = "stale_element"


class FakeController:
    is_open = True
    serial = "3B157Q00CAX00000"
    ui_epoch = 7

    def __init__(self) -> None:
        self.closed = False
        self.tap_calls: list[dict[str, Any]] = []
        self.observe_calls: list[dict[str, Any]] = []
        self.plan_calls: list[dict[str, Any]] = []
        self.scroll_calls: list[dict[str, Any]] = []
        self.collect_calls: list[dict[str, Any]] = []
        self.roi_calls: list[dict[str, Any]] = []
        self.deeplink_calls: list[tuple[str, str, Any]] = []

    def open(self) -> "FakeController":
        return self

    def close(self, *, remove_auto_temps: bool = False) -> None:
        self.closed = True

    def observe(self, **kwargs: Any) -> Any:
        self.observe_calls.append(kwargs)

        class _Obs:
            screenshot = None

            def to_compact_dict(self, *, max_ui_chars: int = 4500, include_base64: bool = False) -> dict[str, Any]:
                return {"ui": {"ui_epoch": 7, "sparse": False, "elements": []}}

        return _Obs()

    def observe_roi(self, roi: list[float], **kwargs: Any) -> dict[str, Any]:
        self.roi_calls.append({"roi": roi, **kwargs})
        return {"ok": True, "ui_epoch": 7, "screenshot": {"inline_mime": "image/jpeg", "inline_base64": "RkFLRQ=="}}

    def tap(self, **kwargs: Any) -> dict[str, Any]:
        self.tap_calls.append(kwargs)
        if kwargs.get("text") == "找不到文字":
            raise _FakeElementNotFoundError("not found by text")
        if kwargs.get("ref") == 99:
            raise _FakeStaleElementError("stale ref #99")
        if kwargs.get("text") == "确认支付" and kwargs.get("confirm_token") != "tok_direct_1":
            raise FakeGuardBlockedError(
                "Payment button requires human confirmation",
                {
                    "confirm_token": "tok_direct_1",
                    "action_summary": "tap:text:确认支付",
                    "reasons": ["sensitive_keyword:确认支付"],
                    "risk_level": "critical",
                    "expires_in_sec": 60.0,
                    "screen_context": {"package": "com.eg.android.AlipayGphone"},
                },
            )
        return {"ok": True, "action": "tap", "point": [540, 1200], "ref": kwargs.get("ref"), "text": kwargs.get("text")}

    def run_plan(self, steps: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.plan_calls.append({"steps": steps, **kwargs})
        return {"ok": True, "completed_steps": len(steps)}

    def scroll_find(self, **kwargs: Any) -> dict[str, Any]:
        self.scroll_calls.append(kwargs)
        return {"ok": True, "found": True, "text": kwargs.get("text")}

    def collect_list(self, **kwargs: Any) -> dict[str, Any]:
        self.collect_calls.append(kwargs)
        return {"ok": True, "items": [{"text": "item1"}]}

    def open_deeplink(self, app: str, route: str, params: Any = None, **kwargs: Any) -> dict[str, Any]:
        self.deeplink_calls.append((app, route, params))
        return {"ok": True, "app": app, "route": route}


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


def test_phone_bridge_direct_hand_eye_hybrid_tap_guard_and_v030_primitives() -> None:
    async def _run() -> None:
        ctrl = FakeController()
        bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())

        # 1) Hybrid tap: text not found -> seamlessly falls back to ref and extracts tap_xy
        res = await bridge.execute_direct_tool("phone_tap", {"text": "找不到文字", "ref": 8})
        assert res["ok"] is True
        assert res["ref"] == 8
        assert res["tap_xy"] == [540, 1200]
        assert len(ctrl.tap_calls) == 2

        # 2) StaleElementError returns needs_frame_refresh=True
        stale = await bridge.execute_direct_tool("phone_tap", {"ref": 99})
        assert stale["ok"] is False
        assert stale["needs_frame_refresh"] is True

        # 3) Direct ActionGuard block -> single-use confirm_token -> replay succeeds
        blocked = await bridge.execute_direct_tool("phone_tap", {"text": "确认支付"})
        assert blocked["need_confirm"] is True
        assert blocked["confirmation"]["confirm_token"] == "tok_direct_1"
        pending = bridge.consume_confirmation("tok_direct_1")
        assert pending.source == "direct"
        replayed = await bridge.execute_direct_tool(
            pending.replay_kind,
            pending.replay_args,
            confirm_token=pending.confirm_token,
        )
        assert replayed["ok"] is True

        # 4) v0.3.0 slow-brain primitives: UI-tree first observe, ROI, plan, scroll_find, collect_list, deeplink
        meta, img = bridge.execute_phone_tool_sync("phone_observe", {})
        assert img is None
        assert ctrl.observe_calls[-1]["include_screenshot"] is False
        assert meta["ui"]["ui_epoch"] == 7

        roi_meta, roi_img = bridge.execute_phone_tool_sync("phone_observe_roi", {"roi": [0.1, 0.2, 0.9, 0.6]})
        assert roi_img == ("image/jpeg", "RkFLRQ==")
        assert "inline_base64" not in roi_meta.get("screenshot", {})

        plan_res, _ = bridge.execute_phone_tool_sync("phone_plan", {"steps": [{"op": "key", "key": "home"}]})
        assert plan_res["ok"] is True and len(ctrl.plan_calls) == 1

        sf_res, _ = bridge.execute_phone_tool_sync("phone_scroll_find", {"text": "电池", "tap_on_found": True})
        assert sf_res["found"] is True and ctrl.scroll_calls[-1]["tap_on_found"] is True

        cl_res, _ = bridge.execute_phone_tool_sync("phone_collect_list", {"max_pages": 2})
        assert cl_res["ok"] is True and ctrl.collect_calls[-1]["max_pages"] == 2

        dl_res, _ = bridge.execute_phone_tool_sync(
            "phone_app",
            {"action": "open_deeplink", "app": "bilibili", "route": "search", "params": {"query": "RK3576"}},
        )
        assert dl_res["ok"] is True
        assert ctrl.deeplink_calls[-1] == ("bilibili", "search", {"query": "RK3576"})

        bridge.close()

    asyncio.run(_run())
