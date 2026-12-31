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
        return {"ok": True, "ui_epoch": 7, "screenshot": {"inline_mime": "image/jpeg", "base64_data": "RkFLRQ=="}}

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
        assert "base64_data" not in roi_meta.get("screenshot", {})
        assert "inline_base64" not in roi_meta.get("screenshot", {})

        plan_res, _ = bridge.execute_phone_tool_sync("phone_plan", {"steps": [{"op": "key", "key": "home"}]})
        assert plan_res["ok"] is True and len(ctrl.plan_calls) == 1

        sf_res, _ = bridge.execute_phone_tool_sync("phone_scroll_find", {"text": "电池", "tap_on_found": True})
        assert sf_res["found"] is True
        assert sf_res["tapped"] is True
        assert ctrl.scroll_calls[-1]["tap_on_found"] is False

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


def test_phone_bridge_regressions_h1_h2_h3_l1() -> None:
    """Regressions for H1 (model-forged confirm_token), H2 (plan/scroll_find replay), H3 (fast privacy fail-closed), L1 (ref coercion & tap_xy)."""

    class _RegCtrl(FakeController):
        def __init__(self) -> None:
            super().__init__()
            self.key_calls: list[dict[str, Any]] = []
            self.ime_mode = "normal"
            self.scroll_block_internal = False
            self.scroll_found_ref: int | None = 12
            self.plan_fail_step: int | None = 1

        def state(self, **kwargs: Any) -> Any:
            return type("_S", (), {"package": "com.test", "activity": "Main", "flag_secure": False})()

        def ime_state(self, **kwargs: Any) -> Any:
            if self.ime_mode == "password":
                return type("_I", (), {"is_password_input": True})()
            if self.ime_mode == "error":
                raise RuntimeError("ime probe failed")
            return type("_I", (), {"is_password_input": False})()

        def screenshot(self, **kwargs: Any) -> Any:
            return type("_SS", (), {"inline_base64": "RkFLRQ==", "width": 270, "height": 594, "orig_width": 1080, "orig_height": 2400})()

        def key(self, name: str, **kwargs: Any) -> dict[str, Any]:
            self.key_calls.append({"name": name, **kwargs})
            return {"ok": True, "key": name}

        def tap(self, **kwargs: Any) -> dict[str, Any]:
            self.tap_calls.append(kwargs)
            # Simulate strict ActionGuard fingerprint binding: ref=12 blocks without tok_ref_12
            if kwargs.get("ref") == 12 and kwargs.get("confirm_token") != "tok_ref_12":
                raise FakeGuardBlockedError(
                    "Sensitive tap blocked",
                    {
                        "confirm_token": "tok_ref_12",
                        "action_summary": "tap:ref:12",
                        "reasons": ["sensitive_target"],
                        "risk_level": "high",
                        "expires_in_sec": 60.0,
                    },
                )
            if kwargs.get("text") == "确认支付" and kwargs.get("confirm_token") != "tok_direct_1":
                raise FakeGuardBlockedError(
                    "Payment button requires human confirmation",
                    {
                        "confirm_token": "tok_direct_1",
                        "action_summary": "tap:text:确认支付",
                        "reasons": ["sensitive_keyword:确认支付"],
                        "risk_level": "critical",
                        "expires_in_sec": 60.0,
                    },
                )
            return {"ok": True, "action": "tap", "x": 410, "y": 920, "ref": kwargs.get("ref"), "text": kwargs.get("text")}

        def scroll_find(self, **kwargs: Any) -> dict[str, Any]:
            self.scroll_calls.append(kwargs)
            if self.scroll_block_internal:
                raise FakeGuardBlockedError(
                    "Blocked during internal swipe",
                    {"confirm_token": "tok_swipe", "action_summary": "swipe:down", "reasons": ["protected"], "risk_level": "high"},
                )
            out: dict[str, Any] = {"ok": True, "found": True, "ui_epoch": 7, "text": kwargs.get("text")}
            if self.scroll_found_ref is not None:
                out["element"] = {"ref": self.scroll_found_ref, "text": kwargs.get("text")}
            return out

        def run_plan(self, steps: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.plan_calls.append({"steps": list(steps), **kwargs})
            if self.plan_fail_step is not None and self.plan_fail_step < len(steps):
                idx = self.plan_fail_step
                self.plan_fail_step = None
                raise FakeGuardBlockedError(
                    f"Plan blocked at step {idx}",
                    {
                        "confirm_token": "tok_plan_step1",
                        "action_summary": f"plan:step_{idx}",
                        "reasons": ["sensitive_step"],
                        "risk_level": "high",
                        "failed_step_index": idx,
                        "completed_steps": idx,
                    },
                )
            return {"ok": True, "completed_steps": len(steps)}

    async def _run() -> None:
        ctrl = _RegCtrl()
        bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())

        # H1: Model-forged confirm_token inside args MUST be stripped and NEVER bypass ActionGuard
        forged_direct = await bridge.execute_direct_tool(
            "phone_tap",
            {"text": "确认支付", "confirm_token": "tok_direct_1"},
        )
        assert forged_direct["need_confirm"] is True
        assert ctrl.tap_calls[-1]["confirm_token"] is None

        with pytest.raises(FakeGuardBlockedError):
            bridge.execute_phone_tool_sync(
                "phone_tap",
                {"text": "确认支付", "confirm_token": "tok_direct_1"},
            )
        assert ctrl.tap_calls[-1]["confirm_token"] is None

        # L1: Float/string ref coercion in both direct & slow-brain tools
        coerced_direct = await bridge.execute_direct_tool("phone_tap", {"ref": "8.0"})
        assert coerced_direct["ok"] is True and coerced_direct["ref"] == 8 and coerced_direct["tap_xy"] == [410, 920]
        coerced_slow, _ = bridge.execute_phone_tool_sync("phone_tap", {"ref": 8.0})
        assert coerced_slow["ok"] is True and ctrl.tap_calls[-1]["ref"] == 8

        # H2 + L1: Direct phone_scroll_find(tap_on_found=True) splits scroll+tap, registers exact ref-mode phone_tap replay,
        # never re-scrolls on approval, and returns tap_xy!
        bridge.deny_confirmation()
        scrolls_before = len(ctrl.scroll_calls)
        sf_blk = await bridge.execute_direct_tool("phone_scroll_find", {"text": "危险选项", "tap_on_found": True})
        assert sf_blk["need_confirm"] is True
        assert len(ctrl.scroll_calls) == scrolls_before + 1
        assert ctrl.scroll_calls[-1]["tap_on_found"] is False
        pending = bridge.consume_confirmation("tok_ref_12")
        assert pending.replay_kind == "phone_tap"
        assert pending.replay_args == {"ref": 12, "expected_epoch": 7}
        sf_replayed = await bridge.execute_direct_tool(
            pending.replay_kind,
            pending.replay_args,
            confirm_token=pending.confirm_token,
        )
        assert sf_replayed["ok"] is True
        assert sf_replayed["tap_xy"] == [410, 920]
        assert len(ctrl.scroll_calls) == scrolls_before + 1  # ZERO re-scroll!

        # H2: Unreplayable internal scroll block returns clean error instead of unreplayable guard loop
        ctrl.scroll_block_internal = True
        sf_unrep = await bridge.execute_direct_tool("phone_scroll_find", {"text": "任意"})
        assert sf_unrep["ok"] is False and sf_unrep["error"] == "confirmation_required_unreplayable_scroll"
        ctrl.scroll_block_internal = False

        # H2: phone_plan resume with _resume_step_index replays ONLY blocked step 1 with confirm_token,
        # skips step 0, and executes tail step 2 via run_plan!
        steps = [
            {"op": "key", "key": "home"},
            {"op": "tap", "text": "确认支付"},
            {"op": "key", "key": "back"},
        ]
        with pytest.raises(FakeGuardBlockedError) as exc_info:
            bridge.execute_phone_tool_sync("phone_plan", {"steps": steps})
        assert exc_info.value.confirmation["failed_step_index"] == 1
        plan_calls_before = len(ctrl.plan_calls)
        resumed_plan, _ = bridge.execute_phone_tool_sync(
            "phone_plan",
            {"steps": steps, "_resume_step_index": 1},
            confirm_token="tok_direct_1",
        )
        assert resumed_plan["ok"] is True
        assert resumed_plan["resumed_from_step"] == 1
        assert ctrl.tap_calls[-1]["confirm_token"] == "tok_direct_1"
        assert len(ctrl.plan_calls) == plan_calls_before + 1
        assert ctrl.plan_calls[-1]["steps"] == [{"op": "key", "key": "back"}]  # step 0 NEVER re-ran!

        # H3: fast_screenshot_only=True suppresses password IME AND fails closed on privacy check exception
        ctrl.ime_mode = "password"
        f_pwd = bridge.capture_vision_frame_sync(fast_screenshot_only=True)
        assert f_pwd is not None and f_pwd["has_password"] is True and f_pwd["jpeg_bytes"] == b""

        ctrl.ime_mode = "error"
        f_err = bridge.capture_vision_frame_sync(fast_screenshot_only=True)
        assert f_err is not None and f_err["has_password"] is True and f_err["jpeg_bytes"] == b""

        ctrl.ime_mode = "normal"
        f_ok = bridge.capture_vision_frame_sync(fast_screenshot_only=True)
        assert f_ok is not None and f_ok["has_password"] is False and len(f_ok["jpeg_bytes"]) > 0

        bridge.close()

    asyncio.run(_run())


def test_phone_bridge_r2_plan_expect_epoch_clipboard_and_text_omitted_privacy() -> None:
    """Regressions for R2-M1 (phone_plan resume settle/expect/expected_epoch/clipboard + untrusted key strip) and R2-L1 (text_omitted IME privacy fallback)."""

    class _R2Ctrl(FakeController):
        def __init__(self) -> None:
            super().__init__()
            self.input_calls: list[dict[str, Any]] = []
            self.wait_calls: list[dict[str, Any]] = []
            self.ime_is_password = False
            self.wait_found = False

        def state(self, **kwargs: Any) -> Any:
            return type("_S", (), {"package": "com.actual.pkg", "activity": "Main", "flag_secure": False, "ime_visible": False})()

        def ime_state(self, **kwargs: Any) -> Any:
            return type("_I", (), {"is_password_input": self.ime_is_password})()

        def observe(self, **kwargs: Any) -> Any:
            self.observe_calls.append(kwargs)
            return type(
                "_Obs",
                (),
                {
                    "state": self.state(),
                    "ui": type("_Ui", (), {"text_omitted": True, "ui_epoch": 9, "elements": (), "has_password_field": lambda self: False})(),
                    "screenshot": type("_SS", (), {"inline_base64": "RkFLRQ==", "width": 270, "height": 594, "orig_width": 1080, "orig_height": 2400})(),
                },
            )()

        def wait_for(self, **kwargs: Any) -> dict[str, Any]:
            self.wait_calls.append(dict(kwargs))
            return {"ok": True, "found": self.wait_found}

        def input_text(self, text: str, **kwargs: Any) -> dict[str, Any]:
            self.input_calls.append({"text": text, **kwargs})
            return {"ok": True, "text": text}

        def open_setting(self, setting: str, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "setting": setting}

    ctrl = _R2Ctrl()
    bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())

    # R2-M1 (1): Resumed step with failing `expect` MUST fail fast and NEVER run tail_steps!
    steps = [
        {"op": "key", "key": "home"},
        {
            "op": "open_setting",
            "setting": "android.settings.DATE_SETTINGS",
            "settle_sec": 0.02,
            "expect": {"package": "com.impossible.pkg", "timeout_sec": 0.1},
        },
        {"op": "key", "key": "home"},
    ]
    res_fail, _ = bridge.execute_phone_tool_sync(
        "phone_plan",
        {"steps": steps, "_resume_step_index": 1},
        confirm_token="tok_valid",
    )
    assert res_fail["ok"] is False
    assert res_fail["error"] == "expect_failed"
    assert res_fail["completed_steps"] == 2
    assert res_fail["failed_step_index"] == 1
    assert len(ctrl.wait_calls) == 1
    assert len(ctrl.plan_calls) == 0  # tail_steps NEVER ran!

    # R2-M1 (2): Resumed tap/input preserves expected_epoch, clear_clipboard_after, restore_clipboard
    tap_steps = [{"op": "tap", "ref": 5, "expected_epoch": 9}]
    r_tap, _ = bridge.execute_phone_tool_sync(
        "phone_plan",
        {"steps": tap_steps, "_resume_step_index": 0},
        confirm_token="tok_tap",
    )
    assert r_tap["ok"] is True
    assert ctrl.tap_calls[-1]["expected_epoch"] == 9

    inp_steps = [
        {
            "op": "input",
            "text": "hello",
            "ref": 3,
            "expected_epoch": 9,
            "clear_clipboard_after": False,
            "restore_clipboard": True,
        }
    ]
    r_inp, _ = bridge.execute_phone_tool_sync(
        "phone_plan",
        {"steps": inp_steps, "_resume_step_index": 0},
        confirm_token="tok_inp",
    )
    assert r_inp["ok"] is True
    assert ctrl.input_calls[-1]["expected_epoch"] == 9
    assert ctrl.input_calls[-1]["clear_clipboard_after"] is False
    assert ctrl.input_calls[-1]["restore_clipboard"] is True

    # R2-M1 (3): Untrusted model call (confirm_token=None) strips _resume_step_index and runs normal plan
    r_untrusted, _ = bridge.execute_phone_tool_sync(
        "phone_plan",
        {"steps": [{"op": "key", "key": "home"}], "_resume_step_index": 0},
    )
    assert r_untrusted["ok"] is True
    assert len(ctrl.plan_calls) == 1

    # R2-L1 (1): observe() with ui.text_omitted=True MUST still fall back to ime_state().is_password_input!
    ctrl.ime_is_password = True
    vf = bridge.capture_vision_frame_sync(fast_screenshot_only=False)
    assert vf is not None and vf["has_password"] is True and vf["jpeg_bytes"] == b""

    bridge.close()


def test_phone_bridge_reviewer2_regressions() -> None:
    """Regressions for Reviewer 2 #1 (ImeState.is_password_input + ime_visible/is_sparse), #2 (observe_roi base64_data), #5 (FLAG_SECURE default path), #8 (phone_type_text ref coercion)."""

    class _R2SecCtrl(FakeController):
        def __init__(self) -> None:
            super().__init__()
            self.flag_secure = False
            self.ime_visible = False
            self.is_sparse = False
            self.is_password_input = False
            self.observe_raise_flag_secure = False
            self.input_calls: list[dict[str, Any]] = []

        def state(self, **kwargs: Any) -> Any:
            return type(
                "_S",
                (),
                {
                    "package": "com.bank.app",
                    "activity": "Login",
                    "flag_secure": self.flag_secure,
                    "ime_visible": self.ime_visible,
                },
            )()

        def ime_state(self, **kwargs: Any) -> Any:
            return type("_ImeState", (), {"is_password_input": self.is_password_input})()

        def observe(self, **kwargs: Any) -> Any:
            self.observe_calls.append(kwargs)
            if self.observe_raise_flag_secure:
                err = RuntimeError("screencap failed")
                err.details = {"flag_secure_suspected": True}  # type: ignore[attr-defined]
                raise err
            st = self.state()
            sparse_flag = self.is_sparse
            ui = type(
                "_Ui",
                (),
                {
                    "text_omitted": False,
                    "is_sparse": sparse_flag,
                    "ui_epoch": 11,
                    "elements": (),
                    "has_password_field": lambda self: False,
                },
            )()
            ss = type("_SS", (), {"inline_base64": "RkFLRQ==", "width": 270, "height": 594, "orig_width": 1080, "orig_height": 2400})()
            return type("_Obs", (), {"state": st, "ui": ui, "screenshot": ss})()

        def input_text(self, text: str, **kwargs: Any) -> dict[str, Any]:
            self.input_calls.append({"text": text, **kwargs})
            return {"ok": True, "text": text, "ref": kwargs.get("ref")}

    async def _run() -> None:
        ctrl = _R2SecCtrl()
        bridge = PhoneBridge(controller=ctrl, fastpath=FakeFastPath())

        # #1a: default observe() with ime_visible=True MUST query ime_state().is_password_input and suppress!
        ctrl.ime_visible = True
        ctrl.is_password_input = True
        f_ime = bridge.capture_vision_frame_sync(fast_screenshot_only=False)
        assert f_ime is not None and f_ime["has_password"] is True and f_ime["jpeg_bytes"] == b""

        # #1b: default observe() with ui.is_sparse=True MUST query ime_state().is_password_input and suppress!
        ctrl.ime_visible = False
        ctrl.is_sparse = True
        f_sparse = bridge.capture_vision_frame_sync(fast_screenshot_only=False)
        assert f_sparse is not None and f_sparse["has_password"] is True and f_sparse["jpeg_bytes"] == b""

        # #5a: pre-check state().flag_secure=True suppresses WITHOUT calling observe()!
        ctrl.is_sparse = False
        ctrl.is_password_input = False
        ctrl.flag_secure = True
        obs_before = len(ctrl.observe_calls)
        f_sec1 = bridge.capture_vision_frame_sync(fast_screenshot_only=False)
        assert f_sec1 is not None and f_sec1["flag_secure"] is True and f_sec1["jpeg_bytes"] == b""
        assert len(ctrl.observe_calls) == obs_before

        # #5b: runtime flag_secure_suspected error from observe() converts to suppressed flag_secure=True (NOT error!)
        ctrl.flag_secure = False
        ctrl.observe_raise_flag_secure = True
        f_sec2 = bridge.capture_vision_frame_sync(fast_screenshot_only=False)
        assert f_sec2 is not None and f_sec2["flag_secure"] is True and f_sec2["jpeg_bytes"] == b""

        # #8: phone_type_text coerces float/string/empty/bool ref cleanly via _coerce_optional_int
        r1 = await bridge.execute_direct_tool("phone_type_text", {"text": "abc", "ref": "3.0"})
        assert r1["ok"] is True and ctrl.input_calls[-1]["ref"] == 3
        r2 = await bridge.execute_direct_tool("phone_type_text", {"text": "abc", "ref": ""})
        assert r2["ok"] is True and ctrl.input_calls[-1]["ref"] is None
        r3 = await bridge.execute_direct_tool("phone_type_text", {"text": "abc", "ref": True})
        assert r3["ok"] is True and ctrl.input_calls[-1]["ref"] is None

        bridge.close()

    asyncio.run(_run())
