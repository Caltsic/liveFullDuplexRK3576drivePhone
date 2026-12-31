"""Unit tests for `HeliumSlowBrain`: Keep-Alive HTTP reuse, thoughtSignature, Guard pause/resume, and preemption."""

from __future__ import annotations

import asyncio
import http.server
import json
import socketserver
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from tspi_live.config import SlowBrainConfig
from tspi_live.phone_bridge import PhoneBridge
from tspi_live.slow_brain import HeliumSlowBrain


class _GuardErr(RuntimeError):
    code = "confirmation_required"

    def __init__(self, confirmation: dict[str, Any]) -> None:
        super().__init__("Sensitive action blocked by ActionGuard")
        self.confirmation = confirmation


@dataclass
class _FakeState:
    package: str = "com.android.settings"

    def as_dict(self) -> dict[str, Any]:
        return {"screen_on": True, "locked": False, "package": self.package}


@dataclass
class _FakeCaps:
    model: str = "RMX5090"
    market_name: str = "realme GT7 Pro"
    sdk: int = 36


@dataclass
class _FakeShot:
    inline_base64: str = "AAAA"
    inline_mime: str = "image/jpeg"


@dataclass
class _FakeObs:
    screenshot: _FakeShot = field(default_factory=_FakeShot)

    def to_compact_dict(self, *, max_ui_chars: int = 4500, include_base64: bool = False) -> dict[str, Any]:
        return {"state": {"package": "com.eg.android.AlipayGphone"}, "ui": {"elements": [{"ref": 1, "text": "付款"}]}}


class _MockPhoneController:
    is_open = True
    serial = "3B157Q00CAX00000"

    def __init__(self) -> None:
        self.tap_tokens: list[str | None] = []

    def open(self):
        return self

    def close(self, *, remove_auto_temps: bool = False) -> None:
        return None

    def state(self, *, cancel_token: Any = None):
        return _FakeState()

    def capabilities(self, *, cancel_token: Any = None):
        return _FakeCaps()

    def observe(self, **kwargs: Any):
        return _FakeObs()

    def tap(self, **kwargs: Any) -> dict[str, Any]:
        tok = kwargs.get("confirm_token")
        self.tap_tokens.append(tok)
        if tok != "slow_tok_777":
            raise _GuardErr(
                {
                    "confirm_token": "slow_tok_777",
                    "action_summary": "tap:ref:1:付款",
                    "reasons": ["sensitive_keyword:付款"],
                    "risk_level": "critical",
                    "expires_in_sec": 60.0,
                    "screen_context": {"package": "com.eg.android.AlipayGphone"},
                }
            )
        return {"ok": True, "action": "tap", "ref": kwargs.get("ref")}


class _MockFastPath:
    def execute(self, command: str, **kwargs: Any):
        raise AssertionError("not used")


class _KeepAliveMockServer:
    def __init__(self, responses: list[dict[str, Any]], *, delay_sec: float = 0.0) -> None:
        self.responses = list(responses)
        self.delay_sec = delay_sec
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                with outer._lock:
                    outer.requests.append((self.path, body))
                    idx = len(outer.requests) - 1
                    resp_obj = outer.responses[min(idx, len(outer.responses) - 1)]
                if outer.delay_sec > 0:
                    time.sleep(outer.delay_sec)
                data = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(data)

        class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self) -> "_KeepAliveMockServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_slow_brain_keep_alive_guard_pause_and_resume() -> None:
    # Step 1: call phone_observe (with thoughtSignature!)
    # Step 2: call phone_tap(ref=1) -> triggers GuardBlockedError pause!
    # Step 3 (after resume with confirm_token): return final spoken summary!
    responses = [
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "thoughtSignature": "sig_step_1",
                                "functionCall": {"id": "c1", "name": "phone_observe", "args": {"include_screenshot": True}},
                            }
                        ],
                    }
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "thoughtSignature": "sig_step_2",
                                "functionCall": {"id": "c2", "name": "phone_tap", "args": {"ref": 1}},
                            }
                        ],
                    }
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "已经按照你的确认点击了付款按钮。"}],
                    }
                }
            ]
        },
    ]

    srv = _KeepAliveMockServer(responses).start()
    try:
        ctrl = _MockPhoneController()
        bridge = PhoneBridge(controller=ctrl, fastpath=_MockFastPath())
        cfg = SlowBrainConfig(
            base_url=f"http://127.0.0.1:{srv.port}",
            api_key="test-key",
            model_low="gemini-helium-low",
            model_medium="gemini-helium-medium",
        )
        brain = HeliumSlowBrain(cfg, bridge)

        res1 = asyncio.run(brain.run_task("点击付款按钮", complexity="complex"))
        assert res1.status == "need_confirm"
        assert res1.model == "gemini-helium-medium"
        assert res1.confirmation is not None
        assert res1.confirmation.confirm_token == "slow_tok_777"
        assert brain.has_paused_task("slow_tok_777") is True

        # Verify thoughtSignature & inlineData screenshot were preserved in step 2 request!
        assert srv.requests[0][0] == "/v1beta/models/gemini-helium-medium:generateContent"
        step2_contents = srv.requests[1][1]["contents"]
        assert step2_contents[1]["parts"][0]["thoughtSignature"] == "sig_step_1"
        assert any("inlineData" in p for p in step2_contents[2]["parts"])

        # Resume after explicit user confirmation with single-use token
        pending = bridge.consume_confirmation("slow_tok_777")
        res2 = asyncio.run(brain.resume_after_confirmation(pending.confirm_token))
        assert res2.status == "completed"
        assert "付款" in res2.summary
        assert ctrl.tap_tokens == [None, "slow_tok_777"]

        # Verify HTTP/1.1 Keep-Alive reused a SINGLE TCP connection across all 3 requests!
        http_client = brain._get_http()
        assert http_client.request_count == 3
        assert http_client.connection_creations == 1

        brain.close()
        bridge.close()
    finally:
        srv.stop()


def test_slow_brain_preempts_inflight_http_request_immediately() -> None:
    srv = _KeepAliveMockServer(
        [{"candidates": [{"content": {"role": "model", "parts": [{"text": "late"}]}}]}],
        delay_sec=3.0,
    ).start()
    try:
        ctrl = _MockPhoneController()
        bridge = PhoneBridge(controller=ctrl, fastpath=_MockFastPath())
        cfg = SlowBrainConfig(base_url=f"http://127.0.0.1:{srv.port}", api_key="test-key")
        brain = HeliumSlowBrain(cfg, bridge)

        async def _run() -> None:
            tok = bridge.tasks.begin_task("slow_cancel_test")
            task = asyncio.create_task(brain.run_task("慢任务", cancel_token=tok))
            await asyncio.sleep(0.15)
            t0 = time.perf_counter()
            bridge.interrupt("user_stop")
            res = await task
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status == "cancelled"
            assert elapsed_ms < 500.0  # aborted long before the 3.0s server delay!

        asyncio.run(_run())
        brain.close()
        bridge.close()
    finally:
        srv.stop()


def test_slow_brain_plan_and_scroll_find_guard_resume_regressions() -> None:
    """Regression for H2: phone_plan resumes from failed_step_index without re-running prior steps, and phone_scroll_find resumes tap without re-scrolling."""

    class _PlanScrollCtrl(_MockPhoneController):
        def __init__(self) -> None:
            super().__init__()
            self.plan_runs: list[list[dict[str, Any]]] = []
            self.scroll_calls: list[dict[str, Any]] = []
            self.tap_calls: list[dict[str, Any]] = []

        def run_plan(self, steps: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.plan_runs.append(list(steps))
            if len(self.plan_runs) == 1:
                raise _GuardErr(
                    {
                        "confirm_token": "plan_tok_1",
                        "action_summary": "plan:step1:tap",
                        "reasons": ["sensitive_keyword:付款"],
                        "risk_level": "critical",
                        "expires_in_sec": 60.0,
                        "failed_step_index": 1,
                        "completed_steps": 1,
                    }
                )
            return {"ok": True, "completed_steps": len(steps)}

        def scroll_find(self, **kwargs: Any) -> dict[str, Any]:
            self.scroll_calls.append(dict(kwargs))
            return {"ok": True, "found": True, "ui_epoch": 5, "element": {"ref": 9, "text": "确认支付"}}

        def tap(self, **kwargs: Any) -> dict[str, Any]:
            self.tap_calls.append(dict(kwargs))
            tok = kwargs.get("confirm_token")
            if kwargs.get("text") == "付款" and tok != "plan_tok_1":
                raise _GuardErr({"confirm_token": "plan_tok_1", "action_summary": "tap:付款", "reasons": ["pay"], "risk_level": "critical", "expires_in_sec": 60.0})
            if kwargs.get("ref") == 9 and tok != "scroll_tok_9":
                raise _GuardErr({"confirm_token": "scroll_tok_9", "action_summary": "tap:ref:9", "reasons": ["pay"], "risk_level": "critical", "expires_in_sec": 60.0})
            return {"ok": True, "action": "tap", "x": 500, "y": 1000}

    responses = [
        # 1) phone_plan with 3 steps -> blocks at step 1
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "id": "p1",
                                    "name": "phone_plan",
                                    "args": {
                                        "steps": [
                                            {"op": "key", "key": "home"},
                                            {"op": "tap", "text": "付款"},
                                            {"op": "key", "key": "back"},
                                        ]
                                    },
                                }
                            }
                        ],
                    }
                }
            ]
        },
        # 2) phone_scroll_find(tap_on_found=True) -> finds ref 9, tap blocks
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "id": "sf1",
                                    "name": "phone_scroll_find",
                                    "args": {"text": "确认支付", "tap_on_found": True},
                                }
                            }
                        ],
                    }
                }
            ]
        },
        # 3) Done
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "两步敏感操作均已完成。"}]}}]},
    ]

    srv = _KeepAliveMockServer(responses).start()
    try:
        ctrl = _PlanScrollCtrl()
        bridge = PhoneBridge(controller=ctrl, fastpath=_MockFastPath())
        cfg = SlowBrainConfig(base_url=f"http://127.0.0.1:{srv.port}", api_key="test-key")
        brain = HeliumSlowBrain(cfg, bridge)

        # Block 1: phone_plan step 1
        r1 = asyncio.run(brain.run_task("执行计划并滚动点击"))
        assert r1.status == "need_confirm"
        assert r1.confirmation is not None and r1.confirmation.confirm_token == "plan_tok_1"

        # Approve plan_tok_1 -> replays step 1 with token, runs tail step 2 ONLY, then calls scroll_find and blocks on ref=9!
        p1 = bridge.consume_confirmation("plan_tok_1")
        r2 = asyncio.run(brain.resume_after_confirmation(p1.confirm_token))
        assert r2.status == "need_confirm"
        assert r2.confirmation is not None and r2.confirmation.confirm_token == "scroll_tok_9"
        assert ctrl.plan_runs[-1] == [{"op": "key", "key": "back"}]  # step 0 NEVER re-ran!
        assert len(ctrl.scroll_calls) == 1

        # Approve scroll_tok_9 -> replays ONLY ctrl.tap(ref=9, expected_epoch=5, confirm_token="scroll_tok_9") with ZERO re-scroll!
        p2 = bridge.consume_confirmation("scroll_tok_9")
        r3 = asyncio.run(brain.resume_after_confirmation(p2.confirm_token))
        assert r3.status == "completed"
        assert len(ctrl.scroll_calls) == 1  # ZERO re-scroll!
        assert ctrl.tap_calls[-1]["ref"] == 9
        assert ctrl.tap_calls[-1]["expected_epoch"] == 5
        assert ctrl.tap_calls[-1]["confirm_token"] == "scroll_tok_9"

        brain.close()
        bridge.close()
    finally:
        srv.stop()
