"""In-process persistent bridge to Stage-1 `tspi_phone` SDK (zero CLI subprocess spawn).

Responsibilities:
- Owns a warm `PhoneController`, `FastPathRouter`, and `TaskController`.
- Preserves Stage-1 anti-emulator isolation, non-root `lckfb` execution, and `ActionGuard`.
- Implements the single-use `PendingConfirmation` state machine for `GuardBlockedError`
  (NEVER disables or auto-bypasses `ActionGuard`).
- Exposes lock-free `< 2 ms` `interrupt()` via `TaskController.interrupt()`.
- Provides strictly optional, decoupled lazy access to `tspi_cam`.
"""

from __future__ import annotations

import asyncio
import secrets
import threading
import time
from typing import Any, Callable

from .events import PendingConfirmation
from .exceptions import ConfirmationError, LiveError

# Compact preloaded Gemini functionDeclarations matching `tspi_phone`'s public SDK
SLOW_BRAIN_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "phone_status",
        "description": "Fast read-only screen state: on/off, locked, foreground package/activity, flag_secure, resolution; optional battery/wifi/bt/volume.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_sysinfo": {"type": "BOOLEAN", "description": "Include battery, Wi-Fi, Bluetooth, and media volume."},
            },
        },
    },
    {
        "name": "phone_observe",
        "description": "Unified low-context perception: screen state + #ref interactive UI elements + downscaled JPEG screenshot (<=96KiB). Prefer #ref for taps/inputs.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_screenshot": {"type": "BOOLEAN", "description": "Capture downscaled JPEG screenshot (default true)."},
                "ui_mode": {"type": "STRING", "enum": ["auto", "full", "fast", "none"], "description": "UI hierarchy mode (default auto)."},
                "max_nodes": {"type": "INTEGER", "description": "Max pruned UI elements (default 60)."},
                "force_refresh": {"type": "BOOLEAN", "description": "Bypass UI cache."},
                "annotate_som": {"type": "BOOLEAN", "description": "Overlay #ref boxes on screenshot for dense visual UIs."},
            },
        },
    },
    {
        "name": "phone_tap",
        "description": "Tap, double-tap, or long-press by #ref, text/desc/res_id locator, or (x,y) coordinates (pixel or normalized 0..1). Guard-checked.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "ref": {"type": "INTEGER", "description": "Element #ref from last phone_observe."},
                "text": {"type": "STRING", "description": "Visible text or content-desc substring."},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "exact": {"type": "BOOLEAN"},
                "x": {"type": "NUMBER"},
                "y": {"type": "NUMBER"},
                "normalized": {"type": "BOOLEAN", "description": "Interpret (x,y) in [0,1] ratio."},
                "double_tap": {"type": "BOOLEAN"},
                "long_press_ms": {"type": "INTEGER"},
            },
        },
    },
    {
        "name": "phone_swipe",
        "description": "Scroll by direction (up|down|left|right), swipe (x1,y1)->(x2,y2), or drag-and-drop (drag=true). Guard-checked.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "direction": {"type": "STRING", "enum": ["up", "down", "left", "right"]},
                "x1": {"type": "NUMBER"},
                "y1": {"type": "NUMBER"},
                "x2": {"type": "NUMBER"},
                "y2": {"type": "NUMBER"},
                "normalized": {"type": "BOOLEAN"},
                "drag": {"type": "BOOLEAN"},
                "distance_ratio": {"type": "NUMBER"},
                "duration_ms": {"type": "INTEGER"},
            },
        },
    },
    {
        "name": "phone_input",
        "description": "Input Chinese, Unicode, Emoji, or ASCII text into focused field or target ref/locator. Guard-checked.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {"type": "STRING", "description": "Text to input."},
                "ref": {"type": "INTEGER", "description": "Optional #ref of input box to focus first."},
                "locator_text": {"type": "STRING"},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "clear_first": {"type": "BOOLEAN"},
                "submit": {"type": "BOOLEAN", "description": "Press Enter after input."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "phone_key",
        "description": "Press a single Android key (home|back|enter|volume_up|volume_down|wake|sleep|...) or multi-key chord (keys=['ctrl','a']).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "key": {"type": "STRING"},
                "keys": {"type": "ARRAY", "items": {"type": "STRING"}},
                "long_press": {"type": "BOOLEAN"},
            },
        },
    },
    {
        "name": "phone_clipboard",
        "description": "Read, write, or clear Android primary clipboard. Guard-checked on sensitive screens.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {"type": "STRING", "enum": ["get", "set", "clear"]},
                "text": {"type": "STRING"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "phone_app",
        "description": "Launch/stop/list apps, open URL/deep-link, open Android Settings (wifi|bluetooth|display|...), global search, or statusbar.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "enum": ["launch", "stop", "list", "open_url", "open_setting", "open_search", "statusbar"],
                },
                "app": {"type": "STRING"},
                "url": {"type": "STRING"},
                "setting": {"type": "STRING"},
                "package": {"type": "STRING"},
                "panel": {"type": "STRING", "enum": ["notifications", "settings", "collapse"]},
                "query": {"type": "STRING"},
                "third_party_only": {"type": "BOOLEAN"},
                "limit": {"type": "INTEGER"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "phone_wait",
        "description": "Interruptibly wait for foreground package and/or UI text/element match.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "package": {"type": "STRING"},
                "text": {"type": "STRING"},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "exact": {"type": "BOOLEAN"},
                "timeout_sec": {"type": "NUMBER"},
            },
        },
    },
]


def is_guard_blocked_exception(exc: BaseException) -> bool:
    """Detect `tspi_phone.GuardBlockedError` (or compatible duck-typed guard error)."""
    return getattr(exc, "code", "") == "confirmation_required" and isinstance(
        getattr(exc, "confirmation", None), dict
    )


def is_task_cancelled_exception(exc: BaseException) -> bool:
    """Detect `tspi_phone.TaskCancelledError` (or compatible cancellation error)."""
    return getattr(exc, "code", "") == "task_cancelled" or isinstance(exc, asyncio.CancelledError)


class _FallbackCancellationToken:
    """Minimal compatible cancellation token when `tspi_phone` is not installed (unit tests)."""

    def __init__(self, *, task_id: str = "", name: str = "") -> None:
        self.task_id = task_id or f"task_{secrets.token_hex(4)}"
        self.name = name
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = ""
        self._next_handle = 1
        self._hooks: dict[int, Callable[[], None]] = {}

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def check(self) -> None:
        if self._event.is_set():
            raise LiveError(f"Task {self.task_id} cancelled: {self.reason}", code="task_cancelled")

    def register_cancel_hook(self, cb: Callable[[], None]) -> int:
        fire_now = False
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            if self._event.is_set():
                fire_now = True
            else:
                self._hooks[h] = cb
        if fire_now:
            try:
                cb()
            except Exception:
                pass
        return h

    def unregister_cancel_hook(self, handle: int) -> None:
        with self._lock:
            self._hooks.pop(handle, None)

    def cancel(self, reason: str = "cancelled") -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason
            self._event.set()
            cbs = list(self._hooks.values())
            self._hooks.clear()
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass
        return True


class _FallbackTaskController:
    """Minimal compatible TaskController used only when `tspi_phone` is not installed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: _FallbackCancellationToken | None = None
        self._active_name = ""
        self._started = 0.0
        self._listeners: list[Callable[[Any], None]] = []

    def add_listener(self, fn: Callable[[Any], None]) -> None:
        with self._lock:
            if fn not in self._listeners:
                self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[Any], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    @property
    def active_task(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active is None:
                return None
            return {
                "task_id": self._active.task_id,
                "name": self._active_name,
                "cancelled": self._active.is_cancelled,
                "elapsed_sec": round(max(0.0, time.monotonic() - self._started), 3),
            }

    def begin_task(self, name: str, *, preempt_current: bool = True) -> _FallbackCancellationToken:
        prev: _FallbackCancellationToken | None = None
        tok = _FallbackCancellationToken(name=name)
        with self._lock:
            if preempt_current and self._active is not None and not self._active.is_cancelled:
                prev = self._active
            self._active = tok
            self._active_name = name
            self._started = time.monotonic()
        if prev is not None:
            prev.cancel(f"preempted_by:{name}")
        return tok

    def interrupt(self, reason: str = "user_interrupt") -> bool:
        with self._lock:
            tok = self._active
        if tok is None:
            return False
        return tok.cancel(reason=reason)

    def finish_task(self, token: Any, *, status: str = "completed", detail: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._active is token:
                self._active = None
                self._active_name = ""
                self._started = 0.0


def _create_default_task_controller() -> Any:
    try:
        from tspi_phone import TaskController

        return TaskController()
    except ImportError:
        return _FallbackTaskController()


class PhoneBridge:
    """Thread-safe, warm, in-process bridge wrapping `tspi_phone` public Python SDK."""

    def __init__(
        self,
        *,
        serial: str | None = None,
        controller: Any | None = None,
        fastpath: Any | None = None,
        task_controller: Any | None = None,
        enable_camera: bool = False,
    ) -> None:
        self._serial = serial
        self._controller = controller
        self._fastpath = fastpath
        self.tasks = task_controller if task_controller is not None else _create_default_task_controller()
        self.enable_camera = enable_camera

        self._init_lock = threading.Lock()
        self._confirm_lock = threading.Lock()
        self._pending_confirmation: PendingConfirmation | None = None
        self._closed = False

    def _ensure_ready(self) -> tuple[Any, Any]:
        if self._closed:
            raise LiveError("PhoneBridge is closed", code="bridge_closed")
        if self._controller is not None and self._fastpath is not None:
            if hasattr(self._controller, "is_open") and not self._controller.is_open:
                self._controller.open()
            return self._controller, self._fastpath

        with self._init_lock:
            if self._controller is None:
                try:
                    from tspi_phone import PhoneConfig, PhoneController
                except ImportError as exc:
                    raise LiveError(
                        "Stage-1 SDK `tspi_phone` is not installed in this Python environment.",
                        code="tspi_phone_missing",
                    ) from exc
                cfg = PhoneConfig(serial=self._serial)
                ctrl = PhoneController(cfg)
                ctrl.open()
                self._controller = ctrl
            elif hasattr(self._controller, "is_open") and not self._controller.is_open:
                self._controller.open()

            if self._fastpath is None:
                try:
                    from tspi_phone import FastPathRouter
                except ImportError as exc:
                    raise LiveError("Stage-1 `FastPathRouter` unavailable", code="tspi_phone_missing") from exc
                self._fastpath = FastPathRouter(self._controller, task_controller=self.tasks)

            return self._controller, self._fastpath

    @property
    def pending_confirmation(self) -> PendingConfirmation | None:
        with self._confirm_lock:
            if self._pending_confirmation is not None and self._pending_confirmation.is_expired:
                self._pending_confirmation = None
            return self._pending_confirmation

    def register_guard_block(
        self,
        exc: BaseException,
        *,
        source: str,
        replay_kind: str,
        replay_args: dict[str, Any],
        task_id: str = "",
        goal: str = "",
    ) -> PendingConfirmation:
        """Record a `GuardBlockedError` as a single-use `PendingConfirmation`."""
        conf = dict(getattr(exc, "confirmation", {}) or {})
        token = str(conf.get("confirm_token") or "").strip()
        if not token:
            raise ConfirmationError("GuardBlockedError did not provide a valid confirm_token")
        ttl = float(conf.get("expires_in_sec", 60.0) or 60.0)
        reasons_raw = conf.get("reasons") or ()
        reasons = tuple(str(r) for r in reasons_raw) if isinstance(reasons_raw, (list, tuple)) else (str(reasons_raw),)

        pending = PendingConfirmation(
            confirm_token=token,
            action_summary=str(conf.get("action_summary") or replay_kind),
            reasons=reasons,
            risk_level=str(conf.get("risk_level") or "high"),
            screen_context=dict(conf.get("screen_context") or {}),
            source=source,
            replay_kind=replay_kind,
            replay_args=dict(replay_args),
            expires_at=time.monotonic() + max(1.0, ttl),
            expires_in_sec=ttl,
            task_id=task_id,
            goal=goal,
        )
        with self._confirm_lock:
            self._pending_confirmation = pending
        return pending

    def consume_confirmation(self, confirm_token: str) -> PendingConfirmation:
        """Validate and atomically consume the active single-use `PendingConfirmation`."""
        tok = (confirm_token or "").strip()
        if not tok:
            raise ConfirmationError("Explicit confirm_token is required for human confirmation approval")
        with self._confirm_lock:
            pending = self._pending_confirmation
            if pending is None:
                raise ConfirmationError("No pending sensitive action awaiting confirmation")
            if pending.is_expired:
                self._pending_confirmation = None
                raise ConfirmationError("Pending confirmation token has expired; please re-initiate the action")
            if not secrets.compare_digest(pending.confirm_token, tok):
                raise ConfirmationError("confirm_token does not match the active pending confirmation")
            # Consume atomically (single-use)
            self._pending_confirmation = None
            return pending

    def deny_confirmation(self, confirm_token: str = "") -> PendingConfirmation | None:
        """Cancel and discard any pending confirmation."""
        with self._confirm_lock:
            pending = self._pending_confirmation
            if pending is None:
                return None
            if confirm_token.strip() and not secrets.compare_digest(pending.confirm_token, confirm_token.strip()):
                raise ConfirmationError("confirm_token does not match the active pending confirmation")
            self._pending_confirmation = None
            return pending

    def interrupt(self, reason: str = "voice_barge_in") -> dict[str, Any]:
        """Lock-free `< 2 ms` emergency preemption of any active phone task."""
        t0 = time.perf_counter()
        interrupted = bool(self.tasks.interrupt(reason=reason))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {"ok": True, "interrupted": interrupted, "reason": reason, "elapsed_ms": elapsed_ms}

    def is_interrupt_utterance(self, command: str) -> bool:
        """Fast check whether a short utterance maps to an L0 emergency stop."""
        try:
            from tspi_phone.fastpath import is_interrupt_command

            return bool(is_interrupt_command(command))
        except Exception:
            low = (command or "").strip().strip(" 。，！？!?.").lower()
            return low in {"stop", "cancel", "abort", "停", "停下", "停止", "别动", "取消", "住手", "别操作了"}

    def execute_fastpath_sync(
        self,
        command: str,
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        """Execute an L0 deterministic command via `FastPathRouter` (runs in-process)."""
        if self.is_interrupt_utterance(command):
            res = self.interrupt(reason="l0_fastpath_stop")
            return {
                "matched": True,
                "executed": True,
                "intent": {"action": "interrupt", "raw": command},
                "result": res,
                "elapsed_ms": res["elapsed_ms"],
            }

        _, router = self._ensure_ready()
        try:
            fp_res = router.execute(command, confirm_token=confirm_token, cancel_token=cancel_token)
            return fp_res.as_dict()
        except Exception as exc:
            if is_guard_blocked_exception(exc):
                pending = self.register_guard_block(
                    exc,
                    source="fastpath",
                    replay_kind="fastpath",
                    replay_args={"command": command},
                )
                return {
                    "matched": True,
                    "executed": False,
                    "need_confirm": True,
                    "error": "confirmation_required",
                    "message": str(exc),
                    "confirmation": pending.to_public_dict(),
                }
            raise

    async def execute_fastpath(
        self,
        command: str,
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        if self.is_interrupt_utterance(command):
            # Stay directly on the event loop for sub-millisecond preemption without thread-pool delay
            return self.execute_fastpath_sync(command, confirm_token=confirm_token, cancel_token=cancel_token)
        return await asyncio.to_thread(
            self.execute_fastpath_sync,
            command,
            confirm_token=confirm_token,
            cancel_token=cancel_token,
        )

    def get_status_sync(self, *, include_sysinfo: bool = False, cancel_token: Any | None = None) -> dict[str, Any]:
        ctrl, _ = self._ensure_ready()
        st = ctrl.state(cancel_token=cancel_token)
        caps = ctrl.capabilities(cancel_token=cancel_token)
        out: dict[str, Any] = {
            "ok": True,
            "serial": ctrl.serial,
            "model": caps.model,
            "market_name": caps.market_name,
            "sdk": caps.sdk,
            "state": st.as_dict(),
            "active_task": self.tasks.active_task,
        }
        if include_sysinfo:
            out["sysinfo"] = ctrl.system_info(cancel_token=cancel_token).as_dict()
        return out

    async def get_status(self, *, include_sysinfo: bool = False, cancel_token: Any | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.get_status_sync,
            include_sysinfo=include_sysinfo,
            cancel_token=cancel_token,
        )

    def execute_phone_tool_sync(
        self,
        name: str,
        args: dict[str, Any],
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
        screenshot_max_width: int = 540,
        max_inline_image_bytes: int = 98304,
    ) -> tuple[dict[str, Any], tuple[str, str] | None]:
        """Dispatch a `phone_*` slow-brain tool call directly against in-process `PhoneController`.

        Returns `(json_result_dict, optional_(mime_type, base64_image))`.
        Raises `GuardBlockedError` / `TaskCancelledError` directly so callers handle pause/preemption.
        """
        ctrl, router = self._ensure_ready()
        a = dict(args or {})
        eff_token = confirm_token if confirm_token is not None else a.get("confirm_token")

        if name == "phone_status":
            return (
                self.get_status_sync(
                    include_sysinfo=bool(a.get("include_sysinfo", False)),
                    cancel_token=cancel_token,
                ),
                None,
            )

        if name == "phone_observe":
            include_ss = bool(a.get("include_screenshot", True))
            obs = ctrl.observe(
                include_screenshot=include_ss,
                ui_mode=str(a.get("ui_mode") or "auto"),
                max_width=int(a.get("max_width") or screenshot_max_width),
                include_base64=include_ss,
                max_inline_bytes=int(a.get("max_inline_bytes") or max_inline_image_bytes),
                max_nodes=int(a.get("max_nodes") or 60),
                force_refresh=bool(a.get("force_refresh", False)),
                annotate_som=bool(a.get("annotate_som", False)),
                cancel_token=cancel_token,
            )
            meta = obs.to_compact_dict(max_ui_chars=4500, include_base64=False)
            img: tuple[str, str] | None = None
            if include_ss and obs.screenshot and obs.screenshot.inline_base64:
                img = (obs.screenshot.inline_mime or "image/jpeg", obs.screenshot.inline_base64)
            return meta, img

        if name == "phone_tap":
            if bool(a.get("double_tap", False)):
                res = ctrl.double_tap(
                    x=a.get("x"),
                    y=a.get("y"),
                    ref=a.get("ref"),
                    text=a.get("text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    exact=bool(a.get("exact", False)),
                    normalized=bool(a.get("normalized", False)),
                    interval_ms=int(a.get("interval_ms") or 80),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            else:
                res = ctrl.tap(
                    x=a.get("x"),
                    y=a.get("y"),
                    ref=a.get("ref"),
                    text=a.get("text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    exact=bool(a.get("exact", False)),
                    normalized=bool(a.get("normalized", False)),
                    long_press_ms=int(a.get("long_press_ms") or 0),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            return res, None

        if name == "phone_swipe":
            if bool(a.get("drag", False)):
                res = ctrl.drag_and_drop(
                    float(a["x1"]),
                    float(a["y1"]),
                    float(a["x2"]),
                    float(a["y2"]),
                    normalized=bool(a.get("normalized", False)),
                    duration_ms=int(a.get("duration_ms") or 600),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            else:
                res = ctrl.swipe(
                    direction=a.get("direction"),
                    x1=a.get("x1"),
                    y1=a.get("y1"),
                    x2=a.get("x2"),
                    y2=a.get("y2"),
                    normalized=bool(a.get("normalized", False)),
                    distance_ratio=float(a.get("distance_ratio") or 0.55),
                    duration_ms=int(a.get("duration_ms") or 280),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            return res, None

        if name == "phone_input":
            res = ctrl.input_text(
                str(a.get("text", "")),
                ref=a.get("ref"),
                locator_text=a.get("locator_text"),
                desc=a.get("desc"),
                res_id=a.get("res_id"),
                strategy=str(a.get("strategy") or "auto"),
                clear_first=bool(a.get("clear_first", False)),
                submit=bool(a.get("submit", False)),
                clear_clipboard_after=bool(a.get("clear_clipboard_after", False)),
                restore_clipboard=bool(a.get("restore_clipboard", False)),
                confirm_token=eff_token,
                cancel_token=cancel_token,
            )
            return res, None

        if name == "phone_key":
            if a.get("keys") is not None:
                res = ctrl.key_combo(
                    a["keys"],
                    hold_ms=int(a.get("hold_ms") or 0),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            else:
                res = ctrl.key(
                    a["key"],
                    long_press=bool(a.get("long_press", False)),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
            return res, None

        if name == "phone_clipboard":
            act = str(a.get("action") or "").strip().lower()
            if act == "get":
                return ctrl.clipboard_get(confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "set":
                return ctrl.clipboard_set(str(a.get("text", "")), confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "clear":
                return ctrl.clipboard_clear(confirm_token=eff_token, cancel_token=cancel_token), None
            raise ValueError(f"Unknown phone_clipboard action: {act!r}")

        if name == "phone_app":
            act = str(a.get("action") or "").strip().lower()
            if act == "launch":
                return ctrl.launch_app(str(a["app"]), confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "stop":
                return ctrl.stop_app(str(a["app"]), confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "list":
                return (
                    ctrl.list_apps(
                        query=a.get("query"),
                        third_party_only=bool(a.get("third_party_only", True)),
                        limit=int(a.get("limit") or 60),
                        cancel_token=cancel_token,
                    ),
                    None,
                )
            if act == "open_url":
                return ctrl.open_url(str(a["url"]), confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "open_setting":
                return (
                    ctrl.open_setting(
                        str(a["setting"]),
                        package=a.get("package"),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    ),
                    None,
                )
            if act == "open_search":
                return ctrl.open_global_search(confirm_token=eff_token, cancel_token=cancel_token), None
            if act == "statusbar":
                return (
                    ctrl.statusbar(
                        str(a.get("panel") or "notifications"),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    ),
                    None,
                )
            raise ValueError(f"Unknown phone_app action: {act!r}")

        if name == "phone_wait":
            res = ctrl.wait_for(
                text=a.get("text"),
                desc=a.get("desc"),
                res_id=a.get("res_id"),
                package=a.get("package"),
                exact=bool(a.get("exact", False)),
                timeout_sec=float(a.get("timeout_sec") or 10.0),
                poll_interval_sec=float(a.get("poll_interval_sec") or 0.5),
                cancel_token=cancel_token,
            )
            return res, None

        if name == "phone_fastpath":
            res = router.execute(
                str(a["command"]),
                confirm_token=eff_token,
                cancel_token=cancel_token,
            )
            return res.as_dict(), None

        raise ValueError(f"Unsupported phone tool: {name!r}")

    def doctor_sync(self, *, run_screenshot_test: bool = False) -> dict[str, Any]:
        ctrl, _ = self._ensure_ready()
        return ctrl.doctor(run_screenshot_test=run_screenshot_test)

    @staticmethod
    def probe_optional_camera() -> dict[str, Any]:
        """Check whether optional `tspi_cam` is importable without activating V4L2/VCM hardware."""
        try:
            import importlib.util

            spec = importlib.util.find_spec("tspi_cam")
            return {"available": spec is not None, "module": "tspi_cam"}
        except Exception:
            return {"available": False, "module": "tspi_cam"}

    def close(self) -> None:
        self._closed = True
        self.tasks.interrupt("bridge_shutdown")
        with self._confirm_lock:
            self._pending_confirmation = None
        ctrl = self._controller
        self._controller = None
        self._fastpath = None
        if ctrl is not None and hasattr(ctrl, "close"):
            try:
                ctrl.close(remove_auto_temps=True)
            except TypeError:
                ctrl.close()
            except Exception:
                pass
