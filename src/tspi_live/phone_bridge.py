"""In-process persistent bridge to Stage-1 `tspi_phone` v0.3.0 SDK (zero CLI subprocess spawn).

Responsibilities:
- Owns a warm `PhoneController`, `FastPathRouter`, and `TaskController`.
- Preserves Stage-1 anti-emulator isolation, non-root `lckfb` execution, and `ActionGuard`.
- Exposes direct Live hand-eye primitives (`execute_direct_tool`) with Hybrid `tap(text/ref/x,y)`
  grounding, click-echo coordinate extraction, and `StaleElementError` refresh hints.
- Exposes the full Stage-1 `tspi_phone v0.3.0` high-leverage toolkit to `HeliumSlowBrain`
  (`observe_after='diff'`, `ui_epoch`/`expected_epoch`, `phone_plan`, `phone_scroll_find`,
  `phone_collect_list`, `phone_observe_roi`, `open_deeplink`, UI-tree first).
- Implements the single-use `PendingConfirmation` state machine for `GuardBlockedError`
  (NEVER disables or auto-bypasses `ActionGuard`).
- Exposes lock-free `< 2 ms` `interrupt()` via `TaskController.interrupt()`.
- Provides strictly optional, decoupled lazy access to `tspi_cam`.
"""

from __future__ import annotations

import asyncio
import base64
import secrets
import threading
import time
from typing import Any, Callable

from .events import PendingConfirmation
from .exceptions import ConfirmationError, LiveError

# Compact preloaded Gemini functionDeclarations matching `tspi_phone` v0.3.0 public SDK
SLOW_BRAIN_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "phone_status",
        "description": (
            "Fast read-only screen state: on/off, locked, foreground package/activity, flag_secure, "
            "resolution; optional battery/wifi/bt/volume and zero-screenshot IME state."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_sysinfo": {"type": "BOOLEAN", "description": "Include battery, Wi-Fi, Bluetooth, and media volume."},
                "include_ime": {"type": "BOOLEAN", "description": "Include IME visibility, focus, password inputType, and Enter action."},
            },
        },
    },
    {
        "name": "phone_observe",
        "description": (
            "Low-context perception: screen state + #ref interactive UI elements (with ui_epoch/ui_hash/sparse/text_omitted). "
            "UI-tree first (include_screenshot defaults to false); set include_screenshot=true only when sparse/text_omitted or visual inspection is needed."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_screenshot": {"type": "BOOLEAN", "description": "Capture downscaled JPEG screenshot (default false; UI-tree first)."},
                "ui_mode": {"type": "STRING", "enum": ["auto", "full", "fast", "none"], "description": "UI hierarchy mode (default auto)."},
                "max_nodes": {"type": "INTEGER", "description": "Max pruned UI elements (default 60)."},
                "max_chars": {"type": "INTEGER", "description": "Max JSON chars for UI tree (default 4500)."},
                "force_refresh": {"type": "BOOLEAN", "description": "Bypass UI cache."},
                "annotate_som": {"type": "BOOLEAN", "description": "Overlay #ref boxes on screenshot for dense visual UIs."},
            },
        },
    },
    {
        "name": "phone_observe_roi",
        "description": (
            "Native-resolution normalized ROI crop & zoom (2-4x sharper than 540px preview, <=96KiB JPEG) "
            "for dense icons, small prices/text, or sparse UI regions."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "roi": {
                    "type": "ARRAY",
                    "items": {"type": "NUMBER"},
                    "description": "Normalized crop box [x1, y1, x2, y2] in [0.0, 1.0].",
                },
                "max_width": {"type": "INTEGER", "description": "Output crop width cap in px (default 1080)."},
                "annotate_som": {"type": "BOOLEAN", "description": "Draw crop-local #ref boxes."},
            },
            "required": ["roi"],
        },
    },
    {
        "name": "phone_tap",
        "description": (
            "Tap, double-tap, or long-press by #ref (+ optional expected_epoch), text/desc/res_id locator, or (x,y). "
            "Supports atomic observe_after='diff'|'full'. Guard-checked."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "ref": {"type": "INTEGER", "description": "Element #ref from last phone_observe."},
                "expected_epoch": {"type": "INTEGER", "description": "ui_epoch guard to reject stale #ref taps."},
                "text": {"type": "STRING", "description": "Visible text or content-desc substring."},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "exact": {"type": "BOOLEAN"},
                "x": {"type": "NUMBER"},
                "y": {"type": "NUMBER"},
                "normalized": {"type": "BOOLEAN", "description": "Interpret (x,y) in [0,1] ratio."},
                "double_tap": {"type": "BOOLEAN"},
                "long_press_ms": {"type": "INTEGER"},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"], "description": "Atomic Act-and-Diff post perception."},
                "settle_sec": {"type": "NUMBER"},
            },
        },
    },
    {
        "name": "phone_swipe",
        "description": "Scroll by direction (up|down|left|right), swipe (x1,y1)->(x2,y2), or drag-and-drop (drag=true). Supports observe_after='diff'. Guard-checked.",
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
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
                "settle_sec": {"type": "NUMBER"},
            },
        },
    },
    {
        "name": "phone_input",
        "description": "Input Chinese, Unicode, Emoji, or ASCII text into focused field or target ref/locator. Supports expected_epoch & observe_after='diff'. Guard-checked.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {"type": "STRING", "description": "Text to input."},
                "ref": {"type": "INTEGER", "description": "Optional #ref of input box to focus first."},
                "expected_epoch": {"type": "INTEGER", "description": "Optional ui_epoch guard for #ref."},
                "locator_text": {"type": "STRING"},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "clear_first": {"type": "BOOLEAN"},
                "submit": {"type": "BOOLEAN", "description": "Press Enter after input."},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
                "settle_sec": {"type": "NUMBER"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "phone_key",
        "description": "Press a single Android key (home|back|enter|volume_up|volume_down|wake|sleep|...) or multi-key chord (keys=['ctrl','a']). Supports observe_after='diff'.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "key": {"type": "STRING"},
                "keys": {"type": "ARRAY", "items": {"type": "STRING"}},
                "long_press": {"type": "BOOLEAN"},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
                "settle_sec": {"type": "NUMBER"},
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
        "description": (
            "Launch/stop/list apps, open allowlisted deep-links (open_deeplink/list_deeplinks), discover Android 16 AppFunctions, "
            "open URL/Android Settings (wifi|bluetooth|display|...), global search, or statusbar. Supports observe_after='diff'."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "enum": [
                        "launch",
                        "stop",
                        "list",
                        "open_deeplink",
                        "list_deeplinks",
                        "app_functions",
                        "open_url",
                        "open_setting",
                        "open_search",
                        "statusbar",
                    ],
                },
                "app": {"type": "STRING"},
                "route": {"type": "STRING", "description": "Allowlisted deep-link route (for open_deeplink)."},
                "params": {"type": "OBJECT", "description": "Template params dict (for open_deeplink)."},
                "url": {"type": "STRING"},
                "setting": {"type": "STRING"},
                "package": {"type": "STRING"},
                "panel": {"type": "STRING", "enum": ["notifications", "settings", "collapse"]},
                "query": {"type": "STRING"},
                "third_party_only": {"type": "BOOLEAN"},
                "limit": {"type": "INTEGER"},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
                "settle_sec": {"type": "NUMBER"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "phone_plan",
        "description": (
            "Controlled speculative micro-plan (1-5 steps, typical 2-3) with per-step fresh ActionGuard, "
            "fail-fast expect assertions, and final diff. Use for deterministic multi-step UI sequences."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "steps": {
                    "type": "ARRAY",
                    "items": {"type": "OBJECT"},
                    "description": "Ordered step objects with 'op' (tap|double_tap|swipe|input|key|wait|launch|open_deeplink|open_setting|open_search|sleep) and optional 'expect'.",
                },
                "settle_sec": {"type": "NUMBER"},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "phone_scroll_find",
        "description": "Scroll locally on RK3576 until a target UI element appears or end-of-list is reached (zero per-swipe LLM turns). Optional tap_on_found (guard-checked).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {"type": "STRING"},
                "desc": {"type": "STRING"},
                "res_id": {"type": "STRING"},
                "exact": {"type": "BOOLEAN"},
                "direction": {"type": "STRING", "enum": ["up", "down", "left", "right"]},
                "max_swipes": {"type": "INTEGER"},
                "distance_ratio": {"type": "NUMBER"},
                "duration_ms": {"type": "INTEGER"},
                "settle_sec": {"type": "NUMBER"},
                "tap_on_found": {"type": "BOOLEAN"},
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
            },
        },
    },
    {
        "name": "phone_collect_list",
        "description": "Scroll locally across pages and collect deduplicated visible list items within budget for 1-turn synthesis/comparison.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "direction": {"type": "STRING", "enum": ["up", "down", "left", "right"]},
                "max_pages": {"type": "INTEGER"},
                "max_items": {"type": "INTEGER"},
                "max_chars": {"type": "INTEGER"},
                "distance_ratio": {"type": "NUMBER"},
                "duration_ms": {"type": "INTEGER"},
                "settle_sec": {"type": "NUMBER"},
                "clickable_only": {"type": "BOOLEAN"},
            },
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


def is_stale_or_missing_element_exception(exc: BaseException) -> bool:
    """Detect `tspi_phone.StaleElementError` or `ElementNotFoundError`."""
    code = str(getattr(exc, "code", "") or "")
    name = type(exc).__name__
    return code in ("stale_element", "element_not_found") or name in ("StaleElementError", "ElementNotFoundError")


def _extract_tap_xy(res: Any) -> tuple[int, int] | None:
    if not isinstance(res, dict):
        return None
    pt = res.get("point")
    if isinstance(pt, (list, tuple)) and len(pt) == 2:
        try:
            return (int(round(float(pt[0]))), int(round(float(pt[1]))))
        except (TypeError, ValueError):
            pass
    if "x" in res and "y" in res:
        try:
            return (int(round(float(res["x"]))), int(round(float(res["y"]))))
        except (TypeError, ValueError):
            pass
    tap_res = res.get("tap_result")
    if isinstance(tap_res, dict):
        return _extract_tap_xy(tap_res)
    return None


def _ime_is_password(ime: Any) -> bool:
    """Return True if an `ImeState` indicates a password input field (Stage-1 `is_password_input`)."""
    if ime is None:
        return False
    return bool(getattr(ime, "is_password_input", False) or getattr(ime, "is_password", False))


def _is_flag_secure_exception(exc: BaseException) -> bool:
    """Return True if a Stage-1 screenshot/observe error indicates a `FLAG_SECURE` screen."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict) and details.get("flag_secure_suspected"):
        return True
    return "flag_secure" in str(exc).lower()


def _coerce_optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return int(float(s))


def _cancellable_sleep_sync(duration_sec: float, cancel_token: Any | None) -> None:
    """Sleep interruptibly in small slices while polling `cancel_token`."""
    if duration_sec <= 0.0:
        return
    deadline = time.monotonic() + duration_sec
    while True:
        if cancel_token is not None and hasattr(cancel_token, "check"):
            cancel_token.check()
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return
        time.sleep(min(0.05, rem))


def _verify_plan_step_expect(
    ctrl: Any,
    expect: dict[str, Any],
    *,
    cancel_token: Any | None,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate a resumed `phone_plan` step's fail-fast `expect` assertion via public `ctrl` APIs."""
    e_pkg = expect.get("package")
    e_text = expect.get("text")
    e_desc = expect.get("desc")
    e_res_id = expect.get("res_id")
    e_ime = expect.get("ime_visible")
    e_exact = bool(expect.get("exact", False))
    e_timeout = float(expect.get("timeout_sec", 1.5) if expect.get("timeout_sec") is not None else 1.5)

    if any(v is not None for v in (e_pkg, e_text, e_desc, e_res_id)):
        if hasattr(ctrl, "wait_for"):
            wres = ctrl.wait_for(
                text=e_text,
                desc=e_desc,
                res_id=e_res_id,
                package=e_pkg,
                exact=e_exact,
                timeout_sec=max(0.1, e_timeout),
                poll_interval_sec=0.25,
                cancel_token=cancel_token,
            )
            if not isinstance(wres, dict) or not wres.get("found"):
                return False, {"reason": "expect_wait_timeout", "expect": expect, "wait": wres}
        elif e_pkg is not None and hasattr(ctrl, "state"):
            st = ctrl.state(cancel_token=cancel_token)
            actual_pkg = str(getattr(st, "package", "") or "")
            if actual_pkg != str(e_pkg):
                return False, {"reason": "expect_package_mismatch", "expected": e_pkg, "actual": actual_pkg}

    if e_ime is not None and hasattr(ctrl, "state"):
        deadline = time.monotonic() + max(0.0, e_timeout)
        while True:
            st = ctrl.state(cancel_token=cancel_token)
            actual_ime = getattr(st, "ime_visible", None)
            if actual_ime == e_ime:
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False, {"reason": "expect_ime_mismatch", "expected": e_ime, "actual": actual_ime}
            _cancellable_sleep_sync(min(0.2, rem), cancel_token)

    return True, {"ok": True}


def _execute_single_plan_step_with_token(
    ctrl: Any,
    step: dict[str, Any],
    *,
    confirm_token: str,
    cancel_token: Any | None,
    observe_after: str,
    settle_sec: float,
) -> dict[str, Any]:
    """Replay exactly ONE blocked `phone_plan` step using its single-action primitive + `confirm_token`."""
    op = str(step.get("op") or "").strip().lower()
    post_kw: dict[str, Any] = {}
    if observe_after and observe_after != "none":
        post_kw["observe_after"] = observe_after
        post_kw["settle_sec"] = settle_sec

    if op == "tap":
        extra_kw: dict[str, Any] = {}
        exp_epoch = _coerce_optional_int(step.get("expected_epoch"))
        if exp_epoch is not None:
            extra_kw["expected_epoch"] = exp_epoch
        return ctrl.tap(
            x=step.get("x"),
            y=step.get("y"),
            ref=_coerce_optional_int(step.get("ref")),
            text=step.get("text"),
            desc=step.get("desc"),
            res_id=step.get("res_id"),
            exact=bool(step.get("exact", False)),
            normalized=bool(step.get("normalized", False)),
            long_press_ms=int(step.get("long_press_ms") or 0),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **extra_kw,
            **post_kw,
        )
    if op == "double_tap":
        extra_kw = {}
        exp_epoch = _coerce_optional_int(step.get("expected_epoch"))
        if exp_epoch is not None:
            extra_kw["expected_epoch"] = exp_epoch
        return ctrl.double_tap(
            x=step.get("x"),
            y=step.get("y"),
            ref=_coerce_optional_int(step.get("ref")),
            text=step.get("text"),
            desc=step.get("desc"),
            res_id=step.get("res_id"),
            exact=bool(step.get("exact", False)),
            normalized=bool(step.get("normalized", False)),
            interval_ms=int(step.get("interval_ms") or 80),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **extra_kw,
            **post_kw,
        )
    if op == "swipe":
        return ctrl.swipe(
            direction=step.get("direction"),
            x1=step.get("x1"),
            y1=step.get("y1"),
            x2=step.get("x2"),
            y2=step.get("y2"),
            normalized=bool(step.get("normalized", False)),
            distance_ratio=float(step.get("distance_ratio") or 0.55),
            duration_ms=int(step.get("duration_ms") or 280),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    if op == "input":
        extra_kw = {}
        exp_epoch = _coerce_optional_int(step.get("expected_epoch"))
        if exp_epoch is not None:
            extra_kw["expected_epoch"] = exp_epoch
        if "clear_clipboard_after" in step:
            extra_kw["clear_clipboard_after"] = bool(step["clear_clipboard_after"])
        if "restore_clipboard" in step:
            extra_kw["restore_clipboard"] = bool(step["restore_clipboard"])
        return ctrl.input_text(
            str(step.get("text", "")),
            ref=_coerce_optional_int(step.get("ref")),
            locator_text=step.get("locator_text"),
            desc=step.get("desc"),
            res_id=step.get("res_id"),
            strategy=str(step.get("strategy") or "auto"),
            clear_first=bool(step.get("clear_first", False)),
            submit=bool(step.get("submit", False)),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **extra_kw,
            **post_kw,
        )
    if op == "key":
        return ctrl.key(
            step["key"],
            long_press=bool(step.get("long_press", False)),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    if op == "launch":
        return ctrl.launch_app(
            str(step["app"]),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    if op == "open_deeplink":
        return ctrl.open_deeplink(
            str(step["app"]),
            str(step["route"]),
            step.get("params") if isinstance(step.get("params"), dict) else None,
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    if op == "open_setting":
        return ctrl.open_setting(
            str(step["setting"]),
            package=step.get("package"),
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    if op == "open_search":
        return ctrl.open_global_search(
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            **post_kw,
        )
    raise ValueError(f"Cannot replay blocked phone_plan step op={op!r} with confirm_token")


def _optional_post_observe_kwargs(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if args.get("observe_after") is not None:
        out["observe_after"] = str(args["observe_after"])
    if args.get("settle_sec") is not None:
        out["settle_sec"] = float(args["settle_sec"])
    return out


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
    """Thread-safe, warm, in-process bridge wrapping `tspi_phone` v0.3.0 public Python SDK."""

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
        clean_replay = {k: v for k, v in dict(replay_args).items() if k != "confirm_token"}

        pending = PendingConfirmation(
            confirm_token=token,
            action_summary=str(conf.get("action_summary") or replay_kind),
            reasons=reasons,
            risk_level=str(conf.get("risk_level") or "high"),
            screen_context=dict(conf.get("screen_context") or {}),
            source=source,
            replay_kind=replay_kind,
            replay_args=clean_replay,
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

    @staticmethod
    def create_cancel_token(name: str = "direct") -> Any:
        """Create a standalone thread-safe `CancellationToken` without clobbering `TaskController`."""
        try:
            from tspi_phone import CancellationToken

            return CancellationToken(name=name)
        except ImportError:
            return _FallbackCancellationToken(name=name)

    def is_interrupt_utterance(self, command: str) -> bool:
        """Fast check whether a short utterance maps to an L0 emergency stop."""
        try:
            from tspi_phone.fastpath import is_interrupt_command

            return bool(is_interrupt_command(command))
        except Exception:
            low = (command or "").strip().strip(" 。，！？!?.").lower()
            return low in {"stop", "cancel", "abort", "停", "停下", "停止", "别动", "取消", "住手", "别操作了"}

    def capture_vision_frame_sync(
        self,
        *,
        max_width: int = 540,
        max_inline_bytes: int = 98304,
        fast_screenshot_only: bool = False,
        force_refresh: bool = True,
        cancel_token: Any | None = None,
    ) -> dict[str, Any] | None:
        """Capture a raw phone JPEG + UI elements + privacy flags for `PhoneScreenSource`."""
        ctrl, _ = self._ensure_ready()
        t0 = time.perf_counter()

        if fast_screenshot_only:
            if not hasattr(ctrl, "screenshot"):
                return None
            st = ctrl.state(cancel_token=cancel_token) if hasattr(ctrl, "state") else None
            pkg = str(getattr(st, "package", "") or "")
            act = str(getattr(st, "activity", "") or "")
            flag_secure = bool(getattr(st, "flag_secure", False))
            has_password = False
            if not flag_secure and hasattr(ctrl, "ime_state"):
                try:
                    ime = ctrl.ime_state(cancel_token=cancel_token)
                    has_password = _ime_is_password(ime)
                except Exception as exc:
                    if is_task_cancelled_exception(exc):
                        raise
                    # Fail closed on privacy check failure
                    has_password = True
            if flag_secure or has_password:
                return {
                    "jpeg_bytes": b"",
                    "package": pkg,
                    "activity": act,
                    "flag_secure": flag_secure,
                    "has_password": has_password,
                    "ui_epoch": getattr(ctrl, "ui_epoch", None),
                    "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            try:
                ss = ctrl.screenshot(
                    max_width=max_width,
                    include_base64=True,
                    max_inline_bytes=max_inline_bytes,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if _is_flag_secure_exception(exc):
                    return {
                        "jpeg_bytes": b"",
                        "package": pkg,
                        "activity": act,
                        "flag_secure": True,
                        "has_password": False,
                        "ui_epoch": getattr(ctrl, "ui_epoch", None),
                        "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                raise
            b64 = getattr(ss, "inline_base64", "") or ""
            jpeg_bytes = base64.b64decode(b64) if b64 else b""
            return {
                "jpeg_bytes": jpeg_bytes,
                "width": int(getattr(ss, "width", 0) or 0),
                "height": int(getattr(ss, "height", 0) or 0),
                "orig_width": int(getattr(ss, "orig_width", 0) or 0),
                "orig_height": int(getattr(ss, "orig_height", 0) or 0),
                "elements": (),
                "ui_epoch": getattr(ctrl, "ui_epoch", None),
                "package": pkg,
                "activity": act,
                "flag_secure": False,
                "has_password": False,
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if not hasattr(ctrl, "observe"):
            return None
        pre_st = ctrl.state(cancel_token=cancel_token) if hasattr(ctrl, "state") else None
        if bool(getattr(pre_st, "flag_secure", False)):
            return {
                "jpeg_bytes": b"",
                "package": str(getattr(pre_st, "package", "") or ""),
                "activity": str(getattr(pre_st, "activity", "") or ""),
                "flag_secure": True,
                "has_password": False,
                "ui_epoch": getattr(ctrl, "ui_epoch", None),
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        try:
            obs = ctrl.observe(
                include_screenshot=True,
                ui_mode="auto",
                max_width=max_width,
                include_base64=True,
                max_inline_bytes=max_inline_bytes,
                annotate_som=False,
                force_refresh=force_refresh,
                cancel_token=cancel_token,
            )
        except Exception as exc:
            if _is_flag_secure_exception(exc):
                return {
                    "jpeg_bytes": b"",
                    "package": str(getattr(pre_st, "package", "") or ""),
                    "activity": str(getattr(pre_st, "activity", "") or ""),
                    "flag_secure": True,
                    "has_password": False,
                    "ui_epoch": getattr(ctrl, "ui_epoch", None),
                    "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            raise
        st = getattr(obs, "state", None)
        ui = getattr(obs, "ui", None)
        ss = getattr(obs, "screenshot", None)
        pkg = str(getattr(st, "package", "") or "")
        act = str(getattr(st, "activity", "") or "")
        flag_secure = bool(getattr(st, "flag_secure", False))
        has_password = False
        if ui is not None and hasattr(ui, "has_password_field"):
            try:
                has_password = bool(ui.has_password_field())
            except Exception:
                # Fail closed on privacy check failure
                has_password = True
        ui_omitted = bool(getattr(ui, "text_omitted", False)) if ui is not None else False
        ui_sparse = bool(getattr(ui, "is_sparse", False)) if ui is not None else False
        ime_visible = bool(getattr(st, "ime_visible", False))
        if (
            not has_password
            and not flag_secure
            and (ui is None or ui_omitted or ui_sparse or ime_visible)
            and hasattr(ctrl, "ime_state")
        ):
            try:
                ime = ctrl.ime_state(cancel_token=cancel_token)
                has_password = _ime_is_password(ime)
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    raise
                has_password = True

        ui_epoch = getattr(ui, "ui_epoch", None) if ui is not None else getattr(ctrl, "ui_epoch", None)
        if flag_secure or has_password:
            return {
                "jpeg_bytes": b"",
                "package": pkg,
                "activity": act,
                "flag_secure": flag_secure,
                "has_password": has_password,
                "ui_epoch": ui_epoch,
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        b64 = getattr(ss, "inline_base64", "") or "" if ss is not None else ""
        jpeg_bytes = base64.b64decode(b64) if b64 else b""
        elements = tuple(getattr(ui, "elements", ()) or ()) if ui is not None else ()
        return {
            "jpeg_bytes": jpeg_bytes,
            "width": int(getattr(ss, "width", 0) or 0) if ss is not None else 0,
            "height": int(getattr(ss, "height", 0) or 0) if ss is not None else 0,
            "orig_width": int(getattr(ss, "orig_width", 0) or 0) if ss is not None else 0,
            "orig_height": int(getattr(ss, "orig_height", 0) or 0) if ss is not None else 0,
            "elements": elements,
            "ui_epoch": ui_epoch,
            "package": pkg,
            "activity": act,
            "flag_secure": False,
            "has_password": False,
            "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def capture_vision_frame(
        self,
        *,
        max_width: int = 540,
        max_inline_bytes: int = 98304,
        fast_screenshot_only: bool = False,
        force_refresh: bool = True,
        cancel_token: Any | None = None,
    ) -> dict[str, Any] | None:
        return await asyncio.to_thread(
            self.capture_vision_frame_sync,
            max_width=max_width,
            max_inline_bytes=max_inline_bytes,
            fast_screenshot_only=fast_screenshot_only,
            force_refresh=force_refresh,
            cancel_token=cancel_token,
        )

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

    def execute_direct_tool_sync(
        self,
        name: str,
        args: dict[str, Any],
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        """Execute a direct Live hand-eye primitive strictly through `ActionGuard`.

        Returns a structured JSON-safe dict; on `GuardBlockedError` records a `PendingConfirmation`
        (`source="direct"`) and returns `need_confirm=True` (NEVER bypasses `ActionGuard`).
        """
        ctrl, _ = self._ensure_ready()
        a = dict(args or {})
        # Security invariant (H1): NEVER accept confirm_token from model-supplied args!
        a.pop("confirm_token", None)
        eff_token = confirm_token
        t0 = time.perf_counter()

        try:
            if name == "phone_tap":
                txt = str(a["text"]).strip() if a.get("text") else None
                desc = str(a["desc"]).strip() if a.get("desc") else None
                res_id = str(a["res_id"]).strip() if a.get("res_id") else None
                ref = _coerce_optional_int(a.get("ref"))
                expected_epoch = _coerce_optional_int(a.get("expected_epoch"))
                x_val = float(a["x"]) if a.get("x") is not None else None
                y_val = float(a["y"]) if a.get("y") is not None else None
                exact = bool(a.get("exact", False))
                dbl = bool(a.get("double_tap", False))
                lp = int(a.get("long_press_ms") or 0)

                def _do_tap(**kw: Any) -> dict[str, Any]:
                    if dbl:
                        return ctrl.double_tap(
                            interval_ms=int(a.get("interval_ms") or 80),
                            confirm_token=eff_token,
                            cancel_token=cancel_token,
                            **kw,
                        )
                    return ctrl.tap(
                        long_press_ms=lp,
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                        **kw,
                    )

                res: dict[str, Any]
                # Hybrid grounding order: visible text/desc/res_id first -> fallback to ref -> normalized (x,y)
                if txt or desc or res_id:
                    try:
                        res = _do_tap(text=txt, desc=desc, res_id=res_id, exact=exact)
                    except Exception as exc:
                        if is_stale_or_missing_element_exception(exc) and ref is not None:
                            ref_kw: dict[str, Any] = {"ref": ref}
                            if expected_epoch is not None:
                                ref_kw["expected_epoch"] = expected_epoch
                            res = _do_tap(**ref_kw)
                        else:
                            raise
                elif ref is not None:
                    ref_kw = {"ref": ref}
                    if expected_epoch is not None:
                        ref_kw["expected_epoch"] = expected_epoch
                    res = _do_tap(**ref_kw)
                elif x_val is not None and y_val is not None:
                    norm = a.get("normalized")
                    if norm is None:
                        norm = 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0
                    res = _do_tap(x=x_val, y=y_val, normalized=bool(norm))
                else:
                    return {"ok": False, "error": "missing_tap_target", "message": "Provide text, ref, or (x, y)."}

                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                tap_xy = _extract_tap_xy(out)
                if tap_xy is not None:
                    out["tap_xy"] = list(tap_xy)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_swipe":
                if bool(a.get("drag", False)):
                    x1, y1, x2, y2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
                    norm = a.get("normalized")
                    if norm is None:
                        norm = all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2))
                    res = ctrl.drag_and_drop(
                        x1,
                        y1,
                        x2,
                        y2,
                        normalized=bool(norm),
                        duration_ms=int(a.get("duration_ms") or 600),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                else:
                    x1, y1, x2, y2 = a.get("x1"), a.get("y1"), a.get("x2"), a.get("y2")
                    norm = a.get("normalized")
                    if norm is None and None not in (x1, y1, x2, y2):
                        norm = all(0.0 <= float(v) <= 1.0 for v in (x1, y1, x2, y2))
                    res = ctrl.swipe(
                        direction=a.get("direction"),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        normalized=bool(norm) if norm is not None else False,
                        distance_ratio=float(a.get("distance_ratio") or 0.55),
                        duration_ms=int(a.get("duration_ms") or 280),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_type_text":
                res = ctrl.input_text(
                    str(a.get("text", "")),
                    ref=_coerce_optional_int(a.get("ref")),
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
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_key":
                if a.get("keys") is not None:
                    res = ctrl.key_combo(
                        a["keys"],
                        hold_ms=int(a.get("hold_ms") or 0),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                else:
                    if not a.get("key"):
                        return {"ok": False, "error": "missing_key", "message": "Provide key or keys."}
                    res = ctrl.key(
                        a["key"],
                        long_press=bool(a.get("long_press", False)),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_open_app":
                setting = str(a.get("setting") or "").strip()
                app = str(a.get("app") or "").strip()
                dl_route = str(a.get("deeplink_route") or a.get("route") or "").strip()
                url = str(a.get("url") or "").strip()
                if setting:
                    res = ctrl.open_setting(
                        setting,
                        package=a.get("package"),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                elif app and dl_route:
                    params = a.get("deeplink_params") if a.get("deeplink_params") is not None else a.get("params")
                    res = ctrl.open_deeplink(
                        app,
                        dl_route,
                        params if isinstance(params, dict) else None,
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                elif url:
                    res = ctrl.open_url(url, confirm_token=eff_token, cancel_token=cancel_token)
                elif app:
                    res = ctrl.launch_app(app, confirm_token=eff_token, cancel_token=cancel_token)
                else:
                    return {"ok": False, "error": "missing_target", "message": "Provide app, setting, or url."}
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_scroll_find":
                want_tap = bool(a.get("tap_on_found", False))
                try:
                    res = ctrl.scroll_find(
                        text=a.get("text"),
                        desc=a.get("desc"),
                        res_id=a.get("res_id"),
                        exact=bool(a.get("exact", False)),
                        direction=str(a.get("direction") or "down"),
                        max_swipes=int(a.get("max_swipes") if a.get("max_swipes") is not None else 6),
                        distance_ratio=float(a.get("distance_ratio") or 0.48),
                        duration_ms=int(a.get("duration_ms") or 500),
                        settle_sec=float(a.get("settle_sec") or 0.3),
                        tap_on_found=False,
                        cancel_token=cancel_token,
                    )
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        return {
                            "ok": False,
                            "error": "confirmation_required_unreplayable_scroll",
                            "message": str(exc),
                            "hint": "Multi-swipe scroll blocked on a protected screen; use single phone_swipe or phone_tap directly.",
                        }
                    raise

                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                if want_tap and out.get("found"):
                    el_dict = out.get("element") if isinstance(out.get("element"), dict) else {}
                    matched_ref = _coerce_optional_int(el_dict.get("ref"))
                    matched_epoch = _coerce_optional_int(out.get("ui_epoch"))
                    tap_kw: dict[str, Any] = {}
                    if matched_ref is not None:
                        tap_kw["ref"] = matched_ref
                        if matched_epoch is not None:
                            tap_kw["expected_epoch"] = matched_epoch
                    elif a.get("text") or a.get("desc") or a.get("res_id"):
                        tap_kw["text"] = a.get("text")
                        tap_kw["desc"] = a.get("desc")
                        tap_kw["res_id"] = a.get("res_id")
                        tap_kw["exact"] = bool(a.get("exact", False))
                    if tap_kw:
                        try:
                            tap_res = ctrl.tap(
                                confirm_token=eff_token,
                                cancel_token=cancel_token,
                                **tap_kw,
                            )
                        except Exception as exc:
                            if is_guard_blocked_exception(exc):
                                # Register replay strictly with the exact same tap target mode so
                                # ActionGuard's fingerprint matches on approval and never re-scrolls.
                                replay_tap_args: dict[str, Any] = {}
                                if matched_ref is not None:
                                    replay_tap_args["ref"] = matched_ref
                                    if matched_epoch is not None:
                                        replay_tap_args["expected_epoch"] = matched_epoch
                                else:
                                    if a.get("text"):
                                        replay_tap_args["text"] = a["text"]
                                    if a.get("desc"):
                                        replay_tap_args["desc"] = a["desc"]
                                    if a.get("res_id"):
                                        replay_tap_args["res_id"] = a["res_id"]
                                    if a.get("exact"):
                                        replay_tap_args["exact"] = True
                                pending = self.register_guard_block(
                                    exc,
                                    source="direct",
                                    replay_kind="phone_tap",
                                    replay_args=replay_tap_args,
                                )
                                return {
                                    "ok": False,
                                    "need_confirm": True,
                                    "error": "confirmation_required",
                                    "message": str(exc),
                                    "confirmation": pending.to_public_dict(),
                                }
                            raise
                        out["tapped"] = True
                        out["tap_result"] = tap_res
                        tap_xy = _extract_tap_xy(tap_res)
                        if tap_xy is not None:
                            out["tap_xy"] = list(tap_xy)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            return {"ok": False, "error": f"unsupported_direct_tool:{name}"}
        except Exception as exc:
            if is_guard_blocked_exception(exc):
                pending = self.register_guard_block(
                    exc,
                    source="direct",
                    replay_kind=name,
                    replay_args=a,
                )
                return {
                    "ok": False,
                    "need_confirm": True,
                    "error": "confirmation_required",
                    "message": str(exc),
                    "confirmation": pending.to_public_dict(),
                }
            if is_stale_or_missing_element_exception(exc):
                return {
                    "ok": False,
                    "error": getattr(exc, "code", type(exc).__name__),
                    "needs_frame_refresh": True,
                    "message": str(exc),
                    "hint": "Screen changed or element not found; a fresh frame is being pushed. Retry with visible text or updated #ref.",
                }
            if is_task_cancelled_exception(exc):
                return {"ok": False, "error": "task_cancelled", "message": str(exc)}
            return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}

    async def execute_direct_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.execute_direct_tool_sync,
            name,
            args,
            confirm_token=confirm_token,
            cancel_token=cancel_token,
        )

    def get_status_sync(
        self,
        *,
        include_sysinfo: bool = False,
        include_ime: bool = False,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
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
        if include_ime and hasattr(ctrl, "ime_state"):
            out["ime"] = ctrl.ime_state(cancel_token=cancel_token).as_dict()
        return out

    async def get_status(
        self,
        *,
        include_sysinfo: bool = False,
        include_ime: bool = False,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.get_status_sync,
            include_sysinfo=include_sysinfo,
            include_ime=include_ime,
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
        # Security invariant (H1): NEVER accept confirm_token from model-supplied args!
        a.pop("confirm_token", None)
        eff_token = confirm_token
        if eff_token is None:
            a.pop("_resume_step_index", None)
            a.pop("_resume_tap_kwargs", None)
        post_obs = _optional_post_observe_kwargs(a)

        if name == "phone_status":
            return (
                self.get_status_sync(
                    include_sysinfo=bool(a.get("include_sysinfo", False)),
                    include_ime=bool(a.get("include_ime", False)),
                    cancel_token=cancel_token,
                ),
                None,
            )

        if name == "phone_observe":
            # UI-tree first by default (`include_screenshot=False`) for low-token slow-brain loops
            include_ss = bool(a.get("include_screenshot", False))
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
            max_ui_chars = int(a.get("max_chars") or 4500)
            meta = obs.to_compact_dict(max_ui_chars=max_ui_chars, include_base64=False)
            img: tuple[str, str] | None = None
            if include_ss and obs.screenshot and obs.screenshot.inline_base64:
                img = (obs.screenshot.inline_mime or "image/jpeg", obs.screenshot.inline_base64)
            return meta, img

        if name == "phone_observe_roi":
            roi = a.get("roi")
            if not isinstance(roi, list) or len(roi) != 4:
                raise ValueError("phone_observe_roi requires 'roi' as a 4-number array [x1, y1, x2, y2]")
            res = ctrl.observe_roi(
                roi,
                max_width=int(a["max_width"]) if a.get("max_width") is not None else None,
                include_base64=True,
                max_inline_bytes=int(a.get("max_inline_bytes") or max_inline_image_bytes),
                annotate_som=bool(a.get("annotate_som", False)),
                cancel_token=cancel_token,
            )
            meta = dict(res)
            img = None
            shot = meta.get("screenshot")
            if isinstance(shot, dict):
                b64_val = shot.get("base64_data") or shot.get("inline_base64")
                if b64_val:
                    img = (str(shot.get("inline_mime") or "image/jpeg"), str(b64_val))
                    shot = dict(shot)
                    shot.pop("base64_data", None)
                    shot.pop("inline_base64", None)
                    meta["screenshot"] = shot
            elif meta.get("base64_data") or meta.get("inline_base64"):
                b64_val = meta.pop("base64_data", None) or meta.pop("inline_base64", None)
                if b64_val:
                    img = (str(meta.get("inline_mime") or "image/jpeg"), str(b64_val))
            return meta, img

        if name == "phone_tap":
            extra: dict[str, Any] = dict(post_obs)
            if a.get("expected_epoch") is not None:
                extra["expected_epoch"] = int(a["expected_epoch"])
            ref_val = _coerce_optional_int(a.get("ref"))
            if bool(a.get("double_tap", False)):
                res = ctrl.double_tap(
                    x=a.get("x"),
                    y=a.get("y"),
                    ref=ref_val,
                    text=a.get("text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    exact=bool(a.get("exact", False)),
                    normalized=bool(a.get("normalized", False)),
                    interval_ms=int(a.get("interval_ms") or 80),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **extra,
                )
            else:
                res = ctrl.tap(
                    x=a.get("x"),
                    y=a.get("y"),
                    ref=ref_val,
                    text=a.get("text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    exact=bool(a.get("exact", False)),
                    normalized=bool(a.get("normalized", False)),
                    long_press_ms=int(a.get("long_press_ms") or 0),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **extra,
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
                    **post_obs,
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
                    **post_obs,
                )
            return res, None

        if name == "phone_input":
            extra = dict(post_obs)
            if a.get("expected_epoch") is not None:
                extra["expected_epoch"] = int(a["expected_epoch"])
            res = ctrl.input_text(
                str(a.get("text", "")),
                ref=_coerce_optional_int(a.get("ref")),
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
                **extra,
            )
            return res, None

        if name == "phone_key":
            if a.get("keys") is not None:
                res = ctrl.key_combo(
                    a["keys"],
                    hold_ms=int(a.get("hold_ms") or 0),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
                )
            else:
                res = ctrl.key(
                    a["key"],
                    long_press=bool(a.get("long_press", False)),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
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
                return ctrl.launch_app(str(a["app"]), confirm_token=eff_token, cancel_token=cancel_token, **post_obs), None
            if act == "stop":
                return ctrl.stop_app(str(a["app"]), confirm_token=eff_token, cancel_token=cancel_token, **post_obs), None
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
            if act == "open_deeplink":
                params = a.get("params")
                if params is not None and not isinstance(params, dict):
                    raise ValueError("phone_app(action='open_deeplink') 'params' must be an object")
                return (
                    ctrl.open_deeplink(
                        str(a["app"]),
                        str(a["route"]),
                        params,
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                        **post_obs,
                    ),
                    None,
                )
            if act == "list_deeplinks":
                return {"ok": True, "routes": ctrl.list_safe_deeplinks()}, None
            if act == "app_functions":
                return (
                    ctrl.list_app_functions(
                        package=a.get("package"),
                        limit=int(a.get("limit") or 40),
                        cancel_token=cancel_token,
                    ),
                    None,
                )
            if act == "open_url":
                return ctrl.open_url(str(a["url"]), confirm_token=eff_token, cancel_token=cancel_token, **post_obs), None
            if act == "open_setting":
                return (
                    ctrl.open_setting(
                        str(a["setting"]),
                        package=a.get("package"),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                        **post_obs,
                    ),
                    None,
                )
            if act == "open_search":
                return ctrl.open_global_search(confirm_token=eff_token, cancel_token=cancel_token, **post_obs), None
            if act == "statusbar":
                return (
                    ctrl.statusbar(
                        str(a.get("panel") or "notifications"),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                        **post_obs,
                    ),
                    None,
                )
            raise ValueError(f"Unknown phone_app action: {act!r}")

        if name == "phone_plan":
            steps = a.get("steps")
            if not isinstance(steps, list) or not steps:
                raise ValueError("phone_plan requires a non-empty 'steps' array")
            settle = float(a.get("settle_sec") if a.get("settle_sec") is not None else 0.25)
            obs_after = str(a.get("observe_after") or "diff")
            resume_idx = _coerce_optional_int(a.get("_resume_step_index"))
            if eff_token is not None and resume_idx is not None and 0 <= resume_idx < len(steps):
                # Replay ONLY the exact blocked step with `confirm_token` (never re-run prior completed steps!)
                resumed_step = steps[resume_idx]
                tail_steps = steps[resume_idx + 1 :]
                step_obs = "none" if tail_steps else obs_after
                step_settle = float(resumed_step.get("settle_sec") if resumed_step.get("settle_sec") is not None else settle)
                step_op = str(resumed_step.get("op") or "").strip().lower()
                first_res = _execute_single_plan_step_with_token(
                    ctrl,
                    resumed_step,
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    observe_after=step_obs,
                    settle_sec=step_settle,
                )
                if tail_steps and step_settle > 0.0 and step_op not in ("wait", "sleep"):
                    _cancellable_sleep_sync(step_settle, cancel_token)
                step_expect = resumed_step.get("expect") if isinstance(resumed_step.get("expect"), dict) else None
                if step_expect is not None:
                    ok_exp, exp_detail = _verify_plan_step_expect(ctrl, step_expect, cancel_token=cancel_token)
                    if not ok_exp:
                        return {
                            "ok": False,
                            "resumed_from_step": resume_idx,
                            "completed_steps": resume_idx + 1,
                            "failed_step_index": resume_idx,
                            "total_steps": len(steps),
                            "error": "expect_failed",
                            "message": f"Resumed plan step #{resume_idx} post-assertion failed: {exp_detail.get('reason')}",
                            "expect_failed": exp_detail,
                            "step_result": first_res,
                        }, None
                if not tail_steps:
                    return {
                        "ok": True,
                        "resumed_from_step": resume_idx,
                        "completed_steps": len(steps),
                        "total_steps": len(steps),
                        "step_result": first_res,
                    }, None
                try:
                    tail_res = ctrl.run_plan(
                        tail_steps,
                        settle_sec=settle,
                        observe_after=obs_after,
                        cancel_token=cancel_token,
                    )
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        conf = dict(getattr(exc, "confirmation", {}) or {})
                        offset = resume_idx + 1
                        conf["completed_steps"] = int(conf.get("completed_steps", 0) or 0) + offset
                        conf["failed_step_index"] = int(conf.get("failed_step_index", 0) or 0) + offset
                        conf["total_steps"] = len(steps)
                        exc.confirmation = conf  # type: ignore[attr-defined]
                    raise
                return {
                    "ok": bool(tail_res.get("ok", True)) if isinstance(tail_res, dict) else True,
                    "resumed_from_step": resume_idx,
                    "replayed_step_result": first_res,
                    "tail_plan_result": tail_res,
                }, None
            res = ctrl.run_plan(
                steps,
                settle_sec=settle,
                observe_after=obs_after,
                cancel_token=cancel_token,
            )
            return res, None

        if name == "phone_scroll_find":
            want_tap = bool(a.get("tap_on_found", False))
            obs_after = str(a.get("observe_after") or "none")
            settle = float(a.get("settle_sec") or 0.3)
            resume_tap_kw = a.get("_resume_tap_kwargs") if eff_token is not None else None
            if eff_token is not None and isinstance(resume_tap_kw, dict) and resume_tap_kw:
                tap_res = ctrl.tap(
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **resume_tap_kw,
                )
                return {
                    "ok": True,
                    "found": True,
                    "resumed_tap_only": True,
                    "tapped": True,
                    "tap_result": tap_res,
                }, None
            try:
                res = ctrl.scroll_find(
                    text=a.get("text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    exact=bool(a.get("exact", False)),
                    direction=str(a.get("direction") or "down"),
                    max_swipes=int(a.get("max_swipes") if a.get("max_swipes") is not None else 6),
                    distance_ratio=float(a.get("distance_ratio") or 0.48),
                    duration_ms=int(a.get("duration_ms") or 500),
                    settle_sec=settle,
                    tap_on_found=False,
                    observe_after="none" if want_tap else obs_after,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_guard_blocked_exception(exc):
                    return (
                        {
                            "ok": False,
                            "error": "confirmation_required_unreplayable_scroll",
                            "message": str(exc),
                            "hint": "Scroll blocked on a protected screen; use single phone_swipe/phone_tap for confirmation replay.",
                        },
                        None,
                    )
                raise
            out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
            if want_tap and out.get("found"):
                el_dict = out.get("element") if isinstance(out.get("element"), dict) else {}
                matched_ref = _coerce_optional_int(el_dict.get("ref"))
                matched_epoch = _coerce_optional_int(out.get("ui_epoch"))
                tap_kw: dict[str, Any] = {}
                if matched_ref is not None:
                    tap_kw["ref"] = matched_ref
                    if matched_epoch is not None:
                        tap_kw["expected_epoch"] = matched_epoch
                elif a.get("text") or a.get("desc") or a.get("res_id"):
                    tap_kw["text"] = a.get("text")
                    tap_kw["desc"] = a.get("desc")
                    tap_kw["res_id"] = a.get("res_id")
                    tap_kw["exact"] = bool(a.get("exact", False))
                if obs_after and obs_after != "none":
                    tap_kw["observe_after"] = obs_after
                    tap_kw["settle_sec"] = settle
                if tap_kw:
                    try:
                        tap_res = ctrl.tap(
                            confirm_token=eff_token,
                            cancel_token=cancel_token,
                            **tap_kw,
                        )
                    except Exception as exc:
                        if is_guard_blocked_exception(exc):
                            setattr(exc, "_tspi_live_resume_tap_kwargs", dict(tap_kw))
                        raise
                    out["tapped"] = True
                    out["tap_result"] = tap_res
            return out, None

        if name == "phone_collect_list":
            try:
                res = ctrl.collect_list(
                    direction=str(a.get("direction") or "down"),
                    max_pages=int(a.get("max_pages") if a.get("max_pages") is not None else 4),
                    max_items=int(a.get("max_items") if a.get("max_items") is not None else 40),
                    max_chars=int(a["max_chars"]) if a.get("max_chars") is not None else None,
                    distance_ratio=float(a.get("distance_ratio") or 0.45),
                    duration_ms=int(a.get("duration_ms") or 500),
                    settle_sec=float(a.get("settle_sec") or 0.35),
                    clickable_only=bool(a.get("clickable_only", False)),
                    cancel_token=cancel_token,
                )
                return res, None
            except Exception as exc:
                if is_guard_blocked_exception(exc):
                    return (
                        {
                            "ok": False,
                            "error": "confirmation_required_unreplayable_batch",
                            "message": str(exc),
                            "hint": "Multi-page collect_list cannot auto-replay on a protected screen; use single actions.",
                        },
                        None,
                    )
                raise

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
