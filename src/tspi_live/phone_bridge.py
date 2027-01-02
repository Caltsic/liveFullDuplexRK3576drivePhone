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
import math
import re
import secrets
import threading
import time
from typing import Any, Callable

from .events import PendingConfirmation
from .exceptions import ConfirmationError, LiveError

# Extended Chinese & English app name -> candidate Android packages supplementing Stage-1
# `tspi_phone.DEFAULT_APP_ALIASES` (ordered with ColorOS/realme/OPPO + standard OEM fallbacks).
EXTENDED_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "天气": ("com.coloros.weather2", "com.miui.weather2", "com.huawei.android.totemweather", "com.sec.android.daemonapp"),
    "天气预报": ("com.coloros.weather2", "com.miui.weather2", "com.huawei.android.totemweather"),
    "weather": ("com.coloros.weather2", "com.miui.weather2", "com.huawei.android.totemweather"),
    "系统设置": ("com.android.settings",),
    "小红书": ("com.xingin.xhs",),
    "xiaohongshu": ("com.xingin.xhs",),
    "rednote": ("com.xingin.xhs",),
    "拼多多": ("com.xunmeng.pinduoduo",),
    "pdd": ("com.xunmeng.pinduoduo",),
    "微博": ("com.sina.weibo",),
    "weibo": ("com.sina.weibo",),
    "知乎": ("com.zhihu.android",),
    "zhihu": ("com.zhihu.android",),
    "百度": ("com.baidu.searchbox",),
    "baidu": ("com.baidu.searchbox",),
    "百度网盘": ("com.baidu.netdisk",),
    "百度地图": ("com.baidu.BaiduMap",),
    "贴吧": ("com.baidu.tieba",),
    "百度贴吧": ("com.baidu.tieba",),
    "夸克": ("com.quark.browser",),
    "夸克浏览器": ("com.quark.browser",),
    "quark": ("com.quark.browser",),
    "qq": ("com.tencent.mobileqq",),
    "腾讯qq": ("com.tencent.mobileqq",),
    "饿了么": ("me.ele",),
    "闲鱼": ("com.taobao.idlefish",),
    "钉钉": ("com.alibaba.android.rimet",),
    "飞书": ("com.ss.android.lark",),
    "企业微信": ("com.tencent.wework",),
    "12306": ("com.MobileTicket",),
    "铁路12306": ("com.MobileTicket",),
    "携程": ("ctrip.android.view",),
    "携程旅行": ("ctrip.android.view",),
    "腾讯视频": ("com.tencent.qqlive",),
    "爱奇艺": ("com.qiyi.video",),
    "优酷": ("com.youku.phone",),
    "酷狗": ("com.kugou.android",),
    "酷狗音乐": ("com.kugou.android",),
    "喜马拉雅": ("com.ximalaya.ting.android",),
    "滴滴": ("com.sdu.didi.psnger",),
    "滴滴出行": ("com.sdu.didi.psnger",),
    "大众点评": ("com.dianping.v1",),
    "应用商店": ("com.heytap.market", "com.xiaomi.market", "com.huawei.appmarket"),
    "软件商店": ("com.heytap.market", "com.xiaomi.market", "com.huawei.appmarket"),
    "录音": ("com.coloros.soundrecorder", "com.android.soundrecorder"),
    "录音机": ("com.coloros.soundrecorder", "com.android.soundrecorder"),
    "电话": ("com.android.dialer", "com.android.contacts"),
    "拨号": ("com.android.dialer", "com.android.contacts"),
    "网易云": ("com.netease.cloudmusic",),
    "网易云音乐": ("com.netease.cloudmusic",),
    "地图": ("com.autonavi.minimap", "com.baidu.BaiduMap"),
}
_APP_ALIAS_PREFIX_RE = re.compile(r"^(?:打开|启动|进入)")
_APP_ALIAS_SUFFIX_RE = re.compile(r"(?:应用|软件|客户端|app)$", re.IGNORECASE)
_ANDROID_PKG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+(?:/[A-Za-z0-9_.$]+)?$")


def resolve_app_alias_candidates(raw_app: str) -> tuple[str, ...]:
    """Resolve an extended Chinese/English app alias to candidate Android package names."""
    clean = " ".join((raw_app or "").split()).strip()
    if not clean or _ANDROID_PKG_RE.match(clean):
        return ()
    low = clean.lower()
    if low in EXTENDED_APP_ALIASES:
        return EXTENDED_APP_ALIASES[low]
    stripped = _APP_ALIAS_SUFFIX_RE.sub("", _APP_ALIAS_PREFIX_RE.sub("", low)).strip()
    if stripped and stripped in EXTENDED_APP_ALIASES:
        return EXTENDED_APP_ALIASES[stripped]
    return ()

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
        "name": "phone_smart_scroll",
        "description": (
            "Container-aware, physics-damped scroll that auto-detects half-screen comment drawers, "
            "scrollable containers, and IME keyboards to eliminate fling overshoot. Prefer this over raw "
            "phone_swipe whenever scrolling lists or comment sheets. Supports observe_after='diff'. Guard-checked."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "direction": {
                    "type": "STRING",
                    "enum": ["down", "up", "left", "right"],
                    "description": "Content direction aligned with tspi_phone: down=lower, up=upper, right=next page on right, left=previous page on left.",
                },
                "amount": {
                    "type": "STRING",
                    "enum": ["tiny", "small", "half", "page", "fling"],
                    "description": "tiny/small = zero-inertia damped fine scroll; half = reading scroll; fling = short-video flip.",
                },
                "region": {
                    "type": "STRING",
                    "enum": ["auto", "lower", "comment_sheet", "upper", "full"],
                    "description": "Container region hint (default 'auto' detects comment sheets and IME automatically).",
                },
                "observe_after": {"type": "STRING", "enum": ["none", "diff", "full"]},
                "settle_sec": {"type": "NUMBER"},
            },
            "required": ["direction"],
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
    if s.startswith("#"):
        s = s[1:].strip()
    try:
        return int(s)
    except ValueError:
        return int(float(s))


_SUBMIT_LABEL_EXACT: frozenset[str] = frozenset(
    {
        "发送",
        "发布",
        "发表",
        "搜索",
        "提交",
        "send",
        "post",
        "search",
        "submit",
    }
)
_SUBMIT_ID_HINTS: tuple[str, ...] = (
    "send",
    "publish",
    "submit",
    "post_comment",
    "btn_send",
    "iv_send",
    "tv_send",
    "search_btn",
)
_DANGEROUS_SUBMIT_RE = re.compile(
    r"(支付|付款|转账|确认付款|立即支付|立刻付款|下单|订单|提交订单|购买|立即购买|结算|红包|发红包|"
    r"提现|充值|验证码|获取验证码|授权|买入|卖出|删除|注销|卸载|清空|确认删除|"
    r"pay|transfer|order|checkout|buy|purchase|withdraw|red_packet|otp|code|auth|verify|confirm|delete|remove|uninstall)",
    re.IGNORECASE,
)


def _parse_coord_float(raw: Any, label: str = "coordinate") -> float:
    if isinstance(raw, bool):
        raise ValueError(f"Boolean {label} ({raw!r}) is not valid; expected numbers in 0..1000.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} ({raw!r}); expected numbers in 0..1000.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite {label} ({raw!r}); expected numbers in 0..1000.")
    return val


def _normalize_grid_point(
    x_raw: Any,
    y_raw: Any,
    *,
    normalized_flag: bool | None = None,
) -> tuple[float, float, bool]:
    """Validate and convert `(x, y)` coordinates onto Stage-1 `[0.0, 1.0]` normalized space.

    Live hand-eye tools use Gemini's native `0..1000` normalized grid (`0=left/top, 1000=right/bottom`),
    while preserving legacy `[0.0, 1.0]` fractional float coordinates and rejecting out-of-range
    pixel guesses (e.g. `(925, 2627)` on a `1264x2780` display) instead of blindly tapping.
    """
    x = _parse_coord_float(x_raw, "x")
    y = _parse_coord_float(y_raw, "y")

    if normalized_flag is False:
        if x < 0.0 or y < 0.0:
            raise ValueError(f"Negative pixel coordinates ({x}, {y}) are not allowed.")
        return x, y, False

    if x < 0.0 or y < 0.0 or x > 1000.0 or y > 1000.0:
        raise ValueError(
            f"Coordinates ({x_raw}, {y_raw}) exceed the 0..1000 normalized grid! "
            "Do NOT guess raw screen pixels; use `ref`/`text` from `post_screen.elements` or `x, y` in 0..1000."
        )

    if normalized_flag is True:
        if x <= 1.0 and y <= 1.0:
            return x, y, True
        return x / 1000.0, y / 1000.0, True

    # Auto mode: accept legacy `[0.0, 1.0]` fractional coordinates; otherwise treat as `0..1000` grid
    if x <= 1.0 and y <= 1.0 and ((0.0 < x < 1.0) or (0.0 < y < 1.0)):
        return x, y, True
    return x / 1000.0, y / 1000.0, True


def _normalize_grid_segment(
    x1_raw: Any,
    y1_raw: Any,
    x2_raw: Any,
    y2_raw: Any,
    *,
    normalized_flag: bool | None = None,
) -> tuple[float, float, float, float, bool]:
    """Validate and jointly normalize swipe/drag segment endpoints so both points share one scale."""
    x1 = _parse_coord_float(x1_raw, "x1")
    y1 = _parse_coord_float(y1_raw, "y1")
    x2 = _parse_coord_float(x2_raw, "x2")
    y2 = _parse_coord_float(y2_raw, "y2")
    vals = (x1, y1, x2, y2)

    if normalized_flag is False:
        if any(v < 0.0 for v in vals):
            raise ValueError(f"Negative pixel swipe coordinates {vals} are not allowed.")
        return x1, y1, x2, y2, False

    if any(v < 0.0 or v > 1000.0 for v in vals):
        raise ValueError(
            f"Swipe coordinates ({x1_raw}, {y1_raw})->({x2_raw}, {y2_raw}) exceed the 0..1000 normalized grid! "
            "Use `direction` or endpoints in 0..1000."
        )

    if normalized_flag is True:
        if all(v <= 1.0 for v in vals):
            return x1, y1, x2, y2, True
        return x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0, True

    if all(v <= 1.0 for v in vals) and any(0.0 < v < 1.0 for v in vals):
        return x1, y1, x2, y2, True
    return x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0, True


def _short_res_id(res_id: str) -> str:
    s = (res_id or "").strip()
    if not s:
        return ""
    if ":id/" in s:
        s = s.split(":id/", 1)[1]
    elif "/" in s:
        s = s.rsplit("/", 1)[1]
    return s[:28]


def _infer_element_role(el: Any) -> str:
    cls_low = str(getattr(el, "cls", "") or "").lower()
    if bool(getattr(el, "editable", False)) or "edittext" in cls_low:
        return "edit"
    if bool(getattr(el, "checkable", False)) or "switch" in cls_low or "checkbox" in cls_low:
        return "switch"
    clickable = bool(getattr(el, "clickable", False)) or bool(getattr(el, "long_clickable", False))
    text = str(getattr(el, "text", "") or "").strip()
    desc = str(getattr(el, "desc", "") or "").strip()
    if clickable:
        return "button" if (text or desc) else "icon"
    return "text"


def _norm_box_1000(bounds: Any, orig_w: int, orig_h: int) -> list[int] | None:
    if not bounds or len(bounds) != 4 or orig_w <= 0 or orig_h <= 0:
        return None
    try:
        l, t, r, b = (int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3]))
    except (TypeError, ValueError):
        return None
    return [
        max(0, min(1000, int(round(l * 1000.0 / orig_w)))),
        max(0, min(1000, int(round(t * 1000.0 / orig_h)))),
        max(0, min(1000, int(round(r * 1000.0 / orig_w)))),
        max(0, min(1000, int(round(b * 1000.0 / orig_h)))),
    ]


def _format_compact_element(el: Any, orig_w: int, orig_h: int) -> dict[str, Any] | None:
    """Format a `UiElement` (or dict) into a compact, privacy-safe `0..1000` grounding record."""
    if isinstance(el, dict):
        if el.get("password"):
            return None
        flags_in = el.get("flags") or []
        if isinstance(flags_in, (list, tuple)) and "password" in flags_in:
            return None
        flag_set = {str(f).lower() for f in flags_in} if isinstance(flags_in, (list, tuple)) else set()
        cls_low = str(el.get("cls") or "").lower()
        txt = str(el.get("text") or "").strip()
        desc = str(el.get("desc") or "").strip()
        if "edit" in flag_set or "edittext" in cls_low:
            role = "edit"
        elif "checked" in flag_set or "unchecked" in flag_set or "switch" in cls_low or "checkbox" in cls_low:
            role = "switch"
        elif "click" in flag_set or "long" in flag_set:
            role = "button" if (txt or desc) else "icon"
        else:
            role = "text"
        out: dict[str, Any] = {"role": role}
        if el.get("ref") is not None:
            out["ref"] = int(el["ref"])
        if txt:
            out["text"] = txt[:48]
        if desc and desc != txt:
            out["desc"] = desc[:48]
        sid = _short_res_id(str(el.get("id") or el.get("res_id") or ""))
        if sid:
            out["id"] = sid
        if flags_in:
            out["flags"] = [str(f) for f in flags_in[:5]]
        box = _norm_box_1000(el.get("bounds"), orig_w, orig_h)
        if box is not None:
            out["box"] = box
        return out

    if bool(getattr(el, "password", False)):
        return None
    out = {
        "ref": int(getattr(el, "ref", 0) or 0),
        "role": _infer_element_role(el),
    }
    txt = str(getattr(el, "text", "") or "").strip()
    desc = str(getattr(el, "desc", "") or "").strip()
    if txt:
        out["text"] = txt[:48]
    if desc and desc != txt:
        out["desc"] = desc[:48]
    sid = _short_res_id(str(getattr(el, "res_id", "") or ""))
    if sid:
        out["id"] = sid
    flags: list[str] = []
    if getattr(el, "clickable", False):
        flags.append("click")
    if getattr(el, "long_clickable", False):
        flags.append("long")
    if getattr(el, "editable", False):
        flags.append("edit")
    if getattr(el, "focused", False):
        flags.append("focus")
    if getattr(el, "checkable", False):
        flags.append("checked" if getattr(el, "checked", False) else "unchecked")
    if not getattr(el, "enabled", True):
        flags.append("disabled")
    if flags:
        out["flags"] = flags
    box = _norm_box_1000(getattr(el, "bounds", None), orig_w, orig_h)
    if box is not None:
        out["box"] = box
    return out


def _is_status_bar_element(el: Any, orig_h: int) -> bool:
    """Identify top Android system status-bar chrome (carrier/clock/battery/NFC/signal)."""
    if orig_h <= 0:
        return False
    bounds = getattr(el, "bounds", None)
    if not bounds or len(bounds) != 4:
        return False
    try:
        b = int(bounds[3])
    except (TypeError, ValueError):
        return False
    editable = bool(getattr(el, "editable", False)) or ("edittext" in str(getattr(el, "cls", "") or "").lower())
    focused = bool(getattr(el, "focused", False))
    if editable or focused:
        return False
    if b <= int(orig_h * 0.045):
        return True
    res_id_raw = str(getattr(el, "res_id", "") or "").lower()
    return res_id_raw.startswith("com.android.systemui:") and b <= int(orig_h * 0.06)


def _extract_visible_texts(elements: Any, *, orig_h: int = 0, limit: int = 40) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for el in elements or ():
        if bool(getattr(el, "password", False)):
            continue
        if _is_status_bar_element(el, orig_h):
            continue
        lbl = str(getattr(el, "text", "") or "").strip() or str(getattr(el, "desc", "") or "").strip()
        if not lbl:
            continue
        short = lbl[:48]
        if short not in seen:
            seen.add(short)
            out.append(short)
            if len(out) >= limit:
                break
    return out


def build_post_screen_summary(
    raw_frame: dict[str, Any] | None,
    *,
    before_meta: dict[str, Any] | None = None,
    max_elements: int = 22,
) -> dict[str, Any] | None:
    """Build a compact, privacy-gated `post_screen` UI summary (with `0..1000` boxes) for `toolResponse`."""
    if not raw_frame:
        return None
    pkg = str(raw_frame.get("package") or "")
    act = str(raw_frame.get("activity") or "")
    ui_epoch = raw_frame.get("ui_epoch")
    flag_secure = bool(raw_frame.get("flag_secure", False))
    has_password = bool(raw_frame.get("has_password", False))
    locked = bool(raw_frame.get("locked", False))
    if flag_secure or has_password:
        redacted_out: dict[str, Any] = {
            "package": pkg,
            "activity": act,
            "ui_epoch": ui_epoch,
            "privacy_redacted": True,
            "reason": "flag_secure" if flag_secure else "password_field",
            "elements": [],
        }
        if locked:
            redacted_out["locked"] = True
        return redacted_out

    orig_w = int(raw_frame.get("orig_width") or raw_frame.get("width") or 0)
    orig_h = int(raw_frame.get("orig_height") or raw_frame.get("height") or 0)
    screen_area = float(orig_w * orig_h) if (orig_w > 0 and orig_h > 0) else 0.0
    ime_visible = bool(raw_frame.get("ime_visible", False))
    elements_raw = raw_frame.get("elements") or ()

    scored: list[tuple[tuple[int, int, int], tuple[int, int], dict[str, Any]]] = []
    focused_input: dict[str, Any] | None = None
    first_editable: dict[str, Any] | None = None

    for el in elements_raw:
        if bool(getattr(el, "password", False)):
            continue
        bounds = getattr(el, "bounds", None)
        if not bounds or len(bounds) != 4:
            continue
        l, t, r, b = (int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3]))
        bw, bh = r - l, b - t
        if bw <= 0 or bh <= 0:
            continue
        editable = bool(getattr(el, "editable", False)) or ("edittext" in str(getattr(el, "cls", "") or "").lower())
        focused = bool(getattr(el, "focused", False))
        clickable = bool(getattr(el, "clickable", False))
        long_click = bool(getattr(el, "long_clickable", False))
        checkable = bool(getattr(el, "checkable", False))
        txt = str(getattr(el, "text", "") or "").strip()
        desc = str(getattr(el, "desc", "") or "").strip()
        has_label = bool(txt or desc)

        if screen_area > 0.0 and (bw * bh) / screen_area >= 0.65:
            if not (editable or focused):
                continue
        # Skip Android top status-bar chrome (carrier, NFC, silent, Wi-Fi, clock) so Top-22 slots
        # go to real app controls instead of system status icons.
        if _is_status_bar_element(el, orig_h):
            continue
        if not (has_label or editable or focused or clickable or long_click or checkable):
            continue

        rec = _format_compact_element(el, orig_w, orig_h)
        if rec is None:
            continue
        if editable and focused and focused_input is None:
            focused_input = rec
        elif editable and first_editable is None:
            first_editable = rec

        if editable or focused:
            prio = 0
        elif (clickable or long_click or checkable) and has_label:
            prio = 1
        elif has_label:
            prio = 2
        else:
            prio = 3
        scored.append(((prio, t, l), (t, l), rec))

    scored.sort(key=lambda item: item[0])
    chosen = scored[: max(1, int(max_elements))]
    # Present selected elements in natural top-to-bottom, left-to-right reading order
    chosen.sort(key=lambda item: item[1])
    compact_els = [item[2] for item in chosen]

    if focused_input is None and ime_visible and first_editable is not None:
        focused_input = first_editable

    summary: dict[str, Any] = {
        "package": pkg,
        "activity": act,
        "ui_epoch": ui_epoch,
        "ime_visible": ime_visible,
        "elements": compact_els,
    }
    if locked:
        summary["locked"] = True
    if orig_w > 0 and orig_h > 0:
        summary["screen_size"] = [orig_w, orig_h]
    if focused_input is not None:
        summary["focused_input"] = focused_input

    if before_meta is not None and not before_meta.get("privacy_redacted"):
        b_pkg = str(before_meta.get("package") or "")
        b_act = str(before_meta.get("activity") or "")
        b_ime = bool(before_meta.get("ime_visible", False))
        b_hash = str(before_meta.get("ui_hash") or "")
        a_hash = str(raw_frame.get("ui_hash") or "")
        b_texts = list(before_meta.get("visible_texts") or ())
        a_texts = _extract_visible_texts(elements_raw, orig_h=orig_h)
        b_set = set(b_texts)
        a_set = set(a_texts)
        added = [t for t in a_texts if t not in b_set][:6]
        removed = [t for t in b_texts if t not in a_set][:6]
        pkg_changed = (b_pkg != pkg) or (b_act != act)
        ime_changed = b_ime != ime_visible
        hash_changed = bool(b_hash and a_hash and b_hash != a_hash)
        screen_changed = bool(pkg_changed or ime_changed or hash_changed or added or removed)
        summary["screen_changed"] = screen_changed
        diff: dict[str, Any] = {}
        if pkg_changed:
            diff["package_changed"] = f"{b_pkg} -> {pkg}"
        if ime_changed:
            diff["ime_visible"] = ime_visible
        if added:
            diff["added_texts"] = added
        if removed:
            diff["removed_texts"] = removed
        if diff:
            summary["diff_summary"] = diff

    return summary


def _is_search_input_widget(el: Any | None) -> bool:
    if el is None:
        return False
    rid = str(getattr(el, "res_id", "") or "").lower()
    desc = str(getattr(el, "desc", "") or "").lower()
    return ("search" in rid) or ("search" in desc) or ("搜索" in desc)


def _find_submit_buttons(
    elements: Any,
    orig_w: int,
    orig_h: int,
    *,
    draft_el: Any | None = None,
) -> list[tuple[Any, dict[str, Any]]]:
    """Identify safe, enabled, clickable, spatially-aligned send/publish/search buttons."""
    draft_cy: int | None = None
    draft_bh: int = 0
    if draft_el is not None:
        db = getattr(draft_el, "bounds", None)
        if db and len(db) == 4:
            dl, dt, dr, db_y = (int(db[0]), int(db[1]), int(db[2]), int(db[3]))
            if dr > dl and db_y > dt:
                draft_cy = (dt + db_y) // 2
                draft_bh = db_y - dt
    draft_is_search = _is_search_input_widget(draft_el)
    draft_is_single_line = bool(draft_cy is not None and orig_h > 0 and draft_bh < int(orig_h * 0.20))

    cands: list[tuple[tuple[int, int, int, int], Any, dict[str, Any]]] = []
    for el in elements or ():
        if el is draft_el:
            continue
        if bool(getattr(el, "password", False)) or not bool(getattr(el, "enabled", True)):
            continue
        if bool(getattr(el, "editable", False)):
            continue
        if _is_status_bar_element(el, orig_h):
            continue
        bounds = getattr(el, "bounds", None)
        if not bounds or len(bounds) != 4:
            continue
        try:
            l, t, r, b = (int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3]))
        except (TypeError, ValueError):
            continue
        if r <= l or b <= t:
            continue

        txt = str(getattr(el, "text", "") or "").strip()
        desc = str(getattr(el, "desc", "") or "").strip()
        sid = _short_res_id(str(getattr(el, "res_id", "") or ""))
        combined = f"{txt} {desc} {sid}"
        if _DANGEROUS_SUBMIT_RE.search(combined):
            continue
        clickable = bool(getattr(el, "clickable", False))
        cls_low = str(getattr(el, "cls", "") or "").lower()
        # Require actual clickability (or explicit Button widget) — never match static TextView/ImageView headers
        if not (clickable or ("button" in cls_low)):
            continue

        t_low = txt.lower()
        d_low = desc.lower()
        s_low = sid.lower()
        exact_label = t_low if t_low in _SUBMIT_LABEL_EXACT else (d_low if d_low in _SUBMIT_LABEL_EXACT else "")
        exact_hit = bool(exact_label)
        # Restrict res_id heuristic strictly to unlabeled icon-only clickable controls (or those also matching exact label)
        # so labeled buttons like `btn_submit_order` ("提交订单") NEVER match loosely on res_id!
        unlabeled = not txt and not desc
        id_hit = clickable and (unlabeled or exact_hit) and any(h in s_low for h in _SUBMIT_ID_HINTS)
        if not (exact_hit or id_hit):
            continue

        cx = (l + r) // 2
        cy = (t + b) // 2
        near_draft = 1
        if draft_cy is not None:
            max_dy = max(180, int(orig_h * 0.14)) if orig_h > 0 else 220
            if abs(cy - draft_cy) <= max_dy:
                near_draft = 0
            else:
                # Enforce spatial alignment so unrelated top-bar "搜索" / bottom-tab "发布" are never auto-tapped!
                if id_hit and not exact_hit:
                    continue
                if exact_label in ("搜索", "search"):
                    max_search_dy = max(240, int(orig_h * 0.18)) if orig_h > 0 else 260
                    if not (draft_is_search and abs(cy - draft_cy) <= max_search_dy):
                        continue
                elif exact_label in ("提交", "submit"):
                    continue
                elif exact_label in ("发送", "发布", "发表", "send", "post"):
                    # Single-line chat/comment bars have Send right beside the bar; only multi-line
                    # compose editors place a top-right toolbar "发布"/"发送" button outside `near_draft`.
                    if draft_is_single_line or not (orig_w > 0 and cx >= int(orig_w * 0.65)):
                        continue

        rec = _format_compact_element(el, orig_w, orig_h)
        if rec is None:
            continue
        in_lower_or_right = 0 if ((orig_h > 0 and cy >= orig_h * 0.35) or (orig_w > 0 and cx >= orig_w * 0.65)) else 1
        rank = (near_draft, 0 if exact_hit else 1, in_lower_or_right, -cx)
        cands.append((rank, el, rec))

    cands.sort(key=lambda item: item[0])
    return [(item[1], item[2]) for item in cands]


def _find_draft_input_element(elements: Any, typed_text: str) -> Any | None:
    """Return the visible non-password editable input widget still containing `typed_text`, if any."""
    needle = (typed_text or "").strip()
    if not needle:
        return None
    short_needle = needle[:16]
    fallback_match: Any | None = None
    for el in elements or ():
        if bool(getattr(el, "password", False)):
            continue
        cls_low = str(getattr(el, "cls", "") or "").lower()
        sid_low = _short_res_id(str(getattr(el, "res_id", "") or "")).lower()
        is_input_widget = (
            bool(getattr(el, "editable", False))
            or ("edittext" in cls_low)
            or (bool(getattr(el, "focused", False)) and any(k in sid_low for k in ("edit", "input", "comment_et", "search_src")))
        )
        if not is_input_widget:
            continue
        val = str(getattr(el, "text", "") or "").strip()
        if not val:
            continue
        if needle == val or needle in val or (len(short_needle) >= 3 and short_needle in val):
            if bool(getattr(el, "focused", False)):
                return el
            if fallback_match is None:
                fallback_match = el
    return fallback_match


def _input_still_holds_draft(elements: Any, typed_text: str) -> bool:
    """Return True if a visible non-password editable input field still contains `typed_text`."""
    return _find_draft_input_element(elements, typed_text) is not None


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
        raw_target = str(step["app"])
        cands = resolve_app_alias_candidates(raw_target)
        resolved = cands[0] if cands else raw_target
        return ctrl.launch_app(
            resolved,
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
        self._meta_lock = threading.Lock()
        self._pending_confirmation: PendingConfirmation | None = None
        self._last_screen_meta: dict[str, Any] | None = None
        self._pkg_installed_cache: dict[str, tuple[bool, float]] = {}
        self._pkg_cache_ttl_sec: float = 120.0
        self._closed = False

    def _resolve_app_target(
        self,
        ctrl: Any,
        raw_app: str,
        *,
        cancel_token: Any | None = None,
    ) -> str:
        """Resolve common Chinese/English app aliases not in Stage-1 `tspi_phone` to an installed package.

        Probes per candidate via `ctrl.list_apps(query=cand, third_party_only=False, limit=10)` so devices
        with >300 installed packages are never affected by Stage-1 `list_apps` 300-entry global truncation.
        """
        clean = str(raw_app or "").strip()
        if not clean:
            return clean
        candidates = resolve_app_alias_candidates(clean)
        if not candidates:
            return clean
        if len(candidates) == 1:
            return candidates[0]

        has_list_apps = hasattr(ctrl, "list_apps")
        now_m = time.monotonic()
        for cand in candidates:
            with self._meta_lock:
                cached = self._pkg_installed_cache.get(cand)
            if cached is not None and (now_m - cached[1]) <= self._pkg_cache_ttl_sec:
                if cached[0]:
                    return cand
                continue
            if not has_list_apps:
                break
            try:
                res = ctrl.list_apps(
                    query=cand,
                    third_party_only=False,
                    limit=10,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    raise
                res = None
            if res is None or (isinstance(res, dict) and res.get("ok") is False):
                continue
            if isinstance(res, dict):
                raw_list = res.get("packages") or res.get("apps") or res.get("items") or ()
            elif isinstance(res, (list, tuple)):
                raw_list = res
            else:
                continue
            parsed: set[str] = set()
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    parsed.add(item.strip())
                elif isinstance(item, dict):
                    pkg = str(item.get("package") or item.get("name") or "").strip()
                    if pkg:
                        parsed.add(pkg)
            is_inst = cand in parsed
            with self._meta_lock:
                if len(self._pkg_installed_cache) >= 256:
                    self._pkg_installed_cache.clear()
                self._pkg_installed_cache[cand] = (is_inst, time.monotonic())
            if is_inst:
                return cand
        return candidates[0]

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
                with self._meta_lock:
                    self._last_screen_meta = {
                        "package": pkg,
                        "activity": act,
                        "ui_epoch": getattr(ctrl, "ui_epoch", None),
                        "ime_visible": bool(getattr(st, "ime_visible", False)),
                        "privacy_redacted": True,
                    }
                return {
                    "jpeg_bytes": b"",
                    "package": pkg,
                    "activity": act,
                    "flag_secure": flag_secure,
                    "has_password": has_password,
                    "locked": bool(getattr(st, "locked", False)),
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
                    with self._meta_lock:
                        self._last_screen_meta = {
                            "package": pkg,
                            "activity": act,
                            "ui_epoch": getattr(ctrl, "ui_epoch", None),
                            "ime_visible": bool(getattr(st, "ime_visible", False)),
                            "privacy_redacted": True,
                        }
                    return {
                        "jpeg_bytes": b"",
                        "package": pkg,
                        "activity": act,
                        "flag_secure": True,
                        "has_password": False,
                        "locked": bool(getattr(st, "locked", False)),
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
                "locked": bool(getattr(st, "locked", False)),
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if not hasattr(ctrl, "observe"):
            return None
        pre_st = ctrl.state(cancel_token=cancel_token) if hasattr(ctrl, "state") else None
        if bool(getattr(pre_st, "flag_secure", False)):
            pre_pkg = str(getattr(pre_st, "package", "") or "")
            pre_act = str(getattr(pre_st, "activity", "") or "")
            pre_epoch = getattr(ctrl, "ui_epoch", None)
            with self._meta_lock:
                self._last_screen_meta = {
                    "package": pre_pkg,
                    "activity": pre_act,
                    "ui_epoch": pre_epoch,
                    "ime_visible": bool(getattr(pre_st, "ime_visible", False)),
                    "privacy_redacted": True,
                }
            return {
                "jpeg_bytes": b"",
                "package": pre_pkg,
                "activity": pre_act,
                "flag_secure": True,
                "has_password": False,
                "locked": bool(getattr(pre_st, "locked", False)),
                "ui_epoch": pre_epoch,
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
                pre_pkg = str(getattr(pre_st, "package", "") or "")
                pre_act = str(getattr(pre_st, "activity", "") or "")
                pre_epoch = getattr(ctrl, "ui_epoch", None)
                with self._meta_lock:
                    self._last_screen_meta = {
                        "package": pre_pkg,
                        "activity": pre_act,
                        "ui_epoch": pre_epoch,
                        "ime_visible": bool(getattr(pre_st, "ime_visible", False)),
                        "privacy_redacted": True,
                    }
                return {
                    "jpeg_bytes": b"",
                    "package": pre_pkg,
                    "activity": pre_act,
                    "flag_secure": True,
                    "has_password": False,
                    "locked": bool(getattr(pre_st, "locked", False)),
                    "ui_epoch": pre_epoch,
                    "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            raise
        st = getattr(obs, "state", None)
        ui = getattr(obs, "ui", None)
        ss = getattr(obs, "screenshot", None)
        if st is None and ui is None and ss is None:
            return None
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
        locked = bool(getattr(st, "locked", False))
        if flag_secure or has_password:
            with self._meta_lock:
                self._last_screen_meta = {
                    "package": pkg,
                    "activity": act,
                    "ui_epoch": ui_epoch,
                    "ime_visible": ime_visible,
                    "privacy_redacted": True,
                }
            return {
                "jpeg_bytes": b"",
                "package": pkg,
                "activity": act,
                "flag_secure": flag_secure,
                "has_password": has_password,
                "locked": locked,
                "ime_visible": ime_visible,
                "ui_epoch": ui_epoch,
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        b64 = getattr(ss, "inline_base64", "") or "" if ss is not None else ""
        jpeg_bytes = base64.b64decode(b64) if b64 else b""
        elements = tuple(getattr(ui, "elements", ()) or ()) if ui is not None else ()
        orig_w = int((getattr(ss, "orig_width", 0) if ss is not None else 0) or getattr(st, "width", 0) or 0)
        orig_h = int((getattr(ss, "orig_height", 0) if ss is not None else 0) or getattr(st, "height", 0) or 0)
        ui_hash = str(getattr(ui, "ui_hash", "") or "") if ui is not None else ""
        focused_window = str(getattr(st, "focused_window", "") or "")
        with self._meta_lock:
            self._last_screen_meta = {
                "package": pkg,
                "activity": act,
                "ui_epoch": ui_epoch,
                "ui_hash": ui_hash,
                "ime_visible": ime_visible,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "visible_texts": _extract_visible_texts(elements, orig_h=orig_h),
                "elements": elements,
                "privacy_redacted": False,
            }
        return {
            "jpeg_bytes": jpeg_bytes,
            "width": int(getattr(ss, "width", 0) or 0) if ss is not None else 0,
            "height": int(getattr(ss, "height", 0) or 0) if ss is not None else 0,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "elements": elements,
            "ui_epoch": ui_epoch,
            "ui_hash": ui_hash,
            "ime_visible": ime_visible,
            "locked": locked,
            "focused_window": focused_window,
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
            out_fp = fp_res.as_dict()
            if out_fp.get("executed"):
                self.invalidate_screen_meta()
            return out_fp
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

    def _get_cached_screen_meta(self) -> dict[str, Any] | None:
        with self._meta_lock:
            return dict(self._last_screen_meta) if self._last_screen_meta is not None else None

    def get_cached_screen_meta(self) -> dict[str, Any] | None:
        """Public snapshot of the latest privacy-safe cached screen metadata."""
        return self._get_cached_screen_meta()

    def invalidate_screen_meta(self) -> None:
        """Clear cached screen metadata after mutating actions whose post-screen was not re-captured."""
        with self._meta_lock:
            self._last_screen_meta = None

    def _update_screen_meta_from_observe(
        self,
        obs: Any,
        *,
        ctrl: Any,
        cancel_token: Any | None = None,
    ) -> dict[str, Any] | None:
        """Keep `_last_screen_meta` fresh after UI-only `phone_observe` while preserving strict privacy redaction."""
        st = getattr(obs, "state", None)
        ui = getattr(obs, "ui", None)
        ss = getattr(obs, "screenshot", None)
        if st is None and ui is None:
            return None
        pkg = str(getattr(st, "package", "") or "")
        act = str(getattr(st, "activity", "") or "")
        flag_secure = bool(getattr(st, "flag_secure", False))
        has_password = False
        if ui is not None and hasattr(ui, "has_password_field"):
            try:
                has_password = bool(ui.has_password_field())
            except Exception:
                has_password = True
        ime_visible = bool(getattr(st, "ime_visible", False))
        ui_omitted = bool(getattr(ui, "text_omitted", False)) if ui is not None else False
        ui_sparse = bool(getattr(ui, "is_sparse", False)) if ui is not None else False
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
            meta: dict[str, Any] = {
                "package": pkg,
                "activity": act,
                "ui_epoch": ui_epoch,
                "ime_visible": ime_visible,
                "privacy_redacted": True,
            }
        else:
            elements = tuple(getattr(ui, "elements", ()) or ()) if ui is not None else ()
            orig_w = int((getattr(ss, "orig_width", 0) if ss is not None else 0) or getattr(st, "width", 0) or 0)
            orig_h = int((getattr(ss, "orig_height", 0) if ss is not None else 0) or getattr(st, "height", 0) or 0)
            ui_hash = str(getattr(ui, "ui_hash", "") or "") if ui is not None else ""
            meta = {
                "package": pkg,
                "activity": act,
                "ui_epoch": ui_epoch,
                "ui_hash": ui_hash,
                "ime_visible": ime_visible,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "visible_texts": _extract_visible_texts(elements, orig_h=orig_h),
                "elements": elements,
                "privacy_redacted": False,
            }
        with self._meta_lock:
            self._last_screen_meta = meta
        return dict(meta)

    @staticmethod
    def _lookup_element_at_xy(meta: dict[str, Any] | None, tap_xy: tuple[int, int] | None) -> dict[str, Any] | None:
        if not meta or meta.get("privacy_redacted") or tap_xy is None:
            return None
        px, py = tap_xy
        els = meta.get("elements") or ()
        orig_w = int(meta.get("orig_width") or 0)
        orig_h = int(meta.get("orig_height") or 0)
        hits: list[tuple[int, int, Any]] = []
        for el in els:
            if bool(getattr(el, "password", False)):
                continue
            bounds = getattr(el, "bounds", None)
            if not bounds or len(bounds) != 4:
                continue
            l, t, r, b = (int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3]))
            if l <= px <= r and t <= py <= b:
                area = max(0, r - l) * max(0, b - t)
                inter = 0 if (getattr(el, "clickable", False) or getattr(el, "editable", False) or getattr(el, "long_clickable", False)) else 1
                hits.append((area, inter, el))
        if not hits:
            return None
        hits.sort(key=lambda item: (item[0], item[1]))
        return _format_compact_element(hits[0][2], orig_w, orig_h)

    def execute_direct_tool_sync(
        self,
        name: str,
        args: dict[str, Any],
        *,
        confirm_token: str | None = None,
        cancel_token: Any | None = None,
        capture_post_screen: bool = True,
        post_settle_sec: float | None = None,
        vision_max_width: int = 420,
        vision_max_bytes: int = 53248,
        include_raw_frame: bool = False,
    ) -> dict[str, Any]:
        """Execute a direct Live hand-eye primitive strictly through `ActionGuard`.

        Returns a structured JSON-safe dict enriched with synchronous `post_screen` (when
        `include_raw_frame=True`, also attaches internal `_raw_vision_frame` for `DualBrainOrchestrator`
        to push the exact matching SoM JPEG with zero duplicate ADB dumps). On `GuardBlockedError`
        records a `PendingConfirmation` (`source="direct"`) and returns `need_confirm=True`
        (NEVER bypasses `ActionGuard`).
        """
        ctrl, _ = self._ensure_ready()
        a = dict(args or {})
        # Security invariant (H1): NEVER accept confirm_token from model-supplied args!
        a.pop("confirm_token", None)
        eff_token = confirm_token
        t0 = time.perf_counter()
        before_meta = self._get_cached_screen_meta()
        can_observe = bool(capture_post_screen and hasattr(ctrl, "observe") and hasattr(ctrl, "state"))

        def _capture_post(
            settle: float,
            *,
            ref_before: dict[str, Any] | None = before_meta,
            max_elements: int = 22,
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            if not can_observe:
                return None, None
            if settle > 0.0:
                _cancellable_sleep_sync(settle, cancel_token)
            try:
                raw = self.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    raise
                return None, None
            if raw is None:
                return None, None
            summary = build_post_screen_summary(raw, before_meta=ref_before, max_elements=max_elements)
            return raw, summary

        def _attach_post(
            out: dict[str, Any],
            *,
            default_settle: float,
            ref_before: dict[str, Any] | None = before_meta,
            max_elements: int = 22,
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            eff_settle = default_settle if post_settle_sec is None else max(0.0, float(post_settle_sec))
            raw, summary = _capture_post(eff_settle, ref_before=ref_before, max_elements=max_elements)
            if summary is not None:
                out["post_screen"] = summary
                if "screen_changed" in summary:
                    out["screen_changed"] = summary["screen_changed"]
                if summary.get("ui_epoch") is not None:
                    out["ui_epoch"] = summary["ui_epoch"]
            if include_raw_frame and raw is not None:
                out["_raw_vision_frame"] = raw
            return raw, summary

        try:
            if cancel_token is not None and hasattr(cancel_token, "check"):
                cancel_token.check()
            if name == "phone_read_screen":
                if not (hasattr(ctrl, "observe") and hasattr(ctrl, "state")):
                    return {"ok": False, "error": "observe_unavailable", "message": "Controller does not support observe()."}
                raw = self.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
                if raw is None:
                    return {"ok": False, "error": "empty_observation", "message": "Failed to observe current screen."}
                summary = build_post_screen_summary(raw, before_meta=before_meta, max_elements=26)
                out: dict[str, Any] = {
                    "ok": True,
                    "action": "read_screen",
                    "post_screen": summary,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                if include_raw_frame:
                    out["_raw_vision_frame"] = raw
                if summary and summary.get("ui_epoch") is not None:
                    out["ui_epoch"] = summary["ui_epoch"]
                return out

            if name == "phone_tap":
                txt = str(a["text"]).strip() if a.get("text") else None
                desc = str(a["desc"]).strip() if a.get("desc") else None
                res_id = str(a["res_id"]).strip() if a.get("res_id") else None
                ref = _coerce_optional_int(a.get("ref"))
                expected_epoch = _coerce_optional_int(a.get("expected_epoch"))
                has_xy = a.get("x") is not None and a.get("y") is not None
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
                # Hybrid grounding order: visible text/desc/res_id first -> fallback to ref -> 0..1000 grid (x,y)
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
                elif has_xy:
                    norm_flag = a.get("normalized") if isinstance(a.get("normalized"), bool) else None
                    try:
                        nx, ny, use_norm = _normalize_grid_point(a["x"], a["y"], normalized_flag=norm_flag)
                    except ValueError as coord_exc:
                        err_out: dict[str, Any] = {
                            "ok": False,
                            "error": "coordinates_out_of_range",
                            "needs_frame_refresh": True,
                            "message": str(coord_exc),
                        }
                        _attach_post(err_out, default_settle=0.0)
                        err_out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                        return err_out
                    res = _do_tap(x=nx, y=ny, normalized=use_norm)
                else:
                    return {"ok": False, "error": "missing_tap_target", "message": "Provide text, ref, or (x, y) in 0..1000."}

                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                tap_xy = _extract_tap_xy(out)
                if tap_xy is not None:
                    out["tap_xy"] = list(tap_xy)
                orig_w = int((before_meta or {}).get("orig_width") or 0)
                orig_h = int((before_meta or {}).get("orig_height") or 0)
                if isinstance(out.get("element"), dict):
                    tapped_el = _format_compact_element(out["element"], orig_w, orig_h)
                    if tapped_el is not None:
                        out["tapped_element"] = tapped_el
                elif tap_xy is not None:
                    tapped_el = self._lookup_element_at_xy(before_meta, tap_xy)
                    if tapped_el is not None:
                        out["tapped_element"] = tapped_el
                _attach_post(out, default_settle=0.12)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_swipe":
                norm_flag = a.get("normalized") if isinstance(a.get("normalized"), bool) else None
                if bool(a.get("drag", False)):
                    try:
                        x1, y1, x2, y2, use_norm = _normalize_grid_segment(
                            a["x1"], a["y1"], a["x2"], a["y2"], normalized_flag=norm_flag
                        )
                    except (KeyError, ValueError) as coord_exc:
                        err_out = {
                            "ok": False,
                            "error": "coordinates_out_of_range",
                            "needs_frame_refresh": True,
                            "message": str(coord_exc),
                        }
                        _attach_post(err_out, default_settle=0.0)
                        err_out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                        return err_out
                    res = ctrl.drag_and_drop(
                        x1,
                        y1,
                        x2,
                        y2,
                        normalized=use_norm,
                        duration_ms=int(a.get("duration_ms") or 600),
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                else:
                    rx1, ry1, rx2, ry2 = a.get("x1"), a.get("y1"), a.get("x2"), a.get("y2")
                    coords_given = [v is not None for v in (rx1, ry1, rx2, ry2)]
                    sx1, sy1, sx2, sy2 = rx1, ry1, rx2, ry2
                    use_norm = bool(norm_flag) if norm_flag is not None else False
                    if any(coords_given):
                        if not all(coords_given):
                            err_out = {
                                "ok": False,
                                "error": "coordinates_out_of_range",
                                "needs_frame_refresh": True,
                                "message": "Provide all four swipe endpoints (x1, y1, x2, y2) in 0..1000, or use `direction`.",
                            }
                            _attach_post(err_out, default_settle=0.0)
                            err_out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                            return err_out
                        try:
                            sx1, sy1, sx2, sy2, use_norm = _normalize_grid_segment(
                                rx1, ry1, rx2, ry2, normalized_flag=norm_flag
                            )
                        except ValueError as coord_exc:
                            err_out = {
                                "ok": False,
                                "error": "coordinates_out_of_range",
                                "needs_frame_refresh": True,
                                "message": str(coord_exc),
                            }
                            _attach_post(err_out, default_settle=0.0)
                            err_out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                            return err_out
                    dist_ratio = float(a.get("distance_ratio") or 0.55)
                    raw_dur = a.get("duration_ms")
                    if raw_dur is not None:
                        eff_dur = int(raw_dur)
                    elif dist_ratio <= 0.35:
                        # Auto-damp fine directional swipes to eliminate high-inertia RecyclerView overshoot
                        eff_dur = 650
                    else:
                        eff_dur = 280
                    res = ctrl.swipe(
                        direction=a.get("direction"),
                        x1=sx1,
                        y1=sy1,
                        x2=sx2,
                        y2=sy2,
                        normalized=use_norm,
                        distance_ratio=dist_ratio,
                        duration_ms=eff_dur,
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                    )
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                _attach_post(out, default_settle=0.32)
                out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            if name == "phone_type_text":
                typed_text = str(a.get("text", ""))
                want_submit = bool(a.get("submit", False))
                res = ctrl.input_text(
                    typed_text,
                    ref=_coerce_optional_int(a.get("ref")),
                    locator_text=a.get("locator_text"),
                    desc=a.get("desc"),
                    res_id=a.get("res_id"),
                    strategy=str(a.get("strategy") or "auto"),
                    clear_first=bool(a.get("clear_first", False)),
                    submit=want_submit,
                    clear_clipboard_after=bool(a.get("clear_clipboard_after", False)),
                    restore_clipboard=bool(a.get("restore_clipboard", False)),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                )
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                out["typed"] = True

                raw_post, post_summary = _attach_post(
                    out,
                    default_settle=(0.22 if want_submit else 0.14),
                )

                def _meta_from_raw_frame(raw_f: dict[str, Any]) -> dict[str, Any]:
                    r_els = raw_f.get("elements") or ()
                    r_h = int(raw_f.get("orig_height") or raw_f.get("height") or 0)
                    return {
                        "package": str(raw_f.get("package") or ""),
                        "activity": str(raw_f.get("activity") or ""),
                        "ui_epoch": raw_f.get("ui_epoch"),
                        "ui_hash": str(raw_f.get("ui_hash") or ""),
                        "ime_visible": bool(raw_f.get("ime_visible", False)),
                        "visible_texts": _extract_visible_texts(r_els, orig_h=r_h),
                        "privacy_redacted": bool(raw_f.get("flag_secure") or raw_f.get("has_password")),
                    }

                def _draft_looks_submitted(
                    draft_widget: Any | None,
                    *,
                    ime_vis: bool,
                    summary: dict[str, Any] | None,
                    is_step2: bool = False,
                ) -> bool:
                    scr_changed = summary.get("screen_changed") if isinstance(summary, dict) else None
                    if draft_widget is None:
                        return scr_changed is not False
                    # Draft text is still present in the input widget.
                    # Only treat as submitted when IME closed AND focus dropped AND there is genuine
                    # post-submit evidence (not merely the typed draft itself changing `before_meta`!).
                    if ime_vis or bool(getattr(draft_widget, "focused", False)):
                        return False
                    diff = (summary.get("diff_summary") or {}) if isinstance(summary, dict) else {}
                    pkg_changed = bool(diff.get("package_changed"))
                    added = [str(t).strip() for t in (diff.get("added_texts") or []) if str(t).strip()]
                    needle = typed_text.strip()
                    has_non_draft_added = any(t != needle and (not needle or needle not in t) for t in added)
                    if is_step2:
                        # Relative to `post1_meta` (taken AFTER typing), Send tap still left draft behind:
                        # only consider submitted if navigation or non-draft result content appeared.
                        return bool(pkg_changed or has_non_draft_added)
                    # Step 1 (Enter): Android SearchViews (e.g. ColorOS Settings search) retain the query
                    # inside `search_src_text` while closing IME, dropping focus, and loading results.
                    if _is_search_input_widget(draft_widget) and scr_changed is True:
                        return True
                    return bool(pkg_changed or has_non_draft_added)

                # Verify whether `submit=True` actually submitted (Enter does NOT submit comments/messages
                # in Douyin/WeChat/Taobao, whereas Android search bars keep query text after closing IME!).
                # Auto-tap a safe spatially-aligned Send button strictly via ActionGuard (with fresh
                # `confirm_token=None`), or honestly report `submitted=False` / `submit_verified=False`.
                if want_submit and typed_text.strip():
                    if raw_post is None or raw_post.get("flag_secure") or raw_post.get("has_password"):
                        out["submitted"] = None
                        out["submit_verified"] = False
                    else:
                        post_els = raw_post.get("elements") or ()
                        orig_w = int(raw_post.get("orig_width") or raw_post.get("width") or 0)
                        orig_h = int(raw_post.get("orig_height") or raw_post.get("height") or 0)
                        post_epoch = _coerce_optional_int(raw_post.get("ui_epoch"))
                        ime_vis = bool(raw_post.get("ime_visible", False))
                        scr_changed = post_summary.get("screen_changed") if isinstance(post_summary, dict) else None
                        draft_el = _find_draft_input_element(post_els, typed_text)
                        if draft_el is not None and not _draft_looks_submitted(
                            draft_el, ime_vis=ime_vis, summary=post_summary, is_step2=False
                        ):
                            send_cands = _find_submit_buttons(post_els, orig_w, orig_h, draft_el=draft_el)
                            if send_cands:
                                top_el, top_info = send_cands[0]
                                tap_kw_send: dict[str, Any] = {"ref": int(top_el.ref)}
                                if post_epoch is not None:
                                    tap_kw_send["expected_epoch"] = post_epoch
                                try:
                                    # Security invariant (H3): NEVER forward the already-consumed `eff_token`
                                    # from `input_text` into this secondary `tap()` call.
                                    send_tap_res = ctrl.tap(
                                        confirm_token=None,
                                        cancel_token=cancel_token,
                                        **tap_kw_send,
                                    )
                                except Exception as send_exc:
                                    if is_guard_blocked_exception(send_exc):
                                        # Replay ONLY the send-button tap on approval — NEVER re-type text!
                                        pending = self.register_guard_block(
                                            send_exc,
                                            source="direct",
                                            replay_kind="phone_tap",
                                            replay_args=dict(tap_kw_send),
                                        )
                                        return {
                                            "ok": False,
                                            "typed": True,
                                            "submitted": False,
                                            "submit_verified": True,
                                            "need_confirm": True,
                                            "error": "confirmation_required",
                                            "message": str(send_exc),
                                            "confirmation": pending.to_public_dict(),
                                        }
                                    if is_task_cancelled_exception(send_exc):
                                        raise
                                    out["submitted"] = False
                                    out["submit_verified"] = True
                                    out["needs_send_tap"] = True
                                    out["send_buttons"] = [info for _, info in send_cands[:4]]
                                    out["warning"] = (
                                        "文字已输入但自动点击发送按钮失败，尚未发送！切勿重复调用 phone_type_text，"
                                        "请根据 post_screen 点击发送按钮。"
                                    )
                                else:
                                    tap_xy = _extract_tap_xy(send_tap_res)
                                    if tap_xy is not None:
                                        out["tap_xy"] = list(tap_xy)
                                    out["send_button_tapped"] = top_info
                                    post1_meta = _meta_from_raw_frame(raw_post)
                                    raw_post2, post_summary2 = _capture_post(
                                        0.25 if post_settle_sec is None else max(0.0, float(post_settle_sec)),
                                        ref_before=before_meta,
                                    )
                                    if raw_post2 is not None and post_summary2 is not None:
                                        out["post_screen"] = post_summary2
                                        if include_raw_frame:
                                            out["_raw_vision_frame"] = raw_post2
                                        if "screen_changed" in post_summary2:
                                            out["screen_changed"] = post_summary2["screen_changed"]
                                        if post_summary2.get("ui_epoch") is not None:
                                            out["ui_epoch"] = post_summary2["ui_epoch"]
                                        if raw_post2.get("flag_secure") or raw_post2.get("has_password"):
                                            out["submitted"] = None
                                            out["submit_verified"] = False
                                            out["submit_method"] = "send_button"
                                        else:
                                            # Diff step 2 strictly against `post1_meta` (after typing, before Send tap)
                                            # so typing the draft itself can never false-positive `submitted=True`!
                                            step2_diff = build_post_screen_summary(raw_post2, before_meta=post1_meta)
                                            draft_el2 = _find_draft_input_element(raw_post2.get("elements") or (), typed_text)
                                            ok_sub2 = _draft_looks_submitted(
                                                draft_el2,
                                                ime_vis=bool(raw_post2.get("ime_visible", False)),
                                                summary=step2_diff,
                                                is_step2=True,
                                            )
                                            out["submitted"] = ok_sub2
                                            out["submit_verified"] = True
                                            out["submit_method"] = "send_button"
                                            if not ok_sub2:
                                                out["needs_send_tap"] = True
                                                out["warning"] = (
                                                    "已输入文字并点击发送按钮，但草稿仍留在输入框内，请先核对 post_screen，"
                                                    "切勿重复调用 phone_type_text。"
                                                )
                                    else:
                                        out["submitted"] = None
                                        out["submit_verified"] = False
                                        out["submit_method"] = "send_button"
                            else:
                                out["submitted"] = False
                                out["submit_verified"] = True
                                out["needs_send_tap"] = True
                                out["send_buttons"] = []
                                out["warning"] = (
                                    "文字已输入但按回车未发送，且未识别到明确发送按钮！切勿重复调用 phone_type_text，"
                                    "请根据 post_screen 点击发送按钮或告知用户。"
                                )
                        elif draft_el is None and scr_changed is False:
                            out["submitted"] = False
                            out["submit_verified"] = False
                            out["warning"] = "按回车后未检测到界面变化，无法确认已提交，请核对 post_screen。"
                        else:
                            out["submitted"] = True
                            out["submit_verified"] = True
                            out["submit_method"] = "enter"
                elif not want_submit:
                    out["submitted"] = False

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
                _attach_post(out, default_settle=0.12)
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
                    resolved_app = self._resolve_app_target(ctrl, app, cancel_token=cancel_token)
                    # Pin resolved package in `a` so any ActionGuard confirmation replay uses the exact same target (M1)
                    a["app"] = resolved_app
                    res = ctrl.launch_app(resolved_app, confirm_token=eff_token, cancel_token=cancel_token)
                else:
                    return {"ok": False, "error": "missing_target", "message": "Provide app, setting, or url."}
                out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out.setdefault("ok", True)
                _attach_post(out, default_settle=0.45)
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
                _attach_post(out, default_settle=0.15)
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
                stale_out: dict[str, Any] = {
                    "ok": False,
                    "error": getattr(exc, "code", type(exc).__name__),
                    "needs_frame_refresh": True,
                    "message": str(exc),
                    "hint": "Screen changed or element not found; inspect updated `post_screen.elements` and retry with exact `text` or `#ref`.",
                }
                try:
                    _attach_post(stale_out, default_settle=0.0)
                except Exception as cap_exc:
                    if is_task_cancelled_exception(cap_exc):
                        return {"ok": False, "error": "task_cancelled", "message": str(cap_exc)}
                return stale_out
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
        capture_post_screen: bool = True,
        post_settle_sec: float | None = None,
        vision_max_width: int = 420,
        vision_max_bytes: int = 53248,
        include_raw_frame: bool = False,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.execute_direct_tool_sync,
            name,
            args,
            confirm_token=confirm_token,
            cancel_token=cancel_token,
            capture_post_screen=capture_post_screen,
            post_settle_sec=post_settle_sec,
            vision_max_width=vision_max_width,
            vision_max_bytes=vision_max_bytes,
            include_raw_frame=include_raw_frame,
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
            a.pop("_resume_swipe_kwargs", None)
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
            self._update_screen_meta_from_observe(obs, ctrl=ctrl, cancel_token=cancel_token)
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
            self.invalidate_screen_meta()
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
                dist_ratio = float(a.get("distance_ratio") or 0.55)
                eff_dur = int(a["duration_ms"]) if a.get("duration_ms") is not None else (650 if dist_ratio <= 0.35 else 280)
                res = ctrl.swipe(
                    direction=a.get("direction"),
                    x1=a.get("x1"),
                    y1=a.get("y1"),
                    x2=a.get("x2"),
                    y2=a.get("y2"),
                    normalized=bool(a.get("normalized", False)),
                    distance_ratio=dist_ratio,
                    duration_ms=eff_dur,
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
                )
            self.invalidate_screen_meta()
            return res, None

        if name == "phone_smart_scroll":
            from .execution_agents import detect_scroll_corridor, plan_calibrated_swipe

            direction = str(a.get("direction") or "down").strip().lower()
            amount = str(a.get("amount") or "half").strip().lower()
            region = str(a.get("region") or "auto").strip().lower()
            resume_swipe_kw = a.get("_resume_swipe_kwargs") if eff_token is not None else None
            if eff_token is not None and isinstance(resume_swipe_kw, dict) and resume_swipe_kw:
                res = ctrl.swipe(
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **resume_swipe_kw,
                )
                self.invalidate_screen_meta()
                out_smart = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
                out_smart["smart_scroll"] = {
                    "direction": direction,
                    "amount": amount,
                    "resumed_pinned_swipe": True,
                }
                return out_smart, None

            meta = self._get_cached_screen_meta()
            if (meta is None or (not meta.get("elements") and not meta.get("privacy_redacted"))) and hasattr(ctrl, "observe"):
                try:
                    obs_pre = ctrl.observe(
                        include_screenshot=False,
                        ui_mode="auto",
                        force_refresh=True,
                        cancel_token=cancel_token,
                    )
                    meta = self._update_screen_meta_from_observe(obs_pre, ctrl=ctrl, cancel_token=cancel_token)
                except Exception as exc:
                    if is_task_cancelled_exception(exc):
                        raise
                    meta = meta or {}
            meta = meta or {}
            els = () if meta.get("privacy_redacted") else (meta.get("elements") or ())
            orig_w = int(meta.get("orig_width") or 0)
            orig_h = int(meta.get("orig_height") or 0)
            ime_vis = bool(meta.get("ime_visible", False))
            corridor = detect_scroll_corridor(
                els,
                orig_w,
                orig_h,
                direction=direction,
                region=region,
                ime_visible=ime_vis,
            )
            if corridor.ime_crowded:
                return (
                    {
                        "ok": False,
                        "error": "ime_crowded",
                        "ime_visible": True,
                        "message": "Soft keyboard covers the scrollable area; call phone_key(key='back') first to dismiss the keyboard before scrolling.",
                    },
                    None,
                )
            plan = plan_calibrated_swipe(corridor, direction=direction, amount=amount)
            eff_post = dict(post_obs)
            eff_post.setdefault("observe_after", "diff")
            eff_post.setdefault("settle_sec", plan.settle_sec)
            swipe_kw: dict[str, Any] = {
                "x1": plan.x1 / 1000.0,
                "y1": plan.y1 / 1000.0,
                "x2": plan.x2 / 1000.0,
                "y2": plan.y2 / 1000.0,
                "normalized": True,
                "duration_ms": plan.duration_ms,
                **eff_post,
            }
            try:
                res = ctrl.swipe(
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **swipe_kw,
                )
            except Exception as exc:
                if is_guard_blocked_exception(exc):
                    # Pin exact swipe endpoints so ActionGuard token fingerprint matches on resume (L2)
                    setattr(exc, "_tspi_live_resume_swipe_kwargs", dict(swipe_kw))
                raise
            self.invalidate_screen_meta()
            out_smart = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
            out_smart["smart_scroll"] = {
                "direction": plan.direction,
                "amount": plan.amount,
                "container": plan.corridor_kind,
                "duration_ms": plan.duration_ms,
                "corridor_1000": [plan.x1, plan.y1, plan.x2, plan.y2],
            }
            return out_smart, None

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
            self.invalidate_screen_meta()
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
            self.invalidate_screen_meta()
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
                resolved_app = self._resolve_app_target(ctrl, str(a["app"]), cancel_token=cancel_token)
                try:
                    res = ctrl.launch_app(resolved_app, confirm_token=eff_token, cancel_token=cancel_token, **post_obs)
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        setattr(exc, "_tspi_live_resume_app", resolved_app)
                    raise
                self.invalidate_screen_meta()
                return res, None
            if act == "stop":
                resolved_app = self._resolve_app_target(ctrl, str(a["app"]), cancel_token=cancel_token)
                try:
                    res = ctrl.stop_app(resolved_app, confirm_token=eff_token, cancel_token=cancel_token, **post_obs)
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        setattr(exc, "_tspi_live_resume_app", resolved_app)
                    raise
                self.invalidate_screen_meta()
                return res, None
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
                res = ctrl.open_deeplink(
                    str(a["app"]),
                    str(a["route"]),
                    params,
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
                )
                self.invalidate_screen_meta()
                return res, None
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
                res = ctrl.open_url(str(a["url"]), confirm_token=eff_token, cancel_token=cancel_token, **post_obs)
                self.invalidate_screen_meta()
                return res, None
            if act == "open_setting":
                res = ctrl.open_setting(
                    str(a["setting"]),
                    package=a.get("package"),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
                )
                self.invalidate_screen_meta()
                return res, None
            if act == "open_search":
                res = ctrl.open_global_search(confirm_token=eff_token, cancel_token=cancel_token, **post_obs)
                self.invalidate_screen_meta()
                return res, None
            if act == "statusbar":
                res = ctrl.statusbar(
                    str(a.get("panel") or "notifications"),
                    confirm_token=eff_token,
                    cancel_token=cancel_token,
                    **post_obs,
                )
                self.invalidate_screen_meta()
                return res, None
            raise ValueError(f"Unknown phone_app action: {act!r}")

        if name == "phone_plan":
            raw_steps = a.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                raise ValueError("phone_plan requires a non-empty 'steps' array")
            steps: list[dict[str, Any]] = []
            for st in raw_steps:
                if isinstance(st, dict) and str(st.get("op") or "").strip().lower() == "launch" and st.get("app"):
                    st_copy = dict(st)
                    st_copy["app"] = self._resolve_app_target(ctrl, str(st["app"]), cancel_token=cancel_token)
                    steps.append(st_copy)
                else:
                    steps.append(st)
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
                try:
                    first_res = _execute_single_plan_step_with_token(
                        ctrl,
                        resumed_step,
                        confirm_token=eff_token,
                        cancel_token=cancel_token,
                        observe_after=step_obs,
                        settle_sec=step_settle,
                    )
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        setattr(exc, "_tspi_live_resume_steps", steps)
                    raise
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
                        setattr(exc, "_tspi_live_resume_steps", steps)
                    raise
                return {
                    "ok": bool(tail_res.get("ok", True)) if isinstance(tail_res, dict) else True,
                    "resumed_from_step": resume_idx,
                    "replayed_step_result": first_res,
                    "tail_plan_result": tail_res,
                }, None
            try:
                res = ctrl.run_plan(
                    steps,
                    settle_sec=settle,
                    observe_after=obs_after,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_guard_blocked_exception(exc):
                    setattr(exc, "_tspi_live_resume_steps", steps)
                raise
            self.invalidate_screen_meta()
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
            self.invalidate_screen_meta()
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
                self.invalidate_screen_meta()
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
            out_fp = res.as_dict()
            if out_fp.get("executed"):
                self.invalidate_screen_meta()
            return out_fp, None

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
        with self._meta_lock:
            self._last_screen_meta = None
            self._pkg_installed_cache.clear()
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
