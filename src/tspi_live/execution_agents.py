"""Calibrated smartphone execution specialists (`ScrollAgent`, `TapAgent`).

Runs on the single physical-phone execution lane through `PhoneBridge` (`ActionGuard` strictly
enforced, `< 2 ms` `CancelToken` preemption, zero third-party runtime dependencies):
- `ScrollAgent`: container-aware + physics-damped local scroll (`0` LLM calls for normal/fine
  scrolling, auto-detecting half-screen comment drawers and IME keyboards, tracking anchor
  displacement and reversal damping), escalating cleanly to Helium verification only when
  searching for a semantic target or explicitly verifying complex scroll alignment.
- `TapAgent`: fast deterministic local tap (`0` LLM calls for clear unambiguous UI buttons,
  with avatar/outbound-send guards), seamlessly auto-escalating to Helium precision grounding
  for ambiguous targets, visual-only icons, long-presses, or post-action verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

from .phone_bridge import (
    PhoneBridge,
    _extract_visible_texts,
    _format_compact_element,
    _is_search_input_widget,
    _is_status_bar_element,
    _short_res_id,
    is_task_cancelled_exception,
)
from .working_memory import (
    ActionRecord,
    SessionWorkingMemory,
    StructuredCallback,
)

_SCROLLABLE_CLASS_HINTS: tuple[str, ...] = (
    "recyclerview",
    "listview",
    "scrollview",
    "nestedscrollview",
    "viewpager",
    "gridview",
    "abslistview",
)
_COMMENT_SHEET_HINTS_RE = re.compile(
    r"(评论|回复|善语结善缘|发条友善|说点什么|comment|reply)",
    re.IGNORECASE,
)
_AVATAR_HINTS_RE = re.compile(
    r"(avatar|head|portrait|profile|user_icon|头像)",
    re.IGNORECASE,
)
_OUTBOUND_SUBMIT_LABELS: frozenset[str] = frozenset(
    {"发送", "发布", "发表", "提交", "send", "post", "publish", "submit"}
)
_OUTBOUND_SUBMIT_LABEL_RE = re.compile(
    r"^(?:(?:立即|确认|点击|直接)?(?:发送|发布|发表|提交)"
    r"(?:评论|消息|动态|回复|内容|笔记|帖子|视频|作品)?(?:\s*[\(（]\d+[\)）])?"
    r"|发评论|发消息|send|post|publish|submit)$",
    re.IGNORECASE,
)
_OUTBOUND_SUBMIT_INTENT_RE = re.compile(
    r"(发送|发布|发表|提交|发出去|发评论|发消息|\bsend\b|\bpost\b|\bpublish\b|\bsubmit\b)",
    re.IGNORECASE,
)
_READONLY_SEARCH_INTENT_RE = re.compile(
    r"(搜索|搜一下|搜一搜|查找|查一下|查询|\bsearch\b|\bquery\b|\bfind\b)",
    re.IGNORECASE,
)

SCROLL_VERIFIER_SYSTEM_INSTRUCTION = (
    "You are the dedicated Android Scroll Verification Specialist on TaishanPi RK3576.\n"
    "Your ONLY job is to scroll the screen accurately until the user's target content is cleanly visible.\n"
    "Rules:\n"
    "1) Prefer `phone_smart_scroll` (container-aware, damped, zero-inertia) or `phone_scroll_find` "
    "(when searching a literal visible keyword) instead of raw `phone_swipe`.\n"
    "2) Use `amount='tiny'` or `'small'` when fine-tuning or reversing after an overshoot; use "
    "`region='lower'` / `'comment_sheet'` for half-screen comment drawers.\n"
    "3) Inspect UI text first (`phone_observe(include_screenshot=false)`); only request a screenshot "
    "when `ui.sparse == true` or visual verification is required.\n"
    "4) Stop IMMEDIATELY once the target is visible or end-of-list is reached. Do NOT tap unrelated buttons.\n"
    "5) Reply with 1 concise Chinese sentence describing what is now visible."
)

TAP_SPECIALIST_SYSTEM_INSTRUCTION = (
    "You are the dedicated Android Precision Tap / Long-Press / Verified-Input Specialist on TaishanPi RK3576.\n"
    "Your job is to locate the exact target element ON THE CURRENT SCREEN, perform the requested interaction, and verify the post-action diff.\n"
    "Rules:\n"
    "1) Inspect UI tree first (`phone_observe(include_screenshot=false)`); only request a screenshot or "
    "`phone_observe_roi` if `ui.sparse == true`, `ui.text_omitted == true`, or target is visual-only.\n"
    "2) Distinguish comment text from user avatars (`avatar`/`head`/`portrait`) — NEVER tap an avatar when user wants a comment.\n"
    "3) Attach `observe_after='diff'` and `expected_epoch` on `#ref` taps to verify the action took effect.\n"
    "4) For text submission (`phone_input`), if Enter did not submit, tap the adjacent Send/发布 button and NEVER re-type text.\n"
    "5) If the target is NOT on the current screen and requires multi-step navigation/searching, STOP IMMEDIATELY "
    "and reply in 1 Chinese sentence stating the target is not on this screen (so the caller delegates to `phone_execute_task`).\n"
    "6) Never bypass payment, password, or sensitive confirmations.\n"
    "7) Reply with 1 concise Chinese sentence summarizing the verified outcome."
)


@dataclass(frozen=True)
class ScrollCorridor:
    """Safe `0..1000` normalized swipe corridor for the active scrollable container."""

    kind: str  # bottom_sheet | scrollable_widget | above_ime | upper | full_screen
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    ime_crowded: bool = False

    @property
    def center_x(self) -> int:
        # Bias slightly left of right-side Douyin/Bilibili vertical action icons (x~850..980)
        mid = (self.x_min + self.x_max) // 2
        if self.x_min <= 460 <= self.x_max:
            return 460
        return mid

    @property
    def center_y(self) -> int:
        return (self.y_min + self.y_max) // 2

    @property
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)

    @property
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)


@dataclass(frozen=True)
class SwipePlan:
    """Explicit calibrated swipe gesture in `0..1000` coordinates + damped timing."""

    direction: str
    amount: str
    corridor_kind: str
    x1: int
    y1: int
    x2: int
    y2: int
    duration_ms: int
    settle_sec: float
    span_frac: float
    is_reversal: bool = False


def _bounds_to_1000(bounds: Any, orig_w: int, orig_h: int) -> tuple[int, int, int, int] | None:
    if not bounds or len(bounds) != 4 or orig_w <= 0 or orig_h <= 0:
        return None
    try:
        l, t, r, b = int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])
    except (TypeError, ValueError):
        return None
    if r <= l or b <= t:
        return None
    return (
        max(0, min(1000, int(round(l * 1000.0 / orig_w)))),
        max(0, min(1000, int(round(t * 1000.0 / orig_h)))),
        max(0, min(1000, int(round(r * 1000.0 / orig_w)))),
        max(0, min(1000, int(round(b * 1000.0 / orig_h)))),
    )


def detect_scroll_corridor(
    elements: Any,
    orig_w: int,
    orig_h: int,
    *,
    direction: str = "down",
    region: str = "auto",
    ime_visible: bool = False,
) -> ScrollCorridor:
    """Detect a safe `0..1000` swipe corridor respecting half-screen drawers and IME keyboards."""
    d = (direction or "down").strip().lower()
    is_horiz = d in ("left", "right")
    reg = (region or "auto").strip().lower()

    def _apply_ime_clamp(kind: str, x_min: int, y_min: int, x_max: int, y_max: int) -> ScrollCorridor:
        if not ime_visible:
            return ScrollCorridor(kind=kind, x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, ime_crowded=False)
        eff_y_hi = min(y_max, 460)
        raw_span = eff_y_hi - y_min
        crowded = (not is_horiz) and (raw_span < 160)
        if raw_span < 120:
            # Clamp strictly above the IME so fallback swipes NEVER touch live keyboard keys (H4)
            return ScrollCorridor(
                kind=kind,
                x_min=x_min,
                y_min=160,
                x_max=x_max,
                y_max=450,
                ime_crowded=True,
            )
        return ScrollCorridor(
            kind=kind,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=eff_y_hi,
            ime_crowded=crowded,
        )

    if reg in ("lower", "bottom", "bottom_sheet", "comment", "comment_sheet", "comments"):
        return _apply_ime_clamp("bottom_sheet", 140, 540, 820, 860)
    if reg in ("upper", "top"):
        return ScrollCorridor(kind="upper", x_min=140, y_min=170, x_max=820, y_max=450, ime_crowded=False)
    if reg == "full":
        return _apply_ime_clamp("above_ime" if ime_visible else "full_screen", 140, 180 if ime_visible else 220, 820, 780)

    els = list(elements or ())
    if orig_w <= 0 or orig_h <= 0 or not els:
        return _apply_ime_clamp("above_ime" if ime_visible else "full_screen", 140, 190 if ime_visible else 240, 820, 760)

    scroll_boxes: list[tuple[int, int, int, int, int]] = []
    labeled_boxes: list[tuple[int, int, int, int]] = []
    comment_cues = 0

    for el in els:
        box = _bounds_to_1000(getattr(el, "bounds", None), orig_w, orig_h)
        if box is None:
            continue
        l, t, r, b = box
        if b <= 55 or t >= 960:
            continue
        w = r - l
        h = b - t
        cls_low = str(getattr(el, "cls", "") or getattr(el, "class_name", "") or "").lower()
        txt = str(getattr(el, "text", "") or "").strip()
        desc = str(getattr(el, "desc", "") or "").strip()
        sid = _short_res_id(str(getattr(el, "res_id", "") or "")).lower()
        if _COMMENT_SHEET_HINTS_RE.search(f"{txt} {desc} {sid}"):
            comment_cues += 1
        if txt or desc:
            labeled_boxes.append((l, t, r, b))

        is_scrollable = bool(getattr(el, "scrollable", False)) or any(k in cls_low for k in _SCROLLABLE_CLASS_HINTS)
        if is_scrollable and w >= 420 and h >= 200:
            scroll_boxes.append((w * h, l, t, r, b))

    has_top_toolbar = any(60 <= ((bx[1] + bx[3]) // 2) <= 200 for bx in labeled_boxes)
    lower_labeled = [bx for bx in labeled_boxes if ((bx[1] + bx[3]) // 2) >= 390]
    bottom_sheet_detected = (
        len(labeled_boxes) >= 4
        and (len(lower_labeled) / max(1, len(labeled_boxes))) >= 0.65
        and (comment_cues >= 1 or (not has_top_toolbar and len(labeled_boxes) >= 6))
    )

    if scroll_boxes:
        lower_scrolls = [sb for sb in scroll_boxes if sb[2] >= 300 and sb[4] >= 700]
        if lower_scrolls:
            lower_scrolls.sort(key=lambda s: s[0], reverse=True)
            _, l, t, r, b = lower_scrolls[0]
            pad_y = max(45, min(90, int((b - t) * 0.14)))
            y_lo = max(140, min(860, t + pad_y))
            y_hi = max(y_lo + 40, min(880, b - pad_y))
            return _apply_ime_clamp(
                "bottom_sheet",
                max(100, l + 60),
                y_lo,
                min(860, max(l + 200, r - 60)),
                y_hi,
            )

    if bottom_sheet_detected:
        sheet_top = min(bx[1] for bx in lower_labeled)
        sheet_bot = max(bx[3] for bx in lower_labeled)
        y_lo = max(500, min(680, sheet_top + 100))
        y_hi = min(870, max(y_lo + 140, sheet_bot - 60))
        return _apply_ime_clamp("bottom_sheet", 140, y_lo, 820, y_hi)

    if scroll_boxes:
        scroll_boxes.sort(key=lambda s: s[0], reverse=True)
        _, l, t, r, b = scroll_boxes[0]
        pad_y = max(60, min(110, int((b - t) * 0.15)))
        y_lo = max(160, min(720, t + pad_y))
        y_hi = max(y_lo + 60, min(840, b - pad_y))
        return _apply_ime_clamp(
            "above_ime" if ime_visible else "scrollable_widget",
            max(100, l + 60),
            y_lo,
            min(860, max(l + 200, r - 60)),
            y_hi,
        )

    return _apply_ime_clamp("above_ime" if ime_visible else "full_screen", 140, 190 if ime_visible else 240, 820, 760)


def plan_calibrated_swipe(
    corridor: ScrollCorridor,
    *,
    direction: str,
    amount: str = "half",
    is_reversal: bool = False,
    consecutive_same_dir: int = 0,
) -> SwipePlan:
    """Compute explicit `0..1000` endpoints + damped timing to eliminate fling overshoot."""
    d = (direction or "down").strip().lower()
    if d not in ("down", "up", "left", "right"):
        d = "down"
    amt = (amount or "half").strip().lower()

    presets: dict[str, tuple[float, int, float]] = {
        "tiny": (0.30, 740, 0.22),
        "micro": (0.28, 760, 0.22),
        "small": (0.44, 650, 0.25),
        "half": (0.62, 540, 0.30),
        "page": (0.82, 420, 0.35),
        "fling": (0.85, 250, 0.40),
    }
    span_frac, duration_ms, settle_sec = presets.get(amt, presets["half"])

    if corridor.kind == "bottom_sheet" and amt in ("half", "page"):
        duration_ms = max(duration_ms, 560)

    if is_reversal and amt != "fling":
        span_frac = max(0.22, round(span_frac * 0.65, 3))
        duration_ms = max(duration_ms, 720)
        settle_sec = min(settle_sec, 0.25)
    elif consecutive_same_dir >= 3 and amt in ("half", "page"):
        span_frac = min(0.88, round(span_frac * 1.10, 3))

    if amt == "fling" and corridor.kind not in ("bottom_sheet", "above_ime") and not corridor.ime_crowded:
        y_lo, y_hi = 240, 760
        x_lo, x_hi = 160, 840
        cx, cy = 460, 500
    else:
        y_lo, y_hi = corridor.y_min, corridor.y_max
        x_lo, x_hi = corridor.x_min, corridor.x_max
        cx, cy = corridor.center_x, corridor.center_y

    if d in ("down", "up"):
        avail = max(0, y_hi - y_lo)
        delta = min(avail, max(80, int(round(avail * span_frac))))
        mid_y = (y_lo + y_hi) // 2
        seg_lo = max(y_lo, mid_y - delta // 2)
        seg_hi = min(y_hi, seg_lo + delta)
        if seg_hi - seg_lo < delta:
            seg_lo = max(y_lo, seg_hi - delta)
        if d == "down":
            x1, y1, x2, y2 = cx, seg_hi, cx, seg_lo
        else:
            x1, y1, x2, y2 = cx, seg_lo, cx, seg_hi
    else:
        avail_x = max(0, x_hi - x_lo)
        delta_x = min(avail_x, max(120, int(round(avail_x * span_frac))))
        mid_x = (x_lo + x_hi) // 2
        seg_x_lo = max(x_lo, mid_x - delta_x // 2)
        seg_x_hi = min(x_hi, seg_x_lo + delta_x)
        if seg_x_hi - seg_x_lo < delta_x:
            seg_x_lo = max(x_lo, seg_x_hi - delta_x)
        if d == "right":
            # Reveal content / next page on the right -> finger drags right-to-left (aligned with tspi_phone, H4)
            x1, y1, x2, y2 = seg_x_hi, cy, seg_x_lo, cy
        else:
            # Reveal content / previous page on the left -> finger drags left-to-right (aligned with tspi_phone, H4)
            x1, y1, x2, y2 = seg_x_lo, cy, seg_x_hi, cy

    return SwipePlan(
        direction=d,
        amount=amt,
        corridor_kind=corridor.kind,
        x1=int(x1),
        y1=int(y1),
        x2=int(x2),
        y2=int(y2),
        duration_ms=int(duration_ms),
        settle_sec=float(settle_sec),
        span_frac=float(span_frac),
        is_reversal=is_reversal,
    )


def _extract_anchor_positions(elements: Any, orig_h: int) -> dict[str, tuple[int, int]]:
    """Map visible non-status-bar text labels to `(cx, cy)` pixel positions for shift detection."""
    pos: dict[str, tuple[int, int]] = {}
    for el in elements or ():
        if bool(getattr(el, "password", False)):
            continue
        if _is_status_bar_element(el, orig_h):
            continue
        lbl = str(getattr(el, "text", "") or getattr(el, "desc", "") or "").strip()
        if not lbl or lbl in pos:
            continue
        b = getattr(el, "bounds", None)
        if b and len(b) == 4:
            try:
                pos[lbl] = ((int(b[0]) + int(b[2])) // 2, (int(b[1]) + int(b[3])) // 2)
            except (TypeError, ValueError):
                pass
    return pos


def _elements_shifted(
    before_pos: dict[str, tuple[int, int]],
    after_pos: dict[str, tuple[int, int]],
    *,
    min_delta_px: int = 20,
) -> bool:
    for lbl, (bx, by) in before_pos.items():
        ap = after_pos.get(lbl)
        if ap is not None and (abs(ap[0] - bx) >= min_delta_px or abs(ap[1] - by) >= min_delta_px):
            return True
    return False


def _compute_anchor_delta(
    before_texts: list[str],
    after_texts: list[str],
) -> tuple[int, list[str], list[str]]:
    b_set = set(before_texts)
    a_set = set(after_texts)
    added = [t for t in after_texts if t not in b_set]
    removed = [t for t in before_texts if t not in a_set]
    moved = max(len(added), len(removed))
    return moved, added[:4], removed[:4]


class ScrollAgent:
    """Calibrated Scroll Specialist: 0-LLM container-aware damped scroll + optional Helium verification."""

    def __init__(
        self,
        phone: PhoneBridge,
        memory: SessionWorkingMemory,
        *,
        slow_brain: Any | None = None,
    ) -> None:
        self.phone = phone
        self.memory = memory
        self.slow_brain = slow_brain

    def _get_fresh_elements_meta(
        self,
        *,
        cancel_token: Any | None = None,
        vision_max_width: int = 480,
        vision_max_bytes: int = 65536,
        force_observe: bool = False,
    ) -> dict[str, Any]:
        meta = self.phone.get_cached_screen_meta()
        cur_view = self.memory.current_screen
        stale = (cur_view.updated_mono <= 0.0) or ((time.monotonic() - cur_view.updated_mono) > 4.0)
        if not force_observe and meta and not meta.get("privacy_redacted") and meta.get("elements") and not stale:
            return meta
        if hasattr(self.phone, "capture_vision_frame_sync"):
            try:
                raw = self.phone.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    raise
                raw = None
            if isinstance(raw, dict):
                self.memory.update_screen_from_raw(raw)
                return self.phone.get_cached_screen_meta() or raw
        return meta or {}

    def execute_sync(
        self,
        direction: str,
        *,
        amount: str = "half",
        region: str = "auto",
        target_description: str = "",
        intent: str = "",
        verify: bool = False,
        dismiss_ime_if_blocked: bool = True,
        cancel_token: Any | None = None,
        vision_max_width: int = 480,
        vision_max_bytes: int = 65536,
    ) -> tuple[StructuredCallback, dict[str, Any] | None]:
        """Run calibrated scroll (fast local path OR Helium closed-loop target verification)."""
        t0 = time.perf_counter()
        d = (direction or "down").strip().lower()
        if d not in ("down", "up", "left", "right"):
            d = "down"
        clean_target = (target_description or "").strip()
        clean_intent = (intent or clean_target or f"向{d}滑动({amount})").strip()
        if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
            return (
                StructuredCallback(
                    status="cancelled",
                    agent="scroll_agent",
                    intent=clean_intent,
                    summary="滑动操作已按您的要求立即取消。",
                    elapsed_ms=0.0,
                ),
                None,
            )

        # Route semantic/target-seeking or explicitly verified scrolls to Helium closed-loop verification
        if (clean_target or verify) and self.slow_brain is not None and hasattr(self.slow_brain, "run_task_sync"):
            return self._execute_verified_scroll_sync(
                direction=d,
                amount=amount,
                region=region,
                target_description=clean_target or clean_intent,
                intent=clean_intent,
                cancel_token=cancel_token,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
                started_perf=t0,
            )

        try:
            meta = self._get_fresh_elements_meta(
                cancel_token=cancel_token,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
            )
        except Exception as exc:
            if is_task_cancelled_exception(exc):
                return (
                    StructuredCallback(
                        status="cancelled",
                        agent="scroll_agent",
                        intent=clean_intent,
                        summary="滑动操作已按您的要求立即取消。",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    ),
                    None,
                )
            raise
        elements = meta.get("elements") or ()
        orig_w = int(meta.get("orig_width") or meta.get("width") or 0)
        orig_h = int(meta.get("orig_height") or meta.get("height") or 0)
        ime_vis = bool(meta.get("ime_visible", False))
        before_texts = list(meta.get("visible_texts") or ())

        corridor = detect_scroll_corridor(
            elements,
            orig_w,
            orig_h,
            direction=d,
            region=region,
            ime_visible=ime_vis,
        )

        # If soft keyboard covers the scroll corridor, dismiss IME cleanly instead of refusing!
        dismissed_ime = False
        if corridor.ime_crowded and dismiss_ime_if_blocked:
            key_res = self.phone.execute_direct_tool_sync(
                "phone_key",
                {"key": "back"},
                cancel_token=cancel_token,
                capture_post_screen=True,
                post_settle_sec=0.25,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
                include_raw_frame=True,
            )
            if key_res.get("need_confirm"):
                cb = StructuredCallback(
                    status="need_confirm",
                    agent="scroll_agent",
                    intent=clean_intent,
                    summary="收起键盘时触发了安全确认，请确认后继续。",
                    need_confirm=True,
                    confirmation=key_res.get("confirmation"),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return cb, None
            if key_res.get("error") == "task_cancelled":
                return (
                    StructuredCallback(
                        status="cancelled",
                        agent="scroll_agent",
                        intent=clean_intent,
                        summary="滑动操作已按您的要求立即取消。",
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    ),
                    None,
                )
            dismissed_ime = bool(key_res.get("ok"))
            meta = self.phone.get_cached_screen_meta() or meta
            elements = meta.get("elements") or ()
            orig_w = int(meta.get("orig_width") or orig_w)
            orig_h = int(meta.get("orig_height") or orig_h)
            ime_vis = bool(meta.get("ime_visible", False))
            before_texts = list(meta.get("visible_texts") or before_texts)
            corridor = detect_scroll_corridor(
                elements,
                orig_w,
                orig_h,
                direction=d,
                region=region,
                ime_visible=ime_vis,
            )

        before_pos = {} if meta.get("privacy_redacted") else _extract_anchor_positions(elements, orig_h)
        is_rev, same_dir, rev_cnt = self.memory.inspect_scroll_state(d)
        plan = plan_calibrated_swipe(
            corridor,
            direction=d,
            amount=amount,
            is_reversal=is_rev,
            consecutive_same_dir=same_dir,
        )

        res = self.phone.execute_direct_tool_sync(
            "phone_swipe",
            {
                "x1": plan.x1,
                "y1": plan.y1,
                "x2": plan.x2,
                "y2": plan.y2,
                "normalized": True,
                "duration_ms": plan.duration_ms,
            },
            cancel_token=cancel_token,
            capture_post_screen=True,
            post_settle_sec=plan.settle_sec,
            vision_max_width=vision_max_width,
            vision_max_bytes=vision_max_bytes,
            include_raw_frame=True,
        )
        raw_frame = res.pop("_raw_vision_frame", None)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if res.get("need_confirm"):
            cb = StructuredCallback(
                status="need_confirm",
                agent="scroll_agent",
                intent=clean_intent,
                summary="滑动操作触发了敏感页面安全防护，请确认后继续。",
                need_confirm=True,
                confirmation=res.get("confirmation"),
                elapsed_ms=elapsed_ms,
            )
            return cb, None

        if res.get("error") == "task_cancelled":
            return (
                StructuredCallback(
                    status="cancelled",
                    agent="scroll_agent",
                    intent=clean_intent,
                    summary="滑动操作已按您的要求立即取消。",
                    elapsed_ms=elapsed_ms,
                ),
                None,
            )

        if not res.get("ok"):
            err_msg = str(res.get("message") or res.get("error") or "滑动失败")
            self.memory.record_action(
                ActionRecord(agent="scroll_agent", intent=clean_intent, status="failed", what_changed=err_msg, elapsed_ms=elapsed_ms)
            )
            return (
                StructuredCallback(
                    status="failed",
                    agent="scroll_agent",
                    intent=clean_intent,
                    summary=f"滑动未成功：{err_msg}",
                    current_view=self.memory.current_screen.short_label(),
                    suggestion="可改为交由慢脑复杂任务排查当前页面状态。",
                    elapsed_ms=elapsed_ms,
                ),
                raw_frame,
            )

        view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.update_screen_from_summary(res.get("post_screen"))
        after_els = (raw_frame.get("elements") if isinstance(raw_frame, dict) else None) or ()
        after_h = int((raw_frame.get("orig_height") or raw_frame.get("height") or orig_h) if isinstance(raw_frame, dict) else orig_h)
        after_texts = [] if view.privacy_redacted else _extract_visible_texts(after_els, orig_h=after_h)
        after_pos = {} if view.privacy_redacted else _extract_anchor_positions(after_els, after_h)
        moved_items, added_preview, _ = _compute_anchor_delta(before_texts, after_texts)
        pos_shifted = _elements_shifted(before_pos, after_pos)
        screen_changed = res.get("screen_changed")
        if screen_changed is False:
            reached_boundary = True
        elif plan.amount == "fling" and screen_changed is True:
            reached_boundary = False
        elif moved_items > 0 or pos_shifted:
            reached_boundary = False
        else:
            reached_boundary = bool(before_texts and after_texts)

        self.memory.record_scroll_result(
            direction=d,
            container_kind=plan.corridor_kind,
            corridor_1000=(plan.x1, plan.y1, plan.x2, plan.y2),
            span_frac=plan.span_frac,
            moved_items=moved_items,
            reached_boundary=reached_boundary,
            anchor_texts=tuple(after_texts[:8]),
        )

        dir_cn = {"down": "向下", "up": "向上", "left": "向左", "right": "向右"}.get(d, d)
        region_cn = {
            "bottom_sheet": "下半屏列表",
            "scrollable_widget": "滚动区域",
            "above_ime": "键盘上方区域",
            "upper": "上半屏",
            "full_screen": "屏幕",
        }.get(plan.corridor_kind, "屏幕")
        prefix = "先收起了键盘，并" if dismissed_ime else ""
        if reached_boundary:
            what_changed = f"{region_cn}内容未再移动，可能已到顶部或底部边界"
            summary = f"{prefix}已尝试{dir_cn}滑动{region_cn}，但画面没有继续滚动，可能已经到头了。"
            suggestion = "可以告知用户已经滑到底/到顶，或询问是否换个方向/交给慢脑查找。"
        else:
            preview_txt = "、".join(added_preview[:3]) if added_preview else ""
            what_changed = f"新露出约{moved_items}项内容" + (f"（含：{preview_txt}）" if preview_txt else "")
            damped_note = "已按回退阻尼微调" if plan.is_reversal else f"在{region_cn}平稳滑动"
            summary = f"{prefix}{damped_note}{dir_cn}滑动完成，{what_changed}。"
            suggestion = (
                "用户连续多次反向微调，若仍未对准目标建议下次直接给 target_description 让滑动专家带复核定位。"
                if rev_cnt >= 2
                else ""
            )

        self.memory.record_action(
            ActionRecord(
                agent="scroll_agent",
                intent=clean_intent,
                status="completed",
                what_changed=what_changed,
                elapsed_ms=elapsed_ms,
            )
        )
        cb = StructuredCallback(
            status="completed",
            agent="scroll_agent",
            intent=clean_intent,
            summary=summary,
            what_changed=what_changed,
            current_view=view.short_label(),
            suggestion=suggestion,
            elapsed_ms=elapsed_ms,
            extra={
                "direction": d,
                "container": plan.corridor_kind,
                "duration_ms": plan.duration_ms,
                "moved_items": moved_items,
                "reached_boundary": reached_boundary,
                "damped_reversal": plan.is_reversal,
            },
        )
        return cb, raw_frame

    def _execute_verified_scroll_sync(
        self,
        *,
        direction: str,
        amount: str,
        region: str,
        target_description: str,
        intent: str,
        cancel_token: Any | None,
        vision_max_width: int,
        vision_max_bytes: int,
        started_perf: float,
    ) -> tuple[StructuredCallback, dict[str, Any] | None]:
        ctx = self.memory.build_execution_context_text()
        goal = (
            f"请精准滑动找到目标：{target_description}\n"
            f"建议方向：{direction}，建议幅度：{amount}，区域提示：{region}。\n"
            "请优先使用 `phone_smart_scroll`（或精准关键词用 `phone_scroll_find`），找到后立刻停止并汇报。"
        )
        res = self.slow_brain.run_task_sync(
            goal,
            complexity="normal",
            cancel_token=cancel_token,
            context_text=ctx,
            max_steps_override=5,
            system_instruction_override=SCROLL_VERIFIER_SYSTEM_INSTRUCTION,
        )
        elapsed_ms = round((time.perf_counter() - started_perf) * 1000.0, 1)

        if res.status == "need_confirm":
            conf = res.confirmation.to_public_dict() if res.confirmation is not None else None
            return (
                StructuredCallback(
                    status="need_confirm",
                    agent="scroll_agent",
                    intent=intent,
                    summary=res.summary,
                    need_confirm=True,
                    confirmation=conf,
                    elapsed_ms=elapsed_ms,
                    steps=res.steps,
                ),
                None,
            )

        raw_frame: dict[str, Any] | None = None
        if res.status in ("completed", "failed") and hasattr(self.phone, "capture_vision_frame_sync"):
            try:
                raw_frame = self.phone.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    return (
                        StructuredCallback(
                            status="cancelled",
                            agent="scroll_agent",
                            intent=intent,
                            summary="滑动操作已按您的要求立即取消。",
                            elapsed_ms=round((time.perf_counter() - started_perf) * 1000.0, 1),
                        ),
                        None,
                    )
                raw_frame = None

        view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
        self.memory.record_action(
            ActionRecord(
                agent="scroll_agent",
                intent=intent,
                status=res.status,
                what_changed=res.summary[:100],
                elapsed_ms=elapsed_ms,
                verified=True,
            )
        )
        return (
            StructuredCallback(
                status=res.status,
                agent="scroll_agent",
                intent=intent,
                summary=res.summary,
                what_changed=res.summary if res.status == "completed" else res.error,
                current_view=view.short_label(),
                elapsed_ms=elapsed_ms,
                steps=res.steps,
                extra={"verified": True, "model": res.model},
            ),
            raw_frame,
        )


def _element_looks_like_avatar(el: Any) -> bool:
    sid = _short_res_id(str(getattr(el, "res_id", "") or "")).lower()
    desc = str(getattr(el, "desc", "") or "").lower()
    txt = str(getattr(el, "text", "") or "").strip()
    return bool(not txt and _AVATAR_HINTS_RE.search(f"{sid} {desc}"))


def _label_looks_like_outbound_submit(label: str) -> bool:
    s = (label or "").strip()
    if not s:
        return False
    return (s.lower() in _OUTBOUND_SUBMIT_LABELS) or bool(_OUTBOUND_SUBMIT_LABEL_RE.match(s))


def _intent_looks_like_outbound_submit(intent: str) -> bool:
    s = (intent or "").strip()
    return bool(s and _OUTBOUND_SUBMIT_INTENT_RE.search(s))


def resolve_local_tap_candidate(
    elements: Any,
    orig_w: int,
    orig_h: int,
    *,
    target: str = "",
    ref: int | None = None,
) -> tuple[str, Any | None, list[dict[str, Any]]]:
    """Deterministically resolve a clear UI tap candidate on RK3576 (`0` LLM calls).

    Returns `(status, matched_element, candidate_summaries)` where `status` is one of:
    - `"matched"`: single unambiguous element ready to tap
    - `"ambiguous"`: multiple equally strong candidates -> escalate to Helium `TapAgent`
    - `"not_found"`: not in current UI tree -> escalate to Helium `TapAgent`
    """
    els = list(elements or ())
    clean_target = (target or "").strip()
    t_low = clean_target.lower()

    if ref is not None:
        for el in els:
            if getattr(el, "ref", None) == ref:
                if bool(getattr(el, "password", False)) or not bool(getattr(el, "enabled", True)):
                    break
                if clean_target and _element_looks_like_avatar(el) and not _AVATAR_HINTS_RE.search(clean_target):
                    break
                if clean_target:
                    el_txt = str(getattr(el, "text", "") or "").strip().lower()
                    el_desc = str(getattr(el, "desc", "") or "").strip().lower()
                    if (el_txt or el_desc) and not (
                        (el_txt and (t_low in el_txt or el_txt in t_low))
                        or (el_desc and (t_low in el_desc or el_desc in t_low))
                    ):
                        break
                info = _format_compact_element(el, orig_w, orig_h)
                return "matched", el, ([info] if info else [])

    if not clean_target:
        return "not_found", None, []

    exact_hits: list[tuple[int, Any, dict[str, Any]]] = []
    sub_hits: list[tuple[int, Any, dict[str, Any]]] = []

    for el in els:
        if bool(getattr(el, "password", False)) or not bool(getattr(el, "enabled", True)):
            continue
        if _is_status_bar_element(el, orig_h):
            continue
        if _element_looks_like_avatar(el) and not _AVATAR_HINTS_RE.search(clean_target):
            continue
        txt = str(getattr(el, "text", "") or "").strip()
        desc = str(getattr(el, "desc", "") or "").strip()
        if not txt and not desc:
            continue
        tl = txt.lower()
        dl = desc.lower()
        clickable = bool(getattr(el, "clickable", False)) or bool(getattr(el, "long_clickable", False))
        prio = 0 if clickable else 1
        info = _format_compact_element(el, orig_w, orig_h)
        if info is None:
            continue

        if tl == t_low or dl == t_low:
            exact_hits.append((prio, el, info))
        elif (len(t_low) >= 2) and (t_low in tl or t_low in dl):
            sub_hits.append((prio, el, info))

    if exact_hits:
        exact_hits.sort(key=lambda item: item[0])
        best_prio = exact_hits[0][0]
        top_exact = [item for item in exact_hits if item[0] == best_prio]
        if len(top_exact) == 1:
            return "matched", top_exact[0][1], [top_exact[0][2]]
        return "ambiguous", None, [item[2] for item in top_exact[:4]]

    if sub_hits:
        sub_hits.sort(key=lambda item: item[0])
        best_prio = sub_hits[0][0]
        top_sub = [item for item in sub_hits if item[0] == best_prio]
        if len(top_sub) == 1:
            return "matched", top_sub[0][1], [top_sub[0][2]]
        return "ambiguous", None, [item[2] for item in top_sub[:4]]

    return "not_found", None, []


_LAUNCHER_EXACT_PACKAGES: frozenset[str] = frozenset(
    {
        "com.miui.home",
        "com.android.launcher",
        "com.android.launcher3",
        "com.oplus.launcher",
        "com.coloros.launcher",
        "com.huawei.android.launcher",
        "com.hihonor.android.launcher",
        "com.sec.android.app.launcher",
        "com.google.android.apps.nexuslauncher",
        "com.cyanogenmod.trebuchet",
        "org.lineageos.trebuchet",
    }
)


def _is_launcher_foreground(package: str, activity: str = "") -> bool:
    """Return True strictly for Android Home/Launcher packages (never `.homepage.*` inside Settings/apps)."""
    pkg = (package or "").strip().lower()
    if not pkg:
        return False
    if pkg in _LAUNCHER_EXACT_PACKAGES:
        return True
    return (
        "launcher" in pkg
        or "trebuchet" in pkg
        or pkg.endswith(".home")
        or pkg.endswith(".homescreen")
    )


class TapAgent:
    """Precision Tap / Long-Press / Verified-Input Specialist with fast 0-LLM reflex channel."""

    def __init__(
        self,
        phone: PhoneBridge,
        memory: SessionWorkingMemory,
        *,
        slow_brain: Any | None = None,
    ) -> None:
        self.phone = phone
        self.memory = memory
        self.slow_brain = slow_brain

    def quick_tap_sync(
        self,
        target: str = "",
        *,
        ref: int | None = None,
        app: str = "",
        setting: str = "",
        double_tap: bool = False,
        long_press_ms: int = 0,
        allow_outbound_submit: bool = True,
        cancel_token: Any | None = None,
        vision_max_width: int = 480,
        vision_max_bytes: int = 65536,
    ) -> tuple[StructuredCallback, dict[str, Any] | None]:
        """Ultra-fast deterministic tap/app-launch, auto-escalating to Helium on miss/ambiguity."""
        t0 = time.perf_counter()
        clean_target = (target or "").strip()
        clean_app = (app or "").strip()
        clean_setting = (setting or "").strip()
        if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
            return (
                StructuredCallback(
                    status="cancelled",
                    agent="fast_reflex",
                    intent=clean_target or clean_app or clean_setting or "点击目标",
                    summary="点击操作已取消。",
                    elapsed_ms=0.0,
                ),
                None,
            )

        # 1) Direct app / Android settings launch (0 LLM calls, ~0.3s)
        if clean_app or clean_setting:
            intent_str = f"打开{clean_app or clean_setting}"
            res = self.phone.execute_direct_tool_sync(
                "phone_open_app",
                {"app": clean_app or None, "setting": clean_setting or None},
                cancel_token=cancel_token,
                capture_post_screen=True,
                post_settle_sec=0.45,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
                include_raw_frame=True,
            )
            raw_frame = res.pop("_raw_vision_frame", None)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if res.get("need_confirm"):
                return (
                    StructuredCallback(
                        status="need_confirm",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary=f"打开 {clean_app or clean_setting} 触发了安全确认。",
                        need_confirm=True,
                        confirmation=res.get("confirmation"),
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )
            if res.get("error") == "task_cancelled":
                return (
                    StructuredCallback(
                        status="cancelled",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary="操作已取消。",
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
            ok = bool(res.get("ok"))
            # Fallback for unlisted Chinese app names ONLY when on a launcher/home screen:
            # refresh stale cache if needed and require an EXACT clickable icon label match (H2/L1).
            if not ok and clean_app and not clean_setting and "." not in clean_app:
                has_fresh_raw = isinstance(raw_frame, dict) and bool(raw_frame.get("elements"))
                stale_app = (
                    self.memory.current_screen.updated_mono <= 0.0
                    or (time.monotonic() - self.memory.current_screen.updated_mono) > 4.0
                )
                meta_app = (
                    raw_frame
                    if has_fresh_raw
                    else ({} if stale_app else (self.phone.get_cached_screen_meta() or {}))
                )
                if not meta_app.get("elements") and hasattr(self.phone, "capture_vision_frame_sync"):
                    try:
                        raw_app_pre = self.phone.capture_vision_frame_sync(
                            max_width=vision_max_width,
                            max_inline_bytes=vision_max_bytes,
                            fast_screenshot_only=False,
                            force_refresh=True,
                            cancel_token=cancel_token,
                        )
                    except Exception as exc:
                        if is_task_cancelled_exception(exc):
                            return (
                                StructuredCallback(
                                    status="cancelled",
                                    agent="fast_reflex",
                                    intent=intent_str,
                                    summary="操作已取消。",
                                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                                ),
                                None,
                            )
                        raw_app_pre = None
                    if isinstance(raw_app_pre, dict):
                        raw_frame = raw_app_pre
                        view = self.memory.update_screen_from_raw(raw_app_pre)
                        meta_app = self.phone.get_cached_screen_meta() or raw_app_pre
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                redacted_app = bool(
                    meta_app.get("privacy_redacted")
                    or meta_app.get("flag_secure")
                    or meta_app.get("has_password")
                )
                fg_pkg = str(meta_app.get("package") or view.package or "")
                fg_act = str(meta_app.get("activity") or view.activity or "")
                if not redacted_app and meta_app.get("elements") and _is_launcher_foreground(fg_pkg, fg_act):
                    low_app = clean_app.lower()
                    exact_icon_hits = [
                        el
                        for el in (meta_app.get("elements") or ())
                        if bool(getattr(el, "clickable", False))
                        and not bool(getattr(el, "password", False))
                        and (
                            str(getattr(el, "text", "") or "").strip().lower() == low_app
                            or str(getattr(el, "desc", "") or "").strip().lower() == low_app
                        )
                    ]
                    el_app = exact_icon_hits[0] if len(exact_icon_hits) == 1 else None
                    if el_app is not None:
                        matched_app_lbl = str(getattr(el_app, "text", "") or getattr(el_app, "desc", "") or "").strip()
                        if not allow_outbound_submit and (
                            _label_looks_like_outbound_submit(clean_app)
                            or _label_looks_like_outbound_submit(matched_app_lbl)
                        ):
                            self.memory.mark_outbound_confirmation_pending()
                            return (
                                StructuredCallback(
                                    status="need_user_input",
                                    agent="fast_reflex",
                                    intent=intent_str,
                                    summary=f"目标按钮是「{matched_app_lbl or clean_app}」，为防误发已暂缓点击。",
                                    current_view=view.short_label(),
                                    suggestion="请先向用户确认是否真的要发布或发送。",
                                    need_user_input=True,
                                    elapsed_ms=elapsed_ms,
                                ),
                                None,
                            )
                        tap_fb_args: dict[str, Any] = {"ref": int(el_app.ref)}
                        if meta_app.get("ui_epoch") is not None:
                            tap_fb_args["expected_epoch"] = int(meta_app["ui_epoch"])
                        fb_res = self.phone.execute_direct_tool_sync(
                            "phone_tap",
                            tap_fb_args,
                            cancel_token=cancel_token,
                            capture_post_screen=True,
                            post_settle_sec=0.45,
                            vision_max_width=vision_max_width,
                            vision_max_bytes=vision_max_bytes,
                            include_raw_frame=True,
                        )
                        fb_raw = fb_res.pop("_raw_vision_frame", None)
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        if fb_res.get("need_confirm"):
                            return (
                                StructuredCallback(
                                    status="need_confirm",
                                    agent="fast_reflex",
                                    intent=intent_str,
                                    summary=f"点击「{clean_app}」图标触发了安全确认。",
                                    need_confirm=True,
                                    confirmation=fb_res.get("confirmation"),
                                    elapsed_ms=elapsed_ms,
                                ),
                                None,
                            )
                        if fb_res.get("error") == "task_cancelled":
                            return (
                                StructuredCallback(
                                    status="cancelled",
                                    agent="fast_reflex",
                                    intent=intent_str,
                                    summary="操作已取消。",
                                    elapsed_ms=elapsed_ms,
                                ),
                                None,
                            )
                        if fb_res.get("ok"):
                            ok = True
                            if fb_raw is not None:
                                raw_frame = fb_raw
                                view = self.memory.update_screen_from_raw(raw_frame)
                            elif fb_res.get("post_screen"):
                                view = self.memory.update_screen_from_summary(fb_res.get("post_screen"))
                            res = fb_res
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.memory.record_action(
                ActionRecord(
                    agent="fast_reflex",
                    intent=intent_str,
                    status="completed" if ok else "failed",
                    what_changed=view.short_label(),
                    elapsed_ms=elapsed_ms,
                )
            )
            return (
                StructuredCallback(
                    status="completed" if ok else "failed",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary=f"已打开{clean_app or clean_setting}。" if ok else f"打开{clean_app or clean_setting}失败：{res.get('message') or res.get('error')}",
                    what_changed=f"当前位于 {view.package}" if view.package else "",
                    current_view=view.short_label(),
                    suggestion="" if ok else "请改用 phone_execute_task 让后台专家在桌面或应用列表中找到并打开该应用。",
                    elapsed_ms=elapsed_ms,
                ),
                raw_frame,
            )

        intent_str = clean_target or (f"点击#{ref}" if ref is not None else "点击目标")

        # Check outbound send safety BEFORE local resolution OR Helium auto-escalation (H2/H3)
        if not allow_outbound_submit and (
            _label_looks_like_outbound_submit(clean_target) or _intent_looks_like_outbound_submit(clean_target)
        ):
            self.memory.mark_outbound_confirmation_pending()
            return (
                StructuredCallback(
                    status="need_user_input",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary=f"检测到即将点击「{clean_target}」，但您刚才未明确要求发送/发布，已暂缓执行。",
                    current_view=self.memory.current_screen.short_label(),
                    suggestion="请先向用户确认是否真的要发布/发送。",
                    need_user_input=True,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ),
                None,
            )

        # 2) Inspect current UI tree (fresh capture if cache stale/missing)
        meta = self.phone.get_cached_screen_meta()
        stale = (self.memory.current_screen.updated_mono <= 0.0) or ((time.monotonic() - self.memory.current_screen.updated_mono) > 4.0)
        refreshed_locally = False
        latest_raw_frame: dict[str, Any] | None = None
        if (not meta or not meta.get("elements") or stale) and hasattr(self.phone, "capture_vision_frame_sync"):
            try:
                raw_pre = self.phone.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    return (
                        StructuredCallback(
                            status="cancelled",
                            agent="fast_reflex",
                            intent=intent_str,
                            summary="点击操作已取消。",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        ),
                        None,
                    )
                raw_pre = None
            if isinstance(raw_pre, dict):
                self.memory.update_screen_from_raw(raw_pre)
                meta = self.phone.get_cached_screen_meta() or raw_pre
                latest_raw_frame = raw_pre
                refreshed_locally = True

        els = (meta or {}).get("elements") or ()
        orig_w = int((meta or {}).get("orig_width") or (meta or {}).get("width") or 0)
        orig_h = int((meta or {}).get("orig_height") or (meta or {}).get("height") or 0)
        ui_epoch = (meta or {}).get("ui_epoch")
        redacted = bool(
            (meta or {}).get("privacy_redacted")
            or (meta or {}).get("flag_secure")
            or (meta or {}).get("has_password")
        )

        status, matched_el, cands = (
            ("not_found", None, [])
            if redacted
            else resolve_local_tap_candidate(els, orig_w, orig_h, target=clean_target, ref=ref)
        )

        # Refresh once locally on cached miss before deciding fail-fast vs disambiguation (M1)
        if status == "not_found" and not refreshed_locally and not redacted and hasattr(self.phone, "capture_vision_frame_sync"):
            try:
                raw_pre2 = self.phone.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    return (
                        StructuredCallback(
                            status="cancelled",
                            agent="fast_reflex",
                            intent=intent_str,
                            summary="点击操作已取消。",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        ),
                        None,
                    )
                raw_pre2 = None
            if isinstance(raw_pre2, dict):
                self.memory.update_screen_from_raw(raw_pre2)
                meta = self.phone.get_cached_screen_meta() or raw_pre2
                latest_raw_frame = raw_pre2
                els = (meta or {}).get("elements") or ()
                orig_w = int((meta or {}).get("orig_width") or (meta or {}).get("width") or 0)
                orig_h = int((meta or {}).get("orig_height") or (meta or {}).get("height") or 0)
                ui_epoch = (meta or {}).get("ui_epoch")
                redacted = bool(
                    (meta or {}).get("privacy_redacted")
                    or (meta or {}).get("flag_secure")
                    or (meta or {}).get("has_password")
                )
                status, matched_el, cands = (
                    ("not_found", None, [])
                    if redacted
                    else resolve_local_tap_candidate(els, orig_w, orig_h, target=clean_target, ref=ref)
                )

        # Even when matched by ref, double-check matched element's visible label for outbound submit safety
        if status == "matched" and matched_el is not None and not allow_outbound_submit:
            matched_lbl = str(getattr(matched_el, "text", "") or getattr(matched_el, "desc", "") or "").strip()
            if _label_looks_like_outbound_submit(matched_lbl):
                self.memory.mark_outbound_confirmation_pending()
                return (
                    StructuredCallback(
                        status="need_user_input",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary=f"目标按钮是「{matched_lbl}」，为防误发已暂缓点击。",
                        current_view=self.memory.current_screen.short_label(),
                        suggestion="请确认用户确实要发布或发送后再操作。",
                        need_user_input=True,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    ),
                    None,
                )

        if status == "matched" and matched_el is not None:
            tap_args: dict[str, Any] = {
                "ref": int(matched_el.ref),
                "double_tap": bool(double_tap),
            }
            if long_press_ms > 0:
                tap_args["long_press_ms"] = int(long_press_ms)
            if ui_epoch is not None:
                tap_args["expected_epoch"] = int(ui_epoch)
            res = self.phone.execute_direct_tool_sync(
                "phone_tap",
                tap_args,
                cancel_token=cancel_token,
                capture_post_screen=True,
                post_settle_sec=0.14,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
                include_raw_frame=True,
            )
            raw_frame = res.pop("_raw_vision_frame", None)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            if res.get("need_confirm"):
                return (
                    StructuredCallback(
                        status="need_confirm",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary=f"点击「{intent_str}」触发了安全确认。",
                        need_confirm=True,
                        confirmation=res.get("confirmation"),
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )

            if res.get("error") == "task_cancelled":
                return (
                    StructuredCallback(
                        status="cancelled",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary="点击操作已取消。",
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )

            if res.get("ok"):
                view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.update_screen_from_summary(res.get("post_screen"))
                changed = res.get("screen_changed")
                diff = (res.get("post_screen") or {}).get("diff_summary") or {}
                added = diff.get("added_texts") or []
                if changed is False:
                    what_changed = "点击已触发但界面未明显变化"
                    suggestion = "如果没进入预期页面，可让点击专家（phone_interact）复核重试。"
                else:
                    what_changed = f"界面已更新（出现：{'、'.join(added[:3])}）" if added else "界面已更新"
                    suggestion = ""
                self.memory.record_action(
                    ActionRecord(agent="fast_reflex", intent=intent_str, status="completed", what_changed=what_changed, elapsed_ms=elapsed_ms)
                )
                return (
                    StructuredCallback(
                        status="completed",
                        agent="fast_reflex",
                        intent=intent_str,
                        summary=f"已点击「{intent_str}」，{what_changed}。",
                        what_changed=what_changed,
                        current_view=view.short_label(),
                        suggestion=suggestion,
                        elapsed_ms=elapsed_ms,
                        extra={"tap_xy": res.get("tap_xy"), "screen_changed": changed},
                    ),
                    raw_frame,
                )

            # Matched element tap failed (e.g. stale epoch after screen transition): fail fast (<1s) with
            # fresh frame instead of silently stalling inside a multi-step Helium loop!
            err_msg = str(res.get("message") or res.get("error") or "点击未命中")
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
            self.memory.record_action(
                ActionRecord(agent="fast_reflex", intent=intent_str, status="failed", what_changed=err_msg[:80], elapsed_ms=elapsed_ms)
            )
            return (
                StructuredCallback(
                    status="failed",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary=f"点击「{intent_str}」失败（{err_msg}），页面可能已变化。",
                    what_changed=err_msg,
                    current_view=view.short_label(),
                    suggestion="请查看最新画面，或直接调用 phone_execute_task 让后台专家接管。",
                    elapsed_ms=elapsed_ms,
                    extra={"suggest_delegate": True},
                ),
                raw_frame or latest_raw_frame,
            )

        # 3) Disambiguate visible duplicates via bounded 2-step Helium TapAgent;
        #    NEVER silently burn 20s in Helium when the target does NOT exist on the current screen!
        if status == "ambiguous" and self.slow_brain is not None and hasattr(self.slow_brain, "run_task_sync"):
            action_kind = "long_press" if long_press_ms > 0 else ("double_tap" if double_tap else "tap")
            hint = f"（当前屏有 {len(cands)} 个同名候选，仅在当前屏精准点选正确项）"
            return self.interact_sync(
                action=action_kind,
                intent=f"{intent_str}{hint}",
                verify=True,
                allow_outbound_submit=allow_outbound_submit,
                cancel_token=cancel_token,
                max_steps_override=2,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
            )

        # Fast-fail (<0.5s, 0 LLM calls) when target is privacy-protected, ambiguous without slow_brain,
        # or absent from the current screen (PR #8 / L1).
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        cur_view = self.memory.current_screen.short_label()
        if redacted:
            self.memory.record_action(
                ActionRecord(
                    agent="fast_reflex",
                    intent=intent_str,
                    status="failed",
                    what_changed="privacy_redacted",
                    elapsed_ms=elapsed_ms,
                )
            )
            return (
                StructuredCallback(
                    status="failed",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary="当前处于隐私或密码保护页面，已暂停自动识别与点击。",
                    what_changed="privacy_redacted",
                    current_view=cur_view,
                    suggestion="请由用户在手机上亲自完成敏感页面操作，完成后再继续。",
                    elapsed_ms=elapsed_ms,
                    extra={"privacy_redacted": True},
                ),
                None,
            )
        if status == "ambiguous":
            self.memory.record_action(
                ActionRecord(
                    agent="fast_reflex",
                    intent=intent_str,
                    status="failed",
                    what_changed="ambiguous_on_screen",
                    elapsed_ms=elapsed_ms,
                )
            )
            return (
                StructuredCallback(
                    status="failed",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary=f"当前屏幕存在 {len(cands)} 个与「{intent_str}」匹配的候选项，无法直接唯一点击。",
                    what_changed="ambiguous_on_screen",
                    current_view=cur_view,
                    suggestion="请改用 phone_interact 精准指定要点击哪一个，或向用户确认。",
                    elapsed_ms=elapsed_ms,
                    extra={"ambiguous_on_screen": True, "candidate_count": len(cands), "suggest_delegate": True},
                ),
                latest_raw_frame,
            )
        self.memory.record_action(
            ActionRecord(
                agent="fast_reflex",
                intent=intent_str,
                status="failed",
                what_changed="当前屏未找到目标",
                elapsed_ms=elapsed_ms,
            )
        )
        return (
            StructuredCallback(
                status="failed",
                agent="fast_reflex",
                intent=intent_str,
                summary=f"当前屏幕未找到「{intent_str}」（当前位于：{cur_view}）。",
                what_changed="not_found_on_screen",
                current_view=cur_view,
                suggestion="该目标不在当前屏，切勿继续用 phone_quick_tap 盲点，请立刻调用 phone_execute_task 让后台专家搜索或切换页面。",
                elapsed_ms=elapsed_ms,
                extra={"not_found_on_screen": True, "suggest_delegate": True},
            ),
            latest_raw_frame,
        )

    def interact_sync(
        self,
        action: str,
        intent: str,
        *,
        text: str = "",
        submit: bool = False,
        clear_first: bool = False,
        verify: bool = True,
        allow_outbound_submit: bool = True,
        cancel_token: Any | None = None,
        max_steps_override: int | None = None,
        vision_max_width: int = 480,
        vision_max_bytes: int = 65536,
    ) -> tuple[StructuredCallback, dict[str, Any] | None]:
        """Execute non-trivial tap / long-press / verified text submit / keyboard dismissal."""
        t0 = time.perf_counter()
        act = (action or "tap").strip().lower()
        clean_intent = (intent or act).strip()
        if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
            return (
                StructuredCallback(
                    status="cancelled",
                    agent="tap_agent",
                    intent=clean_intent,
                    summary="操作已取消。",
                    elapsed_ms=0.0,
                ),
                None,
            )

        # Outbound publish/send protection across ALL phone_interact actions (H2/H3),
        # while exempting local read-only search submissions (R2-2/R3-1/L3).
        is_readonly_search = False
        if act in ("type_and_send", "type", "input") and not _intent_looks_like_outbound_submit(clean_intent):
            if _READONLY_SEARCH_INTENT_RE.search(clean_intent):
                is_readonly_search = True
            else:
                scr_mono = self.memory.current_screen.updated_mono
                cache_fresh = (scr_mono > 0.0) and ((time.monotonic() - scr_mono) <= 3.5)
                cached_meta = self.phone.get_cached_screen_meta() or {}
                if cache_fresh and not cached_meta.get("privacy_redacted") and any(
                    bool(getattr(el, "focused", False))
                    and (bool(getattr(el, "editable", False)) or "edittext" in str(getattr(el, "cls", "") or "").lower())
                    and _is_search_input_widget(el)
                    for el in (cached_meta.get("elements") or ())
                ):
                    is_readonly_search = True

        outbound_input_action = act in ("type_and_send", "type", "input") and (
            bool(submit) or _intent_looks_like_outbound_submit(clean_intent)
        )
        if not allow_outbound_submit and (
            (outbound_input_action and not is_readonly_search)
            or (act in ("tap", "double_tap", "long_press") and _intent_looks_like_outbound_submit(clean_intent))
        ):
            self.memory.mark_outbound_confirmation_pending()
            return (
                StructuredCallback(
                    status="need_user_input",
                    agent="tap_agent",
                    intent=clean_intent,
                    summary=f"操作「{clean_intent}」涉及发送/发布内容，但您刚才未明确要求发送，已暂缓执行。",
                    current_view=self.memory.current_screen.short_label(),
                    suggestion="请先向用户确认是否真的要发布或发送。",
                    need_user_input=True,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ),
                None,
            )

        # Fast 0-LLM keyboard dismissal (preserving ActionGuard & cancellation semantics, H3)
        if act in ("dismiss_keyboard", "close_keyboard", "hide_keyboard"):
            res = self.phone.execute_direct_tool_sync(
                "phone_key",
                {"key": "back"},
                cancel_token=cancel_token,
                capture_post_screen=True,
                post_settle_sec=0.22,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
                include_raw_frame=True,
            )
            raw_frame = res.pop("_raw_vision_frame", None)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if res.get("need_confirm"):
                return (
                    StructuredCallback(
                        status="need_confirm",
                        agent="tap_agent",
                        intent=clean_intent,
                        summary="收起键盘时触发了安全确认，请确认后继续。",
                        need_confirm=True,
                        confirmation=res.get("confirmation"),
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )
            if res.get("error") == "task_cancelled":
                return (
                    StructuredCallback(
                        status="cancelled",
                        agent="tap_agent",
                        intent=clean_intent,
                        summary="收起键盘操作已取消。",
                        elapsed_ms=elapsed_ms,
                    ),
                    None,
                )
            if not res.get("ok"):
                err_msg = str(res.get("message") or res.get("error") or "按键失败")
                self.memory.record_action(
                    ActionRecord(agent="tap_agent", intent="收起键盘", status="failed", what_changed=err_msg, elapsed_ms=elapsed_ms)
                )
                return (
                    StructuredCallback(
                        status="failed",
                        agent="tap_agent",
                        intent=clean_intent,
                        summary=f"收起键盘失败：{err_msg}",
                        current_view=self.memory.current_screen.short_label(),
                        elapsed_ms=elapsed_ms,
                    ),
                    raw_frame,
                )
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.update_screen_from_summary(res.get("post_screen"))
            closed = not view.ime_visible
            self.memory.record_action(
                ActionRecord(agent="tap_agent", intent="收起键盘", status="completed" if closed else "failed", elapsed_ms=elapsed_ms)
            )
            return (
                StructuredCallback(
                    status="completed" if closed else "failed",
                    agent="tap_agent",
                    intent=clean_intent,
                    summary="键盘已收起。" if closed else "已按返回键但键盘仍在显示。",
                    what_changed="键盘已关闭" if closed else "键盘未关闭",
                    current_view=view.short_label(),
                    elapsed_ms=elapsed_ms,
                ),
                raw_frame,
            )

        skip_text_in_goal = False
        # Fast-path verified text input & submit when an editable box is already visible/focused
        if act in ("type_and_send", "type", "input") and text:
            meta = self.phone.get_cached_screen_meta() or {}
            stale = (self.memory.current_screen.updated_mono <= 0.0) or ((time.monotonic() - self.memory.current_screen.updated_mono) > 3.5)
            els = meta.get("elements") or ()
            has_editable = (not stale) and (
                bool(meta.get("ime_visible"))
                or any(
                    bool(getattr(el, "editable", False)) or "edittext" in str(getattr(el, "cls", "") or "").lower()
                    for el in els
                )
            )
            if not has_editable and hasattr(self.phone, "capture_vision_frame_sync"):
                try:
                    raw_pre = self.phone.capture_vision_frame_sync(
                        max_width=vision_max_width,
                        max_inline_bytes=vision_max_bytes,
                        fast_screenshot_only=False,
                        force_refresh=True,
                        cancel_token=cancel_token,
                    )
                except Exception as exc:
                    if is_task_cancelled_exception(exc):
                        return (
                            StructuredCallback(
                                status="cancelled",
                                agent="tap_agent",
                                intent=clean_intent,
                                summary="输入操作已取消。",
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                            ),
                            None,
                        )
                    raw_pre = None
                if isinstance(raw_pre, dict):
                    self.memory.update_screen_from_raw(raw_pre)
                    meta = self.phone.get_cached_screen_meta() or raw_pre
                    els = meta.get("elements") or ()
                    has_editable = bool(meta.get("ime_visible")) or any(
                        bool(getattr(el, "editable", False)) or "edittext" in str(getattr(el, "cls", "") or "").lower()
                        for el in els
                    )
            if has_editable:
                res = self.phone.execute_direct_tool_sync(
                    "phone_type_text",
                    {
                        "text": text,
                        "clear_first": bool(clear_first),
                        "submit": bool(submit),
                    },
                    cancel_token=cancel_token,
                    capture_post_screen=True,
                    post_settle_sec=0.25 if submit else 0.14,
                    vision_max_width=vision_max_width,
                    vision_max_bytes=vision_max_bytes,
                    include_raw_frame=True,
                )
                raw_frame = res.pop("_raw_vision_frame", None)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if res.get("need_confirm"):
                    return (
                        StructuredCallback(
                            status="need_confirm",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary="发送操作触发了安全确认，请确认后继续。",
                            need_confirm=True,
                            confirmation=res.get("confirmation"),
                            elapsed_ms=elapsed_ms,
                        ),
                        None,
                    )
                if res.get("error") == "task_cancelled":
                    return (
                        StructuredCallback(
                            status="cancelled",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary="输入操作已取消。",
                            elapsed_ms=elapsed_ms,
                        ),
                        None,
                    )
                view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.update_screen_from_summary(res.get("post_screen"))
                if res.get("ok") and (not submit or res.get("submitted") is True):
                    msg = f"已输入「{text[:24]}」并确认发送成功。" if submit else f"已输入「{text[:24]}」。"
                    self.memory.record_action(
                        ActionRecord(agent="tap_agent", intent=clean_intent, status="completed", what_changed=msg, elapsed_ms=elapsed_ms)
                    )
                    return (
                        StructuredCallback(
                            status="completed",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary=msg,
                            what_changed=msg,
                            current_view=view.short_label(),
                            elapsed_ms=elapsed_ms,
                            extra={"submitted": res.get("submitted"), "typed": True},
                        ),
                        raw_frame,
                    )
                # H3: Never re-type or escalate blindly when typed=True and submitted=None (e.g. FLAG_SECURE/unverified)
                if res.get("typed") and submit and res.get("submitted") is None:
                    msg = f"文字「{text[:24]}」已输入，但当前页面受隐私保护或未抓到后续画面，暂无法确认是否已发送，请查看手机确认。"
                    self.memory.record_action(
                        ActionRecord(agent="tap_agent", intent=clean_intent, status="need_user_input", what_changed=msg, elapsed_ms=elapsed_ms)
                    )
                    return (
                        StructuredCallback(
                            status="need_user_input",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary=msg,
                            current_view=view.short_label(),
                            suggestion="切勿重复输入文字，可询问用户是否已看到发送成功。",
                            need_user_input=True,
                            elapsed_ms=elapsed_ms,
                            extra={"typed": True, "submitted": None, "submit_verified": False},
                        ),
                        raw_frame,
                    )
                if res.get("typed") and submit and res.get("submitted") is False:
                    if self.slow_brain is not None and hasattr(self.slow_brain, "run_task_sync"):
                        clean_intent = f"文字「{text}」已经输入到输入框中，绝不可重复输入！请找到发送/发布按钮点击并确认发出。"
                        skip_text_in_goal = True
                    else:
                        return (
                            StructuredCallback(
                                status="failed",
                                agent="tap_agent",
                                intent=clean_intent,
                                summary="文字已输入但未能确认发送按钮，请不要重复输入。",
                                current_view=view.short_label(),
                                elapsed_ms=elapsed_ms,
                                extra={"typed": True, "submitted": False},
                            ),
                            raw_frame,
                        )
                elif not res.get("ok") and self.slow_brain is None:
                    return (
                        StructuredCallback(
                            status="failed",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary=f"输入失败：{res.get('message') or res.get('error')}",
                            current_view=view.short_label(),
                            elapsed_ms=elapsed_ms,
                        ),
                        raw_frame,
                    )

        # Precision Helium Tap/Long-Press/Input Specialist
        if self.slow_brain is None or not hasattr(self.slow_brain, "run_task_sync"):
            return (
                StructuredCallback(
                    status="failed",
                    agent="tap_agent",
                    intent=clean_intent,
                    summary="当前未配置 Helium 识屏点击专家。",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ),
                None,
            )

        ctx = self.memory.build_execution_context_text()
        extra_text = f"\n需要输入的文字：{text}（submit={submit}）" if (text and not skip_text_in_goal) else ""
        verify_note = "操作完成后务必通过 observe_after='diff' 核验结果。" if verify else ""
        goal = f"动作类型：{act}\n精准目标：{clean_intent}{extra_text}\n{verify_note}"
        eff_max_steps = (
            max(1, min(4, int(max_steps_override)))
            if max_steps_override is not None
            else (2 if skip_text_in_goal else 3)
        )
        res = self.slow_brain.run_task_sync(
            goal,
            complexity="normal",
            cancel_token=cancel_token,
            context_text=ctx,
            max_steps_override=eff_max_steps,
            system_instruction_override=TAP_SPECIALIST_SYSTEM_INSTRUCTION,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if res.status == "need_confirm":
            conf = res.confirmation.to_public_dict() if res.confirmation is not None else None
            return (
                StructuredCallback(
                    status="need_confirm",
                    agent="tap_agent",
                    intent=clean_intent,
                    summary=res.summary,
                    need_confirm=True,
                    confirmation=conf,
                    elapsed_ms=elapsed_ms,
                    steps=res.steps,
                ),
                None,
            )

        raw_frame = None
        if res.status in ("completed", "failed") and hasattr(self.phone, "capture_vision_frame_sync"):
            try:
                raw_frame = self.phone.capture_vision_frame_sync(
                    max_width=vision_max_width,
                    max_inline_bytes=vision_max_bytes,
                    fast_screenshot_only=False,
                    force_refresh=True,
                    cancel_token=cancel_token,
                )
            except Exception as exc:
                if is_task_cancelled_exception(exc):
                    return (
                        StructuredCallback(
                            status="cancelled",
                            agent="tap_agent",
                            intent=clean_intent,
                            summary="操作已取消。",
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        ),
                        None,
                    )
                raw_frame = None

        view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
        self.memory.record_action(
            ActionRecord(
                agent="tap_agent",
                intent=clean_intent,
                status=res.status,
                what_changed=res.summary[:100],
                elapsed_ms=elapsed_ms,
                verified=bool(verify),
            )
        )
        return (
            StructuredCallback(
                status=res.status,
                agent="tap_agent",
                intent=clean_intent,
                summary=res.summary,
                what_changed=res.summary if res.status == "completed" else res.error,
                current_view=view.short_label(),
                elapsed_ms=elapsed_ms,
                steps=res.steps,
                extra={"verified": verify, "model": res.model},
            ),
            raw_frame,
        )
