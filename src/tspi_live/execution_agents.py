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
    "Your job is to locate the exact target element, perform the requested interaction, and verify the post-action diff.\n"
    "Rules:\n"
    "1) Inspect UI tree first (`phone_observe(include_screenshot=false)`); only request a screenshot or "
    "`phone_observe_roi` if `ui.sparse == true`, `ui.text_omitted == true`, or target is visual-only.\n"
    "2) Distinguish comment text from user avatars (`avatar`/`head`/`portrait`) — NEVER tap an avatar when user wants a comment.\n"
    "3) Attach `observe_after='diff'` and `expected_epoch` on `#ref` taps to verify the action took effect.\n"
    "4) For text submission (`phone_input`), if Enter did not submit, tap the adjacent Send/发布 button and NEVER re-type text.\n"
    "5) Never bypass payment, password, or sensitive confirmations.\n"
    "6) Reply with 1 concise Chinese sentence summarizing the verified outcome."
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
    reg = (region or "auto").strip().lower()
    if reg in ("lower", "bottom", "bottom_sheet", "comment", "comment_sheet", "comments"):
        y_lo, y_hi = 540, 860
        if ime_visible:
            y_hi = min(y_hi, 480)
        return ScrollCorridor(
            kind="bottom_sheet",
            x_min=140,
            y_min=min(y_lo, y_hi),
            x_max=820,
            y_max=y_hi,
            ime_crowded=ime_visible and (y_hi - y_lo) < 150,
        )
    if reg in ("upper", "top"):
        return ScrollCorridor(kind="upper", x_min=140, y_min=170, x_max=820, y_max=460, ime_crowded=False)
    if reg == "full":
        y_hi = 480 if ime_visible else 780
        y_lo = 180 if ime_visible else 220
        return ScrollCorridor(
            kind="above_ime" if ime_visible else "full_screen",
            x_min=140,
            y_min=y_lo,
            x_max=820,
            y_max=y_hi,
            ime_crowded=ime_visible and (y_hi - y_lo) < 170,
        )

    els = list(elements or ())
    if orig_w <= 0 or orig_h <= 0 or not els:
        y_lo, y_hi = (190, 480) if ime_visible else (240, 760)
        return ScrollCorridor(
            kind="above_ime" if ime_visible else "full_screen",
            x_min=140,
            y_min=y_lo,
            x_max=820,
            y_max=y_hi,
            ime_crowded=ime_visible and (y_hi - y_lo) < 170,
        )

    # 1) Look for explicit scrollable container widgets first
    scroll_boxes: list[tuple[int, int, int, int, int]] = []  # (area, l, t, r, b)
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

    # Detect half-screen comment / bottom sheet even when a full-screen background feed exists,
    # while avoiding false positives on full-screen large-title pages (e.g. ColorOS Settings with top toolbar).
    has_top_toolbar = any(60 <= ((bx[1] + bx[3]) // 2) <= 200 for bx in labeled_boxes)
    lower_labeled = [bx for bx in labeled_boxes if ((bx[1] + bx[3]) // 2) >= 390]
    bottom_sheet_detected = (
        len(labeled_boxes) >= 4
        and (len(lower_labeled) / max(1, len(labeled_boxes))) >= 0.65
        and (comment_cues >= 1 or (not has_top_toolbar and len(labeled_boxes) >= 6))
    )

    if scroll_boxes:
        # Prefer a lower-half scrollable container (e.g. comment RecyclerView over background feed)
        lower_scrolls = [sb for sb in scroll_boxes if sb[2] >= 300 and sb[4] >= 700]
        if lower_scrolls:
            lower_scrolls.sort(key=lambda s: s[0], reverse=True)
            _, l, t, r, b = lower_scrolls[0]
            pad_y = max(45, min(90, int((b - t) * 0.14)))
            y_lo = max(140, min(860, t + pad_y))
            y_hi = max(y_lo + 40, min(880, b - pad_y))
            if ime_visible:
                y_hi = min(y_hi, 480)
            return ScrollCorridor(
                kind="bottom_sheet",
                x_min=max(100, l + 60),
                y_min=y_lo,
                x_max=min(860, max(l + 200, r - 60)),
                y_max=max(y_lo, y_hi),
                ime_crowded=ime_visible and (y_hi - y_lo) < 160,
            )

    if bottom_sheet_detected:
        sheet_top = min(bx[1] for bx in lower_labeled)
        sheet_bot = max(bx[3] for bx in lower_labeled)
        # Keep clear of comment-sheet header/title bar (top ~90-120 units) and bottom input bar
        y_lo = max(500, min(680, sheet_top + 100))
        y_hi = min(870, max(y_lo + 140, sheet_bot - 60))
        if ime_visible:
            y_hi = min(y_hi, 480)
        return ScrollCorridor(
            kind="bottom_sheet",
            x_min=140,
            y_min=y_lo,
            x_max=820,
            y_max=max(y_lo, y_hi),
            ime_crowded=ime_visible and (y_hi - y_lo) < 160,
        )

    if scroll_boxes:
        scroll_boxes.sort(key=lambda s: s[0], reverse=True)
        _, l, t, r, b = scroll_boxes[0]
        pad_y = max(60, min(110, int((b - t) * 0.15)))
        y_lo = max(160, min(720, t + pad_y))
        y_hi = max(y_lo + 60, min(840, b - pad_y))
        if ime_visible:
            y_hi = min(y_hi, 480)
        return ScrollCorridor(
            kind="above_ime" if ime_visible else "scrollable_widget",
            x_min=max(100, l + 60),
            y_min=y_lo,
            x_max=min(860, max(l + 200, r - 60)),
            y_max=max(y_lo, y_hi),
            ime_crowded=ime_visible and (y_hi - y_lo) < 170,
        )

    y_lo, y_hi = (190, 480) if ime_visible else (240, 760)
    return ScrollCorridor(
        kind="above_ime" if ime_visible else "full_screen",
        x_min=140,
        y_min=y_lo,
        x_max=820,
        y_max=y_hi,
        ime_crowded=ime_visible and (y_hi - y_lo) < 170,
    )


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

    # Physics presets: (span_frac_of_corridor, duration_ms, post_settle_sec)
    presets: dict[str, tuple[float, int, float]] = {
        "tiny": (0.30, 740, 0.22),
        "micro": (0.28, 760, 0.22),
        "small": (0.44, 650, 0.25),
        "half": (0.62, 540, 0.30),
        "page": (0.82, 420, 0.35),
        "fling": (0.85, 250, 0.40),
    }
    span_frac, duration_ms, settle_sec = presets.get(amt, presets["half"])

    # In compact bottom sheets, default "half" should stay nicely damped to avoid overshooting comments
    if corridor.kind == "bottom_sheet" and amt in ("half", "page"):
        duration_ms = max(duration_ms, 560)

    # Reversal damping: user immediately reversed direction ("滑过头了往回滑") -> cut span & damp inertia!
    if is_reversal and amt != "fling":
        span_frac = max(0.22, round(span_frac * 0.65, 3))
        duration_ms = max(duration_ms, 720)
        settle_sec = min(settle_sec, 0.25)

    # Fling (short-video feed flip) uses comfortable full-screen span unless explicitly inside bottom sheet
    if amt == "fling" and corridor.kind != "bottom_sheet":
        y_lo, y_hi = 240, 760
        x_lo, x_hi = 160, 840
        cx, cy = 460, 500
    else:
        y_lo, y_hi = corridor.y_min, corridor.y_max
        x_lo, x_hi = corridor.x_min, corridor.x_max
        cx, cy = corridor.center_x, corridor.center_y

    if d in ("down", "up"):
        avail = max(120, y_hi - y_lo)
        delta = max(90, min(avail, int(round(avail * span_frac))))
        mid_y = (y_lo + y_hi) // 2
        seg_lo = max(110, mid_y - delta // 2)
        seg_hi = min(900, seg_lo + delta)
        if seg_hi - seg_lo < 80:
            seg_lo = max(110, seg_hi - 80)
        if d == "down":
            # Reveal lower content -> finger drags upward
            x1, y1, x2, y2 = cx, seg_hi, cx, seg_lo
        else:
            # Reveal upper/earlier content -> finger drags downward
            x1, y1, x2, y2 = cx, seg_lo, cx, seg_hi
    else:
        avail_x = max(200, x_hi - x_lo)
        delta_x = max(140, min(avail_x, int(round(avail_x * span_frac))))
        mid_x = (x_lo + x_hi) // 2
        seg_x_lo = max(80, mid_x - delta_x // 2)
        seg_x_hi = min(920, seg_x_lo + delta_x)
        if d == "left":
            # Move to right page -> finger drags right-to-left
            x1, y1, x2, y2 = seg_x_hi, cy, seg_x_lo, cy
        else:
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

        meta = self._get_fresh_elements_meta(
            cancel_token=cancel_token,
            vision_max_width=vision_max_width,
            vision_max_bytes=vision_max_bytes,
        )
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
            dismissed_ime = True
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
        moved_items, added_preview, _ = _compute_anchor_delta(before_texts, after_texts)
        screen_changed = res.get("screen_changed")
        reached_boundary = (screen_changed is False) or (moved_items == 0 and bool(before_texts) and bool(after_texts))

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
                    raise
                raw_frame = None

        view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
        self.memory.record_action(
            ActionRecord(
                agent="scroll_agent",
                intent=intent,
                status=res.status,
                what_changed=res.summary[:100],
                elapsed_ms=elapsed_ms,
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
    return (label or "").strip().lower() in _OUTBOUND_SUBMIT_LABELS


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
                # Guard against avatar mis-taps when caller described a comment/text row
                if clean_target and _element_looks_like_avatar(el) and not _AVATAR_HINTS_RE.search(clean_target):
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
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
            ok = bool(res.get("ok"))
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
                    elapsed_ms=elapsed_ms,
                ),
                raw_frame,
            )

        intent_str = clean_target or (f"点击#{ref}" if ref is not None else "点击目标")

        # 2) Inspect current UI tree (fresh capture if cache stale/missing)
        meta = self.phone.get_cached_screen_meta()
        stale = (self.memory.current_screen.updated_mono <= 0.0) or ((time.monotonic() - self.memory.current_screen.updated_mono) > 4.0)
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
                    raise
                raw_pre = None
            if isinstance(raw_pre, dict):
                self.memory.update_screen_from_raw(raw_pre)
                meta = self.phone.get_cached_screen_meta() or raw_pre

        els = (meta or {}).get("elements") or ()
        orig_w = int((meta or {}).get("orig_width") or (meta or {}).get("width") or 0)
        orig_h = int((meta or {}).get("orig_height") or (meta or {}).get("height") or 0)
        ui_epoch = (meta or {}).get("ui_epoch")
        redacted = bool((meta or {}).get("privacy_redacted"))

        # Check outbound send safety before executing a quick tap on "发布"/"发送"
        if not allow_outbound_submit and _label_looks_like_outbound_submit(clean_target):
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

        status, matched_el, cands = (
            ("not_found", None, [])
            if redacted
            else resolve_local_tap_candidate(els, orig_w, orig_h, target=clean_target, ref=ref)
        )

        # Even when matched by ref, double-check matched element's visible label for outbound submit safety
        if status == "matched" and matched_el is not None and not allow_outbound_submit:
            matched_lbl = str(getattr(matched_el, "text", "") or getattr(matched_el, "desc", "") or "").strip()
            if _label_looks_like_outbound_submit(matched_lbl):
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

        # 3) Seamless auto-escalation to Helium TapAgent on ambiguity, missing label, or stale ref!
        if self.slow_brain is not None and hasattr(self.slow_brain, "run_task_sync"):
            action_kind = "long_press" if long_press_ms > 0 else ("double_tap" if double_tap else "tap")
            hint = f"（本地候选歧义：{len(cands)}个匹配）" if status == "ambiguous" else "（本地未直接匹配到唯一标签，请识屏定位）"
            return self.interact_sync(
                action=action_kind,
                intent=f"{intent_str}{hint}",
                verify=True,
                cancel_token=cancel_token,
                vision_max_width=vision_max_width,
                vision_max_bytes=vision_max_bytes,
            )

        # Fallback if no slow_brain injected (e.g. minimal unit test): try direct text tap
        if clean_target:
            fallback_args: dict[str, Any] = {"text": clean_target, "double_tap": bool(double_tap)}
            if long_press_ms > 0:
                fallback_args["long_press_ms"] = int(long_press_ms)
            res = self.phone.execute_direct_tool_sync(
                "phone_tap",
                fallback_args,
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
            ok = bool(res.get("ok"))
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
            return (
                StructuredCallback(
                    status="completed" if ok else "failed",
                    agent="fast_reflex",
                    intent=intent_str,
                    summary=f"已点击「{intent_str}」。" if ok else f"未在当前屏幕找到唯一目标「{intent_str}」。",
                    current_view=view.short_label(),
                    elapsed_ms=elapsed_ms,
                ),
                raw_frame,
            )

        return (
            StructuredCallback(
                status="failed",
                agent="fast_reflex",
                intent=intent_str,
                summary=f"未能在当前屏幕定位到「{intent_str}」。",
                current_view=self.memory.current_screen.short_label(),
                suggestion="请改用 phone_execute_task 让慢脑排查当前页面。",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ),
            None,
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
        cancel_token: Any | None = None,
        vision_max_width: int = 480,
        vision_max_bytes: int = 65536,
    ) -> tuple[StructuredCallback, dict[str, Any] | None]:
        """Execute non-trivial tap / long-press / verified text submit / keyboard dismissal."""
        t0 = time.perf_counter()
        act = (action or "tap").strip().lower()
        clean_intent = (intent or act).strip()

        # Fast 0-LLM keyboard dismissal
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
            view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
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

        # Fast-path verified text input & submit when an editable box is already visible/focused
        if act in ("type_and_send", "type", "input") and text:
            meta = self.phone.get_cached_screen_meta() or {}
            els = meta.get("elements") or ()
            has_editable = bool(meta.get("ime_visible")) or any(
                bool(getattr(el, "editable", False)) or "edittext" in str(getattr(el, "cls", "") or "").lower()
                for el in els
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
                        raise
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
                # Typed cleanly, but submit=True still needs Send button tapped -> escalate ONLY send step to Helium!
                if res.get("typed") and submit and res.get("submitted") is False and self.slow_brain is not None:
                    clean_intent = f"文字「{text}」已经输入到输入框中，绝不可重复输入！请找到发送/发布按钮点击并确认发出。"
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
        extra_text = f"\n需要输入的文字：{text}（submit={submit}）" if (text and "绝不可重复输入" not in clean_intent) else ""
        verify_note = "操作完成后务必通过 observe_after='diff' 核验结果。" if verify else ""
        goal = f"动作类型：{act}\n精准目标：{clean_intent}{extra_text}\n{verify_note}"
        res = self.slow_brain.run_task_sync(
            goal,
            complexity="normal",
            cancel_token=cancel_token,
            context_text=ctx,
            max_steps_override=4,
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
                    raise
                raw_frame = None

        view = self.memory.update_screen_from_raw(raw_frame) if raw_frame is not None else self.memory.current_screen
        self.memory.record_action(
            ActionRecord(
                agent="tap_agent",
                intent=clean_intent,
                status=res.status,
                what_changed=res.summary[:100],
                elapsed_ms=elapsed_ms,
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
