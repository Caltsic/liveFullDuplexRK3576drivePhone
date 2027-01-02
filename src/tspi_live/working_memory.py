"""Shared session working memory and structured execution callbacks for `tspi-live`.

Decouples the real-time conversational Voice Copilot (`gemini-4-live`) from the
calibrated execution pipeline (`ScrollAgent`, `TapAgent`, `HeliumSlowBrain`):
- Keeps Fast Brain context clean and human-like (compact structured callbacks instead of
  raw 26-element ADB JSON dumps or 100+ redundant video frames).
- Shares concise recent dialogue turns, screen state, action history, and scroll physics
  calibration bidirectionally with Helium execution specialists.
- Strictly privacy-safe: never retains `FLAG_SECURE` or password-field text.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any

_SLOW_BRAIN_TRIGGER_RE = re.compile(
    r"(慢脑|后台专家|复杂任务|让专家|交给后台|用慢脑|让慢脑)",
    re.IGNORECASE,
)
_USER_CORRECTION_RE = re.compile(
    r"(滑过头|划过头|没滑到|滑多了|滑少了|点错了|点偏了|没点到|不对|不是这个|不是那个|重来|撤回|删掉刚才|发错了|没发出去)",
    re.IGNORECASE,
)
_OUTBOUND_SEND_INTENT_RE = re.compile(
    r"(发送|发布|发表|提交|发出去|发评论|发条评论|发一条|写评论|留个言|发消息|发弹幕|帮我发|给我发"
    r"|\bsend\s+(?:it|this|message|comment)\b|\bpost\s+(?:it|this|comment)\b|\bpublish\b)",
    re.IGNORECASE,
)
_OUTBOUND_NEGATION_RE = re.compile(
    r"(不要发|别发|不用发|别提交|不要提交|取消发|别评|不要评|不发了|先不发|don'?t\s+(?:send|post|publish))",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[，。！？!?.,;；\n]+")
_AFFIRMATIVE_OUTBOUND_CONFIRM_RE = re.compile(
    r"^(?:是的|对的?|好的?|行|可以|确认|同意|嗯|没问题|发吧|点吧|发出去吧|确认发布|确认发送"
    r"|yes|ok|sure|confirm|go\s+ahead)",
    re.IGNORECASE,
)
_NEGATIVE_OUTBOUND_DENY_RE = re.compile(
    r"^(?:不要|别|不用|算了|取消|不是|不行|先不|不发|no|cancel|stop|don'?t)",
    re.IGNORECASE,
)
_INLINE_OUTBOUND_DENY_RE = re.compile(
    r"(不用了|不要了|算了|取消吧|不发了|别发了|先不发|先不要|don'?t\s+(?:send|post|publish))",
    re.IGNORECASE,
)
_COMMENT_DRAWER_HINT_RE = re.compile(
    r"(条评论|全部评论|热门评论|最新评论|善语结善缘|发条友善|说点什么|评论区|comment)",
    re.IGNORECASE,
)


def detect_user_signals(text: str) -> dict[str, bool]:
    """Detect lightweight routing/safety cues from a genuine user utterance (clause-ordered)."""
    s = (text or "").strip()
    if not s:
        return {
            "explicit_slow_brain": False,
            "correction": False,
            "outbound_send_intent": False,
            "outbound_negated": False,
        }
    outbound = False
    negated = False
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(s) if c.strip()] or [s]
    for clause in clauses:
        if _OUTBOUND_NEGATION_RE.search(clause):
            outbound = False
            negated = True
        elif _OUTBOUND_SEND_INTENT_RE.search(clause):
            outbound = True
            negated = False
    return {
        "explicit_slow_brain": bool(_SLOW_BRAIN_TRIGGER_RE.search(s)),
        "correction": bool(_USER_CORRECTION_RE.search(s)),
        "outbound_send_intent": outbound,
        "outbound_negated": negated,
    }


def _infer_overlay_hint(
    elements: Any,
    orig_h: int,
    *,
    ime_visible: bool,
    privacy_redacted: bool,
) -> str:
    if privacy_redacted:
        return "secure_redacted"
    if ime_visible:
        return "keyboard"
    els = list(elements or ())
    if not els or orig_h <= 0:
        return "normal"

    total_labeled = 0
    lower_labeled = 0
    has_comment_cue = False
    has_top_toolbar = False
    for el in els:
        bounds = getattr(el, "bounds", None)
        if not bounds or len(bounds) != 4:
            continue
        try:
            t, b = int(bounds[1]), int(bounds[3])
        except (TypeError, ValueError):
            continue
        if b <= t or b <= int(orig_h * 0.055):
            continue
        txt = str(getattr(el, "text", "") or "").strip()
        desc = str(getattr(el, "desc", "") or "").strip()
        sid = str(getattr(el, "res_id", "") or "").strip()
        combined = f"{txt} {desc} {sid}"
        if _COMMENT_DRAWER_HINT_RE.search(combined):
            has_comment_cue = True
        if txt or desc:
            total_labeled += 1
            cy_norm = ((t + b) * 500.0) / float(orig_h)
            if 60.0 <= cy_norm <= 200.0:
                has_top_toolbar = True
            if cy_norm >= 380.0:
                lower_labeled += 1

    if has_comment_cue and total_labeled >= 3 and (lower_labeled / max(1, total_labeled)) >= 0.55:
        return "comment_sheet"
    if not has_top_toolbar and total_labeled >= 6 and (lower_labeled / max(1, total_labeled)) >= 0.72:
        return "bottom_sheet"
    return "normal"


def _infer_overlay_hint_from_summary(
    elements: Any,
    *,
    ime_visible: bool,
    privacy_redacted: bool,
) -> str:
    if privacy_redacted:
        return "secure_redacted"
    if ime_visible:
        return "keyboard"
    items = [it for it in (elements or ()) if isinstance(it, dict)]
    if not items:
        return "normal"
    total_labeled = 0
    lower_labeled = 0
    has_comment_cue = False
    has_top_toolbar = False
    for it in items:
        box = it.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            t, b = int(box[1]), int(box[3])
        except (TypeError, ValueError):
            continue
        if b <= t or b <= 55:
            continue
        txt = str(it.get("text") or "").strip()
        desc = str(it.get("desc") or "").strip()
        sid = str(it.get("id") or "").strip()
        if _COMMENT_DRAWER_HINT_RE.search(f"{txt} {desc} {sid}"):
            has_comment_cue = True
        if txt or desc:
            total_labeled += 1
            cy_norm = (t + b) / 2.0
            if 60.0 <= cy_norm <= 200.0:
                has_top_toolbar = True
            if cy_norm >= 380.0:
                lower_labeled += 1
    if has_comment_cue and total_labeled >= 3 and (lower_labeled / max(1, total_labeled)) >= 0.55:
        return "comment_sheet"
    if not has_top_toolbar and total_labeled >= 6 and (lower_labeled / max(1, total_labeled)) >= 0.72:
        return "bottom_sheet"
    return "normal"


@dataclass(frozen=True)
class ScreenView:
    """Compact privacy-safe snapshot of what is currently on the phone screen."""

    package: str = ""
    activity: str = ""
    ime_visible: bool = False
    overlay_hint: str = "normal"
    top_texts: tuple[str, ...] = ()
    ui_epoch: int | None = None
    privacy_redacted: bool = False
    updated_mono: float = 0.0

    def short_label(self) -> str:
        pkg_short = self.package.split(".")[-1] if self.package else "unknown"
        parts = [pkg_short]
        if self.privacy_redacted:
            parts.append("隐私/安全页面")
        else:
            if self.overlay_hint and self.overlay_hint != "normal":
                parts.append(self.overlay_hint)
            if self.ime_visible and self.overlay_hint != "keyboard":
                parts.append("键盘已展开")
            if self.top_texts:
                parts.append(" | ".join(self.top_texts[:4]))
        return " · ".join(parts)


@dataclass(frozen=True)
class ActionRecord:
    """Compact execution trace item stored in `SessionWorkingMemory`."""

    agent: str
    intent: str
    status: str
    what_changed: str = ""
    elapsed_ms: float = 0.0
    verified: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class ScrollCalibrationState:
    """Tracks recent scroll physics and anchor deltas so `ScrollAgent` stays calibrated."""

    last_direction: str = ""
    last_container_kind: str = "full_screen"
    last_corridor_1000: tuple[int, int, int, int] = (460, 240, 460, 760)
    last_moved_items: int = 0
    last_reached_boundary: bool = False
    last_span_frac: float = 0.50
    consecutive_scrolls: int = 0
    reversal_count: int = 0
    last_scroll_mono: float = 0.0
    last_anchor_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructuredCallback:
    """High-signal structured callback returned from execution agents to Fast Brain."""

    status: str  # completed | started | need_confirm | need_user_input | cancelled | failed
    agent: str  # fast_reflex | scroll_agent | tap_agent | task_agent | direct
    intent: str
    summary: str
    what_changed: str = ""
    current_view: str = ""
    suggestion: str = ""
    need_user_input: bool = False
    need_confirm: bool = False
    confirmation: dict[str, Any] | None = None
    elapsed_ms: float = 0.0
    steps: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("completed", "started")

    def to_fast_brain_payload(self) -> dict[str, Any]:
        """Compact JSON dict suitable for Gemini Live `toolResponse` (zero raw 26-element bloat)."""
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "agent": self.agent,
            "summary": self.summary,
        }
        if self.what_changed:
            payload["what_changed"] = self.what_changed
        if self.current_view:
            payload["current_view"] = self.current_view
        if self.suggestion:
            payload["suggestion"] = self.suggestion
        if self.need_user_input:
            payload["need_user_input"] = True
        if self.need_confirm:
            payload["need_confirm"] = True
        if self.confirmation is not None:
            payload["confirmation"] = dict(self.confirmation)
        if self.elapsed_ms > 0:
            payload["elapsed_ms"] = round(float(self.elapsed_ms), 1)
        if self.steps > 1:
            payload["steps"] = int(self.steps)
        for k, v in self.extra.items():
            if k not in payload and v is not None and v != "":
                payload[k] = v
        return payload

    def to_bg_notice_text(self) -> str:
        """Compact structured callback text delivered when an async Helium task finishes."""
        parts = [f"[执行回调·{self.agent}·{self.status}]"]
        if self.intent:
            parts.append(f"目标：{self.intent[:80]}")
        if self.summary:
            parts.append(f"结果：{self.summary[:160]}")
        if self.what_changed:
            parts.append(f"画面变化：{self.what_changed[:120]}")
        if self.current_view:
            parts.append(f"当前页面：{self.current_view[:100]}")
        if self.suggestion:
            parts.append(f"建议：{self.suggestion[:100]}")
        if self.status == "completed":
            parts.append("请用一两句自然口语向用户反馈，必要时简短给出下一步建议。")
        elif self.status == "need_user_input":
            parts.append("请简洁向用户询问确认或澄清。")
        elif self.status == "failed":
            parts.append("请如实简短告知失败原因，并建议下一步替代方案。")
        return "；".join(parts)


_OPPOSITE_DIR: dict[str, str] = {
    "down": "up",
    "up": "down",
    "left": "right",
    "right": "left",
}


class SessionWorkingMemory:
    """Thread-safe shared session memory between Voice Copilot and Execution Agents."""

    def __init__(self, *, max_turns: int = 8, max_actions: int = 8) -> None:
        self._lock = threading.RLock()
        self._turns: deque[tuple[str, str, float]] = deque(maxlen=max(2, int(max_turns)))
        self._actions: deque[ActionRecord] = deque(maxlen=max(2, int(max_actions)))
        self._screen: ScreenView = ScreenView()
        self._scroll: ScrollCalibrationState = ScrollCalibrationState()
        self._active_goal: str = ""
        self._user_correction_streak: int = 0
        self._last_correction_mono: float = 0.0
        self._current_user_turn_counted_correction: bool = False
        self._explicit_slow_brain_mono: float = 0.0
        self._last_outbound_send_intent_mono: float = 0.0
        self._pending_outbound_confirm_mono: float = 0.0
        self._last_genuine_user_text: str = ""
        self._last_genuine_user_mono: float = 0.0

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._actions.clear()
            self._screen = ScreenView()
            self._scroll = ScrollCalibrationState()
            self._active_goal = ""
            self._user_correction_streak = 0
            self._last_correction_mono = 0.0
            self._current_user_turn_counted_correction = False
            self._explicit_slow_brain_mono = 0.0
            self._last_outbound_send_intent_mono = 0.0
            self._pending_outbound_confirm_mono = 0.0
            self._last_genuine_user_text = ""
            self._last_genuine_user_mono = 0.0

    @property
    def current_screen(self) -> ScreenView:
        with self._lock:
            return self._screen

    @property
    def user_correction_streak(self) -> int:
        with self._lock:
            return self._user_correction_streak

    @property
    def last_genuine_user_text(self) -> str:
        with self._lock:
            return self._last_genuine_user_text

    def set_active_goal(self, goal: str) -> None:
        with self._lock:
            self._active_goal = (goal or "").strip()[:120]

    def record_turn(
        self,
        role: str,
        text: str,
        *,
        suspected_echo: bool = False,
        now_mono: float | None = None,
    ) -> dict[str, bool]:
        """Record a dialogue turn (ignoring echoes) and update user intent signals."""
        clean = " ".join((text or "").split()).strip()
        if not clean or suspected_echo:
            return {
                "explicit_slow_brain": False,
                "correction": False,
                "outbound_send_intent": False,
                "outbound_negated": False,
            }
        ts = time.monotonic() if now_mono is None else float(now_mono)
        signals = detect_user_signals(clean) if role == "user" else {
            "explicit_slow_brain": False,
            "correction": False,
            "outbound_send_intent": False,
            "outbound_negated": False,
        }
        with self._lock:
            # Merge streaming fragments from the same role within 1.8s into one turn entry
            merged_with_prev = bool(
                self._turns and self._turns[-1][0] == role and (ts - self._turns[-1][2]) <= 1.8
            )
            if merged_with_prev:
                prev_role, prev_txt, _ = self._turns[-1]
                # Preserve clause boundaries when merging multi-char complete sentences within 1.8s
                if len(prev_txt) >= 3 and len(clean) >= 4 and prev_txt[-1] not in "，。！？!?.,;； ":
                    merged = f"{prev_txt}，{clean}"
                else:
                    merged = (prev_txt + clean) if (not prev_txt.endswith(" ") and len(clean) <= 12) else f"{prev_txt} {clean}"
                self._turns[-1] = (prev_role, merged[:180], ts)
                eval_text = merged
            else:
                self._turns.append((role, clean[:180], ts))
                eval_text = clean
                if role == "user":
                    self._current_user_turn_counted_correction = False

            if role == "user":
                self._last_genuine_user_text = eval_text[:180]
                self._last_genuine_user_mono = ts
                merged_sig = detect_user_signals(eval_text)
                if merged_sig["explicit_slow_brain"]:
                    self._explicit_slow_brain_mono = ts
                if merged_sig["correction"] and not self._current_user_turn_counted_correction:
                    self._user_correction_streak = min(6, self._user_correction_streak + 1)
                    self._last_correction_mono = ts
                    self._current_user_turn_counted_correction = True
                elif (
                    not merged_sig["correction"]
                    and not merged_with_prev
                    and self._user_correction_streak > 0
                    and self._last_correction_mono > 0.0
                    and (ts - self._last_correction_mono) > 30.0
                ):
                    self._user_correction_streak = 0

                if merged_sig["outbound_negated"]:
                    self._last_outbound_send_intent_mono = 0.0
                    self._pending_outbound_confirm_mono = 0.0
                elif merged_sig["outbound_send_intent"]:
                    self._last_outbound_send_intent_mono = ts
                    self._pending_outbound_confirm_mono = 0.0
                elif self._pending_outbound_confirm_mono > 0.0 and (ts - self._pending_outbound_confirm_mono) <= 20.0:
                    # Unlock pending outbound-submit prompt on natural affirmative confirmation (H3),
                    # while checking EVERY clause for polite denials ("嗯，算了", "好的，不用了", R2-M1) FIRST!
                    clean_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(clean) if c.strip()] or [clean]
                    has_deny_clause = any(
                        _NEGATIVE_OUTBOUND_DENY_RE.search(c) or _INLINE_OUTBOUND_DENY_RE.search(c)
                        for c in clean_clauses
                    )
                    if has_deny_clause:
                        self._pending_outbound_confirm_mono = 0.0
                        self._last_outbound_send_intent_mono = 0.0
                    elif _AFFIRMATIVE_OUTBOUND_CONFIRM_RE.search(clean):
                        self._last_outbound_send_intent_mono = ts
                        self._pending_outbound_confirm_mono = 0.0
                        merged_sig["outbound_send_intent"] = True
                signals = merged_sig
        return signals

    def mark_outbound_confirmation_pending(self, *, now_mono: float | None = None) -> None:
        """Arm a short-TTL confirmation window so natural user replies ('是的'/'发吧') unlock once."""
        ts = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._pending_outbound_confirm_mono = ts

    def reset_correction_streak(self) -> None:
        with self._lock:
            self._user_correction_streak = 0

    def user_recently_requested_slow_brain(self, *, within_sec: float = 15.0, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            return self._explicit_slow_brain_mono > 0.0 and (now - self._explicit_slow_brain_mono) <= within_sec

    def user_recently_requested_outbound_send(
        self,
        *,
        within_sec: float = 20.0,
        now_mono: float | None = None,
    ) -> bool:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            return self._last_outbound_send_intent_mono > 0.0 and (now - self._last_outbound_send_intent_mono) <= within_sec

    def update_screen_from_raw(self, raw_frame: dict[str, Any] | None, *, now_mono: float | None = None) -> ScreenView:
        if not isinstance(raw_frame, dict):
            return self.current_screen
        now = time.monotonic() if now_mono is None else float(now_mono)
        els = raw_frame.get("elements") or ()
        has_pw_el = any(bool(getattr(el, "password", False)) for el in els)
        redacted = bool(
            raw_frame.get("flag_secure")
            or raw_frame.get("has_password")
            or raw_frame.get("privacy_redacted")
            or has_pw_el
        )
        pkg = str(raw_frame.get("package") or "")
        act = str(raw_frame.get("activity") or "")
        ime = bool(raw_frame.get("ime_visible", False))
        ui_epoch = raw_frame.get("ui_epoch")
        orig_h = int(raw_frame.get("orig_height") or raw_frame.get("height") or 0)

        top_texts: list[str] = []
        if not redacted:
            seen: set[str] = set()
            for el in els:
                if bool(getattr(el, "password", False)):
                    continue
                bounds = getattr(el, "bounds", None)
                if orig_h > 0 and bounds and len(bounds) == 4:
                    try:
                        if int(bounds[3]) <= int(orig_h * 0.055):
                            continue
                    except (TypeError, ValueError):
                        pass
                lbl = str(getattr(el, "text", "") or getattr(el, "desc", "") or "").strip()
                if not lbl or lbl in seen:
                    continue
                seen.add(lbl)
                top_texts.append(lbl[:32])
                if len(top_texts) >= 8:
                    break

        overlay = _infer_overlay_hint(els, orig_h, ime_visible=ime, privacy_redacted=redacted)
        view = ScreenView(
            package=pkg,
            activity=act,
            ime_visible=ime,
            overlay_hint=overlay,
            top_texts=tuple(top_texts),
            ui_epoch=int(ui_epoch) if isinstance(ui_epoch, int) else None,
            privacy_redacted=redacted,
            updated_mono=now,
        )
        with self._lock:
            self._screen = view
        return view

    def update_screen_from_summary(self, summary: dict[str, Any] | None, *, now_mono: float | None = None) -> ScreenView:
        if not isinstance(summary, dict):
            return self.current_screen
        now = time.monotonic() if now_mono is None else float(now_mono)
        redacted = bool(summary.get("privacy_redacted"))
        pkg = str(summary.get("package") or "")
        act = str(summary.get("activity") or "")
        ime = bool(summary.get("ime_visible", False))
        ui_epoch = summary.get("ui_epoch")
        top_texts: list[str] = []
        if not redacted:
            seen: set[str] = set()
            for item in summary.get("elements") or ():
                if not isinstance(item, dict):
                    continue
                lbl = str(item.get("text") or item.get("desc") or "").strip()
                if not lbl or lbl in seen:
                    continue
                seen.add(lbl)
                top_texts.append(lbl[:32])
                if len(top_texts) >= 8:
                    break
        overlay = _infer_overlay_hint_from_summary(
            summary.get("elements"),
            ime_visible=ime,
            privacy_redacted=redacted,
        )
        view = ScreenView(
            package=pkg,
            activity=act,
            ime_visible=ime,
            overlay_hint=overlay,
            top_texts=tuple(top_texts),
            ui_epoch=int(ui_epoch) if isinstance(ui_epoch, int) else None,
            privacy_redacted=redacted,
            updated_mono=now,
        )
        with self._lock:
            self._screen = view
        return view

    def record_action(self, record: ActionRecord) -> None:
        with self._lock:
            self._actions.append(record)
            if record.status == "completed" and (record.agent == "task_agent" or record.verified):
                self._user_correction_streak = 0

    def inspect_scroll_state(
        self,
        direction: str,
        *,
        now_mono: float | None = None,
    ) -> tuple[bool, int, int]:
        """Return `(is_reversal, consecutive_same_dir, recent_reversal_count)` for calibration."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        d = (direction or "").strip().lower()
        with self._lock:
            age = now - self._scroll.last_scroll_mono if self._scroll.last_scroll_mono > 0 else 999.0
            if age > 15.0:
                return False, 0, 0
            is_rev = bool(self._scroll.last_direction and _OPPOSITE_DIR.get(self._scroll.last_direction) == d)
            same_dir = self._scroll.consecutive_scrolls if self._scroll.last_direction == d else 0
            rev_cnt = self._scroll.reversal_count + (1 if is_rev else 0)
            return is_rev, same_dir, rev_cnt

    def record_scroll_result(
        self,
        *,
        direction: str,
        container_kind: str,
        corridor_1000: tuple[int, int, int, int],
        span_frac: float,
        moved_items: int,
        reached_boundary: bool,
        anchor_texts: tuple[str, ...],
        now_mono: float | None = None,
    ) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        d = (direction or "").strip().lower()
        with self._lock:
            age = now - self._scroll.last_scroll_mono if self._scroll.last_scroll_mono > 0 else 999.0
            if age > 15.0:
                self._scroll.consecutive_scrolls = 1
                self._scroll.reversal_count = 0
            elif self._scroll.last_direction == d:
                self._scroll.consecutive_scrolls += 1
            elif _OPPOSITE_DIR.get(self._scroll.last_direction) == d:
                self._scroll.consecutive_scrolls = 1
                self._scroll.reversal_count += 1
            else:
                self._scroll.consecutive_scrolls = 1
                self._scroll.reversal_count = 0

            self._scroll.last_direction = d
            self._scroll.last_container_kind = container_kind
            self._scroll.last_corridor_1000 = corridor_1000
            self._scroll.last_span_frac = span_frac
            self._scroll.last_moved_items = moved_items
            self._scroll.last_reached_boundary = reached_boundary
            self._scroll.last_scroll_mono = now
            self._scroll.last_anchor_texts = anchor_texts[:8]

    def build_execution_context_text(self, *, max_chars: int = 700) -> str:
        """Build a concise structured context block injected into Helium execution specialists."""
        with self._lock:
            lines: list[str] = ["[Session Working Memory]"]
            if self._active_goal:
                lines.append(f"ActiveGoal: {self._active_goal}")
            if self._screen.package or self._screen.privacy_redacted:
                lines.append(f"CurrentScreen: {self._screen.short_label()}")
            if self._scroll.last_scroll_mono > 0 and (time.monotonic() - self._scroll.last_scroll_mono) <= 30.0:
                lines.append(
                    "ScrollState: "
                    f"dir={self._scroll.last_direction}, container={self._scroll.last_container_kind}, "
                    f"moved_items={self._scroll.last_moved_items}, boundary={self._scroll.last_reached_boundary}, "
                    f"reversals={self._scroll.reversal_count}"
                )
            if self._turns:
                lines.append("RecentDialogue:")
                for role, txt, _ in list(self._turns)[-4:]:
                    tag = "User" if role == "user" else "Assistant"
                    lines.append(f"- {tag}: {txt[:90]}")
            if self._actions:
                lines.append("RecentActions:")
                for rec in list(self._actions)[-4:]:
                    chg = f" ({rec.what_changed[:60]})" if rec.what_changed else ""
                    lines.append(f"- [{rec.agent}:{rec.status}] {rec.intent[:60]}{chg}")
            text = "\n".join(lines)
            if len(text) > max_chars:
                return text[: max_chars - 3] + "..."
            return text

    def snapshot_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_goal": self._active_goal,
                "current_screen": self._screen.short_label(),
                "recent_turns": len(self._turns),
                "recent_actions": len(self._actions),
                "user_correction_streak": self._user_correction_streak,
                "scroll_container": self._scroll.last_container_kind,
                "scroll_reversals": self._scroll.reversal_count,
            }
