"""Regression & architecture tests for PR #7 decoupled Voice Copilot + calibrated specialists."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Any

from tspi_live.audio_io import NullAudioIO
from tspi_live.config import AppConfig, AudioConfig, LiveConfig, SlowBrainConfig, UIBusConfig, VisionConfig
from tspi_live.events import AssistantState, ToolCallItem, UIEvent, VoiceEvent
from tspi_live.execution_agents import (
    SCROLL_VERIFIER_SYSTEM_INSTRUCTION,
    TAP_SPECIALIST_SYSTEM_INSTRUCTION,
    ScrollAgent,
    TapAgent,
    detect_scroll_corridor,
    plan_calibrated_swipe,
    resolve_local_tap_candidate,
)
from tspi_live.orchestrator import DualBrainOrchestrator, build_fast_brain_tool_declarations
from tspi_live.phone_bridge import PhoneBridge, SLOW_BRAIN_TOOL_DECLARATIONS
from tspi_live.slow_brain import HeliumSlowBrain, SlowBrainResult
from tspi_live.vision_stream import PhoneScreenStreamer, VideoFrame, VideoSource, VideoSourceMux
from tspi_live.working_memory import (
    ActionRecord,
    SessionWorkingMemory,
    StructuredCallback,
    detect_user_signals,
)


@dataclass
class _El:
    ref: int
    text: str = ""
    desc: str = ""
    cls: str = "android.widget.TextView"
    res_id: str = ""
    bounds: tuple[int, int, int, int] = (100, 200, 500, 300)
    clickable: bool = True
    editable: bool = False
    focused: bool = False
    password: bool = False
    enabled: bool = True
    checkable: bool = False
    long_clickable: bool = False
    scrollable: bool = False


@dataclass
class _FakeState:
    package: str = "com.ss.android.ugc.aweme"
    activity: str = ".main.MainActivity"
    focused_window: str = "com.ss.android.ugc.aweme/.main.MainActivity"
    flag_secure: bool = False
    locked: bool = False
    ime_visible: bool = False
    width: int = 1264
    height: int = 2780

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "activity": self.activity,
            "flag_secure": self.flag_secure,
            "locked": self.locked,
            "ime_visible": self.ime_visible,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class _FakeUi:
    elements: tuple[_El, ...]
    ui_epoch: int = 1
    ui_hash: str = "h1"
    is_sparse: bool = False
    text_omitted: bool = False

    def has_password_field(self) -> bool:
        return any(e.password for e in self.elements)


@dataclass
class _FakeShot:
    width: int = 480
    height: int = 1055
    orig_width: int = 1264
    orig_height: int = 2780
    inline_base64: str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q=="
    inline_mime: str = "image/jpeg"


@dataclass
class _FakeObs:
    state: _FakeState
    ui: _FakeUi
    screenshot: _FakeShot | None = None

    def to_compact_dict(self, **kw: Any) -> dict[str, Any]:
        return {"state": self.state.as_dict(), "ui": {"ui_epoch": self.ui.ui_epoch, "count": len(self.ui.elements)}}


class _NoopFastPath:
    def execute(self, command: str, **kw: Any) -> Any:
        class _R:
            def as_dict(self) -> dict[str, Any]:
                return {"matched": False, "executed": False, "command": command}

        return _R()


class _FakeCtrl:
    serial = "TEST_RMX5090"

    def __init__(self) -> None:
        self.cur_state = _FakeState()
        self.cur_elements: tuple[_El, ...] = ()
        self.cur_epoch = 1
        self.cur_hash = "h1"
        self.swipe_calls: list[dict[str, Any]] = []
        self.tap_calls: list[dict[str, Any]] = []
        self.key_calls: list[dict[str, Any]] = []
        self.input_calls: list[dict[str, Any]] = []
        self.on_swipe: Any = None
        self.on_key: Any = None
        self.on_tap: Any = None
        self.on_input: Any = None

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def state(self, **kw: Any) -> _FakeState:
        return self.cur_state

    def capabilities(self, **kw: Any) -> Any:
        class _C:
            model = "RMX5090"
            market_name = "GT7 Pro"
            sdk = 36

        return _C()

    def ime_state(self, **kw: Any) -> Any:
        class _I:
            is_password_input = False

            def as_dict(self) -> dict[str, Any]:
                return {"ime_visible": False, "is_password_input": False}

        return _I()

    def observe(self, **kw: Any) -> _FakeObs:
        shot = _FakeShot() if kw.get("include_screenshot", True) else None
        return _FakeObs(
            state=self.cur_state,
            ui=_FakeUi(elements=self.cur_elements, ui_epoch=self.cur_epoch, ui_hash=self.cur_hash),
            screenshot=shot,
        )

    def swipe(self, **kw: Any) -> dict[str, Any]:
        self.swipe_calls.append(dict(kw))
        if callable(self.on_swipe):
            return self.on_swipe(kw)
        return {"ok": True, "action": "swipe"}

    def tap(self, **kw: Any) -> dict[str, Any]:
        self.tap_calls.append(dict(kw))
        if callable(self.on_tap):
            return self.on_tap(kw)
        return {"ok": True, "action": "tap", "x": 400, "y": 900}

    def key(self, key: str, **kw: Any) -> dict[str, Any]:
        self.key_calls.append({"key": key, **kw})
        if callable(self.on_key):
            return self.on_key(key, kw)
        return {"ok": True, "action": "key", "key": key}

    def input_text(self, text: str, **kw: Any) -> dict[str, Any]:
        self.input_calls.append({"text": text, **kw})
        if callable(self.on_input):
            return self.on_input(text, kw)
        return {"ok": True, "action": "input_text", "text": text}

    def launch_app(self, app: str, **kw: Any) -> dict[str, Any]:
        self.cur_state = _FakeState(package=f"com.app.{app}")
        self.cur_epoch += 1
        self.cur_hash = f"app_{app}"
        return {"ok": True, "app": app}


class _RecordingSlowBrain:
    def __init__(self, *, status: str = "completed", summary: str = "专家已完成。") -> None:
        self.calls: list[dict[str, Any]] = []
        self.status = status
        self.summary = summary
        self.delay_sec: float = 0.0

    def run_task_sync(
        self,
        goal: str,
        *,
        complexity: str = "normal",
        cancel_token: Any | None = None,
        context_text: str = "",
        max_steps_override: int | None = None,
        system_instruction_override: str | None = None,
    ) -> SlowBrainResult:
        self.calls.append(
            {
                "goal": goal,
                "complexity": complexity,
                "context_text": context_text,
                "max_steps_override": max_steps_override,
                "system_instruction_override": system_instruction_override,
            }
        )
        return SlowBrainResult(
            status=self.status,
            task_id="sb_1",
            goal=goal,
            model="gemini-helium-low",
            summary=self.summary,
            steps=2,
            elapsed_ms=120.0,
        )

    async def run_task(
        self,
        goal: str,
        *,
        complexity: str = "normal",
        cancel_token: Any | None = None,
        context_text: str = "",
        max_steps_override: int | None = None,
        system_instruction_override: str | None = None,
    ) -> SlowBrainResult:
        if self.delay_sec > 0:
            await asyncio.sleep(self.delay_sec)
        return self.run_task_sync(
            goal,
            complexity=complexity,
            cancel_token=cancel_token,
            context_text=context_text,
            max_steps_override=max_steps_override,
            system_instruction_override=system_instruction_override,
        )

    def discard_paused_task(self, token: str) -> bool:
        return False

    def close(self) -> None:
        pass


def test_scroll_corridor_half_screen_comment_sheet_ime_and_reversal_damping() -> None:
    # Simulate Douyin half-screen comment sheet (y=40%..95% on 1264x2780 display)
    w, h = 1264, 2780
    sheet_els = (
        _El(ref=1, text="328条评论", bounds=(400, 1120, 860, 1200)),
        _El(ref=2, text="评论A：太强了", bounds=(120, 1300, 1100, 1480)),
        _El(ref=3, text="评论B：泰山派牛", bounds=(120, 1520, 1100, 1700)),
        _El(ref=4, text="评论C：求教程", bounds=(120, 1740, 1100, 1920)),
        _El(ref=5, text="评论D：点赞支持", bounds=(120, 1960, 1100, 2140)),
        _El(ref=6, text="善语结善缘，恶言伤人心", bounds=(100, 2480, 900, 2620), editable=True),
    )

    corridor = detect_scroll_corridor(sheet_els, w, h, direction="down", ime_visible=False)
    assert corridor.kind == "bottom_sheet"
    assert corridor.y_min >= 500
    assert corridor.y_max <= 870
    assert corridor.ime_crowded is False

    # Normal half scroll inside bottom sheet must stay strictly below y=480 and be damped (>=560ms)
    plan_down = plan_calibrated_swipe(corridor, direction="down", amount="half", is_reversal=False)
    assert plan_down.y1 > plan_down.y2  # down content -> finger drags upward
    assert plan_down.y2 >= 480  # never touches top video/header area!
    assert plan_down.duration_ms >= 560

    # Immediate reversal ("滑过头往回滑") must cut span and enforce strong damping (>=720ms)
    plan_rev = plan_calibrated_swipe(corridor, direction="up", amount="half", is_reversal=True)
    assert plan_rev.y1 < plan_rev.y2  # up content -> finger drags downward
    assert plan_rev.span_frac < plan_down.span_frac
    assert plan_rev.duration_ms >= 720
    assert plan_rev.is_reversal is True

    # Short-video fling keeps crisp fast swipe
    full_corridor = detect_scroll_corridor((), w, h, direction="down", ime_visible=False)
    plan_fling = plan_calibrated_swipe(full_corridor, direction="down", amount="fling")
    assert plan_fling.duration_ms <= 260

    # Open IME keyboard over comment sheet flags ime_crowded=True so ScrollAgent dismisses IME cleanly
    corridor_ime = detect_scroll_corridor(sheet_els, w, h, direction="down", ime_visible=True)
    assert corridor_ime.ime_crowded is True


def test_scroll_agent_fast_calibrated_ime_dismiss_boundary_and_helium_verify() -> None:
    ctrl = _FakeCtrl()
    sheet_page1 = (
        _El(ref=1, text="328条评论", bounds=(400, 1120, 860, 1200)),
        _El(ref=2, text="评论1", bounds=(120, 1300, 1100, 1480)),
        _El(ref=3, text="评论2", bounds=(120, 1520, 1100, 1700)),
        _El(ref=4, text="评论3", bounds=(120, 1740, 1100, 1920)),
        _El(ref=5, text="评论4", bounds=(120, 1960, 1100, 2140)),
    )
    sheet_page2 = (
        _El(ref=1, text="328条评论", bounds=(400, 1120, 860, 1200)),
        _El(ref=2, text="评论4", bounds=(120, 1300, 1100, 1480)),
        _El(ref=3, text="评论5", bounds=(120, 1520, 1100, 1700)),
        _El(ref=4, text="评论6", bounds=(120, 1740, 1100, 1920)),
        _El(ref=5, text="评论7", bounds=(120, 1960, 1100, 2140)),
    )
    ctrl.cur_state = _FakeState(ime_visible=True)
    ctrl.cur_elements = sheet_page1

    def _on_key(k: str, kw: dict[str, Any]) -> dict[str, Any]:
        if k == "back":
            ctrl.cur_state = _FakeState(ime_visible=False)
            ctrl.cur_epoch += 1
            ctrl.cur_hash = "ime_closed"
        return {"ok": True, "key": k}

    def _on_swipe(kw: dict[str, Any]) -> dict[str, Any]:
        ctrl.cur_elements = sheet_page2
        ctrl.cur_epoch += 1
        ctrl.cur_hash = f"sw_{len(ctrl.swipe_calls)}"
        return {"ok": True}

    ctrl.on_key = _on_key
    ctrl.on_swipe = _on_swipe

    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
    mem = SessionWorkingMemory()
    sb = _RecordingSlowBrain(summary="已滑到包含泰山派的评论。")
    agent = ScrollAgent(bridge, mem, slow_brain=sb)

    # 1) Fast 0-LLM scroll auto-dismisses crowded IME, scrolls strictly inside bottom_sheet, counts moved items!
    cb1, raw1 = agent.execute_sync("down", amount="half", intent="往下看评论")
    assert cb1.ok is True and cb1.agent == "scroll_agent"
    assert len(sb.calls) == 0  # Zero LLM calls for normal scroll!
    assert len(ctrl.key_calls) == 1 and ctrl.key_calls[0]["key"] == "back"
    assert len(ctrl.swipe_calls) == 1
    assert ctrl.swipe_calls[0]["normalized"] is True
    assert ctrl.swipe_calls[0]["y2"] >= 0.48  # strictly inside comment sheet!
    assert cb1.extra["moved_items"] >= 3
    assert cb1.extra["reached_boundary"] is False
    assert raw1 is not None

    # 2) Immediate reverse scroll ("up") automatically applies reversal damping (>=720ms) and detects boundary when static
    def _on_swipe_static(kw: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}  # elements & hash unchanged -> boundary!

    ctrl.on_swipe = _on_swipe_static
    cb2, _ = agent.execute_sync("up", amount="half")
    assert cb2.ok is True
    assert cb2.extra["damped_reversal"] is True
    assert ctrl.swipe_calls[-1]["duration_ms"] >= 720
    assert cb2.extra["reached_boundary"] is True
    assert cb2.suggestion  # proactively informs Fast Brain it hit boundary

    # 3) Semantic target scroll routes to Helium Scroll Verifier with working memory context!
    cb3, _ = agent.execute_sync("down", target_description="找到说泰山派的那条评论")
    assert cb3.ok is True and cb3.extra.get("verified") is True
    assert len(sb.calls) == 1
    assert sb.calls[0]["max_steps_override"] == 5
    assert sb.calls[0]["system_instruction_override"] == SCROLL_VERIFIER_SYSTEM_INSTRUCTION
    assert "[Session Working Memory]" in sb.calls[0]["context_text"]


def test_tap_agent_fast_reflex_avatar_guard_outbound_safety_and_auto_escalation() -> None:
    ctrl = _FakeCtrl()
    ctrl.cur_elements = (
        _El(ref=1, text="点赞", bounds=(900, 1200, 1100, 1320)),
        _El(ref=2, text="", desc="用户头像", res_id="com.app:id/user_avatar", bounds=(40, 1400, 160, 1520)),
        _El(ref=3, text="发布", bounds=(1020, 2400, 1200, 2540)),
        _El(ref=4, text="回复", bounds=(200, 1600, 320, 1680)),
        _El(ref=5, text="回复", bounds=(200, 1900, 320, 1980)),
    )
    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
    mem = SessionWorkingMemory()
    sb = _RecordingSlowBrain(summary="已精准点击第二条评论的回复按钮。")
    agent = TapAgent(bridge, mem, slow_brain=sb)

    # 1) Avatar guard rejects avatar ref when target describes text content
    st_av, el_av, _ = resolve_local_tap_candidate(ctrl.cur_elements, 1264, 2780, target="评论正文", ref=2)
    assert st_av == "not_found" and el_av is None

    # 2) Clear unique button taps locally in 0 LLM calls
    cb1, raw1 = agent.quick_tap_sync("点赞")
    assert cb1.ok is True and cb1.agent == "fast_reflex"
    assert len(sb.calls) == 0
    assert len(ctrl.tap_calls) == 1 and ctrl.tap_calls[0]["ref"] == 1
    assert raw1 is not None

    # 3) Outbound publish button blocked when user did NOT recently ask to send/publish!
    cb_pub, _ = agent.quick_tap_sync("发布", allow_outbound_submit=False)
    assert cb_pub.status == "need_user_input"
    assert cb_pub.need_user_input is True
    assert len(ctrl.tap_calls) == 1  # did NOT tap 发布!

    # 4) Ambiguous label ("回复" appears twice) auto-escalates seamlessly to Helium TapAgent!
    cb_amb, _ = agent.quick_tap_sync("回复")
    assert cb_amb.ok is True and cb_amb.agent == "tap_agent"
    assert len(sb.calls) == 1
    assert sb.calls[0]["system_instruction_override"] == TAP_SPECIALIST_SYSTEM_INSTRUCTION
    assert sb.calls[0]["max_steps_override"] == 4

    # 5) Type-and-send where Enter leaves draft unsubmitted escalates ONLY send-button step (never re-types!)
    ctrl.cur_state = _FakeState(ime_visible=True)
    ctrl.cur_elements = (
        _El(ref=10, text="太优雅了", cls="android.widget.EditText", editable=True, focused=True, bounds=(100, 1500, 900, 1620)),
    )
    cb_send, _ = agent.interact_sync("type_and_send", "发送评论太优雅了", text="太优雅了", submit=True)
    assert cb_send.ok is True
    assert len(ctrl.input_calls) == 1
    assert len(sb.calls) == 2
    assert "绝不可重复输入" in sb.calls[1]["goal"]


def test_working_memory_privacy_redaction_and_event_driven_zero_fps_vision() -> None:
    mem = SessionWorkingMemory()
    # Echo turns are completely ignored
    mem.record_turn("user", "马上为您收起键盘", suspected_echo=True)
    assert mem.last_genuine_user_text == ""
    sig = mem.record_turn("user", "滑过头了，让慢脑来帮我发评论吧")
    assert sig["explicit_slow_brain"] is True
    assert sig["correction"] is True
    assert sig["outbound_send_intent"] is True
    assert mem.user_recently_requested_slow_brain() is True
    assert mem.user_recently_requested_outbound_send() is True
    assert detect_user_signals("帮我点个赞")["outbound_send_intent"] is False

    # FLAG_SECURE / password screens MUST be redacted in WorkingMemory
    mem.update_screen_from_raw(
        {
            "package": "com.bank.app",
            "flag_secure": True,
            "elements": (_El(ref=1, text="银行密码123456"),),
        }
    )
    assert mem.current_screen.privacy_redacted is True
    assert mem.current_screen.top_texts == ()
    ctx = mem.build_execution_context_text()
    assert "123456" not in ctx
    assert "隐私/安全页面" in ctx

    # StructuredCallback formatting stays clean & compact
    cb = StructuredCallback(
        status="completed",
        agent="task_agent",
        intent="撤回评论",
        summary="已长按撤回刚才那条评论并关闭键盘。",
        what_changed="评论已删除",
        suggestion="现在可以继续刷下一条视频。",
    )
    payload = cb.to_fast_brain_payload()
    assert payload["ok"] is True and "post_screen" not in payload
    notice = cb.to_bg_notice_text()
    assert "[执行回调·task_agent·completed]" in notice and "撤回评论" in notice

    # VisionConfig defaults to strict 0-FPS event-driven mode (no continuous background frame spam!)
    vcfg = VisionConfig()
    assert vcfg.active_fps == 0.0 and vcfg.idle_fps == 0.0

    async def _run_vision() -> None:
        class _Src(VideoSource):
            def __init__(self) -> None:
                self.n = 0

            @property
            def name(self) -> str:
                return "phone"

            async def capture_frame(self, **kw: Any) -> VideoFrame:
                self.n += 1
                return VideoFrame(
                    jpeg_bytes=b"\xff\xd8\xff" + bytes([self.n]),
                    frame_hash=f"h{self.n}",
                    screen_package="com.demo",
                    screen_activity=f".A{self.n}",
                )

        class _Tr:
            is_connected = True

            def __init__(self) -> None:
                self.sent = 0

            async def send_video_jpeg(self, b: bytes, *, mime_type: str = "image/jpeg") -> None:
                self.sent += 1

        src = _Src()
        tr = _Tr()
        streamer = PhoneScreenStreamer(
            VideoSourceMux(src),
            VisionConfig(enabled=True, active_fps=0.0, idle_fps=0.0, speech_snapshot_min_interval_sec=0.05),
        )
        await streamer.start(tr, push_initial=True)  # type: ignore[arg-type]
        assert tr.sent == 1
        # Rapid speech bursts within min_interval trigger at most 0 frames; after min_interval at most 1!
        streamer.notify_user_speech()
        streamer.notify_user_speech()
        await asyncio.sleep(0.02)
        assert tr.sent == 1
        await asyncio.sleep(0.06)
        streamer.notify_user_speech()
        await asyncio.sleep(0.05)
        assert tr.sent == 2
        # No further continuous background frames after the 1-shot speech snapshot!
        await asyncio.sleep(0.12)
        assert tr.sent == 2
        await streamer.stop()

    asyncio.run(_run_vision())


def test_orchestrator_delayed_bt_echo_blocks_all_tools_and_single_phone_mutex() -> None:
    decls = {d["name"]: d for d in build_fast_brain_tool_declarations()}
    assert set(decls.keys()) == {
        "phone_quick_action",
        "phone_quick_tap",
        "phone_scroll",
        "phone_interact",
        "phone_execute_task",
        "phone_look_screen",
        "phone_interrupt",
        "phone_confirm_action",
        "end_voice_session",
    }
    assert any(d["name"] == "phone_smart_scroll" for d in SLOW_BRAIN_TOOL_DECLARATIONS)

    async def _run() -> None:
        ctrl = _FakeCtrl()
        ctrl.cur_elements = (
            _El(ref=1, text="设置", bounds=(100, 300, 400, 420)),
            _El(ref=3, text="发布", bounds=(1000, 2400, 1200, 2540)),
        )
        bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
        sb = _RecordingSlowBrain(summary="已整理完成。")
        events: list[UIEvent] = []
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False, post_action_delay_sec=0.0, post_swipe_delay_sec=0.0),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=bridge,
            slow_brain=sb,  # type: ignore[arg-type]
            event_listener=events.append,
        )

        class _DummyTr:
            is_connected = True
            non_blocking_supported = True

            def __init__(self) -> None:
                self.texts: list[str] = []

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.texts.append(text)

        tr = _DummyTr()
        orch._transport = tr  # type: ignore[assignment]

        # 1) Simulate L423 -> L430 -> L431: assistant speaks a sentence, 3.5s later BT HFP echoes it verbatim!
        now = time.monotonic()
        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="output_transcript", text="好的，马上为您收起键盘并退出评论区。", detail={"finished": True}),
        )
        # Age assistant speech by 3.5s (past old 1.0s cutoff, inside new 5.5s delayed BT HFP window)
        orch._model_speaking = False
        orch._last_assistant_speech_mono = now - 3.5
        orch._recent_assistant_utterances[-1] = (now - 3.5, orch._recent_assistant_utterances[-1][1])

        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="input_transcript", text="好的，马上为您收起键盘并退出评论区。", detail={"finished": True}),
        )
        assert orch.metrics["suspected_echo_count"] == 1

        # 2) Ghost mutating tool calls (phone_quick_tap("发布") AND phone_execute_task) MUST be suppressed!
        res_tap, sched_tap = await orch._dispatch_single_tool(
            ToolCallItem(call_id="e1", name="phone_quick_tap", args={"target": "发布"})
        )
        assert res_tap["ok"] is False and res_tap["error"] == "echo_triggered_action_suppressed"
        assert sched_tap == "SILENT"
        assert len(ctrl.tap_calls) == 0

        res_task, sched_task = await orch._dispatch_single_tool(
            ToolCallItem(call_id="e2", name="phone_execute_task", args={"goal": "收起键盘"})
        )
        assert res_task["ok"] is False and res_task["error"] == "echo_triggered_action_suppressed"
        assert sched_task == "SILENT"

        # 3) Genuine user speech clears echo gate; tapping "设置" works in 0 LLM calls; tapping "发布" without
        #    send intent STILL pauses for user confirmation (need_user_input=True)!
        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="input_transcript", text="帮我点一下设置", detail={"finished": True}),
        )
        res_ok, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="u1", name="phone_quick_tap", args={"target": "设置"})
        )
        assert res_ok["ok"] is True and res_ok["agent"] == "fast_reflex"
        assert len(ctrl.tap_calls) == 1

        res_pub, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="u2", name="phone_quick_tap", args={"target": "发布"})
        )
        assert res_pub["status"] == "need_user_input"
        assert len(ctrl.tap_calls) == 1  # still NEVER tapped 发布!

        # 4) phone_execute_task injects working memory context and delivers structured callback
        sb.delay_sec = 0.02
        res_bg, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="bg1", name="phone_execute_task", args={"goal": "整理前三个视频标题"})
        )
        assert res_bg["ok"] is True and res_bg["status"] == "started"
        assert orch._slow_bg_task is not None
        await orch._slow_bg_task
        assert len(sb.calls) == 1
        assert "[Session Working Memory]" in sb.calls[0]["context_text"]
        assert any("[执行回调·task_agent·completed]" in t for t in tr.texts)

        # 5) Single-phone mutex: starting a specialist scroll preempts an in-flight slow-brain task
        sb.delay_sec = 2.0
        await orch._dispatch_single_tool(
            ToolCallItem(call_id="bg2", name="phone_execute_task", args={"goal": "慢慢找东西"})
        )
        assert orch._is_slow_brain_running() is True
        res_sc, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="sc1", name="phone_scroll", args={"direction": "down", "amount": "tiny"})
        )
        assert res_sc["ok"] is True
        assert orch._is_slow_brain_running() is False

        # 6) PhoneBridge slow-brain tool `phone_smart_scroll` executes calibrated swipe
        smart_out, img = bridge.execute_phone_tool_sync("phone_smart_scroll", {"direction": "down", "amount": "tiny"})
        assert img is None
        assert smart_out["smart_scroll"]["duration_ms"] >= 700

        # 7) ActionGuard pause/resume in HeliumSlowBrain preserves specialist system_instruction & max_steps
        assert orch.state in (AssistantState.LISTENING, AssistantState.SLEEP_KWS)
        _ = ActionRecord(agent="test", intent="x", status="completed")

    asyncio.run(_run())


def test_slow_brain_specialist_guard_pause_preserves_custom_prompt_and_max_steps() -> None:
    """GuardBlockedError inside TapAgent/ScrollAgent resumes with original specialist instruction & max_steps."""

    class _GuardOnceCtrl(_FakeCtrl):
        def __init__(self) -> None:
            super().__init__()
            self.blocked_once = False

        def tap(self, **kw: Any) -> dict[str, Any]:
            if not kw.get("confirm_token") and not self.blocked_once:
                self.blocked_once = True

                class _G(Exception):
                    code = "confirmation_required"
                    confirmation = {
                        "confirm_token": "tok_spec_99",
                        "action_summary": "tap 发送",
                        "reasons": ["sensitive_confirm"],
                        "risk_level": "high",
                        "screen_context": {"package": "com.demo"},
                        "expires_in_sec": 30.0,
                    }

                raise _G("confirm needed")
            return super().tap(**kw)

    class _StubHttp:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        def post_generate_content(self, model: str, payload: dict[str, Any], *, cancel_token: Any = None) -> dict[str, Any]:
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                return {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"functionCall": {"id": "c1", "name": "phone_tap", "args": {"text": "发送"}}}],
                            }
                        }
                    ]
                }
            return {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "已确认并完成精准点击。"}],
                        }
                    }
                ]
            }

        def close(self) -> None:
            pass

    ctrl = _GuardOnceCtrl()
    bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
    stub_http = _StubHttp()
    sb = HeliumSlowBrain(SlowBrainConfig(api_key="fake"), bridge, http_client=stub_http)  # type: ignore[arg-type]

    res_pause = sb.run_task_sync(
        "精准点击发送",
        context_text="[Session Working Memory]\nActiveGoal: 发评论",
        max_steps_override=4,
        system_instruction_override=TAP_SPECIALIST_SYSTEM_INSTRUCTION,
    )
    assert res_pause.status == "need_confirm"
    assert res_pause.confirmation is not None
    tok = res_pause.confirmation.confirm_token
    assert len(stub_http.payloads) == 1
    assert stub_http.payloads[0]["systemInstruction"]["parts"][0]["text"] == TAP_SPECIALIST_SYSTEM_INSTRUCTION
    assert "[Session Working Memory]" in stub_http.payloads[0]["contents"][0]["parts"][0]["text"]

    # Consume token (simulating explicit user approval) and resume -> preserves TAP_SPECIALIST_SYSTEM_INSTRUCTION!
    bridge.consume_confirmation(tok)
    res_done = sb.resume_after_confirmation_sync(tok)
    assert res_done.status == "completed"
    assert "精准点击" in res_done.summary
    assert len(stub_http.payloads) == 2
    assert stub_http.payloads[1]["systemInstruction"]["parts"][0]["text"] == TAP_SPECIALIST_SYSTEM_INSTRUCTION
    assert len(ctrl.tap_calls) == 1
    assert ctrl.tap_calls[0]["confirm_token"] == tok
