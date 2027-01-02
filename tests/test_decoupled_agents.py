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

    # 4) Ambiguous label ("回复" appears twice) auto-escalates seamlessly to bounded 2-step Helium TapAgent!
    cb_amb, _ = agent.quick_tap_sync("回复")
    assert cb_amb.ok is True and cb_amb.agent == "tap_agent"
    assert len(sb.calls) == 1
    assert sb.calls[0]["system_instruction_override"] == TAP_SPECIALIST_SYSTEM_INSTRUCTION
    assert sb.calls[0]["max_steps_override"] == 2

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


def test_pr7_stage1_regressions_h1_to_h5_m1_to_m4_l1_to_l4() -> None:
    """Comprehensive regressions for all Stage-1 Reviewer 1 findings (H1-H5, M1-M4, L1-L4)."""

    async def _run() -> None:
        ctrl = _FakeCtrl()
        ctrl.cur_elements = (
            _El(ref=1, text="点赞", bounds=(900, 1200, 1100, 1320)),
            _El(ref=5, text="删除评论", bounds=(200, 1500, 600, 1620)),
            _El(ref=6, text="输入密码", password=True, enabled=False, bounds=(200, 1700, 600, 1820)),
            _El(ref=7, text="发布评论", bounds=(1000, 2400, 1220, 2540)),
        )
        bridge = PhoneBridge(controller=ctrl, fastpath=_NoopFastPath())
        sb = _RecordingSlowBrain(summary="专家已处理。")
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False, post_action_delay_sec=0.0, post_swipe_delay_sec=0.0),
            ui_bus=UIBusConfig(enabled=False),
        )
        orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=bridge, slow_brain=sb)  # type: ignore[arg-type]

        class _Tr:
            is_connected = True
            non_blocking_supported = True

            def __init__(self) -> None:
                self.texts: list[str] = []

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.texts.append(text)

        tr = _Tr()
        orch._transport = tr  # type: ignore[assignment]

        # H1: Natural user replies & confirmations in delayed 1.0..5.5s window MUST NOT false-positive as echo!
        now = time.monotonic()
        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="output_transcript", text="检测到目标按钮是发布，请问您确认要发布这条评论吗？", detail={"finished": True}),
        )
        orch._model_speaking = False
        orch._last_assistant_speech_mono = now - 2.0
        orch._recent_assistant_utterances[-1] = (now - 2.0, orch._recent_assistant_utterances[-1][1])
        assert orch._is_likely_self_echo("是的，我确认要发布这条评论", now, finished=True) is False

        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="output_transcript", text="好的，评论区已经打开了，您要往下滑看更多评论，还是发一条评论呢？", detail={"finished": True}),
        )
        orch._model_speaking = False
        orch._last_assistant_speech_mono = now - 2.5
        orch._recent_assistant_utterances[-1] = (now - 2.5, orch._recent_assistant_utterances[-1][1])
        assert orch._is_likely_self_echo("帮我往下滑看更多评论吧", now, finished=True) is False

        # Genuine delayed BT HFP verbatim echo (even with 1 char ASR slip) IS caught!
        await orch._handle_voice_event(
            tr,  # type: ignore[arg-type]
            VoiceEvent(kind="output_transcript", text="好的，马上为您收起键盘并退出评论区。", detail={"finished": True}),
        )
        orch._model_speaking = False
        orch._last_assistant_speech_mono = now - 3.0
        orch._recent_assistant_utterances[-1] = (now - 3.0, orch._recent_assistant_utterances[-1][1])
        assert orch._is_likely_self_echo("好的，马上为您收起键盘并退去评论区。", now, finished=True) is True

        # Echo-only turn MUST block phone_confirm_action(approve) too!
        orch._last_echo_mono = time.monotonic()
        orch._last_genuine_user_mono = orch._last_echo_mono - 2.0
        res_conf_echo, sched_conf = await orch._dispatch_single_tool(
            ToolCallItem(call_id="ce1", name="phone_confirm_action", args={"decision": "approve", "confirm_token": "tok1"})
        )
        assert res_conf_echo["ok"] is False and res_conf_echo["error"] == "echo_triggered_action_suppressed"
        assert sched_conf == "SILENT"

        # H2: send_text() updates working memory & genuine user timestamp; compound outbound labels & phone_interact guarded!
        await orch.send_text("帮我看看屏幕上有什么")
        assert orch.working_memory.last_genuine_user_text == "帮我看看屏幕上有什么"
        assert orch._is_echo_triggered_ghost_action("phone_quick_tap", time.monotonic()) is False
        # Without outbound send intent, BOTH quick_tap("发布评论") AND phone_interact(submit=True / tap "点击发布评论") pause!
        r_pub_comp, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="h2a", name="phone_quick_tap", args={"target": "发布评论"})
        )
        assert r_pub_comp["status"] == "need_user_input"
        r_int_sub, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="h2b", name="phone_interact", args={"action": "type_and_send", "intent": "发评论", "text": "赞", "submit": True})
        )
        assert r_int_sub["status"] == "need_user_input"
        r_int_tap, _ = await orch._dispatch_single_tool(
            ToolCallItem(call_id="h2c", name="phone_interact", args={"action": "tap", "intent": "点击发布评论"})
        )
        assert r_int_tap["status"] == "need_user_input"
        assert len(sb.calls) == 0

        # H3: TapAgent dismiss_keyboard preserves ActionGuard need_confirm; submitted=None NEVER re-types; cancelled does NOT escalate!
        class _GuardBackCtrl(_FakeCtrl):
            def key(self, key: str, **kw: Any) -> dict[str, Any]:
                class _G(Exception):
                    code = "confirmation_required"
                    confirmation = {
                        "confirm_token": "tok_kb_1",
                        "action_summary": "key back",
                        "reasons": ["sensitive_screen"],
                        "risk_level": "high",
                        "screen_context": {"package": "com.bank"},
                        "expires_in_sec": 30.0,
                    }

                raise _G("confirm back")

        g_bridge = PhoneBridge(controller=_GuardBackCtrl(), fastpath=_NoopFastPath())
        g_tap = TapAgent(g_bridge, SessionWorkingMemory(), slow_brain=sb)
        cb_kb, _ = g_tap.interact_sync("dismiss_keyboard", "收起键盘")
        assert cb_kb.status == "need_confirm" and cb_kb.need_confirm is True
        assert cb_kb.confirmation is not None and cb_kb.confirmation["confirm_token"] == "tok_kb_1"

        # submitted=None (e.g. FLAG_SECURE screen after typing) NEVER falls through to re-type in Helium!
        sec_ctrl = _FakeCtrl()
        sec_ctrl.cur_state = _FakeState(ime_visible=True, flag_secure=False)
        sec_ctrl.cur_elements = (_El(ref=10, text="", cls="android.widget.EditText", editable=True, focused=True),)

        def _turn_secure_on_input(txt: str, kw: dict[str, Any]) -> dict[str, Any]:
            sec_ctrl.cur_state = _FakeState(ime_visible=True, flag_secure=True)
            return {"ok": True, "action": "input_text", "text": txt}

        sec_ctrl.on_input = _turn_secure_on_input
        sec_bridge = PhoneBridge(controller=sec_ctrl, fastpath=_NoopFastPath())
        sec_mem = SessionWorkingMemory()
        sb_before = len(sb.calls)
        cb_sec, _ = TapAgent(sec_bridge, sec_mem, slow_brain=sb).interact_sync(
            "type_and_send", "发评论", text="你好", submit=True, allow_outbound_submit=True
        )
        assert cb_sec.status == "need_user_input" and cb_sec.extra.get("submitted") is None
        assert len(sb.calls) == sb_before  # NEVER re-typed via Helium!

        # Cancelled direct tap MUST return status="cancelled" without escalating to Helium!
        cancel_tok = bridge.create_cancel_token("test_cancel")
        cancel_tok.cancel("user_stop")
        cb_can, _ = TapAgent(bridge, SessionWorkingMemory(), slow_brain=sb).quick_tap_sync("点赞", cancel_token=cancel_tok)
        assert cb_can.status == "cancelled"
        assert len(sb.calls) == sb_before

        # H4: phone_observe populates _last_screen_meta; phone_smart_scroll refuses crowded IME & plan NEVER exceeds y_max=460!
        h4_ctrl = _FakeCtrl()
        h4_ctrl.cur_state = _FakeState(ime_visible=True)
        h4_ctrl.cur_elements = (
            _El(ref=1, text="328条评论", bounds=(400, 1120, 860, 1200)),
            _El(ref=2, text="评论1", bounds=(120, 1300, 1100, 1480)),
            _El(ref=3, text="评论2", bounds=(120, 1520, 1100, 1700)),
            _El(ref=4, text="评论3", bounds=(120, 1740, 1100, 1920)),
        )
        h4_bridge = PhoneBridge(controller=h4_ctrl, fastpath=_NoopFastPath())
        assert h4_bridge.get_cached_screen_meta() is None
        h4_bridge.execute_phone_tool_sync("phone_observe", {"include_screenshot": False})
        assert h4_bridge.get_cached_screen_meta() is not None
        smart_ime, _ = h4_bridge.execute_phone_tool_sync("phone_smart_scroll", {"direction": "down", "region": "comment_sheet"})
        assert smart_ime["ok"] is False and smart_ime["error"] == "ime_crowded"
        assert len(h4_ctrl.swipe_calls) == 0  # did NOT swipe into live keyboard!
        cor_ime = detect_scroll_corridor(h4_ctrl.cur_elements, 1264, 2780, direction="down", ime_visible=True)
        plan_ime = plan_calibrated_swipe(cor_ime, direction="down", amount="small")
        assert plan_ime.y1 <= 460 and plan_ime.y2 <= 460

        # M1: Mutating fastpath invalidates cached screen meta!
        class _ExecFastPath:
            def execute(self, cmd: str, **kw: Any) -> Any:
                class _R:
                    def as_dict(self) -> dict[str, Any]:
                        return {"matched": True, "executed": True, "command": cmd, "elapsed_ms": 10.0}

                return _R()

        fp_bridge = PhoneBridge(controller=h4_ctrl, fastpath=_ExecFastPath())
        fp_bridge.execute_phone_tool_sync("phone_observe", {"include_screenshot": False})
        assert fp_bridge.get_cached_screen_meta() is not None
        fp_bridge.execute_fastpath_sync("回桌面")
        assert fp_bridge.get_cached_screen_meta() is None

        # M2: resolve_local_tap_candidate rejects mismatched ref text & password/disabled ref!
        st_mis, el_mis, _ = resolve_local_tap_candidate(ctrl.cur_elements, 1264, 2780, target="点赞", ref=5)
        assert st_mis == "matched" and el_mis is not None and el_mis.ref == 1  # fell back to real "点赞", NOT #5 "删除评论"!
        st_pw, el_pw, _ = resolve_local_tap_candidate(ctrl.cur_elements, 1264, 2780, target="", ref=6)
        assert st_pw == "not_found" and el_pw is None

        # M3: 1-char streaming fragment preserved in echo window & single utterance increments correction streak ONCE!
        mem3 = SessionWorkingMemory()
        t_base = time.monotonic()
        mem3.record_turn("user", "滑过头", now_mono=t_base)
        mem3.record_turn("user", "了", now_mono=t_base + 0.1)
        mem3.record_turn("user", "往回滑", now_mono=t_base + 0.2)
        mem3.record_turn("user", "一点", now_mono=t_base + 0.3)
        assert mem3.user_correction_streak == 1

        # M4: Tall comments shifting vertically without text set change MUST NOT false-report reached_boundary=True!
        m4_ctrl = _FakeCtrl()
        m4_ctrl.cur_elements = (_El(ref=1, text="长评论内容A", bounds=(100, 1400, 1100, 2200)),)

        def _shift_only(kw: dict[str, Any]) -> dict[str, Any]:
            m4_ctrl.cur_elements = (_El(ref=1, text="长评论内容A", bounds=(100, 1100, 1100, 1900)),)
            m4_ctrl.cur_epoch += 1
            m4_ctrl.cur_hash = "shifted_y"
            return {"ok": True}

        m4_ctrl.on_swipe = _shift_only
        cb_shift, _ = ScrollAgent(PhoneBridge(controller=m4_ctrl, fastpath=_NoopFastPath()), SessionWorkingMemory()).execute_sync(
            "down", amount="tiny"
        )
        assert cb_shift.extra["reached_boundary"] is False

        # L1: phone_look_screen returns status="failed" when capture_vision_frame returns None
        class _NullVisBridge(PhoneBridge):
            def capture_vision_frame_sync(self, **kw: Any) -> dict[str, Any] | None:
                return None

        null_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=_NullVisBridge(controller=ctrl, fastpath=_NoopFastPath()))
        r_look, _ = await null_orch._dispatch_single_tool(ToolCallItem(call_id="l1", name="phone_look_screen", args={}))
        assert r_look["ok"] is False and r_look["status"] == "failed"

        # L2: WorkingMemory defensively redacts password element even if has_password flag omitted
        mem_l2 = SessionWorkingMemory()
        mem_l2.update_screen_from_raw({"package": "com.x", "elements": (_El(ref=1, text="secret99", password=True),)})
        assert mem_l2.current_screen.privacy_redacted is True and mem_l2.current_screen.top_texts == ()

        # L4: phone_scroll honors user_recently_requested_slow_brain() even when `intent` arg is omitted!
        orch.working_memory.record_turn("user", "让慢脑帮我往下滑")
        sb_c0 = len(sb.calls)
        await orch._dispatch_single_tool(ToolCallItem(call_id="l4", name="phone_scroll", args={"direction": "down"}))
        assert len(sb.calls) == sb_c0 + 1

        # R2-1: Preempting an in-flight specialist thread MUST wait for thread unwind (ZERO overlap!)
        # AND deliver a SILENT toolResponse for the preempted call_id (never dropped!).
        import threading

        overlap_flag = False
        active_workers = 0
        worker_lock = threading.Lock()
        scroll_entered = threading.Event()

        class _OverlapCheckCtrl(_FakeCtrl):
            def swipe(self, **kw: Any) -> dict[str, Any]:
                nonlocal active_workers, overlap_flag
                tok_c = kw.get("cancel_token")
                with worker_lock:
                    active_workers += 1
                    if active_workers > 1:
                        overlap_flag = True
                scroll_entered.set()
                try:
                    # Wait until cancel_token signals cancellation, then unwind cleanly
                    for _ in range(40):
                        if tok_c is not None and bool(getattr(tok_c, "is_cancelled", False)):
                            break
                        time.sleep(0.01)
                    time.sleep(0.03)  # simulate short ADB cleanup before returning
                    if tok_c is not None and hasattr(tok_c, "check"):
                        tok_c.check()
                    return {"ok": True}
                finally:
                    with worker_lock:
                        active_workers -= 1

        class _OverlapSlowBrain(_RecordingSlowBrain):
            def run_task_sync(self, goal: str, **kw: Any) -> SlowBrainResult:
                nonlocal active_workers, overlap_flag
                with worker_lock:
                    active_workers += 1
                    if active_workers > 1:
                        overlap_flag = True
                try:
                    return super().run_task_sync(goal, **kw)
                finally:
                    with worker_lock:
                        active_workers -= 1

        class _RespCaptureTr:
            is_connected = True
            non_blocking_supported = True

            def __init__(self) -> None:
                self.responses: list[dict[str, Any]] = []
                self.texts: list[str] = []

            async def send_tool_responses(self, resps: Any) -> None:
                self.responses.extend(resps)

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.texts.append(text)

        ov_ctrl = _OverlapCheckCtrl()
        ov_ctrl.cur_elements = (_El(ref=1, text="项目1", bounds=(100, 300, 800, 420)),)
        ov_bridge = PhoneBridge(controller=ov_ctrl, fastpath=_NoopFastPath())
        ov_sb = _OverlapSlowBrain(summary="接管完成。")
        ov_tr = _RespCaptureTr()
        ov_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=ov_bridge, slow_brain=ov_sb)  # type: ignore[arg-type]
        ov_orch._transport = ov_tr  # type: ignore[assignment]

        await ov_orch._handle_tool_calls(
            ov_tr,  # type: ignore[arg-type]
            (ToolCallItem(call_id="c_scroll", name="phone_scroll", args={"direction": "down"}),),
        )
        # Wait for specialist OS thread to enter ctrl.swipe()
        await asyncio.to_thread(scroll_entered.wait, 2.0)
        assert scroll_entered.is_set()
        await ov_orch._handle_tool_calls(
            ov_tr,  # type: ignore[arg-type]
            (ToolCallItem(call_id="c_task", name="phone_execute_task", args={"goal": "接管复杂任务"}),),
        )
        if ov_orch._direct_tool_tasks:
            await asyncio.gather(*list(ov_orch._direct_tool_tasks), return_exceptions=True)
        if ov_orch._slow_bg_task is not None:
            await ov_orch._slow_bg_task
        assert overlap_flag is False
        resp_by_id = {r["id"]: r for r in ov_tr.responses}
        assert "c_scroll" in resp_by_id and "c_task" in resp_by_id
        assert resp_by_id["c_scroll"]["response"]["status"] == "cancelled"
        assert resp_by_id["c_scroll"]["scheduling"] == "SILENT"

        # R2-2: Read-only search submission ("帮我搜一下泰山派") MUST NOT be falsely blocked by outbound guard!
        search_ctrl = _FakeCtrl()
        search_ctrl.cur_state = _FakeState(ime_visible=True)
        search_ctrl.cur_elements = (
            _El(ref=10, text="", res_id="com.app:id/search_src_text", cls="android.widget.EditText", editable=True, focused=True),
        )

        def _on_search_submit(txt: str, kw: dict[str, Any]) -> dict[str, Any]:
            search_ctrl.cur_state = _FakeState(ime_visible=False)
            search_ctrl.cur_elements = (_El(ref=11, text="泰山派搜索结果", bounds=(100, 300, 900, 420)),)
            search_ctrl.cur_epoch += 1
            search_ctrl.cur_hash = "search_done"
            return {"ok": True, "action": "input_text", "text": txt}

        search_ctrl.on_input = _on_search_submit
        search_orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=search_ctrl, fastpath=_NoopFastPath()),
            slow_brain=sb,  # type: ignore[arg-type]
        )
        search_orch._transport = tr  # type: ignore[assignment]
        await search_orch.send_text("帮我搜一下泰山派")
        r_srch, _ = await search_orch._dispatch_single_tool(
            ToolCallItem(
                call_id="r2_2",
                name="phone_interact",
                args={"action": "type_and_send", "intent": "在搜索框输入并搜索泰山派", "text": "泰山派", "submit": True},
            )
        )
        assert r_srch["ok"] is True and r_srch["status"] == "completed"
        assert len(search_ctrl.input_calls) == 1

        # R3-1: Unfocused top-bar "搜索" icon MUST NOT bypass outbound-submit guard for a comment input box!
        r3_ctrl = _FakeCtrl()
        r3_ctrl.cur_state = _FakeState(ime_visible=True)
        r3_ctrl.cur_elements = (
            _El(ref=1, text="", desc="搜索", res_id="com.app:id/search_btn", cls="android.widget.ImageView", editable=False, focused=False),
            _El(ref=2, text="", desc="评论框", res_id="com.app:id/comment_et", cls="android.widget.EditText", editable=True, focused=True),
        )
        r3_bridge = PhoneBridge(controller=r3_ctrl, fastpath=_NoopFastPath())
        r3_bridge.execute_phone_tool_sync("phone_observe", {"include_screenshot": False})
        cb_r3, _ = TapAgent(r3_bridge, SessionWorkingMemory(), slow_brain=sb).interact_sync(
            "type_and_send", "在输入框输入太好了", text="太好了", submit=True, allow_outbound_submit=False
        )
        assert cb_r3.status == "need_user_input"
        assert len(r3_ctrl.input_calls) == 0

        # R3-2: Caller cancellation MUST propagate out of `_preempt_slow_brain_for_single_lane` (not swallowed)!
        async def _never_finishes() -> None:
            await asyncio.sleep(10.0)

        bg_hung = asyncio.create_task(_never_finishes())
        orch._slow_bg_task = bg_hung
        preempt_caller = asyncio.create_task(orch._preempt_slow_brain_for_single_lane("test_cancel", timeout_sec=5.0))
        await asyncio.sleep(0.02)
        preempt_caller.cancel()
        got_cancelled = False
        try:
            await preempt_caller
        except asyncio.CancelledError:
            got_cancelled = True
        finally:
            bg_hung.cancel()
            await asyncio.gather(bg_hung, return_exceptions=True)
            orch._slow_bg_task = None
        assert got_cancelled is True

    asyncio.run(_run())


def test_pr7_stage2_regressions_h1_to_h4_m1_to_m4_l1_to_l3() -> None:
    """Comprehensive regressions for all 11 Stage-2 Reviewer 2 findings (H1-H4, M1-M4, L1-L3)."""
    import threading

    async def _run() -> None:
        cfg = AppConfig(
            live=LiveConfig(token="fake"),
            slow_brain=SlowBrainConfig(api_key="fake"),
            audio=AudioConfig(backend="null"),
            vision=VisionConfig(enabled=False, post_action_delay_sec=0.0, post_swipe_delay_sec=0.0),
            ui_bus=UIBusConfig(enabled=False),
        )

        class _Tr:
            is_connected = True
            non_blocking_supported = True

            def __init__(self) -> None:
                self.responses: list[dict[str, Any]] = []
                self.texts: list[str] = []

            async def send_tool_responses(self, resps: Any) -> None:
                self.responses.extend(resps)

            async def send_text_turn(self, text: str, *, role: str = "user", end_of_turn: bool = True) -> None:
                self.texts.append(text)

        # H1: Slow-brain completion MUST exit EXECUTING_PHONE -> LISTENING immediately (not stuck!)
        h1_ctrl = _FakeCtrl()
        h1_bridge = PhoneBridge(controller=h1_ctrl, fastpath=_NoopFastPath())
        h1_sb = _RecordingSlowBrain(summary="蓝牙已找到。")
        h1_sb.delay_sec = 0.01
        h1_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=h1_bridge, slow_brain=h1_sb)  # type: ignore[arg-type]
        h1_tr = _Tr()
        h1_orch._transport = h1_tr  # type: ignore[assignment]
        await h1_orch._set_state(AssistantState.LISTENING, reason="init")
        await h1_orch._dispatch_single_tool(ToolCallItem(call_id="h1", name="phone_execute_task", args={"goal": "查蓝牙"}))
        assert h1_orch.state == AssistantState.EXECUTING_PHONE
        assert h1_orch._slow_bg_task is not None
        await h1_orch._slow_bg_task
        assert h1_orch.state == AssistantState.LISTENING

        # H2a: Queued direct batch behind active specialist MUST be skipped by preemption epoch & send SILENT response,
        #      AND `_handle_tool_calls(phone_execute_task)` MUST NOT stall `_recv_loop`!
        sw_entered = threading.Event()
        q2_tapped = False

        class _QueueCtrl(_FakeCtrl):
            def swipe(self, **kw: Any) -> dict[str, Any]:
                tok = kw.get("cancel_token")
                sw_entered.set()
                for _ in range(40):
                    if tok is not None and bool(getattr(tok, "is_cancelled", False)):
                        break
                    time.sleep(0.01)
                if tok is not None and hasattr(tok, "check"):
                    tok.check()
                return {"ok": True}

            def tap(self, **kw: Any) -> dict[str, Any]:
                nonlocal q2_tapped
                q2_tapped = True
                return super().tap(**kw)

        q_ctrl = _QueueCtrl()
        q_ctrl.cur_elements = (_El(ref=1, text="点赞", bounds=(100, 300, 400, 420)),)
        q_bridge = PhoneBridge(controller=q_ctrl, fastpath=_NoopFastPath())
        q_sb = _RecordingSlowBrain(summary="完成。")
        q_tr = _Tr()
        q_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=q_bridge, slow_brain=q_sb)  # type: ignore[arg-type]
        q_orch._transport = q_tr  # type: ignore[assignment]

        await q_orch._handle_tool_calls(q_tr, (ToolCallItem(call_id="q1_scroll", name="phone_scroll", args={"direction": "down"}),))  # type: ignore[arg-type]
        await asyncio.to_thread(sw_entered.wait, 2.0)
        assert sw_entered.is_set()
        # Queue a second direct batch while q1 holds `_direct_tool_lock`
        await q_orch._handle_tool_calls(q_tr, (ToolCallItem(call_id="q2_tap", name="phone_quick_tap", args={"target": "点赞"}),))  # type: ignore[arg-type]
        # Incoming phone_execute_task must return off _recv_loop fast (<0.1s) AND preempt BOTH q1 and queued q2!
        t_recv = time.perf_counter()
        await q_orch._handle_tool_calls(q_tr, (ToolCallItem(call_id="q3_task", name="phone_execute_task", args={"goal": "接管"}),))  # type: ignore[arg-type]
        assert (time.perf_counter() - t_recv) < 0.2
        if q_orch._direct_tool_tasks:
            await asyncio.gather(*list(q_orch._direct_tool_tasks), return_exceptions=True)
        if q_orch._slow_bg_task is not None:
            await q_orch._slow_bg_task
        assert q2_tapped is False
        by_id = {r["id"]: r for r in q_tr.responses}
        assert by_id["q1_scroll"]["scheduling"] == "SILENT"
        assert by_id["q2_tap"]["scheduling"] == "SILENT" and by_id["q2_tap"]["response"]["status"] == "cancelled"
        assert "q3_task" in by_id

        # H2b: Confirm replay (`source="slow_brain"`) under `_direct_tool_lock` with a queued batch MUST NOT self-deadlock 2.0s!
        dl_ctrl = _FakeCtrl()
        dl_bridge = PhoneBridge(controller=dl_ctrl, fastpath=_NoopFastPath())

        class _GConfirm(Exception):
            code = "confirmation_required"
            confirmation = {
                "confirm_token": "tok_dl_1",
                "action_summary": "tap pay",
                "reasons": ["payment"],
                "risk_level": "high",
                "screen_context": {},
                "expires_in_sec": 30.0,
            }

        dl_bridge.register_guard_block(_GConfirm("pay"), source="slow_brain", replay_kind="phone_tap", replay_args={}, task_id="t1", goal="pay")

        class _ResumeSB(_RecordingSlowBrain):
            async def resume_after_confirmation(self, confirm_token: str, *, cancel_token: Any = None) -> SlowBrainResult:
                return SlowBrainResult(status="completed", task_id="t1", goal="pay", model="gemini-helium-low", summary="ok", steps=1, elapsed_ms=10.0)

        dl_tr = _Tr()
        dl_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=dl_bridge, slow_brain=_ResumeSB())  # type: ignore[arg-type]
        dl_orch._transport = dl_tr  # type: ignore[assignment]
        t_dl = time.perf_counter()
        await dl_orch._handle_tool_calls(
            dl_tr,  # type: ignore[arg-type]
            (ToolCallItem(call_id="dl_conf", name="phone_confirm_action", args={"decision": "approve", "confirm_token": "tok_dl_1"}),),
        )
        await dl_orch._handle_tool_calls(
            dl_tr,  # type: ignore[arg-type]
            (ToolCallItem(call_id="dl_scroll", name="phone_scroll", args={"direction": "down"}),),
        )
        if dl_orch._direct_tool_tasks:
            await asyncio.gather(*list(dl_orch._direct_tool_tasks), return_exceptions=True)
        if dl_orch._slow_bg_task is not None:
            await dl_orch._slow_bg_task
        assert (time.perf_counter() - t_dl) < 0.8  # NO 2.0s self-deadlock!
        dl_ids = {r["id"]: r for r in dl_tr.responses}
        assert "dl_conf" in dl_ids and "dl_scroll" in dl_ids

        # H3: Read-only & negated comment utterances MUST NOT disarm outbound guard; natural "是的" unlocks pending prompt!
        mem_h3 = SessionWorkingMemory()
        for phrase in ("打开评论区", "往下看评论", "退出评论区", "把刚才那条评论删掉", "不要发送", "别发布"):
            sig = mem_h3.record_turn("user", phrase)
            assert sig["outbound_send_intent"] is False, f"unexpected outbound_send_intent on {phrase!r}"
            assert mem_h3.user_recently_requested_outbound_send() is False
        # Negation clears a previous explicit send intent
        mem_h3.record_turn("user", "帮我发送这条评论")
        assert mem_h3.user_recently_requested_outbound_send() is True
        mem_h3.record_turn("user", "算了不要发送了")
        assert mem_h3.user_recently_requested_outbound_send() is False

        # Natural confirmation unlocks pending outbound pause once
        h3_ctrl = _FakeCtrl()
        h3_ctrl.cur_elements = (_El(ref=3, text="发布", bounds=(1000, 2400, 1200, 2540)),)
        h3_bridge = PhoneBridge(controller=h3_ctrl, fastpath=_NoopFastPath())
        h3_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=h3_bridge, slow_brain=h1_sb)  # type: ignore[arg-type]
        h3_orch._transport = h1_tr  # type: ignore[assignment]
        await h3_orch.send_text("打开评论区看看")
        r_blk, _ = await h3_orch._dispatch_single_tool(ToolCallItem(call_id="p1", name="phone_quick_tap", args={"target": "发布"}))
        assert r_blk["status"] == "need_user_input"
        await h3_orch.send_text("好的，发吧")
        r_unblk, _ = await h3_orch._dispatch_single_tool(ToolCallItem(call_id="p2", name="phone_quick_tap", args={"target": "发布"}))
        assert r_unblk["ok"] is True and len(h3_ctrl.tap_calls) == 1
        # type_and_send with omitted `submit` defaults submit=True and STILL enforces outbound guard!
        h3_orch.working_memory.clear()
        await h3_orch.send_text("打开评论区")
        r_ts_blk, _ = await h3_orch._dispatch_single_tool(
            ToolCallItem(call_id="p3", name="phone_interact", args={"action": "type_and_send", "intent": "发一条评论", "text": "赞"})
        )
        assert r_ts_blk["status"] == "need_user_input"

        # H4: All 4 axes match tspi_phone content-direction convention (down: y1>y2, up: y1<y2, right: x1>x2, left: x1<x2)
        cor_full = detect_scroll_corridor((), 1264, 2780, direction="down")
        p_down = plan_calibrated_swipe(cor_full, direction="down")
        p_up = plan_calibrated_swipe(cor_full, direction="up")
        p_right = plan_calibrated_swipe(cor_full, direction="right")
        p_left = plan_calibrated_swipe(cor_full, direction="left")
        assert p_down.y1 > p_down.y2
        assert p_up.y1 < p_up.y2
        assert p_right.x1 > p_right.x2
        assert p_left.x1 < p_left.x2

        # M1: TaskCancelledError during capture_vision_frame_sync returns SILENT cancelled (never WHEN_IDLE)
        class _CancelVisBridge(PhoneBridge):
            def capture_vision_frame_sync(self, **kw: Any) -> dict[str, Any] | None:
                class _TC(Exception):
                    code = "task_cancelled"

                raise _TC("cancelled")

        m1_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=_CancelVisBridge(controller=h1_ctrl, fastpath=_NoopFastPath()))
        r_m1, sched_m1 = await m1_orch._dispatch_single_tool(ToolCallItem(call_id="m1", name="phone_scroll", args={"direction": "down"}))
        assert r_m1["status"] == "cancelled" and sched_m1 == "SILENT"

        # M2: Common Chinese confirmations/continuations at 2.2s delay MUST NOT false-flag as echo!
        m2_cases = [
            ("请问您确认发布这条评论吗？", "好，确认发布这条评论"),
            ("请问您确认发布这条评论吗？", "嗯，确认发布这条评论"),
            ("您要继续往下滑看评论，还是发一条评论呢？", "继续往下滑看评论"),
            ("要继续往上滑看前面的评论吗？", "行，继续往上滑看前面的评论"),
        ]
        for a_txt, u_txt in m2_cases:
            m2_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=h1_bridge)
            m2_orch._transport = h1_tr  # type: ignore[assignment]
            now_m2 = time.monotonic()
            await m2_orch._handle_voice_event(h1_tr, VoiceEvent(kind="output_transcript", text=a_txt, detail={"finished": True}))  # type: ignore[arg-type]
            m2_orch._model_speaking = False
            m2_orch._last_assistant_speech_mono = now_m2 - 2.2
            m2_orch._recent_assistant_utterances[-1] = (now_m2 - 2.2, m2_orch._recent_assistant_utterances[-1][1])
            assert m2_orch._is_likely_self_echo(u_txt, now_m2, finished=True) is False, f"false echo: {u_txt!r}"

        # M3: Abandoning NEED_CONFIRM with a new specialist action clears confirmation & resumes Live Vision!
        m3_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()))
        m3_orch.phone.register_guard_block(_GConfirm("pay"), source="direct", replay_kind="phone_tap", replay_args={})
        m3_orch.vision.pause()
        await m3_orch._set_state(AssistantState.NEED_CONFIRM, reason="guard")
        assert m3_orch.vision.is_paused is True and m3_orch.phone.pending_confirmation is not None
        await m3_orch._dispatch_single_tool(ToolCallItem(call_id="m3", name="phone_scroll", args={"direction": "down"}))
        assert m3_orch.phone.pending_confirmation is None
        assert m3_orch.vision.is_paused is False

        # M4: Verified ScrollAgent completion resets user_correction_streak back to 0!
        m4_mem = SessionWorkingMemory()
        t_m4 = time.monotonic()
        m4_mem.record_turn("user", "滑过头了", now_mono=t_m4)
        m4_mem.record_turn("user", "还是不对", now_mono=t_m4 + 3.0)
        assert m4_mem.user_correction_streak == 2
        m4_sb = _RecordingSlowBrain(summary="已精确滑到目标。")
        ScrollAgent(PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()), m4_mem, slow_brain=m4_sb).execute_sync(
            "down", target_description="找到目标"
        )
        assert m4_mem.user_correction_streak == 0

        # L1: vision_suppressed updates working_memory to privacy_redacted=True
        l1_ctrl = _FakeCtrl()
        l1_ctrl.cur_state = _FakeState(flag_secure=True)
        l1_bridge = PhoneBridge(controller=l1_ctrl, fastpath=_NoopFastPath())
        l1_orch = DualBrainOrchestrator(cfg, audio_io=NullAudioIO(), phone_bridge=l1_bridge)
        l1_orch.working_memory.update_screen_from_raw({"package": "com.normal", "elements": (_El(ref=1, text="公开内容"),)})
        l1_bridge.capture_vision_frame_sync()
        await l1_orch._emit_ui("vision_suppressed", {"reason": "flag_secure"})
        assert l1_orch.working_memory.current_screen.privacy_redacted is True
        assert l1_orch.working_memory.current_screen.top_texts == ()

        # L2: phone_smart_scroll pins exact swipe kwargs on GuardBlockedError and replays them on confirm resume!
        class _GuardSwipeOnceCtrl(_FakeCtrl):
            def __init__(self) -> None:
                super().__init__()
                self.blocked = False

            def swipe(self, **kw: Any) -> dict[str, Any]:
                if not kw.get("confirm_token") and not self.blocked:
                    self.blocked = True
                    raise _GConfirm("swipe sensitive")
                return super().swipe(**kw)

        class _StubSwipeHttp:
            def __init__(self) -> None:
                self.n = 0

            def post_generate_content(self, model: str, payload: dict[str, Any], *, cancel_token: Any = None) -> dict[str, Any]:
                self.n += 1
                if self.n == 1:
                    return {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"functionCall": {"id": "s1", "name": "phone_smart_scroll", "args": {"direction": "down", "amount": "tiny"}}}],
                                }
                            }
                        ]
                    }
                return {"candidates": [{"content": {"role": "model", "parts": [{"text": "已滑动。"}]}}]}

            def close(self) -> None:
                pass

        l2_ctrl = _GuardSwipeOnceCtrl()
        l2_bridge = PhoneBridge(controller=l2_ctrl, fastpath=_NoopFastPath())
        l2_sb = HeliumSlowBrain(SlowBrainConfig(api_key="fake"), l2_bridge, http_client=_StubSwipeHttp())  # type: ignore[arg-type]
        res_p = l2_sb.run_task_sync("微滑一下")
        assert res_p.status == "need_confirm" and res_p.confirmation is not None
        assert "_resume_swipe_kwargs" in res_p.confirmation.replay_args
        pinned_y1 = res_p.confirmation.replay_args["_resume_swipe_kwargs"]["y1"]
        l2_bridge.consume_confirmation(res_p.confirmation.confirm_token)
        res_r = l2_sb.resume_after_confirmation_sync(res_p.confirmation.confirm_token)
        assert res_r.status == "completed"
        assert len(l2_ctrl.swipe_calls) == 1 and l2_ctrl.swipe_calls[0]["y1"] == pinned_y1

        # R2-H1 (all 3 serialization races) + R2-M1 (polite clause-prefixed denials)
        # Race 1: Back-to-back phone_execute_task launches while a0 runs MUST NEVER overlap!
        r2_lock = threading.Lock()
        r2_active = 0
        r2_overlap = False
        a0_started = threading.Event()

        class _SerialSlowBrain(_RecordingSlowBrain):
            def run_task_sync(self, goal: str, *, cancel_token: Any = None, **kw: Any) -> SlowBrainResult:
                nonlocal r2_active, r2_overlap
                with r2_lock:
                    r2_active += 1
                    if r2_active > 1:
                        r2_overlap = True
                if goal == "a0":
                    a0_started.set()
                try:
                    for _ in range(30):
                        if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
                            break
                        time.sleep(0.01)
                    if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
                        return SlowBrainResult(
                            status="cancelled",
                            task_id="c",
                            goal=goal,
                            model="gemini-helium-low",
                            summary="cancelled",
                            steps=0,
                            elapsed_ms=10.0,
                        )
                    return super().run_task_sync(goal, cancel_token=cancel_token, **kw)
                finally:
                    with r2_lock:
                        r2_active -= 1

            async def run_task(self, goal: str, *, cancel_token: Any = None, **kw: Any) -> SlowBrainResult:
                return await asyncio.to_thread(self.run_task_sync, goal, cancel_token=cancel_token, **kw)

        s_tr = _Tr()
        s_orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_FakeCtrl(), fastpath=_NoopFastPath()),
            slow_brain=_SerialSlowBrain(),  # type: ignore[arg-type]
        )
        s_orch._transport = s_tr  # type: ignore[assignment]
        await s_orch._handle_tool_calls(s_tr, (ToolCallItem(call_id="a0", name="phone_execute_task", args={"goal": "a0"}),))  # type: ignore[arg-type]
        await asyncio.to_thread(a0_started.wait, 2.0)
        assert a0_started.is_set()
        await s_orch._handle_tool_calls(s_tr, (ToolCallItem(call_id="a1", name="phone_execute_task", args={"goal": "a1"}),))  # type: ignore[arg-type]
        await s_orch._handle_tool_calls(s_tr, (ToolCallItem(call_id="a2", name="phone_execute_task", args={"goal": "a2"}),))  # type: ignore[arg-type]
        if s_orch._direct_tool_tasks:
            await asyncio.gather(*list(s_orch._direct_tool_tasks), return_exceptions=True)
        if s_orch._slow_bg_task is not None:
            await s_orch._slow_bg_task
        assert r2_overlap is False
        s_ids = {r["id"]: r for r in s_tr.responses}
        assert {"a0", "a1", "a2"}.issubset(s_ids.keys())

        # Race 2: b1_scroll -> b2_slow -> b3_scroll MUST NEVER overlap on PhoneController!
        b_lock = threading.Lock()
        b_active = 0
        b_overlap = False
        b1_entered = threading.Event()

        class _BCheckCtrl(_FakeCtrl):
            def swipe(self, **kw: Any) -> dict[str, Any]:
                nonlocal b_active, b_overlap
                tok = kw.get("cancel_token")
                with b_lock:
                    b_active += 1
                    if b_active > 1:
                        b_overlap = True
                if not b1_entered.is_set():
                    b1_entered.set()
                    for _ in range(30):
                        if tok is not None and bool(getattr(tok, "is_cancelled", False)):
                            break
                        time.sleep(0.01)
                    time.sleep(0.02)
                try:
                    if tok is not None and hasattr(tok, "check"):
                        tok.check()
                    return {"ok": True}
                finally:
                    with b_lock:
                        b_active -= 1

        class _BCheckSB(_RecordingSlowBrain):
            def run_task_sync(self, goal: str, *, cancel_token: Any = None, **kw: Any) -> SlowBrainResult:
                nonlocal b_active, b_overlap
                with b_lock:
                    b_active += 1
                    if b_active > 1:
                        b_overlap = True
                try:
                    for _ in range(20):
                        if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
                            break
                        time.sleep(0.01)
                    return super().run_task_sync(goal, cancel_token=cancel_token, **kw)
                finally:
                    with b_lock:
                        b_active -= 1

            async def run_task(self, goal: str, *, cancel_token: Any = None, **kw: Any) -> SlowBrainResult:
                return await asyncio.to_thread(self.run_task_sync, goal, cancel_token=cancel_token, **kw)

        b_tr = _Tr()
        b_orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_BCheckCtrl(), fastpath=_NoopFastPath()),
            slow_brain=_BCheckSB(),  # type: ignore[arg-type]
        )
        b_orch._transport = b_tr  # type: ignore[assignment]
        await b_orch._handle_tool_calls(b_tr, (ToolCallItem(call_id="b1", name="phone_scroll", args={"direction": "down"}),))  # type: ignore[arg-type]
        await asyncio.to_thread(b1_entered.wait, 2.0)
        await b_orch._handle_tool_calls(b_tr, (ToolCallItem(call_id="b2", name="phone_execute_task", args={"goal": "b2"}),))  # type: ignore[arg-type]
        await b_orch._handle_tool_calls(b_tr, (ToolCallItem(call_id="b3", name="phone_scroll", args={"direction": "up"}),))  # type: ignore[arg-type]
        if b_orch._direct_tool_tasks:
            await asyncio.gather(*list(b_orch._direct_tool_tasks), return_exceptions=True)
        if b_orch._slow_bg_task is not None:
            await b_orch._slow_bg_task
        assert b_overlap is False
        b_ids = {r["id"]: r for r in b_tr.responses}
        assert {"b1", "b2", "b3"}.issubset(b_ids.keys())

        # Race 3: interrupt_all while c2_slow is queued behind c1_scroll MUST NOT drop c2_slow's toolResponse!
        c1_entered = threading.Event()

        class _C1Ctrl(_FakeCtrl):
            def swipe(self, **kw: Any) -> dict[str, Any]:
                tok = kw.get("cancel_token")
                c1_entered.set()
                for _ in range(30):
                    if tok is not None and bool(getattr(tok, "is_cancelled", False)):
                        break
                    time.sleep(0.01)
                if tok is not None and hasattr(tok, "check"):
                    tok.check()
                return {"ok": True}

        c_tr = _Tr()
        c_orch = DualBrainOrchestrator(
            cfg,
            audio_io=NullAudioIO(),
            phone_bridge=PhoneBridge(controller=_C1Ctrl(), fastpath=_NoopFastPath()),
            slow_brain=h1_sb,  # type: ignore[arg-type]
        )
        c_orch._transport = c_tr  # type: ignore[assignment]
        await c_orch._handle_tool_calls(c_tr, (ToolCallItem(call_id="c1", name="phone_scroll", args={"direction": "down"}),))  # type: ignore[arg-type]
        await asyncio.to_thread(c1_entered.wait, 2.0)
        await c_orch._handle_tool_calls(c_tr, (ToolCallItem(call_id="c2", name="phone_execute_task", args={"goal": "c2"}),))  # type: ignore[arg-type]
        await c_orch.interrupt_all(reason="user_stop")
        if c_orch._direct_tool_tasks:
            await asyncio.gather(*list(c_orch._direct_tool_tasks), return_exceptions=True)
        c_ids = {r["id"]: r for r in c_tr.responses}
        assert "c1" in c_ids and "c2" in c_ids
        assert c_ids["c2"]["scheduling"] == "SILENT" and c_ids["c2"]["response"]["status"] == "cancelled"

        # R2-M1: Polite clause-prefixed denials MUST clear pending outbound confirmation (NEVER unlock send!)
        for deny_phrase in ("嗯，算了", "好的，不用了", "行，取消吧", "对，不要"):
            m_deny = SessionWorkingMemory()
            m_deny.mark_outbound_confirmation_pending()
            sig_d = m_deny.record_turn("user", deny_phrase)
            assert sig_d["outbound_send_intent"] is False, f"polite denial unlocked send: {deny_phrase!r}"
            assert m_deny.user_recently_requested_outbound_send() is False, f"still unlocked after {deny_phrase!r}"

    asyncio.run(_run())
