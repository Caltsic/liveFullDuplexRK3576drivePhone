"""Dual-Brain Orchestrator: Skydive-style Live Vision + Direct Hand-Eye Pilot + Helium Deep Specialist.

Connects:
- `VoiceTransport` (`GeminiLiveClient`: 16kHz audio in / 24kHz audio out / `realtimeInput.video` /
  `NON_BLOCKING` tools with `scheduling` / `sessionResumption` + `goAway` reconnect)
- `PhoneScreenStreamer` + `VideoSourceMux` (event-driven `0 FPS` idle -> `1-2 FPS` active ->
  `+120 ms`/`+420 ms` async Push-on-Change SoM + click-echo stream with `FLAG_SECURE` privacy gate)
- `AudioIO` (PipeWire BT HFP / ALSA / WAV / Null)
- `WakeWordDetector` (Manual / EnergyVAD / RKNN seam)
- `PhoneBridge` (in-process Stage-1 `tspi_phone` v0.3.0 SDK, `< 2 ms` barge-in preemption, `ActionGuard`)
- `HeliumSlowBrain` (unattended deep batch specialist over HTTP/1.1 Keep-Alive)
- `LocalUIEventBus` (Unix socket / WS JSON state & control bus for 3.1-inch MIPI display)
"""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from difflib import SequenceMatcher
import re
import time
from typing import Any, Callable

from .audio_io import AudioIO, PipeWireAudioIO, create_audio_io, pcm16_peak_and_clips, pcm16_rms
from .bluetooth_audio import BluetoothAudioDevice, BluetoothAudioManager, discover_pipewire_aec_nodes
from .config import AppConfig
from .events import AssistantState, PendingConfirmation, ToolCallItem, UIEvent, VoiceEvent
from .exceptions import ConfirmationError
from .execution_agents import ScrollAgent, TapAgent
from .phone_bridge import PhoneBridge, is_task_cancelled_exception
from .slow_brain import HeliumSlowBrain, SlowBrainResult
from .ui_bus import LocalUIEventBus
from .vision_stream import PhoneScreenSource, PhoneScreenStreamer, VideoSourceMux
from .voice_transport import GeminiLiveClient, VoiceTransport
from .wakeword import ManualWakeWordDetector, WakeWordDetector
from .working_memory import ActionRecord, SessionWorkingMemory, StructuredCallback, detect_user_signals

DIRECT_HAND_EYE_TOOLS: frozenset[str] = frozenset(
    {
        "phone_tap",
        "phone_swipe",
        "phone_type_text",
        "phone_key",
        "phone_open_app",
        "phone_scroll_find",
        "phone_read_screen",
    }
)

SPECIALIST_INTENT_TOOLS: frozenset[str] = frozenset(
    {
        "phone_quick_tap",
        "phone_scroll",
        "phone_interact",
        "phone_look_screen",
    }
)

_MUTATING_ECHO_GUARD_TOOLS: frozenset[str] = frozenset(
    {
        "phone_quick_action",
        "phone_quick_tap",
        "phone_scroll",
        "phone_interact",
        "phone_execute_task",
        "delegate_deep_task",
        "phone_run_task",
        "phone_tap",
        "phone_swipe",
        "phone_type_text",
        "phone_key",
        "phone_open_app",
        "phone_scroll_find",
    }
)

_ECHO_NORM_RE = re.compile(r"[\s，。！？!?.,;；:、\"'“”‘’（）()\[\]【】\-—~`]+")
_DELAYED_ECHO_USER_REPLY_PREFIXES: tuple[str, ...] = (
    "好",
    "好的",
    "嗯",
    "行",
    "可以",
    "没问题",
    "继续",
    "是的",
    "对的",
    "帮我",
    "麻烦",
    "请帮",
    "我要",
    "我想",
    "我确认",
    "确认",
    "同意",
    "不要",
    "不用",
    "不是",
    "别",
    "那你",
    "那就",
    "那好",
    "算了",
)


def _normalize_transcript_for_echo(text: str) -> str:
    return _ECHO_NORM_RE.sub("", (text or "").strip().lower())

_CLAUSE_SPLIT_RE = re.compile(r"[，。！？!?.,;；:\n]+")
_SLOW_GOAL_CHANGE_RE = re.compile(
    r"(?:不是|不对|错了|查错了|听错了|我说的是|我要查|我要找|我要看|换成|改成|改查|改为|别查|不要查|重新查|换个)"
)
_NON_STOP_PREFIXES: tuple[str, ...] = (
    "不要",
    "别",
    "不能",
    "不用",
    "不必",
    "怎么",
    "如何",
    "为什么",
    "为啥",
    "能否",
    "可以",
    "帮我",
    "don't",
    "dont",
    "do not",
    "not",
    "never",
    "how to",
    "why",
)

LIVE_VOICE_SYSTEM_INSTRUCTION = (
    "你是运行在立创·泰山派 RK3576 上的全双工智能视觉语音助手，正在陪用户一起看并操控一部安卓手机。\n"
    "你的定位是**聪明、自然、有上下文记忆的语音副驾驶（对话与意图路由大脑）**，绝不是死板的机械命令执行器：\n"
    "- 像懂事的朋友一样用简洁自然的中文口语交流（1-2句话，绝不输出任何 Markdown 符号或英文内部思考过程）。\n"
    "- 牢记刚才聊过的内容和刚执行过的动作；遇到模糊需求时先简洁反问澄清；操作完成后结合回调结果（`summary`、`what_changed`、`suggestion`）自然反馈，必要时主动给一句贴心建议。\n"
    "- **只要用户要求操作手机，必须立刻调用对应的意图工具**，绝不可只口头说“好的正在处理”却不调用工具，也绝不可在未看到结构化回调前提前宣称“已发出去/已完成”。\n"
    "- **后台任务运行中收到用户纠正/改目标时**：如果用户说“不是XX，是YY”“改查ZZ”“我说的是…”，**严禁只嘴上答应“收到我这就重新查”而不调工具**！必须**立刻调用 `phone_execute_task(goal=<更新后的完整新目标>)`**（系统会自动急停旧任务并按新目标重启），否则后台仍会继续执行旧的错误目标！\n"
    "清晰分工与路由原则：\n"
    "1) **极速反射（`<1 s`）**：\n"
    "   - 快捷动作（返回/回桌面/亮屏/锁屏/调音量/下一个或上一个视频/双击点赞/下拉通知栏）→ `phone_quick_action`。\n"
    "   - 屏幕上肉眼清晰可见、无歧义的单个按钮或打开某应用/设置 → `phone_quick_tap`（仅用于当前屏明确可见元素或直接启动应用；若当前屏找不到会立刻快速失败并提示改派 `phone_execute_task`，切勿反复用 `phone_quick_tap` 盲点）。\n"
    "2) **滑动专家（`phone_scroll`）**：\n"
    "   - 所有上下/左右滑动、评论区翻页、微调回看，一律交给 `phone_scroll`（它会自动识别半屏评论区、收起遮挡键盘、阻尼防过冲）。\n"
    "   - 轻滑/回退传 `amount='tiny'|'small'`；正常看评论/列表传 `'half'`；刷短视频翻条传 `'fling'`；若要精准滑到某条特定内容，务必填 `target_description` 让滑动专家带复核停到位。\n"
    "3) **精准点击/长按/发评论专家（`phone_interact`）**：\n"
    "   - 密集列表里选某一条、无文字图标、长按评论弹出菜单、输入并发送评论/消息（`action='type_and_send'`）、或收起键盘（`action='dismiss_keyboard'`），直接交给 `phone_interact` 识屏精定位并核验结果。\n"
    "4) **慢脑规划与复杂多步专家（`phone_execute_task`）**：\n"
    "   - 任何 **2 步及以上组合任务**（如“收起键盘并退出评论区”“长按撤回刚才发错的评论”“搜商品按销量对比价格”）、弹窗纠偏、连续失败重试，或者用户直接提到“让慢脑来/后台专家处理”时，**立刻调用 `phone_execute_task`**！\n"
    "   - `phone_execute_task` 会在后台异步执行（此时你仍可随时和用户聊天或响应打断），收到 `[执行回调]` 后再向用户汇报最终结果。\n"
    "5) **按需看屏与查状态**：不确定画面或想查电量/网络/音量时调 `phone_look_screen`。\n"
    "6) **安全与急停底线**：\n"
    "   - 用户说「停下/别动/取消/不要操作了」时，立刻调 `phone_interrupt` 急停。\n"
    "   - 返回 `need_confirm=true` 和 `confirm_token` 时，必须先口头说明风险并征得明确同意，仅在同意后调 `phone_confirm_action(decision='approve', confirm_token=...)`，拒绝调 `'deny'`，绝不可擅自确认。\n"
    "   - 用户明确道别（如「拜拜/退下吧/结束了/再见/不用了」）时，调 `end_voice_session`，收到响应后说一句简短自然的道别语。"
)


def build_fast_brain_tool_declarations(
    *,
    include_camera: bool = False,
    non_blocking: bool = True,
) -> list[dict[str, Any]]:
    """Preloaded clean intent-level function declarations for the decoupled Voice Copilot."""

    def _nb(decl: dict[str, Any]) -> dict[str, Any]:
        if non_blocking:
            decl["behavior"] = "NON_BLOCKING"
        return decl

    decls: list[dict[str, Any]] = [
        _nb(
            {
                "name": "phone_quick_action",
                "description": (
                    "Execute an immediate L0 deterministic shortcut (<150ms): "
                    "返回/回桌面/亮屏/锁屏/大声点/小声点/静音/下一个视频/上一个视频/双击点赞/下拉通知栏。"
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "command": {"type": "STRING", "description": "Short Chinese or English L0 shortcut command."},
                    },
                    "required": ["command"],
                },
            }
        ),
        _nb(
            {
                "name": "phone_quick_tap",
                "description": (
                    "Ultra-fast (<1s) single-step tap on a clear visible button ON THE CURRENT SCREEN OR direct app/setting launch. "
                    "Fails fast (<0.5s) if the target is not currently on screen (use phone_execute_task for searching/navigation). "
                    "Do NOT use for long-press, hidden targets, or multi-step tasks. Guard-checked."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Clear visible button/label text on screen."},
                        "ref": {"type": "INTEGER", "description": "Optional visible #ref badge number."},
                        "app": {"type": "STRING", "description": "Optional app name to launch directly (e.g. '抖音', 'B站', '微信', '设置')."},
                        "setting": {"type": "STRING", "description": "Optional Android setting page (settings|wifi|bluetooth|display|sound|battery|apps). Use 'settings' for main Settings."},
                        "double_tap": {"type": "BOOLEAN", "description": "Double-tap (e.g. like video)."},
                        "silent": {"type": "BOOLEAN", "description": "Suppress follow-up speech for rapid single taps."},
                    },
                },
            }
        ),
        _nb(
            {
                "name": "phone_scroll",
                "description": (
                    "Delegate scrolling to the container-aware, physics-damped ScrollAgent. "
                    "Automatically detects half-screen comment drawers, dismisses blocking keyboards, prevents fling overshoot, "
                    "and returns quantitative scroll feedback. Provide `target_description` whenever scrolling to find or align "
                    "specific content so ScrollAgent verifies visually/structurally until on target. Guard-checked."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "direction": {
                            "type": "STRING",
                            "enum": ["down", "up", "left", "right"],
                            "description": "Content direction: 'down' reveals lower content; 'up' reveals upper content; 'right' moves to next page on the right; 'left' moves to previous page on the left.",
                        },
                        "amount": {
                            "type": "STRING",
                            "enum": ["tiny", "small", "half", "page", "fling"],
                            "description": "tiny/small = damped micro-scroll; half = normal list reading; page = full page; fling = short-video flip.",
                        },
                        "region": {
                            "type": "STRING",
                            "enum": ["auto", "lower", "comment_sheet", "upper", "full"],
                            "description": "Container hint (default 'auto' detects comment sheets and IME automatically).",
                        },
                        "target_description": {
                            "type": "STRING",
                            "description": "Optional specific item/comment/section to scroll to with Helium verification.",
                        },
                        "intent": {"type": "STRING", "description": "Brief human intent summary (e.g. '看下面几条评论')."},
                        "silent": {"type": "BOOLEAN", "description": "Suppress follow-up speech during continuous browsing."},
                    },
                    "required": ["direction"],
                },
            }
        ),
        _nb(
            {
                "name": "phone_interact",
                "description": (
                    "Delegate precision tap, long-press, verified comment/message typing & sending, or keyboard dismissal "
                    "to TapAgent (Helium vision/UI grounding + post-action verification). Use this for dense lists, "
                    "ambiguous icons, long-press menus, and typing/submitting comments. Guard-checked."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": ["tap", "double_tap", "long_press", "type_and_send", "dismiss_keyboard"],
                            "description": "Interaction kind.",
                        },
                        "intent": {"type": "STRING", "description": "Clear Chinese description of the exact target and goal."},
                        "text": {"type": "STRING", "description": "Text to type (for action='type_and_send')."},
                        "submit": {"type": "BOOLEAN", "description": "Submit/send after typing (verifies actual submission)."},
                        "clear_first": {"type": "BOOLEAN", "description": "Clear input field before typing."},
                        "verify": {"type": "BOOLEAN", "description": "Verify post-action UI diff (default true)."},
                    },
                    "required": ["action", "intent"],
                },
            }
        ),
        _nb(
            {
                "name": "phone_execute_task",
                "description": (
                    "Delegate ANY multi-step (>=2 steps), cross-app, search/query, popup/keyboard recovery, comment recall/delete, "
                    "list comparison, or user-requested slow-brain task (慢脑/后台专家) to the Helium Planner & Deep Specialist. "
                    "Calling this while an older background task is running immediately preempts and replaces the old task with the new goal. "
                    "Runs asynchronously in background while you keep chatting naturally and delivers a structured callback on completion."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "goal": {"type": "STRING", "description": "Complete natural-language task goal in Chinese."},
                        "complexity": {
                            "type": "STRING",
                            "enum": ["normal", "complex"],
                            "description": "Use 'normal' (gemini-helium-low) by default; 'complex' (gemini-helium-medium) for cross-app/deep tasks.",
                        },
                    },
                    "required": ["goal"],
                },
            }
        ),
        _nb(
            {
                "name": "phone_look_screen",
                "description": (
                    "Capture 1 crisp fresh frame of the current phone screen and return a concise structured overview "
                    "(app, overlay/keyboard state, visible highlights, and optional battery/Wi-Fi/Bluetooth/volume)."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "include_status": {"type": "BOOLEAN", "description": "Also include battery, Wi-Fi, Bluetooth, and volume."},
                    },
                },
            }
        ),
        _nb(
            {
                "name": "phone_interrupt",
                "description": "Emergency <2ms preemption of any running smartphone operation or background agent.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "reason": {"type": "STRING", "description": "Short interrupt reason."},
                    },
                },
            }
        ),
        _nb(
            {
                "name": "phone_confirm_action",
                "description": (
                    "Approve or deny a paused sensitive/payment smartphone action ONLY AFTER explicitly asking the user aloud. "
                    "Requires the exact single-use confirm_token from the confirmation notice."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "decision": {"type": "STRING", "enum": ["approve", "deny"]},
                        "confirm_token": {"type": "STRING", "description": "Exact single-use confirm_token."},
                    },
                    "required": ["decision"],
                },
            }
        ),
        # Keep `end_voice_session` blocking so farewell audio + turnComplete stay deterministic
        {
            "name": "end_voice_session",
            "description": "Gracefully end the voice session and return to standby after delivering a short spoken farewell.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "reason": {"type": "STRING", "description": "Short goodbye reason."},
                },
            },
        },
    ]
    if include_camera:
        decls.append(
            _nb(
                {
                    "name": "camera_status",
                    "description": "Check optional IMX415 camera module availability (does not power on camera).",
                    "parameters": {"type": "OBJECT", "properties": {}},
                }
            )
        )
    return decls


class DualBrainOrchestrator:
    """Persistent Stage-2 coordinator for Skydive-style Live Vision + Direct Hand-Eye + Helium Specialist."""

    def __init__(
        self,
        config: AppConfig,
        *,
        transport_factory: Callable[[], VoiceTransport] | None = None,
        audio_io: AudioIO | None = None,
        bt_audio: BluetoothAudioManager | None = None,
        wakeword: WakeWordDetector | None = None,
        phone_bridge: PhoneBridge | None = None,
        slow_brain: HeliumSlowBrain | None = None,
        ui_bus: LocalUIEventBus | None = None,
        video_mux: VideoSourceMux | None = None,
        vision_streamer: PhoneScreenStreamer | None = None,
        event_listener: Callable[[UIEvent], None] | None = None,
        speech_rms_threshold: float = 0.015,
    ) -> None:
        self.config = config
        self._transport_factory = transport_factory or (lambda: GeminiLiveClient(config.live))
        self.audio: AudioIO = audio_io if audio_io is not None else create_audio_io(config.audio)
        if bt_audio is not None:
            self.bt_audio: BluetoothAudioManager | None = bt_audio
        elif audio_io is None and config.audio.backend == "pipewire" and config.audio.bt_auto_hfp:
            self.bt_audio = BluetoothAudioManager(
                target_mac=config.audio.bt_device_mac,
                name_hint=config.audio.bt_name_hint,
                auto_reconnect=config.audio.bt_auto_reconnect,
                reconnect_interval_sec=config.audio.bt_reconnect_interval_sec,
                fallback_poll_interval_sec=config.audio.bt_fallback_poll_sec,
                mic_volume=config.audio.bt_mic_volume,
            )
        else:
            self.bt_audio = None
        self.wakeword: WakeWordDetector = wakeword if wakeword is not None else ManualWakeWordDetector()
        self.phone: PhoneBridge = phone_bridge if phone_bridge is not None else PhoneBridge(
            serial=config.phone_serial,
            enable_camera=config.enable_camera,
        )
        self.slow_brain: HeliumSlowBrain = slow_brain if slow_brain is not None else HeliumSlowBrain(
            config.slow_brain,
            self.phone,
            step_callback=self._on_slow_brain_step_sync,
        )
        self.working_memory: SessionWorkingMemory = SessionWorkingMemory()
        self.scroll_agent: ScrollAgent = ScrollAgent(
            self.phone,
            self.working_memory,
            slow_brain=self.slow_brain,
        )
        self.tap_agent: TapAgent = TapAgent(
            self.phone,
            self.working_memory,
            slow_brain=self.slow_brain,
        )
        self.ui_bus: LocalUIEventBus = ui_bus if ui_bus is not None else LocalUIEventBus(
            config.ui_bus,
            runtime_dir=config.runtime_dir,
        )
        self.ui_bus.set_command_handler(self.handle_ui_command)
        self.video_mux: VideoSourceMux = (
            video_mux
            if video_mux is not None
            else VideoSourceMux(PhoneScreenSource(self.phone, config.vision))
        )
        self.vision: PhoneScreenStreamer = (
            vision_streamer
            if vision_streamer is not None
            else PhoneScreenStreamer(
                self.video_mux,
                config.vision,
                on_event=self._emit_ui,
                cancel_token_factory=self.phone.create_cancel_token,
            )
        )
        self._event_listener = event_listener
        self._speech_rms_threshold = speech_rms_threshold

        self._loop: asyncio.AbstractEventLoop | None = None
        self._state: AssistantState = AssistantState.SLEEP_KWS
        self._transport: VoiceTransport | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._capture_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._farewell_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._bg_flush_task: asyncio.Task[None] | None = None
        self._slow_bg_task: asyncio.Task[None] | None = None
        self._slow_bg_call_id: str | None = None
        self._active_slow_goal: str = ""
        self._active_slow_task_id: str = ""
        self._pending_slow_correction_text: str = ""
        self._pending_slow_correction_action_seq: int = 0
        self._pending_slow_correction_wait_new_turn: bool = False
        self._saw_assistant_reply_after_correction: bool = False
        self._action_tool_call_seq: int = 0
        self._last_tool_call_mono: float = 0.0
        self._nudged_slow_correction_keys: set[tuple[str, str]] = set()
        self._last_audio_chunk_mono: float = 0.0
        self._model_turn_audio_start_mono: float = 0.0
        self._last_user_speech_mono: float = 0.0
        self._direct_tool_lock = asyncio.Lock()
        self._direct_tool_tasks: set[asyncio.Task[None]] = set()
        self._direct_preempt_before_seq: int = 0
        self._cancelled_call_ids: set[str] = set()
        self._active_direct_tokens: dict[str, Any] = {}

        self._session_lock = asyncio.Lock()
        self._open_lock = asyncio.Lock()
        self._session_epoch: int = 0
        self._session_closed_evt = asyncio.Event()
        self._session_closed_evt.set()
        self._farewell_turn_done = asyncio.Event()
        self._ending_session = False
        self._reconnecting = False
        self._awaiting_tool_followup = False
        self._saw_post_tool_content = False
        self._model_speaking = False
        self._tool_call_seq: int = 0
        self._subturn_pending_seq: int | None = None
        self._direct_actions_in_flight: int = 0
        self._tool_response_sent_mono: float = 0.0
        self._last_activity_mono = time.monotonic()
        self._turn_sent_mono: float | None = None
        self._turn_saw_audio = False
        self._stop_requested = False

        # Session metadata for `goAway` transparent reconnection via `sessionResumption`
        self._resumption_handle: str | None = None
        self._active_sys_prompt: str = ""
        self._active_tools: list[dict[str, Any]] = []
        self._session_start_capture: bool = False
        self._session_start_vision: bool = False

        # Baseline fix #3: rolling sliding window over streamed `input_transcript` fragments
        self._input_transcript_chunks: list[tuple[float, str]] = []
        self._input_transcript_window_sec: float = 2.5

        # Baseline fix #4: queued background notifications to avoid colliding with active turns
        self._pending_bg_notices: list[str] = []
        self._user_speaking_until: float = 0.0

        # Software self-echo defense-in-depth & consecutive direct hand-eye failure escalation
        self._recent_assistant_utterances: deque[tuple[float, str]] = deque(maxlen=64)
        self._echo_input_chunks: list[tuple[float, str]] = []
        self._pending_user_turn_frags: list[str] = []
        self._last_assistant_speech_mono: float = 0.0
        self._last_echo_mono: float = 0.0
        self._last_genuine_user_mono: float = 0.0
        self._last_direct_action_sig: tuple[float, str, str] | None = None
        self._consecutive_direct_failures: int = 0
        self._aec_active: bool = False
        self._bt_audio_connected: bool = bool(
            self.bt_audio is not None
            and self.bt_audio.last_device is not None
            and self.bt_audio.last_device.is_hfp_duplex_ready
        )
        self._bt_silent_reset_attempted: bool = False
        self._silent_mic_threshold_sec: float = 4.0

        # Observability counters (useful for diagnostics & automated verification)
        self.metrics: dict[str, Any] = {
            "sessions_started": 0,
            "resumptions_completed": 0,
            "first_audio_ms": None,
            "audio_bytes_received": 0,
            "audio_bytes_sent": 0,
            "tool_calls": 0,
            "direct_tool_calls": 0,
            "barge_in_count": 0,
            "bt_disconnects": 0,
            "bt_reconnects": 0,
            "bt_hfp_resets": 0,
            "silent_mic_alerts": 0,
            "mic_clipping_alerts": 0,
            "playback_wan_stalls": 0,
            "slow_correction_nudges": 0,
            "audio_capture_restarts": 0,
            "suspected_echo_count": 0,
            "echo_suppressed_actions": 0,
            "specialist_calls": 0,
            "sync_vision_pushes": 0,
            "aec_active": False,
            "farewell_completed": False,
            "last_close_reason": "",
            "input_transcripts": [],
            "output_transcripts": [],
            "text_outputs": [],
        }

    @property
    def _direct_action_in_flight(self) -> bool:
        return self._direct_actions_in_flight > 0

    @_direct_action_in_flight.setter
    def _direct_action_in_flight(self, value: bool) -> None:
        self._direct_actions_in_flight = max(1, self._direct_actions_in_flight) if value else 0

    @property
    def state(self) -> AssistantState:
        return self._state

    @property
    def is_session_active(self) -> bool:
        return self._transport is not None and self._transport.is_connected

    async def start(self) -> None:
        """Start local UI bus (standby `SLEEP_KWS` ready)."""
        self._loop = asyncio.get_running_loop()
        self._stop_requested = False
        await self.ui_bus.start()
        await self._set_state(AssistantState.SLEEP_KWS, reason="orchestrator_started")

    async def _emit_ui(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        if event_type in ("vision_frame", "vision_suppressed"):
            meta = self.phone.get_cached_screen_meta()
            if isinstance(meta, dict):
                self.working_memory.update_screen_from_raw(meta)
        ev = UIEvent(type=event_type, state=self._state.value, payload=dict(payload or {}))
        if self._event_listener is not None:
            try:
                self._event_listener(ev)
            except Exception:
                pass
        await self.ui_bus.publish(ev)

    async def _set_state(self, new_state: AssistantState, *, reason: str = "") -> None:
        prev = self._state
        self._state = new_state
        await self._emit_ui(
            "state_changed",
            {"prev_state": prev.value, "reason": reason},
        )

    def _touch_activity(self) -> None:
        self._last_activity_mono = time.monotonic()

    def _on_slow_brain_step_sync(self, step_info: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self._emit_ui("phone_task_step", step_info))
            )
        except RuntimeError:
            pass

    async def open_session(
        self,
        *,
        start_capture: bool = True,
        start_vision: bool | None = None,
        system_instruction: str | None = None,
    ) -> None:
        """Connect to the Live Voice frontend and enter full-duplex `LISTENING` state."""
        if self._stop_requested:
            return
        # Serialize concurrent `open_session()` callers via `_open_lock` (kept separate from
        # `_session_lock` so `close_session()` / `shutdown()` NEVER block on slow BT/WS Phase 1!).
        async with self._open_lock:
            if self._stop_requested:
                return
            async with self._session_lock:
                if self._transport is not None and self._transport.is_connected:
                    return
                open_epoch = self._session_epoch

            # Phase 1 (outside `_session_lock`): lock BT HFP mSBC & pre-warm eSCO playback BEFORE
            # connecting Live WebSocket so (a) shutdown/close is never blocked up to 11s on BT connect,
            # (b) audio streams bind before `_recv_task` can produce audio, and (c) eSCO ~600ms warm-up
            # overlaps with WebSocket handshake so the very first syllable is never clipped!
            bt_dev: BluetoothAudioDevice | None = None
            warmed_playback = False
            session_activated = False
            stale_transport: VoiceTransport | None = None
            try:
                if start_capture:
                    bt_dev = await self._prepare_bluetooth_hfp_audio(start_monitor=False)
                    if self._stop_requested or self._session_epoch != open_epoch or self.is_session_active:
                        return
                    # Mark before awaiting so cancellation mid-warm_up_playback still cleans up `pw-play`
                    warmed_playback = True
                    await self.audio.warm_up_playback()
                    if self._stop_requested or self._session_epoch != open_epoch or self.is_session_active:
                        return

                transport = self._transport_factory()
                # Track `transport` for cleanup immediately so cancellation or error before Phase 2
                # activation (including while waiting for `_session_lock`) never leaks an open socket.
                stale_transport = transport
                sys_prompt = (
                    system_instruction
                    if system_instruction is not None
                    else (self.config.live.system_instruction or LIVE_VOICE_SYSTEM_INSTRUCTION)
                )
                tools = build_fast_brain_tool_declarations(
                    include_camera=self.config.enable_camera,
                    non_blocking=self.config.live.enable_non_blocking_tools,
                )
                eff_vision = self.config.vision.enabled if start_vision is None else bool(start_vision)

                await transport.connect(system_instruction=sys_prompt, tool_declarations=tools)

                async with self._session_lock:
                    if (
                        self._stop_requested
                        or self._session_epoch != open_epoch
                        or (self._transport is not None and self._transport.is_connected)
                    ):
                        pass
                    else:
                        try:
                            self._loop = asyncio.get_running_loop()
                            self._ending_session = False
                            self._reconnecting = False
                            self._awaiting_tool_followup = False
                            self._saw_post_tool_content = False
                            self._model_speaking = False
                            self._subturn_pending_seq = None
                            self._direct_actions_in_flight = 0
                            self._tool_response_sent_mono = 0.0
                            self._farewell_turn_done.clear()
                            self._session_closed_evt.clear()
                            self._turn_sent_mono = None
                            self._turn_saw_audio = False
                            self._last_audio_chunk_mono = 0.0
                            self._model_turn_audio_start_mono = 0.0
                            self._last_user_speech_mono = 0.0
                            self._last_tool_call_mono = 0.0
                            self._active_slow_goal = ""
                            self._active_slow_task_id = ""
                            self._clear_pending_slow_correction()
                            self._action_tool_call_seq = 0
                            self._nudged_slow_correction_keys.clear()
                            self._resumption_handle = None
                            self._input_transcript_chunks.clear()
                            self._pending_bg_notices.clear()
                            self._cancelled_call_ids.clear()
                            self._cancel_active_direct_tokens("new_session")
                            self._active_direct_tokens.clear()
                            self._clear_pending_confirmation()
                            self._user_speaking_until = 0.0
                            self._recent_assistant_utterances.clear()
                            self._echo_input_chunks.clear()
                            self._last_assistant_speech_mono = 0.0
                            self._last_echo_mono = 0.0
                            self._last_genuine_user_mono = 0.0
                            self._last_direct_action_sig = None
                            self._consecutive_direct_failures = 0
                            self._bt_silent_reset_attempted = False
                            self.metrics["farewell_completed"] = False

                            self._active_sys_prompt = sys_prompt
                            self._active_tools = tools
                            self._session_start_capture = bool(start_capture)
                            self._session_start_vision = eff_vision

                            self._transport = transport
                            self.metrics["sessions_started"] += 1
                            self._touch_activity()

                            await self._set_state(AssistantState.LISTENING, reason=f"connected:{transport.active_model}")
                            await self._emit_ui(
                                "session_started",
                                {
                                    "model": transport.active_model,
                                    "setup_elapsed_ms": getattr(transport, "setup_elapsed_ms", None),
                                    "vision_enabled": eff_vision,
                                    "non_blocking": transport.non_blocking_supported,
                                },
                            )

                            self._recv_task = asyncio.create_task(self._recv_loop(transport), name="tspi-live-recv")
                            if self.config.live.idle_timeout_sec > 0:
                                self._watchdog_task = asyncio.create_task(
                                    self._idle_watchdog_loop(), name="tspi-live-idle"
                                )
                            if eff_vision:
                                await self.vision.start(transport, push_initial=True)
                            if start_capture:
                                if self.bt_audio is not None and (
                                    bt_dev is not None or self.bt_audio.target_mac or self.bt_audio.name_hint
                                ):
                                    self.bt_audio.start_monitor(
                                        on_reconnected=self._on_bt_audio_reconnected,
                                        on_disconnected=self._on_bt_audio_disconnected,
                                        on_error=self._on_bt_audio_error,
                                    )
                                self._capture_task = asyncio.create_task(
                                    self._capture_loop(transport), name="tspi-live-capture"
                                )
                            session_activated = True
                            stale_transport = None
                        except BaseException:
                            to_cancel = [
                                t
                                for t in (self._capture_task, self._watchdog_task, self._recv_task)
                                if t is not None and not t.done()
                            ]
                            for t in to_cancel:
                                t.cancel()
                            if to_cancel:
                                await asyncio.gather(*to_cancel, return_exceptions=True)
                            self._capture_task = None
                            self._watchdog_task = None
                            self._recv_task = None
                            with contextlib.suppress(Exception):
                                await self.audio.stop_capture()
                            with contextlib.suppress(Exception):
                                await self.vision.stop()
                            if self.bt_audio is not None:
                                with contextlib.suppress(Exception):
                                    await self.bt_audio.stop_monitor()
                            if self._transport is transport:
                                self._transport = None
                            self._session_closed_evt.set()
                            stale_transport = transport
                            with contextlib.suppress(Exception):
                                await self._set_state(AssistantState.SLEEP_KWS, reason="open_session_failed")
                            raise
            finally:
                if stale_transport is not None:
                    with contextlib.suppress(Exception):
                        await stale_transport.close()
                if warmed_playback and not session_activated and not self.is_session_active:
                    with contextlib.suppress(Exception):
                        await self.audio.stop_playback()

    async def _detect_pipewire_aec_pair(self) -> tuple[str | None, str | None]:
        """Return `(aec_source, aec_sink)` when PipeWire WebRTC AEC is enabled, healthy, and loop-free."""
        if not self.config.audio.enable_aec or self.config.audio.backend != "pipewire":
            return None, None
        # Never split AEC across a manually pinned capture OR playback device (would drop AEC reference)
        if self.config.audio.capture_device is not None or self.config.audio.playback_device is not None:
            return None, None
        try:
            if self.bt_audio is not None:
                info = await self.bt_audio.detect_aec_nodes(
                    source_name=self.config.audio.aec_source_name,
                    sink_name=self.config.audio.aec_sink_name,
                )
            elif isinstance(self.audio, PipeWireAudioIO):
                info = await discover_pipewire_aec_nodes(
                    source_name=self.config.audio.aec_source_name,
                    sink_name=self.config.audio.aec_sink_name,
                )
            else:
                return None, None
        except Exception:
            return None, None
        if info.get("available") and info.get("source_name") and info.get("sink_name"):
            return str(info["source_name"]), str(info["sink_name"])
        return None, None

    async def _prepare_bluetooth_hfp_audio(self, *, start_monitor: bool = True) -> BluetoothAudioDevice | None:
        """Auto-lock connected Bluetooth headset to HFP mSBC full-duplex and prefer healthy PipeWire WebRTC AEC."""
        dev: BluetoothAudioDevice | None = None
        if self.bt_audio is not None:
            try:
                dev = await self.bt_audio.ensure_hfp_duplex(set_default=True, reconnect_if_missing=True)
            except Exception as exc:
                await self._emit_ui("bt_audio_error", {"error": str(exc)})
                dev = None

        was_aec = self._aec_active
        aec_src, aec_sink = await self._detect_pipewire_aec_pair()
        aec_active = bool(aec_src and aec_sink)
        self._aec_active = aec_active
        self.metrics["aec_active"] = aec_active

        if dev is not None and dev.is_hfp_duplex_ready:
            self._bt_audio_connected = True
            await self.audio.rebind_devices(
                capture_device=(
                    self.config.audio.capture_device
                    if self.config.audio.capture_device is not None
                    else (aec_src or dev.source_name)
                ),
                playback_device=(
                    self.config.audio.playback_device
                    if self.config.audio.playback_device is not None
                    else (aec_sink or dev.sink_name)
                ),
            )
            payload = dev.as_dict()
            payload["aec_active"] = aec_active
            if aec_active:
                payload["aec_source"] = aec_src
                payload["aec_sink"] = aec_sink
            await self._emit_ui("bt_audio_ready", payload)
        else:
            self._bt_audio_connected = False
            if self.bt_audio is not None or aec_active or was_aec:
                # Revert any previously bound BT node names back to configured defaults (or active PipeWire AEC)
                await self.audio.rebind_devices(
                    capture_device=(
                        self.config.audio.capture_device
                        if self.config.audio.capture_device is not None
                        else aec_src
                    ),
                    playback_device=(
                        self.config.audio.playback_device
                        if self.config.audio.playback_device is not None
                        else aec_sink
                    ),
                )
        if (
            self.bt_audio is not None
            and start_monitor
            and (dev is not None or self.bt_audio.target_mac or self.bt_audio.name_hint)
        ):
            self.bt_audio.start_monitor(
                on_reconnected=self._on_bt_audio_reconnected,
                on_disconnected=self._on_bt_audio_disconnected,
                on_error=self._on_bt_audio_error,
            )
        return dev

    async def _on_bt_audio_error(self, exc: Exception) -> None:
        await self._emit_ui("bt_audio_error", {"error": str(exc)})

    async def _on_bt_audio_disconnected(self, mac: str) -> None:
        self._bt_audio_connected = False
        self.metrics["bt_disconnects"] += 1
        await self._emit_ui("bt_audio_disconnected", {"mac": mac})
        if (self.is_session_active or self._reconnecting) and not self._ending_session and not self._stop_requested:
            active_cap = getattr(self.audio, "active_capture_device", None)
            active_play = getattr(self.audio, "active_playback_device", None)
            cap_is_ephemeral_bt = (
                self.config.audio.capture_device is None
                and isinstance(active_cap, str)
                and active_cap.startswith("bluez_")
            )
            play_is_ephemeral_bt = (
                self.config.audio.playback_device is None
                and isinstance(active_play, str)
                and active_play.startswith("bluez_")
            )
            if cap_is_ephemeral_bt or play_is_ephemeral_bt:
                aec_src, aec_sink = await self._detect_pipewire_aec_pair()
                aec_active = bool(aec_src and aec_sink)
                self._aec_active = aec_active
                self.metrics["aec_active"] = aec_active
                if (
                    (self.is_session_active or self._reconnecting)
                    and not self._ending_session
                    and not self._stop_requested
                ):
                    await self.audio.rebind_devices(
                        capture_device=(
                            self.config.audio.capture_device
                            if self.config.audio.capture_device is not None
                            else (aec_src if cap_is_ephemeral_bt else active_cap)
                        ),
                        playback_device=(
                            self.config.audio.playback_device
                            if self.config.audio.playback_device is not None
                            else (aec_sink if play_is_ephemeral_bt else active_play)
                        ),
                    )
                    if (
                        (self.is_session_active or self._reconnecting)
                        and not self._ending_session
                        and not self._stop_requested
                    ):
                        await self.audio.warm_up_playback()

    async def _on_bt_audio_reconnected(self, dev: BluetoothAudioDevice) -> None:
        self._bt_audio_connected = bool(dev.is_hfp_duplex_ready)
        self.metrics["bt_reconnects"] += 1
        aec_src, aec_sink = await self._detect_pipewire_aec_pair()
        aec_active = bool(aec_src and aec_sink)
        self._aec_active = aec_active
        self.metrics["aec_active"] = aec_active
        payload = dev.as_dict()
        payload["aec_active"] = aec_active
        await self._emit_ui("bt_audio_reconnected", payload)
        if (self.is_session_active or self._reconnecting) and not self._ending_session and not self._stop_requested:
            await self.audio.rebind_devices(
                capture_device=(
                    self.config.audio.capture_device
                    if self.config.audio.capture_device is not None
                    else (aec_src or dev.source_name)
                ),
                playback_device=(
                    self.config.audio.playback_device
                    if self.config.audio.playback_device is not None
                    else (aec_sink or dev.sink_name)
                ),
                force_restart=True,
            )
            await self.audio.warm_up_playback()

    async def send_text(self, text: str) -> None:
        """Send a user text utterance into the active Live session."""
        if self._transport is None or not self._transport.is_connected:
            raise RuntimeError("No active Live voice session")
        if self._ending_session:
            return
        self._touch_activity()
        now_txt = time.monotonic()
        self._last_genuine_user_mono = now_txt
        self._pending_user_turn_frags.clear()
        self._last_user_speech_mono = 0.0
        self.working_memory.record_turn("user", text, suspected_echo=False, now_mono=now_txt)
        self._arm_slow_correction_if_needed(self.working_memory.last_genuine_user_text or text, now_mono=now_txt)
        self.vision.notify_user_speech()
        self._turn_sent_mono = time.perf_counter()
        self._turn_saw_audio = False
        await self._emit_ui("transcript", {"role": "user", "text": text, "final": True})
        await self._set_state(AssistantState.THINKING, reason="user_text_turn")
        await self._transport.send_text_turn(text, role="user", end_of_turn=True)

    def _is_capture_backed_by_bt_hfp(self) -> BluetoothAudioDevice | None:
        """Return active BT HFP device if current live capture stream is routed from it (directly or via AEC)."""
        if not self.audio.is_live_stream or self.bt_audio is None or not self._bt_audio_connected:
            return None
        bt_dev = self.bt_audio.last_device
        if bt_dev is None or not bt_dev.is_hfp_duplex_ready:
            return None
        active_cap = getattr(self.audio, "active_capture_device", None)
        if active_cap is None:
            return bt_dev
        if bt_dev.source_name and active_cap == bt_dev.source_name:
            return bt_dev
        if self._aec_active and active_cap == self.config.audio.aec_source_name:
            return bt_dev
        return None

    async def _recover_silent_bt_mic(self) -> None:
        """One-shot BlueZ HFP disconnect->reconnect recovery when a live BT mic delivers dead-from-birth all-zero PCM."""
        if self.bt_audio is None or self._stop_requested or self._ending_session:
            return
        try:
            # Stop active PipeWire streams first via AudioIO ABC so BlueZ releases stale eSCO cleanly
            await self.audio.stop_capture()
            await self.audio.stop_playback()
            dev = await self.bt_audio.reset_hfp_connection(set_default=True)
            if self._stop_requested or self._ending_session or not self.is_session_active:
                return
            aec_src, aec_sink = await self._detect_pipewire_aec_pair()
            if self._stop_requested or self._ending_session or not self.is_session_active:
                return
            aec_active = bool(aec_src and aec_sink)
            self._aec_active = aec_active
            self.metrics["aec_active"] = aec_active
            if dev is not None and dev.is_hfp_duplex_ready:
                self._bt_audio_connected = True
                self.metrics["bt_hfp_resets"] += 1
                await self.audio.rebind_devices(
                    capture_device=(
                        self.config.audio.capture_device
                        if self.config.audio.capture_device is not None
                        else (aec_src or dev.source_name)
                    ),
                    playback_device=(
                        self.config.audio.playback_device
                        if self.config.audio.playback_device is not None
                        else (aec_sink or dev.sink_name)
                    ),
                    force_restart=True,
                )
                if not self._stop_requested and not self._ending_session and self.is_session_active:
                    await self.audio.warm_up_playback()
                await self._emit_ui(
                    "bt_audio_hfp_reset",
                    {
                        "ok": True,
                        "mac": dev.mac,
                        "profile": dev.active_profile,
                        "aec_active": aec_active,
                    },
                )
            else:
                self._bt_audio_connected = False
                await self.audio.rebind_devices(
                    capture_device=(
                        self.config.audio.capture_device
                        if self.config.audio.capture_device is not None
                        else aec_src
                    ),
                    playback_device=(
                        self.config.audio.playback_device
                        if self.config.audio.playback_device is not None
                        else aec_sink
                    ),
                    force_restart=True,
                )
                if not self._stop_requested and not self._ending_session and self.is_session_active:
                    await self.audio.warm_up_playback()
                await self._emit_ui("bt_audio_hfp_reset", {"ok": False, "aec_active": aec_active})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit_ui("bt_audio_error", {"error": str(exc), "phase": "silent_mic_reset"})

    async def _capture_loop(self, transport: VoiceTransport) -> None:
        backoff = 0.35
        bytes_per_sec = max(
            1,
            int(self.config.audio.input_sample_rate) * max(1, int(self.config.audio.channels)) * 2,
        )
        try:
            while not self._stop_requested and self._transport is transport and transport.is_connected:
                saw_frame = False
                saw_nonzero = False
                zero_bytes_acc = 0
                aec_dither_bytes_acc = 0
                aec_probe_checked = False
                aec_probe_attempts = 0
                aec_probe_next_mono = 0.0
                aec_probe_task: asyncio.Task[tuple[BluetoothAudioDevice, float, bool | None]] | None = None
                silent_alerted = False
                needs_bt_hfp_reset = False
                clip_window_start = 0.0
                clip_window_count = 0
                clip_window_peak = 0
                last_clip_alert_mono = 0.0

                async def _run_raw_bt_probe(
                    dev_obj: BluetoothAudioDevice,
                    dither_sec_val: float,
                ) -> tuple[BluetoothAudioDevice, float, bool | None]:
                    assert self.bt_audio is not None and dev_obj.source_name is not None
                    res_z = await self.bt_audio.probe_raw_source_is_zero(dev_obj.source_name)
                    return dev_obj, dither_sec_val, res_z

                try:
                    async with contextlib.aclosing(self.audio.capture_frames()) as frames:
                        async for frame in frames:
                            saw_frame = True
                            backoff = 0.35
                            if self._stop_requested or self._transport is not transport:
                                break
                            if self._ending_session:
                                # Stop sending mic audio during farewell so room noise cannot interrupt goodbye
                                continue
                            rms = pcm16_rms(frame)
                            peak, clips = pcm16_peak_and_clips(frame)
                            if aec_probe_task is not None and aec_probe_task.done():
                                try:
                                    p_dev, p_dither_sec, raw_is_zero = aec_probe_task.result()
                                except asyncio.CancelledError:
                                    p_dev, p_dither_sec, raw_is_zero = None, 0.0, None
                                except Exception:
                                    p_dev, p_dither_sec, raw_is_zero = None, 0.0, None
                                aec_probe_task = None
                                if raw_is_zero is False:
                                    saw_nonzero = True
                                    aec_probe_checked = True
                                    aec_dither_bytes_acc = 0
                                elif raw_is_zero is True and p_dev is not None and not silent_alerted:
                                    aec_probe_checked = True
                                    silent_alerted = True
                                    self.metrics["silent_mic_alerts"] += 1
                                    can_auto_reset = (
                                        not self._bt_silent_reset_attempted
                                        and bool(self.config.audio.bt_auto_reconnect)
                                    )
                                    await self._emit_ui(
                                        "audio_silent_mic_detected",
                                        {
                                            "zero_sec": round(p_dither_sec, 2),
                                            "bt_mac": p_dev.mac,
                                            "auto_reset": can_auto_reset,
                                            "aec_dither_masked": True,
                                            "hint": (
                                                "Raw Bluetooth HFP mic is all-zero behind WebRTC AEC dither "
                                                "(stale eSCO link or headset mic muted)"
                                            ),
                                        },
                                    )
                                    if can_auto_reset:
                                        self._bt_silent_reset_attempted = True
                                        needs_bt_hfp_reset = True
                                        break
                                else:
                                    # Transient inconclusive probe (`None`): allow bounded retry after cooldown (M2)
                                    if aec_probe_attempts >= 2:
                                        aec_probe_checked = True
                                    else:
                                        aec_probe_next_mono = time.monotonic() + 3.0
                            if not saw_nonzero:
                                is_pure_zero = not (frame and frame.strip(b"\x00"))
                                is_aec_dither_only = (
                                    not is_pure_zero
                                    and self._aec_active
                                    and peak <= 160
                                    and rms < 0.0012
                                )
                                if not is_pure_zero and not is_aec_dither_only:
                                    saw_nonzero = True
                                    zero_bytes_acc = 0
                                    aec_dither_bytes_acc = 0
                                    if aec_probe_task is not None and not aec_probe_task.done():
                                        aec_probe_task.cancel()
                                elif is_pure_zero and not self._model_speaking:
                                    zero_bytes_acc += len(frame)
                                    if self._aec_active:
                                        aec_dither_bytes_acc += len(frame)
                                    zero_sec = zero_bytes_acc / bytes_per_sec
                                    if zero_sec >= self._silent_mic_threshold_sec and not silent_alerted:
                                        bt_dev = self._is_capture_backed_by_bt_hfp()
                                        if bt_dev is not None:
                                            silent_alerted = True
                                            self.metrics["silent_mic_alerts"] += 1
                                            can_auto_reset = (
                                                not self._bt_silent_reset_attempted
                                                and bool(self.config.audio.bt_auto_reconnect)
                                            )
                                            await self._emit_ui(
                                                "audio_silent_mic_detected",
                                                {
                                                    "zero_sec": round(zero_sec, 2),
                                                    "bt_mac": bt_dev.mac,
                                                    "auto_reset": can_auto_reset,
                                                    "aec_dither_masked": False,
                                                    "hint": (
                                                        "Bluetooth HFP mic produced all-zero PCM "
                                                        "(stale eSCO after PipeWire restart or headset mic muted)"
                                                    ),
                                                },
                                            )
                                            if can_auto_reset:
                                                self._bt_silent_reset_attempted = True
                                                needs_bt_hfp_reset = True
                                                break
                                elif (
                                    is_aec_dither_only
                                    and not self._model_speaking
                                    and not aec_probe_checked
                                    and aec_probe_task is None
                                ):
                                    # WebRTC AEC emits tiny comfort-noise dither (~peak<=115, rms~0.0005) even when
                                    # the underlying BlueZ HFP eSCO uplink is dead (all-zero). Probe raw `bluez_input`
                                    # in a background task so live capture forwarding is never stalled (M2).
                                    aec_dither_bytes_acc += len(frame)
                                    dither_sec = aec_dither_bytes_acc / bytes_per_sec
                                    if (
                                        dither_sec >= self._silent_mic_threshold_sec
                                        and not silent_alerted
                                        and time.monotonic() >= aec_probe_next_mono
                                    ):
                                        bt_dev = self._is_capture_backed_by_bt_hfp()
                                        if bt_dev is not None and bt_dev.source_name and self.bt_audio is not None:
                                            aec_probe_attempts += 1
                                            aec_probe_task = asyncio.create_task(
                                                _run_raw_bt_probe(bt_dev, dither_sec),
                                                name="tspi-live-raw-bt-probe",
                                            )
                                            # Yield once so immediate/in-memory probes settle without stalling real PipeWire
                                            await asyncio.sleep(0)
                            if clips > 0:
                                now_clip = time.monotonic()
                                if clip_window_start <= 0.0 or (now_clip - clip_window_start) > 2.0:
                                    clip_window_start = now_clip
                                    clip_window_count = clips
                                    clip_window_peak = peak
                                else:
                                    clip_window_count += clips
                                    clip_window_peak = max(clip_window_peak, peak)
                                if clip_window_count >= 15 and (
                                    last_clip_alert_mono <= 0.0 or (now_clip - last_clip_alert_mono) >= 15.0
                                ):
                                    last_clip_alert_mono = now_clip
                                    self.metrics["mic_clipping_alerts"] += 1
                                    bt_dev_c = self._is_capture_backed_by_bt_hfp()
                                    await self._emit_ui(
                                        "audio_mic_clipping",
                                        {
                                            "peak": clip_window_peak,
                                            "clipped_samples": clip_window_count,
                                            "rms": round(rms, 4),
                                            "bt_mac": bt_dev_c.mac if bt_dev_c is not None else None,
                                            "hint": (
                                                "Microphone PCM clipping detected (distorts Chinese ASR sibilants); "
                                                "lower BT HFP mic gain e.g. --bt-mic-volume 0.60."
                                            ),
                                        },
                                    )
                                    clip_window_count = 0
                                    clip_window_peak = 0
                            if rms >= self._speech_rms_threshold:
                                self._touch_activity()
                                if not self._model_speaking:
                                    self._last_user_speech_mono = time.monotonic()
                                    self.vision.notify_user_speech()
                            await transport.send_audio_pcm16(frame)
                            self.metrics["audio_bytes_sent"] += len(frame)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self._emit_ui("audio_error", {"error": str(exc)})
                    if not self.audio.is_live_stream or "not found" in str(exc).lower():
                        break
                finally:
                    if aec_probe_task is not None:
                        if not aec_probe_task.done():
                            aec_probe_task.cancel()
                        await asyncio.gather(aec_probe_task, return_exceptions=True)
                        aec_probe_task = None

                if needs_bt_hfp_reset:
                    if (
                        not self._stop_requested
                        and not self._ending_session
                        and self._transport is transport
                        and transport.is_connected
                    ):
                        await self._recover_silent_bt_mic()
                        continue
                    break

                if not self.audio.is_live_stream:
                    # Finite source (e.g. WavFileAudioIO EOF): notify end of audio turn and exit
                    if not self._ending_session and self._transport is transport and transport.is_connected:
                        self._turn_sent_mono = time.perf_counter()
                        self._turn_saw_audio = False
                        await transport.send_audio_stream_end()
                    break

                if self._stop_requested or self._ending_session or self._transport is not transport or not transport.is_connected:
                    break

                # Live hardware mic stream ended unexpectedly (e.g. BT headset disconnect/rebind):
                # keep Live session alive and retry capture with bounded backoff.
                self.metrics["audio_capture_restarts"] += 1
                await self._emit_ui(
                    "audio_capture_restarting",
                    {"backoff_sec": round(backoff, 2), "had_frames": saw_frame},
                )
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 1.5)
        except asyncio.CancelledError:
            raise

    async def _recv_loop(self, transport: VoiceTransport) -> None:
        try:
            async for ev in transport.events():
                if self._transport is not transport:
                    break
                await self._handle_voice_event(transport, ev)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit_ui("session_error", {"error": str(exc)})
        finally:
            if self._ending_session and self._transport is transport:
                self._farewell_turn_done.set()
            if self._transport is transport and not self._reconnecting:
                await self._finalize_session_teardown(reason=self.metrics["last_close_reason"] or "transport_closed")

    def _record_and_check_interrupt_transcript(self, text: str, *, finished: bool) -> bool:
        """Maintain a rolling window of streamed `input_transcript` chunks to catch split stop phrases.

        Guards against negation/question prefixes (e.g. "千万别停下", "帮我看看怎么取消") so ordinary
        Chinese/English questions never false-trigger emergency preemption.
        """
        now = time.monotonic()
        cutoff = now - self._input_transcript_window_sec
        self._input_transcript_chunks = [(ts, ch) for ts, ch in self._input_transcript_chunks if ts >= cutoff]
        if text:
            self._input_transcript_chunks.append((now, text))
            # Keep rolling tail bounded to 48 chars
            while len(self._input_transcript_chunks) > 1 and sum(len(c) for _, c in self._input_transcript_chunks) > 48:
                self._input_transcript_chunks.pop(0)

        joined = "".join(ch for _, ch in self._input_transcript_chunks).strip()

        def _prefix_blocks_stop(prefix: str) -> bool:
            p = prefix.strip().lower()
            if not p:
                return False
            return any(p.endswith(neg) for neg in _NON_STOP_PREFIXES)

        matched = False
        if text and self.phone.is_interrupt_utterance(text) and not _prefix_blocks_stop(joined[: max(0, len(joined) - len(text))]):
            matched = True

        if not matched and joined:
            if self.phone.is_interrupt_utterance(joined):
                matched = True
            else:
                clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(joined) if c.strip()]
                last_clause = clauses[-1] if clauses else ""
                if last_clause:
                    if self.phone.is_interrupt_utterance(last_clause):
                        matched = True
                    elif len(last_clause) <= 10:
                        # Check short trailing stop phrases (e.g. "好了别动", "算了停下", "ok stop")
                        words = last_clause.split()
                        if len(words) >= 2 and self.phone.is_interrupt_utterance(words[-1]):
                            if not _prefix_blocks_stop(" ".join(words[:-1])):
                                matched = True
                        if not matched:
                            for tail_len in (4, 3, 2):
                                if len(last_clause) > tail_len:
                                    suffix = last_clause[-tail_len:]
                                    prefix = last_clause[:-tail_len]
                                    if self.phone.is_interrupt_utterance(suffix) and not _prefix_blocks_stop(prefix):
                                        matched = True
                                        break

        if finished or matched:
            self._input_transcript_chunks.clear()
        return matched

    def _is_likely_self_echo(self, user_text: str, now_mono: float, *, finished: bool = False) -> bool:
        """Detect immediate (`<=1.0s`) and order-preserving delayed BT HFP (`<=5.5s`) acoustic self-echo."""
        cutoff_in = now_mono - 2.2
        self._echo_input_chunks = [(ts, ch) for ts, ch in self._echo_input_chunks if ts >= cutoff_in]
        norm_u = _normalize_transcript_for_echo(user_text)
        if norm_u:
            self._echo_input_chunks.append((now_mono, norm_u))
            while len(self._echo_input_chunks) > 1 and sum(len(c) for _, c in self._echo_input_chunks) > 64:
                self._echo_input_chunks.pop(0)
        joined_in = "".join(c for _, c in self._echo_input_chunks)
        self._last_echo_input_joined_len = len(joined_in)
        if finished:
            self._echo_input_chunks.clear()

        since_speech = now_mono - self._last_assistant_speech_mono
        if not self._model_speaking and since_speech > 5.5:
            return False

        cutoff = now_mono - 6.0
        recent_items = [(ts, txt) for ts, txt in self._recent_assistant_utterances if ts >= cutoff]
        if not recent_items:
            return False
        recent_parts = [txt for _, txt in recent_items]
        joined_assistant = "".join(recent_parts)

        # Short utterances (<=5 chars, e.g. "往下滑", "好的", "停下") are ONLY echo-checked within
        # the tight 1.0s playback tail so genuine user replies arriving later are never false-flagged.
        in_tight_window = self._model_speaking or since_speech <= 1.0
        if in_tight_window:
            if len(norm_u) >= 2 and any(norm_u == part for part in recent_parts):
                return True
            if len(norm_u) >= 4 and norm_u in joined_assistant:
                return True
            if len(joined_in) >= 2 and joined_in in joined_assistant:
                return True

        # Delayed BT HFP acoustic echo (1.0s..5.5s): order-preserving matching against grouped assistant
        # utterances (NEVER order-blind unigram bag-of-chars which false-flags natural user answers!).
        cand = joined_in if len(joined_in) >= len(norm_u) else norm_u
        if len(cand) >= 6:
            starts_like_user_reply = any(cand.startswith(p) for p in _DELAYED_ECHO_USER_REPLY_PREFIXES)
            # Group streamed assistant output chunks separated by 0..0.8s into coherent utterances
            grouped_utts: list[str] = []
            prev_ts: float | None = None
            for ts, txt in recent_items:
                if grouped_utts and prev_ts is not None and 0.0 <= (ts - prev_ts) <= 0.8:
                    grouped_utts[-1] += txt
                else:
                    grouped_utts.append(txt)
                prev_ts = ts

            if starts_like_user_reply:
                # Natural user confirmations/selections ("好，确认发布这条评论", "继续往下滑看评论")
                # should only match as echo if they reproduce an assistant utterance with matching opening
                # (e.g. L423 BT echo "好的马上为您收起键盘并退去评论区" vs assistant "好的马上为您收起键盘并退出评论区").
                for utt in grouped_utts:
                    if len(utt) < 6:
                        continue
                    if cand == utt:
                        return True
                    if len(cand) >= 6 and utt[:2] == cand[:2]:
                        sm = SequenceMatcher(None, cand, utt)
                        blocks = sm.get_matching_blocks()
                        longest = max((b.size for b in blocks), default=0)
                        if sm.ratio() >= 0.85 and longest >= 6:
                            return True
                return any(cand == part for part in recent_parts)

            # Non-prefix delayed BT HFP echo: avoid false-flagging short option substrings inside a long
            # assistant question; require high utterance coverage or order-preserving fuzzy similarity (M2).
            for utt in grouped_utts:
                if len(utt) < 6:
                    continue
                if cand == utt:
                    return True
                if cand in utt and len(cand) >= 10 and (len(cand) / float(len(utt))) >= 0.60:
                    return True
                sm = SequenceMatcher(None, cand, utt)
                blocks = sm.get_matching_blocks()
                longest = max((b.size for b in blocks), default=0)
                if sm.ratio() >= 0.80 and longest >= 6:
                    return True
                matched_chars = sum(b.size for b in blocks)
                if (
                    len(cand) >= 10
                    and (matched_chars / float(len(cand))) >= 0.85
                    and (len(cand) / float(len(utt))) >= 0.60
                    and longest >= 6
                ):
                    return True
        return False

    def _is_echo_triggered_ghost_action(self, name: str, now_mono: float) -> bool:
        """Return True if a mutating tool call was triggered solely by suspected self-echo."""
        if name not in _MUTATING_ECHO_GUARD_TOOLS:
            return False
        if self._last_echo_mono <= 0.0:
            return False
        return (
            (now_mono - self._last_echo_mono) <= 5.0
            and self._last_genuine_user_mono < self._last_echo_mono
        )

    async def _handle_voice_event(self, transport: VoiceTransport, ev: VoiceEvent) -> None:
        if ev.kind == "usage":
            await self._emit_ui("usage", dict(ev.detail))
            return

        if ev.kind == "session_resumption_update":
            handle = str(ev.detail.get("handle") or "").strip()
            if handle and ev.detail.get("resumable", False):
                self._resumption_handle = handle
                await self._emit_ui("session_resumption_ready", {"resumable": True})
            return

        self._touch_activity()

        if ev.kind == "interrupted":
            self.metrics["barge_in_count"] += 1
            dropped = await self.audio.flush_playback()
            self._turn_saw_audio = False
            self._last_audio_chunk_mono = 0.0
            self._model_turn_audio_start_mono = 0.0
            self._model_speaking = False
            if self._pending_slow_correction_wait_new_turn:
                self._pending_slow_correction_wait_new_turn = False
            self._set_vision_speaking(False)
            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._subturn_pending_seq = None
            self.vision.notify_user_speech()
            await self._emit_ui("barge_in", {"dropped_bytes": dropped})
            if not self._ending_session and self._state == AssistantState.SPEAKING:
                next_state = (
                    AssistantState.NEED_CONFIRM
                    if self.phone.pending_confirmation is not None
                    else (
                        AssistantState.EXECUTING_PHONE
                        if self._is_slow_brain_running()
                        else AssistantState.LISTENING
                    )
                )
                await self._set_state(next_state, reason="server_interrupted")
            await self._flush_pending_bg_notices()
            return

        if ev.kind == "input_transcript":
            finished = bool(ev.detail.get("finished", False))
            now_tr = time.monotonic()
            norm_frag = _normalize_transcript_for_echo(ev.text)
            in_echo_window = (
                self._model_speaking
                or (now_tr - self._last_assistant_speech_mono) <= 1.0
                or (now_tr - self._last_echo_mono) <= 1.0
            )
            suspected_echo = self._is_likely_self_echo(ev.text, now_tr, finished=finished)
            acc_len = getattr(self, "_last_echo_input_joined_len", len(norm_frag))
            self.metrics["input_transcripts"].append(ev.text)
            if suspected_echo:
                self._last_echo_mono = now_tr
                self._pending_user_turn_frags.clear()
                self.metrics["suspected_echo_count"] += 1
                await self._emit_ui("echo_suspected", {"text": ev.text, "final": finished})
            else:
                # Buffer 1-char streamed fragments inside echo window without dropping them (M3),
                # committing once accumulated non-echo text >=2 chars, outside echo window, or finished.
                committed_user_text = ""
                if norm_frag:
                    self._pending_user_turn_frags.append(ev.text)
                    if acc_len >= 2 or not in_echo_window or finished:
                        buffered = "".join(self._pending_user_turn_frags)
                        self._pending_user_turn_frags.clear()
                        if acc_len >= 2 or not in_echo_window:
                            self._last_genuine_user_mono = now_tr
                        self.working_memory.record_turn("user", buffered, suspected_echo=False, now_mono=now_tr)
                        committed_user_text = self.working_memory.last_genuine_user_text or buffered
                elif finished and self._pending_user_turn_frags:
                    buffered = "".join(self._pending_user_turn_frags)
                    self._pending_user_turn_frags.clear()
                    self.working_memory.record_turn("user", buffered, suspected_echo=False, now_mono=now_tr)
                    committed_user_text = self.working_memory.last_genuine_user_text or buffered
                if committed_user_text:
                    self._arm_slow_correction_if_needed(committed_user_text, now_mono=now_tr)
                    self._last_user_speech_mono = 0.0
                self.vision.notify_user_speech()
            self._user_speaking_until = 0.0 if finished else (now_tr + 1.5)
            await self._emit_ui(
                "transcript",
                {"role": "user", "text": ev.text, "final": finished, "suspected_echo": suspected_echo},
            )
            # Reactive L0 safety barge-in over rolling transcript chunks while phone work is active.
            # Fail safe on explicit emergency stop words (NEVER block `<2 ms` user barge-in stop!).
            allow_stop_check = (not suspected_echo) or self.phone.is_interrupt_utterance(ev.text)
            if allow_stop_check:
                is_stop = self._record_and_check_interrupt_transcript(ev.text, finished=finished)
                if is_stop and (self._is_slow_brain_running() or self._direct_action_in_flight):
                    await self.interrupt_all(reason="asr_barge_in_stop")
            if finished:
                await self._flush_pending_bg_notices()
            return

        if ev.kind == "audio":
            now_aud = time.monotonic()
            self._user_speaking_until = 0.0
            self._model_speaking = True
            self._last_assistant_speech_mono = now_aud
            self._set_vision_speaking(True)
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
            if self._turn_saw_audio and self._last_audio_chunk_mono > 0.0:
                gap_sec = now_aud - self._last_audio_chunk_mono
                if gap_sec >= 1.5:
                    self.metrics["playback_wan_stalls"] += 1
                    await self._emit_ui(
                        "audio_wan_stall",
                        {"gap_sec": round(gap_sec, 2), "state": self._state.value},
                    )
            self._last_audio_chunk_mono = now_aud
            if self._pending_slow_correction_text and not self._pending_slow_correction_wait_new_turn:
                self._saw_assistant_reply_after_correction = True
            if not self._turn_saw_audio:
                self._turn_saw_audio = True
                self._model_turn_audio_start_mono = now_aud
                if self._turn_sent_mono is not None:
                    self.metrics["first_audio_ms"] = round((time.perf_counter() - self._turn_sent_mono) * 1000.0, 2)
                if self._state != AssistantState.SPEAKING:
                    await self._set_state(AssistantState.SPEAKING, reason="model_audio_start")
            self.metrics["audio_bytes_received"] += len(ev.audio_pcm24k)
            await self.audio.play_chunk(ev.audio_pcm24k)
            return

        if ev.kind == "output_transcript":
            now_out = time.monotonic()
            self._last_assistant_speech_mono = now_out
            norm_out = _normalize_transcript_for_echo(ev.text)
            if norm_out:
                self._recent_assistant_utterances.append((now_out, norm_out))
                self.working_memory.record_turn("assistant", ev.text, suspected_echo=False, now_mono=now_out)
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
            if self._pending_slow_correction_text and not self._pending_slow_correction_wait_new_turn:
                self._saw_assistant_reply_after_correction = True
            self.metrics["output_transcripts"].append(ev.text)
            await self._emit_ui("transcript", {"role": "assistant", "text": ev.text, "final": bool(ev.detail.get("finished", False))})
            return

        if ev.kind == "text":
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
            if self._pending_slow_correction_text and not self._pending_slow_correction_wait_new_turn:
                self._saw_assistant_reply_after_correction = True
            self.metrics["text_outputs"].append(ev.text)
            await self._emit_ui("assistant_text", {"text": ev.text})
            return

        if ev.kind == "tool_call":
            await self._handle_tool_calls(transport, ev.tool_calls)
            return

        if ev.kind == "tool_call_cancellation":
            await self._handle_tool_cancellation(ev.cancelled_ids)
            return

        if ev.kind == "turn_complete":
            # `models/gemini-4-live` emits a trailing sub-turn `turnComplete` right after `toolCall`
            # (with 0 audio) BEFORE generating the post-`toolResponse` spoken reply. Suppress that
            # stale sub-turn marker so callers and graceful farewell wait for the actual spoken reply.
            if self._awaiting_tool_followup and not self._saw_post_tool_content and not self._model_speaking:
                self._awaiting_tool_followup = False
                self._subturn_pending_seq = None
                await self._emit_ui("subturn_complete", {"ending_session": self._ending_session})
                return

            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._subturn_pending_seq = None
            self._model_speaking = False
            self._set_vision_speaking(False)
            self._turn_saw_audio = False
            self._last_audio_chunk_mono = 0.0
            self._model_turn_audio_start_mono = 0.0
            was_waiting_old_turn = self._pending_slow_correction_wait_new_turn
            if was_waiting_old_turn:
                self._pending_slow_correction_wait_new_turn = False
            else:
                self._user_speaking_until = 0.0
                self._last_user_speech_mono = 0.0
            self._input_transcript_chunks.clear()
            self._echo_input_chunks.clear()
            self._pending_user_turn_frags.clear()
            await self.audio.mark_turn_complete()
            await self._emit_ui("turn_complete", {"ending_session": self._ending_session})
            if self._ending_session:
                self._farewell_turn_done.set()
            elif self._state in (AssistantState.SPEAKING, AssistantState.THINKING):
                next_state = (
                    AssistantState.NEED_CONFIRM
                    if self.phone.pending_confirmation is not None
                    else (
                        AssistantState.EXECUTING_PHONE
                        if self._is_slow_brain_running()
                        else AssistantState.LISTENING
                    )
                )
                await self._set_state(next_state, reason="turn_complete")
            # Runtime anti-empty-promise guardrail (PR #8 / H3): fire ONLY after a new assistant turn
            # actually replied to the correction without calling any subsequent action/control tool,
            # never on a prior turn's trailing `turn_complete` while the user is still speaking!
            if (
                not was_waiting_old_turn
                and not self._ending_session
                and self._is_slow_brain_running()
                and self._pending_slow_correction_text
                and self._active_slow_goal
                and self._saw_assistant_reply_after_correction
                and self._action_tool_call_seq == self._pending_slow_correction_action_seq
            ):
                corr_txt = self._pending_slow_correction_text
                self._clear_pending_slow_correction()
                dedup_key = (self._active_slow_task_id, _normalize_transcript_for_echo(corr_txt)[:48])
                if dedup_key not in self._nudged_slow_correction_keys:
                    self._nudged_slow_correction_keys.add(dedup_key)
                    if len(self._nudged_slow_correction_keys) > 32:
                        self._nudged_slow_correction_keys.clear()
                        self._nudged_slow_correction_keys.add(dedup_key)
                    self.metrics["slow_correction_nudges"] += 1
                    await self._emit_ui(
                        "slow_correction_nudge",
                        {
                            "active_task_id": self._active_slow_task_id,
                            "active_goal": self._active_slow_goal,
                            "user_correction": corr_txt,
                        },
                    )
                    nudge_msg = (
                        f"[系统提醒] 后台旧任务「{self._active_slow_goal}」仍在继续运行（你刚才没有调用任何工具）。"
                        f"用户刚刚说「{corr_txt}」——如果目标已变，请立刻调用 phone_execute_task(goal=更新后的完整新目标) "
                        "覆盖旧任务；如果用户要停止，请调用 phone_interrupt。"
                    )
                    await self._notify_live_background(nudge_msg)
            await self._flush_pending_bg_notices()
            return

        if ev.kind == "go_away":
            await self._emit_ui("go_away", dict(ev.detail))
            if (
                self.config.live.enable_session_resumption
                and self._resumption_handle
                and not self._ending_session
                and not self._reconnecting
                and (self._reconnect_task is None or self._reconnect_task.done())
            ):
                # Mark `_reconnecting` synchronously BEFORE spawning task so an immediate close on
                # the old transport does not race into `_finalize_session_teardown`.
                self._reconnecting = True
                self._reconnect_task = asyncio.create_task(
                    self._reconnect_on_go_away(dict(ev.detail)),
                    name="tspi-live-goaway-resume",
                )
            return

        if ev.kind == "error":
            await self._emit_ui("session_error", {"error": ev.text, **ev.detail})
            return

        if ev.kind == "closed":
            self.metrics["last_close_reason"] = str(ev.detail.get("close_reason") or "server_closed")
            if self._ending_session:
                self._farewell_turn_done.set()
            return

    def _is_slow_brain_running(self) -> bool:
        return self._slow_bg_task is not None and not self._slow_bg_task.done()

    def _clear_pending_slow_correction(self) -> None:
        self._pending_slow_correction_text = ""
        self._pending_slow_correction_action_seq = 0
        self._pending_slow_correction_wait_new_turn = False
        self._saw_assistant_reply_after_correction = False

    def _arm_slow_correction_if_needed(self, text: str, *, now_mono: float) -> None:
        """Arm/update pending slow-task goal correction across voice ASR streaming and `send_text` (H3/M1)."""
        clean = " ".join((text or "").split()).strip()
        if not clean or not self._is_slow_brain_running():
            return
        sig_corr = detect_user_signals(clean)
        if not (sig_corr.get("correction") or _SLOW_GOAL_CHANGE_RE.search(clean)):
            return
        prev_corr = self._pending_slow_correction_text
        # M1-A: If this assistant turn is ALREADY replying to an armed correction, never demote back to
        # `wait_new_turn=True` when interleaved `output_transcript` broke same-role turn merging!
        if (
            prev_corr
            and not self._pending_slow_correction_wait_new_turn
            and self._saw_assistant_reply_after_correction
        ):
            if clean.startswith(prev_corr[:24]):
                self._pending_slow_correction_text = clean[:160]
            elif clean not in prev_corr:
                self._pending_slow_correction_text = f"{prev_corr} {clean}"[:160]
            return
        # M1-B: If server `audio` onset beat `input_transcript` on a fresh turn right after user spoke,
        # treat this turn as the active reply rather than an older unrelated turn!
        fresh_reply_beat_asr = (
            self._model_speaking
            and self._model_turn_audio_start_mono > 0.0
            and self._last_user_speech_mono > 0.0
            and self._model_turn_audio_start_mono >= self._last_user_speech_mono
            and (now_mono - self._model_turn_audio_start_mono) <= 1.5
        )
        self._pending_slow_correction_text = clean[:160]
        self._pending_slow_correction_action_seq = self._action_tool_call_seq
        if fresh_reply_beat_asr:
            self._pending_slow_correction_wait_new_turn = False
            self._saw_assistant_reply_after_correction = True
        else:
            self._pending_slow_correction_wait_new_turn = bool(self._model_speaking)
            self._saw_assistant_reply_after_correction = False

    async def _handle_tool_calls(self, transport: VoiceTransport, calls: tuple[ToolCallItem, ...]) -> None:
        # Only instant control calls (`end_voice_session`, `phone_interrupt`, `deny`) stay inline
        # on `_recv_loop`. Direct hand-eye primitives, non-interrupt quick actions, and approval
        # replays run in a serialized background task so `_recv_loop` stays 100% responsive for
        # `<2 ms` barge-in preemption and concurrent live audio streaming.
        self._tool_call_seq += 1
        call_seq = self._tool_call_seq
        # Reset inter-chunk WAN stall clock across mid-turn tool calls so legitimate tool execution
        # latency never triggers a false `audio_wan_stall` when post-tool speech resumes (M3).
        self._last_audio_chunk_mono = 0.0
        self._last_user_speech_mono = 0.0
        now_tc = time.monotonic()
        _action_tools = (
            "phone_execute_task",
            "delegate_deep_task",
            "phone_run_task",
            "phone_interrupt",
            "phone_quick_action",
            "phone_quick_tap",
            "phone_scroll",
            "phone_interact",
            "phone_confirm_action",
            "end_voice_session",
        )
        if any(
            (c.name in _action_tools or (c.name in DIRECT_HAND_EYE_TOOLS and c.name != "phone_read_screen"))
            and not self._is_echo_triggered_ghost_action(c.name, now_tc)
            for c in calls
        ):
            self._action_tool_call_seq += 1
            self._last_tool_call_mono = now_tc
            self._clear_pending_slow_correction()

        def _needs_bg_dispatch(c: ToolCallItem) -> bool:
            if c.name in DIRECT_HAND_EYE_TOOLS or c.name in SPECIALIST_INTENT_TOOLS:
                return True
            if c.name in ("phone_execute_task", "delegate_deep_task", "phone_run_task"):
                return True
            if c.name == "phone_quick_action":
                cmd = str(c.args.get("command") or "").strip()
                return not self.phone.is_interrupt_utterance(cmd)
            if c.name == "phone_confirm_action":
                return str(c.args.get("decision") or "").strip().lower() == "approve"
            return False

        has_inline_control = any(c.name in ("end_voice_session", "phone_interrupt") for c in calls)
        has_bg = any(_needs_bg_dispatch(c) for c in calls)
        has_slow_launch = any(c.name in ("phone_execute_task", "delegate_deep_task", "phone_run_task") for c in calls)
        all_req_silent = transport.non_blocking_supported and all(bool(c.args.get("silent", False)) for c in calls)

        if not all_req_silent and not self._model_speaking:
            self._awaiting_tool_followup = True
            self._saw_post_tool_content = False
            self._subturn_pending_seq = call_seq

        if has_bg and not has_inline_control:
            # For non-echo slow-brain launches, immediately mark all strictly earlier queued batches
            # (`call_seq < this_seq`) preempted and signal `<2 ms` cancellation synchronously on
            # `_recv_loop`, then serialize ALL launches/specialists/confirms through `_direct_tool_lock` (R2-H1).
            if has_slow_launch and not self._is_echo_triggered_ghost_action("phone_execute_task", time.monotonic()):
                self._direct_preempt_before_seq = max(self._direct_preempt_before_seq, call_seq)
                self._cancel_active_direct_tokens("preempted_by_slow_launch")
                self.phone.interrupt(reason="preempted_by_slow_launch")
            task = asyncio.create_task(
                self._run_direct_tool_batch(
                    transport,
                    calls,
                    call_seq=call_seq,
                ),
                name="tspi-live-direct-tools",
            )
            self._direct_tool_tasks.add(task)
            task.add_done_callback(self._direct_tool_tasks.discard)
            return

        await self._execute_and_respond_tool_batch(transport, calls, call_seq=call_seq)

    async def _respond_preempted_batch_silent(
        self,
        transport: VoiceTransport,
        calls: tuple[ToolCallItem, ...],
        *,
        call_seq: int,
    ) -> None:
        """Respond `SILENT` cancelled for every `call_id` in a preempted queued direct batch (H2/R2-H1)."""
        responses: list[dict[str, Any]] = []
        for call in calls:
            if call.call_id in self._cancelled_call_ids:
                self._cancelled_call_ids.discard(call.call_id)
                continue
            item: dict[str, Any] = {
                "id": call.call_id,
                "name": call.name,
                "response": {
                    "ok": False,
                    "status": "cancelled",
                    "error": "task_cancelled",
                    "message": "Preempted by a newer smartphone task.",
                },
            }
            if transport.non_blocking_supported and call.name != "end_voice_session":
                item["scheduling"] = "SILENT"
            responses.append(item)
        if not responses:
            return
        if self._subturn_pending_seq == call_seq:
            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._subturn_pending_seq = None
        if transport.is_connected and self._transport is transport:
            await transport.send_tool_responses(responses)
            await self._flush_pending_bg_notices()

    async def _run_direct_tool_batch(
        self,
        transport: VoiceTransport,
        calls: tuple[ToolCallItem, ...],
        *,
        call_seq: int,
    ) -> None:
        try:
            async with self._direct_tool_lock:
                if self._transport is not transport or not transport.is_connected or self._ending_session:
                    return
                if call_seq < self._direct_preempt_before_seq:
                    await self._respond_preempted_batch_silent(transport, calls, call_seq=call_seq)
                    return
                await self._execute_and_respond_tool_batch(transport, calls, call_seq=call_seq)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit_ui("session_error", {"error": f"direct_tool_batch_error: {exc}"})

    async def _execute_and_respond_tool_batch(
        self,
        transport: VoiceTransport,
        calls: tuple[ToolCallItem, ...],
        *,
        call_seq: int = 0,
    ) -> None:
        responses: list[dict[str, Any]] = []
        end_reason: str | None = None
        all_silent = True
        guard_aborted = False

        for call in calls:
            if call.call_id in self._cancelled_call_ids:
                self._cancelled_call_ids.discard(call.call_id)
                continue
            if guard_aborted:
                # Short-circuit remaining calls in the batch after an earlier ActionGuard block,
                # while still responding to every `call_id` so the Live server never stalls.
                item_abort: dict[str, Any] = {
                    "id": call.call_id,
                    "name": call.name,
                    "response": {
                        "ok": False,
                        "error": "aborted_pending_confirmation",
                        "message": "Skipped because an earlier action in this batch requires user confirmation.",
                    },
                }
                if transport.non_blocking_supported and call.name != "end_voice_session":
                    item_abort["scheduling"] = "SILENT"
                responses.append(item_abort)
                continue

            self.metrics["tool_calls"] += 1
            await self._emit_ui("tool_call", {"call_id": call.call_id, "name": call.name, "args": call.args})
            res, scheduling = await self._dispatch_single_tool(call)
            if call.call_id in self._cancelled_call_ids:
                self._cancelled_call_ids.discard(call.call_id)
                continue
            item: dict[str, Any] = {"id": call.call_id, "name": call.name, "response": res}
            if scheduling and transport.non_blocking_supported:
                item["scheduling"] = scheduling
            if item.get("scheduling") != "SILENT":
                all_silent = False
            responses.append(item)
            if res.get("need_confirm"):
                guard_aborted = True
            if call.name == "end_voice_session":
                end_reason = str(call.args.get("reason") or "user_goodbye")
                self._ending_session = True
                self._farewell_turn_done.clear()
                self.vision.pause()

        if not responses:
            if self._subturn_pending_seq == call_seq:
                self._awaiting_tool_followup = False
                self._saw_post_tool_content = False
                self._subturn_pending_seq = None
                await self._flush_pending_bg_notices()
            return

        if transport.is_connected and self._transport is transport:
            cleared_followup = False
            if all_silent:
                if self._subturn_pending_seq == call_seq:
                    self._awaiting_tool_followup = False
                    self._saw_post_tool_content = False
                    self._subturn_pending_seq = None
                    cleared_followup = True
            else:
                self._tool_response_sent_mono = time.monotonic()
                # Preserve existing pending subturn suppression without re-arming if that batch's
                # trailing 0-audio sub-turn already fired or model audio is already streaming.
                if self._subturn_pending_seq == call_seq and not self._model_speaking:
                    self._awaiting_tool_followup = True
            await transport.send_tool_responses(responses)
            if cleared_followup:
                await self._flush_pending_bg_notices()

        if end_reason is not None and (self._farewell_task is None or self._farewell_task.done()):
            self._farewell_task = asyncio.create_task(
                self._finish_graceful_hangup(end_reason),
                name="tspi-live-farewell",
            )

    async def _dispatch_single_tool(self, call: ToolCallItem) -> tuple[dict[str, Any], str]:
        name = call.name
        args = call.args

        if name == "end_voice_session":
            reason = str(args.get("reason") or "user_goodbye")
            return (
                {
                    "ok": True,
                    "closing": True,
                    "reason": reason,
                    "instruction": "请用一句简短自然的话向用户道别。",
                },
                "",
            )

        if name == "phone_interrupt":
            reason = str(args.get("reason") or "voice_interrupt")
            return await self.interrupt_all(reason=reason), "INTERRUPT"

        if name == "phone_get_status":
            try:
                include_sys = bool(args.get("include_sysinfo", False))
                include_ime = bool(args.get("include_ime", False))
                res = await self.phone.get_status(include_sysinfo=include_sys, include_ime=include_ime)
                return res, "WHEN_IDLE"
            except Exception as exc:
                return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}, "WHEN_IDLE"

        if name in SPECIALIST_INTENT_TOOLS:
            return await self._dispatch_specialist_tool(name, args, call_id=call.call_id)

        if name in DIRECT_HAND_EYE_TOOLS:
            return await self._dispatch_direct_hand_eye_tool(name, args, call_id=call.call_id)

        if name == "phone_quick_action":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return {"ok": False, "error": "empty_command"}, "WHEN_IDLE"
            if not self.phone.is_interrupt_utterance(cmd) and self._is_echo_triggered_ghost_action(name, time.monotonic()):
                self.metrics["echo_suppressed_actions"] += 1
                await self._emit_ui("echo_action_suppressed", {"tool": name, "command": cmd})
                return (
                    {
                        "ok": False,
                        "error": "echo_triggered_action_suppressed",
                        "message": "Ignored suspected acoustic-echo quick action.",
                    },
                    "SILENT",
                )
            spoke_already_fp = bool(self._model_speaking or self._turn_saw_audio)
            if not self.phone.is_interrupt_utterance(cmd):
                self._abandon_pending_confirmation_for_new_action()
                await self._preempt_slow_brain_for_single_lane(f"preempted_by_fastpath:{cmd[:20]}")
            prev_state = self._state
            tok = self.phone.create_cancel_token(f"fastpath:{cmd[:20]}")
            tok_key = call.call_id or tok.task_id
            # Keep vision action gate held across post-action state/vision handoff so yielding
            # `_set_state()` broadcasts never let `_adaptive_loop` fire a premature `active_stream`
            # capture before `vision.pause()` or `notify_action_completed()` arms cooldown.
            self._vision_begin_action()
            try:
                self._direct_actions_in_flight += 1
                self._active_direct_tokens[tok_key] = tok
                try:
                    await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"fastpath:{cmd}")
                    res = await self.phone.execute_fastpath(cmd, cancel_token=tok)
                except Exception as exc:
                    is_cancel = is_task_cancelled_exception(exc)
                    await self._set_state(
                        AssistantState.EXECUTING_PHONE
                        if self._is_slow_brain_running()
                        else (AssistantState.LISTENING if is_cancel else prev_state),
                        reason="fastpath_cancelled" if is_cancel else "fastpath_error",
                    )
                    if is_cancel:
                        return {"ok": False, "status": "cancelled", "error": "task_cancelled"}, "SILENT"
                    return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}, "WHEN_IDLE"
                finally:
                    self._active_direct_tokens.pop(tok_key, None)
                    self._direct_actions_in_flight = max(0, self._direct_actions_in_flight - 1)

                if res.get("need_confirm") and isinstance(res.get("confirmation"), dict):
                    self.vision.pause()
                    await self._set_state(AssistantState.NEED_CONFIRM, reason="fastpath_guard_blocked")
                    await self._emit_ui("confirm_required", res["confirmation"])
                    return res, "INTERRUPT"

                await self._set_state(
                    AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                    reason="fastpath_done",
                )
                if res.get("executed"):
                    self.working_memory.record_action(
                        ActionRecord(
                            agent="fast_reflex",
                            intent=cmd,
                            status="completed",
                            elapsed_ms=float(res.get("elapsed_ms") or 0.0),
                        )
                    )
                    self.vision.notify_action_completed(f"fastpath:{cmd}")
                if not res.get("matched"):
                    res["hint"] = "No L0 quick-action matched; use phone_quick_tap/phone_scroll/phone_interact or phone_execute_task."
                spoke_any = bool(spoke_already_fp or self._model_speaking or self._turn_saw_audio)
                return res, ("SILENT" if (res.get("executed") and spoke_any) else "WHEN_IDLE")
            finally:
                self._vision_end_action()

        if name in ("phone_execute_task", "delegate_deep_task", "phone_run_task"):
            goal = str(args.get("goal") or "").strip()
            complexity = str(args.get("complexity") or "normal").strip()
            if not goal:
                return {"ok": False, "error": "empty_goal"}, "WHEN_IDLE"
            if self._is_echo_triggered_ghost_action(name, time.monotonic()):
                self.metrics["echo_suppressed_actions"] += 1
                await self._emit_ui("echo_action_suppressed", {"tool": name, "goal": goal[:60]})
                return (
                    {
                        "ok": False,
                        "error": "echo_triggered_action_suppressed",
                        "message": "Ignored suspected acoustic-echo task delegation.",
                    },
                    "SILENT",
                )
            self.working_memory.set_active_goal(goal)
            res = await self._start_slow_brain_task(goal=goal, complexity=complexity, call_id=call.call_id)
            return res, "WHEN_IDLE"

        if name == "phone_confirm_action":
            decision = str(args.get("decision") or "").strip().lower()
            token = str(args.get("confirm_token") or "").strip()
            # Never allow an echo-only turn to approve a sensitive ActionGuard prompt (never block 'deny')
            if decision == "approve" and self._is_echo_triggered_ghost_action("phone_quick_tap", time.monotonic()):
                self.metrics["echo_suppressed_actions"] += 1
                await self._emit_ui("echo_action_suppressed", {"tool": name, "decision": decision})
                return (
                    {
                        "ok": False,
                        "error": "echo_triggered_action_suppressed",
                        "message": "Ignored suspected acoustic-echo confirmation approval; please await explicit user consent.",
                    },
                    "SILENT",
                )
            res = await self.handle_confirmation(decision=decision, confirm_token=token, call_id=call.call_id)
            return res, ("INTERRUPT" if res.get("need_confirm") else "WHEN_IDLE")

        if name == "camera_status":
            return {"ok": True, **self.phone.probe_optional_camera()}, "WHEN_IDLE"

        return {"ok": False, "error": f"unknown_tool:{name}"}, "WHEN_IDLE"

    def _set_vision_speaking(self, speaking: bool) -> None:
        fn = getattr(self.vision, "set_model_speaking", None)
        if callable(fn):
            fn(speaking)

    def _vision_begin_action(self) -> None:
        fn = getattr(self.vision, "begin_action", None)
        if callable(fn):
            fn()

    def _vision_end_action(self) -> None:
        fn = getattr(self.vision, "end_action", None)
        if callable(fn):
            fn()

    def _abandon_pending_confirmation_for_new_action(self) -> None:
        """Clear any abandoned `NEED_CONFIRM` prompt and resume Live Vision when user moves on (M3)."""
        if self.phone.pending_confirmation is not None:
            self._clear_pending_confirmation()
        if self.vision.is_paused and not self._ending_session and self.phone.pending_confirmation is None:
            self.vision.resume()

    async def _preempt_slow_brain_for_single_lane(self, reason: str, *, timeout_sec: float = 1.5) -> None:
        """Enforce single physical-phone exclusivity before running a specialist or direct action.

        Signals `cancel_token` via `phone.interrupt()` and awaits clean worker-thread unwinding via
        `asyncio.wait` BEFORE falling back to `task.cancel()`, preventing concurrent OS-thread overlap
        on `PhoneController` while propagating caller cancellation cleanly.
        """
        task = self._slow_bg_task
        if task is not None and not task.done():
            self.phone.interrupt(reason=reason)
            done, pending = await asyncio.wait({task}, timeout=timeout_sec)
            for t in done:
                if not t.cancelled():
                    with contextlib.suppress(Exception):
                        t.exception()
            if pending:
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if self._slow_bg_task is task:
                self._active_slow_goal = ""
                self._active_slow_task_id = ""
                self._clear_pending_slow_correction()

    async def _preempt_direct_tasks_for_single_lane(self, reason: str, *, timeout_sec: float = 2.0) -> None:
        """Signal `cancel_token` and await active worker unwinding when called outside `_direct_tool_lock`.

        All direct actions, confirm replays, and slow-brain launches serialize on `_direct_tool_lock`,
        so when the caller already holds `_direct_tool_lock`, no peer direct task can execute concurrently;
        only direct API calls invoked outside `_direct_tool_lock` need to mark cutoff & await unwinding.
        """
        self._cancel_active_direct_tokens(reason)
        cur = asyncio.current_task()
        if self._direct_tool_lock.locked() and cur in self._direct_tool_tasks:
            return
        self._direct_preempt_before_seq = max(self._direct_preempt_before_seq, self._tool_call_seq + 1)
        running = [t for t in list(self._direct_tool_tasks) if t is not cur and not t.done()]
        if not running:
            return
        done, pending = await asyncio.wait(running, timeout=timeout_sec)
        for t in done:
            if not t.cancelled():
                with contextlib.suppress(Exception):
                    t.exception()
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _push_specialist_raw_frame(
        self,
        raw_frame: dict[str, Any] | None,
        *,
        reason: str,
        tap_xy: tuple[int, int] | None = None,
    ) -> bool:
        if raw_frame is None or not self.vision.is_running or self.vision.is_paused:
            return False
        push_raw_fn = getattr(self.vision, "push_raw_frame", None)
        if not callable(push_raw_fn):
            return False
        pushed = bool(
            await push_raw_fn(
                raw_frame,
                annotate_som=True,
                click_echo_xy=tap_xy,
                reason=reason,
                force=True,
            )
        )
        if pushed:
            self.metrics["sync_vision_pushes"] += 1
        return pushed

    async def _dispatch_specialist_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        call_id: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Dispatch clean intent-level Voice Copilot tools through the calibrated specialist pipeline."""
        self.metrics["specialist_calls"] += 1
        now_act = time.monotonic()

        if name != "phone_look_screen" and self._is_echo_triggered_ghost_action(name, now_act):
            self.metrics["echo_suppressed_actions"] += 1
            await self._emit_ui("echo_action_suppressed", {"tool": name})
            return (
                {
                    "ok": False,
                    "error": "echo_triggered_action_suppressed",
                    "message": "Ignored suspected acoustic-echo phone action.",
                },
                "SILENT",
            )

        raw_silent = args.get("silent")
        want_silent = bool(raw_silent) if raw_silent is not None else False
        explicit_loud = raw_silent is False
        spoke_already = bool(self._model_speaking or self._turn_saw_audio)

        if name != "phone_look_screen":
            self._abandon_pending_confirmation_for_new_action()
            await self._preempt_slow_brain_for_single_lane(f"preempted_by:{name}")

        prev_state = self._state
        tok = self.phone.create_cancel_token(f"specialist:{name}")
        tok_key = call_id or tok.task_id
        self._vision_begin_action()
        try:
            self._direct_actions_in_flight += 1
            self._active_direct_tokens[tok_key] = tok
            try:
                if name != "phone_look_screen":
                    await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"specialist:{name}")

                if name == "phone_look_screen":
                    include_status = bool(args.get("include_status", False))
                    raw_frame = await self.phone.capture_vision_frame(
                        max_width=self.config.vision.max_width,
                        max_inline_bytes=self.config.vision.max_jpeg_bytes,
                        fast_screenshot_only=False,
                        force_refresh=True,
                        cancel_token=tok,
                    )
                    if raw_frame is None:
                        cb_fail = StructuredCallback(
                            status="failed",
                            agent="vision",
                            intent="查看当前屏幕",
                            summary="未能获取当前手机画面，请稍后重试。",
                            current_view=self.working_memory.current_screen.short_label(),
                        )
                        return cb_fail.to_fast_brain_payload(), "WHEN_IDLE"
                    view = self.working_memory.update_screen_from_raw(raw_frame)
                    await self._push_specialist_raw_frame(raw_frame, reason="look_screen")
                    extra_info: dict[str, Any] = {
                        "package": view.package,
                        "overlay": view.overlay_hint,
                        "ime_visible": view.ime_visible,
                    }
                    if not view.privacy_redacted and view.top_texts:
                        extra_info["visible_highlights"] = list(view.top_texts[:8])
                    if include_status:
                        st_res = await self.phone.get_status(include_sysinfo=True, include_ime=True, cancel_token=tok)
                        if isinstance(st_res, dict) and st_res.get("sysinfo"):
                            extra_info["sysinfo"] = st_res["sysinfo"]
                    cb = StructuredCallback(
                        status="completed",
                        agent="vision",
                        intent="查看当前屏幕",
                        summary=(
                            "当前处于隐私/密码保护页面，画面已屏蔽。"
                            if view.privacy_redacted
                            else f"已刷新当前画面：{view.short_label()}。"
                        ),
                        current_view=view.short_label(),
                        extra=extra_info,
                    )
                    return cb.to_fast_brain_payload(), "WHEN_IDLE"

                if name == "phone_scroll":
                    direction = str(args.get("direction") or "down").strip().lower()
                    amount = str(args.get("amount") or "half").strip().lower()
                    region = str(args.get("region") or "auto").strip().lower()
                    target_desc = str(args.get("target_description") or "").strip()
                    intent_txt = str(args.get("intent") or "").strip() or self.working_memory.last_genuine_user_text
                    # Honor explicit slow-brain requests or repeated correction streaks even if `intent` was omitted (L3/L4)
                    force_verify = bool(args.get("verify", False)) or (
                        bool(target_desc)
                        or self.working_memory.user_recently_requested_slow_brain()
                        or self.working_memory.user_correction_streak >= 2
                    )
                    cb, raw_frame = await asyncio.to_thread(
                        self.scroll_agent.execute_sync,
                        direction,
                        amount=amount,
                        region=region,
                        target_description=target_desc,
                        intent=intent_txt,
                        verify=force_verify,
                        cancel_token=tok,
                        vision_max_width=self.config.vision.max_width,
                        vision_max_bytes=self.config.vision.max_jpeg_bytes,
                    )
                elif name == "phone_quick_tap":
                    ref_val = args.get("ref")
                    try:
                        ref_int = int(ref_val) if ref_val is not None else None
                    except (TypeError, ValueError):
                        ref_int = None
                    allow_outbound = self.working_memory.user_recently_requested_outbound_send()
                    cb, raw_frame = await asyncio.to_thread(
                        self.tap_agent.quick_tap_sync,
                        str(args.get("target") or ""),
                        ref=ref_int,
                        app=str(args.get("app") or ""),
                        setting=str(args.get("setting") or ""),
                        double_tap=bool(args.get("double_tap", False)),
                        allow_outbound_submit=allow_outbound,
                        cancel_token=tok,
                        vision_max_width=self.config.vision.max_width,
                        vision_max_bytes=self.config.vision.max_jpeg_bytes,
                    )
                elif name == "phone_interact":
                    allow_outbound = self.working_memory.user_recently_requested_outbound_send()
                    act_str = str(args.get("action") or "tap").strip().lower()
                    raw_sub = args.get("submit")
                    eff_submit = (act_str == "type_and_send") if raw_sub is None else bool(raw_sub)
                    cb, raw_frame = await asyncio.to_thread(
                        self.tap_agent.interact_sync,
                        act_str,
                        str(args.get("intent") or ""),
                        text=str(args.get("text") or ""),
                        submit=eff_submit,
                        clear_first=bool(args.get("clear_first", False)),
                        verify=bool(args.get("verify", True)),
                        allow_outbound_submit=allow_outbound,
                        cancel_token=tok,
                        vision_max_width=self.config.vision.max_width,
                        vision_max_bytes=self.config.vision.max_jpeg_bytes,
                    )
                else:
                    return {"ok": False, "error": f"unknown_specialist:{name}"}, "WHEN_IDLE"
            except Exception as exc:
                is_cancel = is_task_cancelled_exception(exc)
                if name != "phone_look_screen":
                    await self._set_state(
                        AssistantState.EXECUTING_PHONE
                        if self._is_slow_brain_running()
                        else (AssistantState.LISTENING if is_cancel else prev_state),
                        reason="specialist_cancelled" if is_cancel else "specialist_error",
                    )
                if is_cancel:
                    return {"ok": False, "status": "cancelled", "error": "task_cancelled"}, "SILENT"
                return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}, "WHEN_IDLE"
            finally:
                self._active_direct_tokens.pop(tok_key, None)
                self._direct_actions_in_flight = max(0, self._direct_actions_in_flight - 1)

            await self._emit_ui("specialist_callback", cb.to_fast_brain_payload())

            if cb.need_confirm and isinstance(cb.confirmation, dict):
                self.vision.pause()
                await self._set_state(AssistantState.NEED_CONFIRM, reason=f"specialist_guard_blocked:{name}")
                await self._emit_ui("confirm_required", cb.confirmation)
                payload = cb.to_fast_brain_payload()
                conf = cb.confirmation
                payload["instruction"] = (
                    f"该操作（{conf.get('action_summary')}）触发了安全防护，请立刻口头向用户说明风险并询问是否确认；"
                    f"仅在用户明确同意后调用 phone_confirm_action(decision='approve', confirm_token='{conf.get('confirm_token')}')。"
                )
                return payload, "INTERRUPT"

            if cb.status == "cancelled":
                await self._set_state(
                    AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                    reason=f"specialist_cancelled:{name}",
                )
                return cb.to_fast_brain_payload(), "SILENT"

            await self._set_state(
                AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                reason=f"specialist_done:{name}",
            )

            raw_xy = cb.extra.get("tap_xy")
            tap_xy = (
                (int(raw_xy[0]), int(raw_xy[1]))
                if isinstance(raw_xy, (list, tuple)) and len(raw_xy) == 2
                else None
            )
            await self._push_specialist_raw_frame(raw_frame, reason=f"specialist:{name}", tap_xy=tap_xy)

            auto_silent = (
                not explicit_loud
                and (spoke_already or self._model_speaking or self._turn_saw_audio)
                and name == "phone_scroll"
                and cb.ok
                and not cb.extra.get("reached_boundary")
                and not cb.suggestion
            )
            return cb.to_fast_brain_payload(), ("SILENT" if (want_silent or auto_silent) else "WHEN_IDLE")
        finally:
            self._vision_end_action()

    async def _dispatch_direct_hand_eye_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        call_id: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Execute a direct `NON_BLOCKING` Live hand-eye action through `ActionGuard` + synchronous single-observe vision."""
        self.metrics["direct_tool_calls"] += 1
        raw_silent = args.get("silent")
        want_silent = bool(raw_silent) if raw_silent is not None else False
        explicit_loud = raw_silent is False
        spoke_already = bool(self._model_speaking or self._turn_saw_audio)

        # Defense-in-depth echo suppression:
        # 1) Exact duplicate swipe within 2.5s (legacy signature preserved for telemetry & tests)
        # 2) Any other mutating direct tool triggered solely by suspected acoustic self-echo!
        now_act = time.monotonic()
        if name == "phone_swipe":
            dir_sig = str(args.get("direction") or "").strip().lower()
            if dir_sig and self._last_direct_action_sig is not None:
                prev_ts, prev_name, prev_sig = self._last_direct_action_sig
                if (
                    prev_name == "phone_swipe"
                    and prev_sig == dir_sig
                    and (now_act - prev_ts) <= 2.5
                    and self._last_echo_mono > prev_ts
                    and self._last_genuine_user_mono <= prev_ts
                ):
                    self.metrics["echo_suppressed_actions"] += 1
                    return (
                        {
                            "ok": False,
                            "error": "duplicate_echo_suppressed",
                            "message": "Ignored suspected acoustic-echo duplicate swipe.",
                        },
                        "SILENT",
                    )
        if name != "phone_read_screen" and self._is_echo_triggered_ghost_action(name, now_act):
            self.metrics["echo_suppressed_actions"] += 1
            await self._emit_ui("echo_action_suppressed", {"tool": name})
            return (
                {
                    "ok": False,
                    "error": "echo_triggered_action_suppressed",
                    "message": "Ignored suspected acoustic-echo phone action.",
                },
                "SILENT",
            )
        if name != "phone_read_screen":
            self._abandon_pending_confirmation_for_new_action()
            await self._preempt_slow_brain_for_single_lane(f"preempted_by:{name}")

        prev_state = self._state
        tok = self.phone.create_cancel_token(f"direct:{name}")
        tok_key = call_id or tok.task_id
        # Hold vision action gate until after `_set_state()`, synchronous `push_raw_frame()`, and cooldown
        # so yielding UIEventBus broadcasts cannot wake `_adaptive_loop` prematurely for a duplicate dump.
        self._vision_begin_action()
        try:
            self._direct_actions_in_flight += 1
            self._active_direct_tokens[tok_key] = tok
            try:
                if name != "phone_read_screen":
                    await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"direct:{name}")
                if name == "phone_read_screen":
                    settle_sec: float | None = 0.0
                elif name == "phone_swipe":
                    settle_sec = self.config.vision.post_swipe_delay_sec
                elif name == "phone_open_app":
                    settle_sec = max(0.45, self.config.vision.post_swipe_delay_sec)
                elif name == "phone_type_text" and bool(args.get("submit", False)):
                    settle_sec = max(0.22, self.config.vision.post_action_delay_sec)
                else:
                    settle_sec = self.config.vision.post_action_delay_sec
                res = await self.phone.execute_direct_tool(
                    name,
                    args,
                    cancel_token=tok,
                    capture_post_screen=True,
                    post_settle_sec=settle_sec,
                    vision_max_width=self.config.vision.max_width,
                    vision_max_bytes=self.config.vision.max_jpeg_bytes,
                    include_raw_frame=True,
                )
            except Exception as exc:
                if name != "phone_read_screen":
                    await self._set_state(
                        AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else prev_state,
                        reason="direct_error",
                    )
                return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}, "WHEN_IDLE"
            finally:
                self._active_direct_tokens.pop(tok_key, None)
                self._direct_actions_in_flight = max(0, self._direct_actions_in_flight - 1)

            # ALWAYS strip binary raw frame before any JSON serialization into `toolResponse`
            raw_frame = res.pop("_raw_vision_frame", None)

            if res.get("need_confirm") and isinstance(res.get("confirmation"), dict):
                self.vision.pause()
                await self._set_state(AssistantState.NEED_CONFIRM, reason=f"direct_guard_blocked:{name}")
                await self._emit_ui("confirm_required", res["confirmation"])
                conf = res["confirmation"]
                res["instruction"] = (
                    f"该操作（{conf.get('action_summary')}）触发了安全防护，请立刻口头向用户说明风险并询问是否确认；"
                    f"仅在用户明确同意后调用 phone_confirm_action(decision='approve', confirm_token='{conf.get('confirm_token')}')。"
                )
                return res, "INTERRUPT"

            # Preserve `SPEAKING` (or current state) on read-only `phone_read_screen` which never entered EXECUTING_PHONE
            if name != "phone_read_screen":
                await self._set_state(
                    AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                    reason=f"direct_done:{name}",
                )

            raw_xy = res.get("tap_xy")
            tap_xy = (
                (int(raw_xy[0]), int(raw_xy[1]))
                if isinstance(raw_xy, (list, tuple)) and len(raw_xy) == 2
                else None
            )

            if raw_frame is not None:
                self.working_memory.update_screen_from_raw(raw_frame)
            elif isinstance(res.get("post_screen"), dict):
                self.working_memory.update_screen_from_summary(res.get("post_screen"))

            # Push the already-captured raw frame synchronously BEFORE returning `toolResponse` so Live's
            # visual eyes (JPEG + SoM + click-echo) and text eyes (`post_screen.elements`) stay 100% synced
            # with ZERO duplicate ADB UI dump!
            raw_suppressed = bool(
                raw_frame is not None and (raw_frame.get("flag_secure") or raw_frame.get("has_password"))
            )
            pushed_sync = False
            if raw_frame is not None and self.vision.is_running and not self.vision.is_paused:
                push_raw_fn = getattr(self.vision, "push_raw_frame", None)
                if callable(push_raw_fn):
                    pushed_sync = bool(
                        await push_raw_fn(
                            raw_frame,
                            annotate_som=True,
                            click_echo_xy=tap_xy,
                            reason=f"post_action:{name}",
                            force=True,
                        )
                    )
                    if pushed_sync:
                        self.metrics["sync_vision_pushes"] += 1

            # Auto-heal StaleElementError / ElementNotFoundError / coordinates_out_of_range
            if res.get("needs_frame_refresh"):
                if pushed_sync:
                    res["refreshed_frame_pushed"] = True
                elif raw_suppressed:
                    res["refreshed_frame_pushed"] = False
                elif self.vision.is_running:
                    pushed = await self.vision.push_now(force=True, annotate_som=True, reason=f"stale_refresh:{name}")
                    res["refreshed_frame_pushed"] = pushed
                self._consecutive_direct_failures += 1
                if self._consecutive_direct_failures >= 2:
                    res["escalation_hint"] = (
                        "连续多次直接操作未命中或越界，建议调用 delegate_deep_task 交给后台专家精确完成，"
                        "或先对照最新 post_screen.elements 核对目标。"
                    )
                return res, "WHEN_IDLE"

            if res.get("ok"):
                if name != "phone_read_screen":
                    sig_val = str(args.get("direction") or args.get("text") or args.get("ref") or "").strip().lower()
                    # Stamp action start time (`now_act`) so echoes arriving DURING swipe #1 are caught!
                    self._last_direct_action_sig = (now_act, name, sig_val)
                    if not pushed_sync and not raw_suppressed:
                        # Fallback for controllers/mocks without `observe()`: keep async Push-on-Change
                        self.vision.notify_action_completed(name, tap_xy=tap_xy)

                    if (bool(args.get("submit", False)) and res.get("submitted") is False) or res.get("needs_send_tap"):
                        self._consecutive_direct_failures += 1
                    elif res.get("screen_changed") is False and name in ("phone_tap", "phone_swipe"):
                        self._consecutive_direct_failures += 1
                    else:
                        self._consecutive_direct_failures = 0

                    if self._consecutive_direct_failures >= 2:
                        res["escalation_hint"] = (
                            "连续 2 次直接操作未达到预期效果，建议改用 delegate_deep_task 交给后台专家精确完成，"
                            "或先调用 phone_read_screen 核对控件。"
                        )

                if name == "phone_read_screen":
                    return res, "WHEN_IDLE"

                # Avoid duplicate confirmation speech on pure scroll/key gestures when model already spoke
                # AND the screen actually changed cleanly (never silence when stuck or escalating!).
                auto_silent = (
                    not explicit_loud
                    and (spoke_already or self._model_speaking or self._turn_saw_audio)
                    and name in ("phone_swipe", "phone_key")
                    and res.get("screen_changed") is not False
                    and not res.get("escalation_hint")
                )
                return res, ("SILENT" if (want_silent or auto_silent) else "WHEN_IDLE")

            if res.get("error") not in ("task_cancelled", "duplicate_echo_suppressed"):
                self._consecutive_direct_failures += 1
                if self._consecutive_direct_failures >= 2:
                    res["escalation_hint"] = (
                        "连续多次直接操作失败，建议改用 delegate_deep_task 交给后台专家精确完成。"
                    )
            return res, "WHEN_IDLE"
        finally:
            self._vision_end_action()

    async def _start_slow_brain_task(self, *, goal: str, complexity: str, call_id: str) -> dict[str, Any]:
        self._consecutive_direct_failures = 0
        self._abandon_pending_confirmation_for_new_action()
        # Enforce single-phone exclusivity: cancel & await in-flight direct/specialist tasks AND prior slow task (H2/H5)
        await self._preempt_direct_tasks_for_single_lane(f"preempted_by_slow:{goal[:24]}")
        await self._preempt_slow_brain_for_single_lane(f"preempted_by:{goal[:24]}")

        tok = self.phone.tasks.begin_task(f"slow:{goal[:32]}", preempt_current=True)
        self._slow_bg_call_id = call_id
        self._active_slow_goal = goal
        self._active_slow_task_id = tok.task_id
        self._clear_pending_slow_correction()
        context_text = self.working_memory.build_execution_context_text()
        self._slow_bg_task = asyncio.create_task(
            self._run_slow_brain_bg(goal=goal, complexity=complexity, cancel_token=tok, context_text=context_text),
            name=f"tspi-slow-{tok.task_id}",
        )
        await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"slow_task:{tok.task_id}")
        await self._emit_ui(
            "phone_task",
            {"task_id": tok.task_id, "status": "started", "goal": goal, "complexity": complexity},
        )
        cb = StructuredCallback(
            status="started",
            agent="task_agent",
            intent=goal,
            summary="已交给慢脑专家在后台规划执行，您可以继续和我聊天或随时打断。",
            current_view=self.working_memory.current_screen.short_label(),
            extra={
                "task_id": tok.task_id,
                "goal": goal,
                "complexity": complexity,
                "instruction": "后台专家已开始执行，请简短口头告知用户正在处理，不要编造尚未完成的结果。",
            },
        )
        return cb.to_fast_brain_payload()

    async def _run_slow_brain_bg(
        self,
        *,
        goal: str,
        complexity: str,
        cancel_token: Any,
        context_text: str = "",
    ) -> None:
        try:
            try:
                res = await self.slow_brain.run_task(
                    goal,
                    complexity=complexity,
                    cancel_token=cancel_token,
                    context_text=context_text,
                )
            except TypeError:
                # Backward compatibility with custom test doubles overriding `run_task(goal, complexity=..., cancel_token=...)`
                res = await self.slow_brain.run_task(goal, complexity=complexity, cancel_token=cancel_token)
        except asyncio.CancelledError:
            self.phone.tasks.finish_task(cancel_token, status="cancelled")
            await self._emit_ui("phone_task", {"task_id": cancel_token.task_id, "status": "cancelled", "goal": goal})
            raise
        except Exception as exc:
            self.phone.tasks.finish_task(cancel_token, status="failed", detail={"error": str(exc)})
            res = SlowBrainResult(
                status="failed",
                task_id=cancel_token.task_id,
                goal=goal,
                model=self.config.slow_brain.model_for_complexity(complexity),
                summary=f"后台任务异常：{exc}",
                steps=0,
                elapsed_ms=0.0,
                error=str(exc),
            )
        else:
            self.phone.tasks.finish_task(cancel_token, status=res.status, detail={"steps": res.steps})

        await self._handle_slow_brain_result(res)

    async def _run_slow_brain_resume_bg(self, *, pending: PendingConfirmation) -> None:
        tok = self.phone.tasks.begin_task(f"resume:{pending.goal[:28]}", preempt_current=True)
        await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"resume:{pending.task_id}")
        try:
            res = await self.slow_brain.resume_after_confirmation(pending.confirm_token, cancel_token=tok)
        except asyncio.CancelledError:
            self.phone.tasks.finish_task(tok, status="cancelled")
            raise
        except Exception as exc:
            self.phone.tasks.finish_task(tok, status="failed", detail={"error": str(exc)})
            res = SlowBrainResult(
                status="failed",
                task_id=pending.task_id or tok.task_id,
                goal=pending.goal,
                model="",
                summary=f"确认后恢复执行失败：{exc}",
                steps=0,
                elapsed_ms=0.0,
                error=str(exc),
            )
        else:
            self.phone.tasks.finish_task(tok, status=res.status, detail={"steps": res.steps})

        await self._handle_slow_brain_result(res)

    async def _handle_slow_brain_result(self, res: SlowBrainResult) -> None:
        self._touch_activity()
        await self._emit_ui("phone_task", res.as_dict())

        if res.status == "need_confirm" and res.confirmation is not None:
            self.vision.pause()
            conf_pub = res.confirmation.to_public_dict()
            await self._set_state(AssistantState.NEED_CONFIRM, reason="slow_brain_guard_blocked")
            await self._emit_ui("confirm_required", conf_pub)
            notice = (
                f"[系统通知·需要用户二次确认] 手机任务「{res.goal}」因安全防护已暂停。"
                f"敏感动作：{conf_pub['action_summary']}；风险原因：{', '.join(conf_pub['reasons'])}；"
                f"confirm_token={conf_pub['confirm_token']}（约 {conf_pub['expires_in_sec']} 秒内有效）。"
                "请立刻口头向用户说明并询问是否确认继续；仅在用户明确同意后调用 "
                f"phone_confirm_action(decision='approve', confirm_token='{conf_pub['confirm_token']}')，"
                "拒绝则调用 decision='deny'。"
            )
            await self._notify_live_background(notice)
            return

        cur_task = asyncio.current_task()
        other_slow_running = (
            self._slow_bg_task is not None
            and self._slow_bg_task is not cur_task
            and not self._slow_bg_task.done()
        )
        if not other_slow_running:
            self._active_slow_goal = ""
            self._active_slow_task_id = ""
            self._clear_pending_slow_correction()
        if self.is_session_active and not self._ending_session:
            if self.phone.pending_confirmation is None:
                self.vision.resume()
            if (
                self._state == AssistantState.EXECUTING_PHONE
                and not self._direct_action_in_flight
                and not other_slow_running
            ):
                await self._set_state(AssistantState.LISTENING, reason=f"slow_brain_{res.status}")
            if res.status != "cancelled":
                self.vision.notify_action_completed("slow_brain_done")

        self.working_memory.record_action(
            ActionRecord(
                agent="task_agent",
                intent=res.goal,
                status=res.status,
                what_changed=res.summary[:100],
                elapsed_ms=res.elapsed_ms,
            )
        )
        cb = StructuredCallback(
            status=res.status,
            agent="task_agent",
            intent=res.goal,
            summary=res.summary,
            current_view=self.working_memory.current_screen.short_label(),
            elapsed_ms=res.elapsed_ms,
            steps=res.steps,
        )
        await self._emit_ui("specialist_callback", cb.to_fast_brain_payload())
        if res.status in ("completed", "failed"):
            await self._notify_live_background(cb.to_bg_notice_text())

    def _can_deliver_bg_notice_now(self) -> bool:
        transport = self._transport
        if transport is None or not transport.is_connected:
            return False
        if self._ending_session or self._reconnecting:
            return False
        if self._model_speaking or self._awaiting_tool_followup:
            return False
        if self._state in (AssistantState.SPEAKING, AssistantState.THINKING):
            return False
        if time.monotonic() < self._user_speaking_until:
            return False
        return True

    async def _notify_live_background(self, text: str) -> None:
        if not text:
            return
        if not self._can_deliver_bg_notice_now():
            self._pending_bg_notices.append(text)
            if len(self._pending_bg_notices) > 8:
                self._pending_bg_notices = self._pending_bg_notices[-8:]
            await self._emit_ui("bg_notice_queued", {"pending": len(self._pending_bg_notices)})
            self._arm_bg_flush_timer()
            return
        await self._send_bg_notice_now(text)

    def _arm_bg_flush_timer(self) -> None:
        if self._bg_flush_task is not None and not self._bg_flush_task.done():
            return
        if self._user_speaking_until <= time.monotonic():
            return

        async def _delayed_flush() -> None:
            try:
                while True:
                    rem = self._user_speaking_until - time.monotonic()
                    if rem <= 0:
                        break
                    await asyncio.sleep(rem + 0.05)
                await self._flush_pending_bg_notices()
            except asyncio.CancelledError:
                raise

        self._bg_flush_task = asyncio.create_task(_delayed_flush(), name="tspi-live-bg-flush")

    async def _send_bg_notice_now(self, text: str) -> None:
        transport = self._transport
        if transport is None or not transport.is_connected or self._ending_session:
            return
        try:
            self._turn_sent_mono = time.perf_counter()
            self._turn_saw_audio = False
            await transport.send_text_turn(text, role="user", end_of_turn=True)
        except Exception:
            pass

    async def _flush_pending_bg_notices(self) -> None:
        if not self._pending_bg_notices or not self._can_deliver_bg_notice_now():
            return
        combined = "\n".join(self._pending_bg_notices)
        self._pending_bg_notices.clear()
        await self._send_bg_notice_now(combined)

    def _cancel_active_direct_tokens(self, reason: str) -> None:
        for tok in list(self._active_direct_tokens.values()):
            if hasattr(tok, "cancel"):
                tok.cancel(reason)

    def _clear_pending_confirmation(self) -> None:
        pending = self.phone.deny_confirmation()
        if pending is not None and pending.source == "slow_brain":
            self.slow_brain.discard_paused_task(pending.confirm_token)

    async def _reconnect_on_go_away(self, detail: dict[str, Any]) -> None:
        """Transparently reconnect Live WebSocket using `sessionResumption` handle upon `goAway`."""
        should_teardown = False
        should_flush_bg = False
        stale_new_transport: VoiceTransport | None = None

        # Phase 1: snapshot reconnect inputs under `_session_lock`, then release lock during network I/O
        # so `close_session()` / `shutdown()` is never blocked by a 15-30s connect timeout.
        async with self._session_lock:
            old_transport = self._transport
            handle = self._resumption_handle
            sys_prompt = self._active_sys_prompt
            tools = self._active_tools
            if old_transport is None or not handle or self._ending_session or self._stop_requested:
                self._reconnecting = False
                return
            self._reconnecting = True

        new_transport = self._transport_factory()
        try:
            await new_transport.connect(
                system_instruction=sys_prompt,
                tool_declarations=tools,
                resumption_handle=handle,
            )
        except asyncio.CancelledError:
            self._reconnecting = False
            try:
                await new_transport.close()
            except Exception:
                pass
            raise
        except Exception as exc:
            async with self._session_lock:
                self._reconnecting = False
                if self._transport is not old_transport:
                    return
                await self._emit_ui("session_error", {"error": f"go_away_resumption_failed: {exc}"})
                if (
                    old_transport is None
                    or not old_transport.is_connected
                    or (self._recv_task is not None and self._recv_task.done())
                ):
                    should_teardown = True
                else:
                    should_flush_bg = True
            if should_teardown:
                await self._finalize_session_teardown(reason="go_away_resumption_failed")
            elif should_flush_bg:
                await self._flush_pending_bg_notices()
            return

        # Phase 3: atomically swap transports if session is still alive and unchanged.
        async with self._session_lock:
            try:
                if self._stop_requested or self._ending_session or self._transport is not old_transport:
                    stale_new_transport = new_transport
                else:
                    old_recv = self._recv_task
                    old_cap = self._capture_task
                    was_speaking = self._model_speaking or self._state == AssistantState.SPEAKING

                    # Cancel & await old capture/recv BEFORE swapping transport & spawning new capture
                    # so `contextlib.aclosing` finishes reaping `pw-record` synchronously (H5 / R1-#1).
                    cur = asyncio.current_task()
                    for task in (old_cap, old_recv):
                        if task is not None and task is not cur and not task.done():
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                    await self.audio.stop_capture()

                    self._transport = new_transport
                    self.vision.rebind_transport(new_transport)
                    try:
                        await old_transport.close()
                    except Exception:
                        pass
                    if was_speaking:
                        await self.audio.flush_playback()

                    # Reset per-connection turn flags, transition out of SPEAKING/THINKING, & sync handle
                    self._resumption_handle = new_transport.latest_resumption_handle
                    self._awaiting_tool_followup = False
                    self._saw_post_tool_content = False
                    self._subturn_pending_seq = None
                    self._model_speaking = False
                    self._set_vision_speaking(False)
                    self._turn_saw_audio = False
                    self._last_audio_chunk_mono = 0.0
                    self._model_turn_audio_start_mono = 0.0

                    if self._state in (AssistantState.SPEAKING, AssistantState.THINKING):
                        next_state = (
                            AssistantState.NEED_CONFIRM
                            if self.phone.pending_confirmation is not None
                            else (
                                AssistantState.EXECUTING_PHONE
                                if (self._is_slow_brain_running() or self._direct_action_in_flight)
                                else AssistantState.LISTENING
                            )
                        )
                        await self._set_state(next_state, reason="go_away_resumed")

                    self._recv_task = asyncio.create_task(self._recv_loop(new_transport), name="tspi-live-recv")
                    if self._session_start_capture:
                        self._capture_task = asyncio.create_task(self._capture_loop(new_transport), name="tspi-live-capture")

                    self.metrics["resumptions_completed"] += 1
                    self._touch_activity()
                    should_flush_bg = True
                    await self._emit_ui(
                        "session_resumed",
                        {
                            "model": new_transport.active_model,
                            "go_away": detail,
                            "setup_elapsed_ms": getattr(new_transport, "setup_elapsed_ms", None),
                        },
                    )
            finally:
                self._reconnecting = False

        if stale_new_transport is not None:
            try:
                await stale_new_transport.close()
            except Exception:
                pass
        elif should_flush_bg:
            await self._flush_pending_bg_notices()

    async def _handle_tool_cancellation(self, cancelled_ids: tuple[str, ...]) -> None:
        await self._emit_ui("tool_call_cancellation", {"ids": list(cancelled_ids)})
        for cid in cancelled_ids:
            self._cancelled_call_ids.add(cid)
            tok = self._active_direct_tokens.get(cid)
            if tok is not None and hasattr(tok, "cancel"):
                tok.cancel("tool_call_cancellation")
        if self._slow_bg_call_id and self._slow_bg_call_id in cancelled_ids:
            await self.interrupt_all(reason="tool_call_cancellation")

    async def interrupt_all(self, *, reason: str = "user_interrupt") -> dict[str, Any]:
        """Preempt any in-flight phone task (<2ms) and flush outgoing TTS playback immediately."""
        self._direct_preempt_before_seq = max(self._direct_preempt_before_seq, self._tool_call_seq + 1)
        self._cancel_active_direct_tokens(reason)
        phone_res = self.phone.interrupt(reason=reason)
        dropped = await self.audio.flush_playback()
        if self._is_slow_brain_running() and self._slow_bg_task is not None:
            self._slow_bg_task.cancel()
        self._active_slow_goal = ""
        self._active_slow_task_id = ""
        self._clear_pending_slow_correction()
        self._clear_pending_confirmation()
        if not self._ending_session:
            self.vision.resume()
        self._model_speaking = False
        self._turn_saw_audio = False
        self._set_vision_speaking(False)
        await self._emit_ui("interrupted", {"reason": reason, "phone": phone_res, "dropped_audio_bytes": dropped})
        if self.is_session_active and not self._ending_session:
            await self._set_state(AssistantState.LISTENING, reason=f"interrupted:{reason}")
        return {"ok": True, "phone": phone_res, "dropped_audio_bytes": dropped}

    async def handle_confirmation(
        self,
        *,
        decision: str,
        confirm_token: str = "",
        call_id: str = "",
    ) -> dict[str, Any]:
        """Approve or deny a pending ActionGuard confirmation (strict single-use confirm_token)."""
        dec = (decision or "").strip().lower()
        if dec not in ("approve", "deny"):
            return {"ok": False, "error": "invalid_decision", "message": "decision must be 'approve' or 'deny'"}

        if dec == "deny":
            try:
                pending = self.phone.deny_confirmation(confirm_token)
            except ConfirmationError as exc:
                return {"ok": False, "error": exc.code, "message": str(exc)}
            if pending is not None and pending.source == "slow_brain":
                self.slow_brain.discard_paused_task(pending.confirm_token)
            self.vision.resume()
            await self._emit_ui("confirm_resolved", {"decision": "deny", "cancelled_action": pending.action_summary if pending else ""})
            if self.is_session_active and not self._ending_session:
                await self._set_state(AssistantState.LISTENING, reason="confirm_denied")
            return {"ok": True, "decision": "denied", "message": "已取消该敏感操作。"}

        # Approve: validate & atomically consume single-use token (keep vision paused until replay succeeds!)
        try:
            pending = self.phone.consume_confirmation(confirm_token)
        except ConfirmationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}

        await self._emit_ui("confirm_resolved", {"decision": "approve", "action_summary": pending.action_summary})

        if pending.source == "direct":
            await self._preempt_slow_brain_for_single_lane(f"preempted_by_confirm:{pending.replay_kind}")
            self._vision_begin_action()
            try:
                self._direct_actions_in_flight += 1
                tok = self.phone.create_cancel_token(f"confirm:{pending.replay_kind}")
                tok_key = call_id or tok.task_id
                self._active_direct_tokens[tok_key] = tok
                await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"confirm_replay_direct:{pending.replay_kind}")
                try:
                    res = await self.phone.execute_direct_tool(
                        pending.replay_kind,
                        pending.replay_args,
                        confirm_token=pending.confirm_token,
                        cancel_token=tok,
                        capture_post_screen=True,
                        vision_max_width=self.config.vision.max_width,
                        vision_max_bytes=self.config.vision.max_jpeg_bytes,
                        include_raw_frame=True,
                    )
                except Exception as exc:
                    if not self._ending_session:
                        self.vision.resume()
                        if self.is_session_active:
                            await self._set_state(
                                AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                                reason="confirm_replay_direct_error",
                            )
                    return {
                        "ok": False,
                        "decision": "approved_error",
                        "source": "direct",
                        "error": getattr(exc, "code", type(exc).__name__),
                        "message": str(exc),
                    }
                finally:
                    self._active_direct_tokens.pop(tok_key, None)
                    self._direct_actions_in_flight = max(0, self._direct_actions_in_flight - 1)

                raw_frame = res.pop("_raw_vision_frame", None)

                if res.get("need_confirm") and isinstance(res.get("confirmation"), dict):
                    self.vision.pause()
                    await self._set_state(AssistantState.NEED_CONFIRM, reason="confirm_replay_reblocked")
                    await self._emit_ui("confirm_required", res["confirmation"])
                    return {
                        "ok": False,
                        "need_confirm": True,
                        "decision": "approved_reblocked",
                        "source": "direct",
                        "confirmation": res["confirmation"],
                        "result": res,
                    }

                if not self._ending_session:
                    self.vision.resume()
                if self.is_session_active and not self._ending_session:
                    await self._set_state(
                        AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                        reason="confirm_direct_done",
                    )
                raw_xy = res.get("tap_xy")
                tap_xy = (
                    (int(raw_xy[0]), int(raw_xy[1]))
                    if isinstance(raw_xy, (list, tuple)) and len(raw_xy) == 2
                    else None
                )
                raw_suppressed = bool(
                    raw_frame is not None and (raw_frame.get("flag_secure") or raw_frame.get("has_password"))
                )
                pushed_sync = False
                if raw_frame is not None:
                    self.working_memory.update_screen_from_raw(raw_frame)
                elif isinstance(res.get("post_screen"), dict):
                    self.working_memory.update_screen_from_summary(res.get("post_screen"))
                if res.get("ok"):
                    self.working_memory.record_action(
                        ActionRecord(
                            agent="direct",
                            intent=f"confirm:{pending.replay_kind}",
                            status="completed",
                        )
                    )
                if raw_frame is not None and self.vision.is_running and not self.vision.is_paused and not self._ending_session:
                    push_raw_fn = getattr(self.vision, "push_raw_frame", None)
                    if callable(push_raw_fn):
                        pushed_sync = bool(
                            await push_raw_fn(
                                raw_frame,
                                annotate_som=True,
                                click_echo_xy=tap_xy,
                                reason=f"confirm_post_action:{pending.replay_kind}",
                                force=True,
                            )
                        )
                        if pushed_sync:
                            self.metrics["sync_vision_pushes"] += 1
                if res.get("needs_frame_refresh") and self.vision.is_running and not self._ending_session:
                    if pushed_sync:
                        res["refreshed_frame_pushed"] = True
                    elif raw_suppressed:
                        res["refreshed_frame_pushed"] = False
                    else:
                        pushed = await self.vision.push_now(
                            force=True,
                            annotate_som=True,
                            reason=f"confirm_stale_refresh:{pending.replay_kind}",
                        )
                        res["refreshed_frame_pushed"] = pushed
                if res.get("ok") and not pushed_sync and not raw_suppressed:
                    self.vision.notify_action_completed(pending.replay_kind, tap_xy=tap_xy)
                return {"ok": bool(res.get("ok", False)), "decision": "approved", "source": "direct", "result": res}
            finally:
                self._vision_end_action()

        if pending.source == "fastpath":
            await self._preempt_slow_brain_for_single_lane("preempted_by_confirm:fastpath")
            self._direct_actions_in_flight += 1
            tok = self.phone.create_cancel_token("confirm:fastpath")
            tok_key = call_id or tok.task_id
            self._active_direct_tokens[tok_key] = tok
            await self._set_state(AssistantState.EXECUTING_PHONE, reason="confirm_replay_fastpath")
            try:
                res = await self.phone.execute_fastpath(
                    str(pending.replay_args.get("command") or ""),
                    confirm_token=pending.confirm_token,
                    cancel_token=tok,
                )
            except Exception as exc:
                if not self._ending_session:
                    self.vision.resume()
                    if self.is_session_active:
                        await self._set_state(
                            AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                            reason="confirm_replay_fastpath_error",
                        )
                return {
                    "ok": False,
                    "decision": "approved_error",
                    "source": "fastpath",
                    "error": getattr(exc, "code", type(exc).__name__),
                    "message": str(exc),
                }
            finally:
                self._active_direct_tokens.pop(tok_key, None)
                self._direct_actions_in_flight = max(0, self._direct_actions_in_flight - 1)

            if res.get("need_confirm") and isinstance(res.get("confirmation"), dict):
                self.vision.pause()
                await self._set_state(AssistantState.NEED_CONFIRM, reason="confirm_fastpath_reblocked")
                await self._emit_ui("confirm_required", res["confirmation"])
                return {
                    "ok": False,
                    "need_confirm": True,
                    "decision": "approved_reblocked",
                    "source": "fastpath",
                    "confirmation": res["confirmation"],
                    "result": res,
                }

            if not self._ending_session:
                self.vision.resume()
            if self.is_session_active and not self._ending_session:
                await self._set_state(
                    AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                    reason="confirm_fastpath_done",
                )
            if res.get("executed"):
                self.vision.notify_action_completed("confirm_fastpath")
            return {"ok": bool(res.get("executed", False)), "decision": "approved", "source": "fastpath", "result": res}

        if pending.source == "slow_brain":
            await self._preempt_direct_tasks_for_single_lane("preempted_by_confirm_resume")
            await self._preempt_slow_brain_for_single_lane("preempted_by_confirm_resume")
            self._slow_bg_call_id = call_id or self._slow_bg_call_id
            self._active_slow_goal = pending.goal
            self._active_slow_task_id = pending.task_id
            self._clear_pending_slow_correction()
            self._slow_bg_task = asyncio.create_task(
                self._run_slow_brain_resume_bg(pending=pending),
                name=f"tspi-slow-resume-{pending.task_id}",
            )
            return {
                "ok": True,
                "decision": "approved",
                "source": "slow_brain",
                "task_id": pending.task_id,
                "status": "resumed",
                "message": "已确认并继续执行该操作。",
            }

        self.vision.resume()
        return {"ok": True, "decision": "approved", "source": pending.source}

    async def _finish_graceful_hangup(self, reason: str) -> None:
        """Wait for farewell turnComplete + playback drain, then cleanly disconnect back to SLEEP_KWS."""
        try:
            await asyncio.wait_for(
                self._farewell_turn_done.wait(),
                timeout=self.config.live.farewell_timeout_sec,
            )
        except asyncio.TimeoutError:
            pass
        await self.audio.drain_playback(timeout_sec=self.config.live.farewell_timeout_sec)
        self.metrics["farewell_completed"] = True
        await self.close_session(reason=f"end_voice_session:{reason}")

    async def _idle_watchdog_loop(self) -> None:
        timeout = max(0.2, float(self.config.live.idle_timeout_sec))
        poll = min(1.0, max(0.05, timeout / 4.0))
        try:
            while self.is_session_active and not self._ending_session:
                await asyncio.sleep(poll)
                if not self.is_session_active or self._ending_session:
                    break
                if self.phone.pending_confirmation is None:
                    if self.vision.is_paused:
                        self.vision.resume()
                    if self._state == AssistantState.NEED_CONFIRM:
                        # Confirmation TTL expired: resume Live Vision and exit NEED_CONFIRM cleanly (H3/M3)
                        await self._set_state(AssistantState.LISTENING, reason="confirm_expired")
                if self._is_slow_brain_running() or self._direct_action_in_flight:
                    self._touch_activity()
                    continue
                if (time.monotonic() - self._last_activity_mono) >= timeout:
                    await self._emit_ui("idle_timeout", {"idle_timeout_sec": timeout})
                    await self.close_session(reason="idle_timeout")
                    break
        except asyncio.CancelledError:
            raise

    async def close_session(self, *, reason: str = "client_sleep") -> None:
        """Close the active Live voice session and transition back to `SLEEP_KWS` standby."""
        self.metrics["last_close_reason"] = reason
        await self._finalize_session_teardown(reason=reason)

    async def _finalize_session_teardown(self, *, reason: str) -> None:
        async with self._session_lock:
            self._session_epoch += 1
            transport = self._transport
            self._transport = None
            self._ending_session = False
            self._reconnecting = False
            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._subturn_pending_seq = None
            self._model_speaking = False
            self._turn_saw_audio = False
            self._last_audio_chunk_mono = 0.0
            self._model_turn_audio_start_mono = 0.0
            self._last_user_speech_mono = 0.0
            self._last_tool_call_mono = 0.0
            self._set_vision_speaking(False)
            self._active_slow_goal = ""
            self._active_slow_task_id = ""
            self._clear_pending_slow_correction()
            self._action_tool_call_seq = 0
            self._nudged_slow_correction_keys.clear()
            self._direct_actions_in_flight = 0
            self._pending_bg_notices.clear()
            self._input_transcript_chunks.clear()
            self._echo_input_chunks.clear()
            self._pending_user_turn_frags.clear()
            self.working_memory.clear()
            self._user_speaking_until = 0.0

            cur = asyncio.current_task()
            # Cancel & await `_capture_task` BEFORE awaiting vision/bt teardown so `pw-record`
            # async-generator cleanup always completes before `close_session()` returns (R1-#1).
            cap_task = self._capture_task
            self._capture_task = None
            if cap_task is not None and cap_task is not cur and not cap_task.done():
                cap_task.cancel()
                await asyncio.gather(cap_task, return_exceptions=True)
            await self.audio.stop_capture()

            await self.vision.stop()
            if self.bt_audio is not None:
                await self.bt_audio.stop_monitor()
            self._clear_pending_confirmation()
            self._cancel_active_direct_tokens(f"session_closed:{reason}")

            for task in list(self._direct_tool_tasks):
                if task is not cur and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            self._direct_tool_tasks.clear()
            self._cancelled_call_ids.clear()
            self._active_direct_tokens.clear()

            for attr in ("_capture_task", "_watchdog_task", "_recv_task", "_farewell_task", "_reconnect_task", "_bg_flush_task"):
                task: asyncio.Task[None] | None = getattr(self, attr)
                setattr(self, attr, None)
                if task is not None and task is not cur and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

            if transport is not None:
                try:
                    await transport.close()
                except Exception:
                    pass

            if not self.metrics["farewell_completed"]:
                await self.audio.flush_playback()
            await self.audio.stop_playback()

            self._session_closed_evt.set()
            if self._state != AssistantState.SLEEP_KWS:
                await self._set_state(AssistantState.SLEEP_KWS, reason=reason)
            await self._emit_ui("session_closed", {"reason": reason})

    async def wait_session_closed(self, timeout_sec: float | None = None) -> bool:
        if timeout_sec is None:
            await self._session_closed_evt.wait()
            return True
        try:
            await asyncio.wait_for(self._session_closed_evt.wait(), timeout=timeout_sec)
            return True
        except asyncio.TimeoutError:
            return False

    async def handle_ui_command(self, cmd_obj: dict[str, Any]) -> dict[str, Any]:
        """Handle control commands arriving from the Local UI Event Bus."""
        cmd = str(cmd_obj.get("cmd") or "").strip().lower()
        if cmd == "wake":
            start_cap = bool(cmd_obj.get("start_capture", True))
            start_vis = cmd_obj.get("start_vision")
            await self.open_session(
                start_capture=start_cap,
                start_vision=(bool(start_vis) if start_vis is not None else None),
            )
            return {"ok": True, "state": self._state.value}
        if cmd == "sleep":
            reason = str(cmd_obj.get("reason") or "ui_sleep")
            await self.close_session(reason=reason)
            return {"ok": True, "state": self._state.value}
        if cmd == "interrupt":
            reason = str(cmd_obj.get("reason") or "ui_interrupt")
            return await self.interrupt_all(reason=reason)
        if cmd == "confirm_action":
            return await self.handle_confirmation(
                decision=str(cmd_obj.get("decision") or ""),
                confirm_token=str(cmd_obj.get("confirm_token") or ""),
            )
        if cmd == "send_text":
            txt = str(cmd_obj.get("text") or "").strip()
            if not txt:
                return {"ok": False, "error": "empty_text"}
            if not self.is_session_active:
                await self.open_session(start_capture=False)
            await self.send_text(txt)
            return {"ok": True, "sent": txt}
        return {"ok": False, "error": f"unknown_cmd:{cmd}"}

    async def shutdown(self) -> None:
        """Unconditional zero-residue shutdown of all subsystems."""
        self._stop_requested = True
        self._direct_preempt_before_seq = max(self._direct_preempt_before_seq, self._tool_call_seq + 1)
        self._cancel_active_direct_tokens("orchestrator_shutdown")
        self.phone.interrupt("orchestrator_shutdown")
        if self._slow_bg_task is not None and not self._slow_bg_task.done():
            self._slow_bg_task.cancel()
            await asyncio.gather(self._slow_bg_task, return_exceptions=True)
        self._slow_bg_task = None

        await self.close_session(reason="shutdown")
        if self.bt_audio is not None:
            await self.bt_audio.stop_monitor()
        await self.video_mux.close()
        await self.audio.close()
        self.wakeword.close()
        self.slow_brain.close()
        self.phone.close()
        await self.ui_bus.stop()
