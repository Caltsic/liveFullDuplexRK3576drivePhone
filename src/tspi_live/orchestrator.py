"""Dual-Brain Orchestrator: full-duplex Live Voice frontend + L0 FastPath + Helium Slow-Brain.

Connects:
- `VoiceTransport` (`GeminiLiveClient`, 16kHz in / 24kHz out)
- `AudioIO` (PipeWire BT HFP / ALSA / WAV / Null)
- `WakeWordDetector` (Manual / EnergyVAD / RKNN seam)
- `PhoneBridge` (in-process Stage-1 `tspi_phone` SDK, `< 2 ms` barge-in preemption, `ActionGuard` confirm state machine)
- `HeliumSlowBrain` (persistent Keep-Alive direct HTTP `gemini-helium-low/medium`)
- `LocalUIEventBus` (Unix socket / WS JSON state & control bus for 3.1-inch MIPI display)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from .audio_io import AudioIO, NullAudioIO, create_audio_io, pcm16_rms
from .config import AppConfig
from .events import AssistantState, PendingConfirmation, ToolCallItem, UIEvent, VoiceEvent
from .exceptions import ConfirmationError
from .phone_bridge import PhoneBridge
from .slow_brain import HeliumSlowBrain, SlowBrainResult
from .ui_bus import LocalUIEventBus
from .voice_transport import GeminiLiveClient, VoiceTransport
from .wakeword import ManualWakeWordDetector, WakeWordDetector

LIVE_VOICE_SYSTEM_INSTRUCTION = (
    "你是运行在立创·泰山派 RK3576 上的全双工语音手机助手，控制着通过 USB 连接的安卓手机。\n"
    "请使用简洁、自然、口语化的中文回复（1-2句话，避免冗长列举或 Markdown 符号）。\n"
    "工具使用原则：\n"
    "1) 简单直接的手机操作（返回、回桌面、调大/调小音量、静音、下一个/上一个视频、上下滑动、亮屏/锁屏、打开设置/微信/相机/蓝牙设置、下拉通知栏、双击点赞）"
    "优先调用 `phone_quick_action`，它能在百毫秒内直接完成。\n"
    "2) 查询电量、Wi-Fi、蓝牙、音量或当前前台应用，调用 `phone_get_status(include_sysinfo=true)`。\n"
    "3) 需要看屏幕、点击特定按钮、输入文字、搜索商品、发消息或多步操作的复杂任务，调用 `phone_run_task` 交由后台慢脑异步执行，"
    "立即口头简短告知用户「好的，正在帮你处理」，等系统自动回传完成通知后再播报结果。\n"
    "4) 用户说「停下/别动/取消/不要操作了」时，立刻调用 `phone_interrupt` 急停。\n"
    "5) 当系统通知某敏感/支付操作需要用户二次确认并给出 `confirm_token` 时，必须先口头向用户说明风险并征得明确同意，"
    "只有在用户明确同意后才能调用 `phone_confirm_action(decision='approve', confirm_token=...)`，"
    "若用户拒绝则调用 `decision='deny'`。绝不可擅自确认。\n"
    "6) 当用户明确道别或表示结束本次对话（如「拜拜/退下吧/结束了/再见/不用了」）时，调用 `end_voice_session`，"
    "收到工具响应后再说一句简短自然的道别语。"
)


def build_fast_brain_tool_declarations(*, include_camera: bool = False) -> list[dict[str, Any]]:
    """Preloaded compact function declarations for the Gemini Live fast brain."""
    decls: list[dict[str, Any]] = [
        {
            "name": "phone_quick_action",
            "description": (
                "Execute an immediate L0 deterministic smartphone command (<150ms): "
                "返回/回桌面/多任务/亮屏/锁屏/大声点/小声点/静音/下一首/上一个视频/下一个视频/上滑/下滑/双击点赞/下拉通知栏/打开设置/打开蓝牙设置/打开微信等。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "command": {
                        "type": "STRING",
                        "description": "Short Chinese or English L0 action command.",
                    },
                },
                "required": ["command"],
            },
        },
        {
            "name": "phone_get_status",
            "description": "Fast read-only phone status: screen on/off, lock state, current app, and optional battery/wifi/bt/volume.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "include_sysinfo": {
                        "type": "BOOLEAN",
                        "description": "Include battery percentage, Wi-Fi, Bluetooth, and media volume.",
                    },
                },
            },
        },
        {
            "name": "phone_run_task",
            "description": (
                "Start an asynchronous background slow-brain task for multi-step UI automation "
                "(observing screen, tapping UI elements, typing Chinese text, searching, messaging, navigating apps)."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "goal": {
                        "type": "STRING",
                        "description": "Clear natural-language goal for the background smartphone agent.",
                    },
                    "complexity": {
                        "type": "STRING",
                        "enum": ["normal", "complex"],
                        "description": "Use 'normal' (gemini-helium-low) by default, 'complex' (gemini-helium-medium) for multi-app verification.",
                    },
                },
                "required": ["goal"],
            },
        },
        {
            "name": "phone_interrupt",
            "description": "Emergency <2ms preemption of any running smartphone automation task.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "reason": {"type": "STRING", "description": "Short interrupt reason."},
                },
            },
        },
        {
            "name": "phone_confirm_action",
            "description": (
                "Approve or deny a paused sensitive/payment smartphone action ONLY AFTER explicitly asking the user aloud. "
                "Requires the exact single-use confirm_token from the system confirmation notice."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "decision": {"type": "STRING", "enum": ["approve", "deny"]},
                    "confirm_token": {"type": "STRING", "description": "Exact single-use confirm_token."},
                },
                "required": ["decision"],
            },
        },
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
            {
                "name": "camera_status",
                "description": "Check optional IMX415 camera module availability (does not power on camera).",
                "parameters": {"type": "OBJECT", "properties": {}},
            }
        )
    return decls


class DualBrainOrchestrator:
    """Persistent Stage-2 coordinator for full-duplex voice and dual-loop smartphone control."""

    def __init__(
        self,
        config: AppConfig,
        *,
        transport_factory: Callable[[], VoiceTransport] | None = None,
        audio_io: AudioIO | None = None,
        wakeword: WakeWordDetector | None = None,
        phone_bridge: PhoneBridge | None = None,
        slow_brain: HeliumSlowBrain | None = None,
        ui_bus: LocalUIEventBus | None = None,
        event_listener: Callable[[UIEvent], None] | None = None,
        speech_rms_threshold: float = 0.015,
    ) -> None:
        self.config = config
        self._transport_factory = transport_factory or (lambda: GeminiLiveClient(config.live))
        self.audio: AudioIO = audio_io if audio_io is not None else create_audio_io(config.audio)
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
        self.ui_bus: LocalUIEventBus = ui_bus if ui_bus is not None else LocalUIEventBus(
            config.ui_bus,
            runtime_dir=config.runtime_dir,
        )
        self.ui_bus.set_command_handler(self.handle_ui_command)
        self._event_listener = event_listener
        self._speech_rms_threshold = speech_rms_threshold

        self._loop: asyncio.AbstractEventLoop | None = None
        self._state: AssistantState = AssistantState.SLEEP_KWS
        self._transport: VoiceTransport | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._capture_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._farewell_task: asyncio.Task[None] | None = None
        self._slow_bg_task: asyncio.Task[None] | None = None
        self._slow_bg_call_id: str | None = None

        self._session_lock = asyncio.Lock()
        self._session_closed_evt = asyncio.Event()
        self._session_closed_evt.set()
        self._farewell_turn_done = asyncio.Event()
        self._ending_session = False
        self._awaiting_tool_followup = False
        self._saw_post_tool_content = False
        self._tool_response_sent_mono: float = 0.0
        self._last_activity_mono = time.monotonic()
        self._turn_sent_mono: float | None = None
        self._turn_saw_audio = False
        self._stop_requested = False

        # Observability counters (useful for diagnostics & automated verification)
        self.metrics: dict[str, Any] = {
            "sessions_started": 0,
            "first_audio_ms": None,
            "audio_bytes_received": 0,
            "audio_bytes_sent": 0,
            "tool_calls": 0,
            "barge_in_count": 0,
            "farewell_completed": False,
            "last_close_reason": "",
            "input_transcripts": [],
            "output_transcripts": [],
            "text_outputs": [],
        }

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
        system_instruction: str | None = None,
    ) -> None:
        """Connect to the Live Voice frontend and enter full-duplex `LISTENING` state."""
        async with self._session_lock:
            if self._transport is not None and self._transport.is_connected:
                return
            self._loop = asyncio.get_running_loop()
            self._ending_session = False
            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._tool_response_sent_mono = 0.0
            self._farewell_turn_done.clear()
            self._session_closed_evt.clear()
            self._turn_sent_mono = None
            self._turn_saw_audio = False
            self.metrics["farewell_completed"] = False

            transport = self._transport_factory()
            sys_prompt = (
                system_instruction
                if system_instruction is not None
                else (self.config.live.system_instruction or LIVE_VOICE_SYSTEM_INSTRUCTION)
            )
            tools = build_fast_brain_tool_declarations(include_camera=self.config.enable_camera)
            await transport.connect(system_instruction=sys_prompt, tool_declarations=tools)

            self._transport = transport
            self.metrics["sessions_started"] += 1
            self._touch_activity()

            await self._set_state(AssistantState.LISTENING, reason=f"connected:{transport.active_model}")
            await self._emit_ui(
                "session_started",
                {
                    "model": transport.active_model,
                    "setup_elapsed_ms": getattr(transport, "setup_elapsed_ms", None),
                },
            )

            self._recv_task = asyncio.create_task(self._recv_loop(transport), name="tspi-live-recv")
            if self.config.live.idle_timeout_sec > 0:
                self._watchdog_task = asyncio.create_task(self._idle_watchdog_loop(), name="tspi-live-idle")
            if start_capture:
                self._capture_task = asyncio.create_task(self._capture_loop(transport), name="tspi-live-capture")

    async def send_text(self, text: str) -> None:
        """Send a user text utterance into the active Live session."""
        if self._transport is None or not self._transport.is_connected:
            raise RuntimeError("No active Live voice session")
        if self._ending_session:
            return
        self._touch_activity()
        self._turn_sent_mono = time.perf_counter()
        self._turn_saw_audio = False
        await self._emit_ui("transcript", {"role": "user", "text": text, "final": True})
        await self._set_state(AssistantState.THINKING, reason="user_text_turn")
        await self._transport.send_text_turn(text, role="user", end_of_turn=True)

    async def _capture_loop(self, transport: VoiceTransport) -> None:
        try:
            async for frame in self.audio.capture_frames():
                if self._stop_requested or self._transport is not transport:
                    break
                if self._ending_session:
                    # Stop sending mic audio during farewell so room noise cannot interrupt goodbye
                    continue
                if pcm16_rms(frame) >= self._speech_rms_threshold:
                    self._touch_activity()
                await transport.send_audio_pcm16(frame)
                self.metrics["audio_bytes_sent"] += len(frame)
            if not self._ending_session and self._transport is transport and transport.is_connected:
                self._turn_sent_mono = time.perf_counter()
                self._turn_saw_audio = False
                await transport.send_audio_stream_end()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit_ui("audio_error", {"error": str(exc)})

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
            if self._ending_session:
                self._farewell_turn_done.set()
            if self._transport is transport:
                await self._finalize_session_teardown(reason=self.metrics["last_close_reason"] or "transport_closed")

    async def _handle_voice_event(self, transport: VoiceTransport, ev: VoiceEvent) -> None:
        if ev.kind == "usage":
            await self._emit_ui("usage", dict(ev.detail))
            return

        self._touch_activity()

        if ev.kind == "interrupted":
            self.metrics["barge_in_count"] += 1
            dropped = await self.audio.flush_playback()
            self._turn_saw_audio = False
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
            return

        if ev.kind == "input_transcript":
            self.metrics["input_transcripts"].append(ev.text)
            await self._emit_ui("transcript", {"role": "user", "text": ev.text, "final": bool(ev.detail.get("finished", False))})
            # Reactive L0 safety barge-in if user utters an unambiguous stop phrase while phone task runs
            if self._is_slow_brain_running() and self.phone.is_interrupt_utterance(ev.text):
                await self.interrupt_all(reason="asr_barge_in_stop")
            return

        if ev.kind == "audio":
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
            if not self._turn_saw_audio:
                self._turn_saw_audio = True
                if self._turn_sent_mono is not None:
                    self.metrics["first_audio_ms"] = round((time.perf_counter() - self._turn_sent_mono) * 1000.0, 2)
                if self._state != AssistantState.SPEAKING:
                    await self._set_state(AssistantState.SPEAKING, reason="model_audio_start")
            self.metrics["audio_bytes_received"] += len(ev.audio_pcm24k)
            await self.audio.play_chunk(ev.audio_pcm24k)
            return

        if ev.kind == "output_transcript":
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
            self.metrics["output_transcripts"].append(ev.text)
            await self._emit_ui("transcript", {"role": "assistant", "text": ev.text, "final": bool(ev.detail.get("finished", False))})
            return

        if ev.kind == "text":
            if self._awaiting_tool_followup:
                self._saw_post_tool_content = True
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
            if self._awaiting_tool_followup and not self._saw_post_tool_content:
                self._awaiting_tool_followup = False
                await self._emit_ui("subturn_complete", {"ending_session": self._ending_session})
                return

            self._awaiting_tool_followup = False
            self._saw_post_tool_content = False
            self._turn_saw_audio = False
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
            return

        if ev.kind == "go_away":
            await self._emit_ui("go_away", dict(ev.detail))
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

    async def _handle_tool_calls(self, transport: VoiceTransport, calls: tuple[ToolCallItem, ...]) -> None:
        responses: list[dict[str, Any]] = []
        end_reason: str | None = None

        for call in calls:
            self.metrics["tool_calls"] += 1
            await self._emit_ui("tool_call", {"call_id": call.call_id, "name": call.name, "args": call.args})
            res = await self._dispatch_single_tool(call)
            responses.append({"id": call.call_id, "name": call.name, "response": res})
            if call.name == "end_voice_session":
                end_reason = str(call.args.get("reason") or "user_goodbye")
                self._ending_session = True
                self._farewell_turn_done.clear()

        if transport.is_connected:
            self._awaiting_tool_followup = True
            self._saw_post_tool_content = False
            self._tool_response_sent_mono = time.monotonic()
            await transport.send_tool_responses(responses)

        if end_reason is not None and (self._farewell_task is None or self._farewell_task.done()):
            self._farewell_task = asyncio.create_task(
                self._finish_graceful_hangup(end_reason),
                name="tspi-live-farewell",
            )

    async def _dispatch_single_tool(self, call: ToolCallItem) -> dict[str, Any]:
        name = call.name
        args = call.args

        if name == "end_voice_session":
            reason = str(args.get("reason") or "user_goodbye")
            return {
                "ok": True,
                "closing": True,
                "reason": reason,
                "instruction": "请用一句简短自然的话向用户道别。",
            }

        if name == "phone_interrupt":
            reason = str(args.get("reason") or "voice_interrupt")
            return await self.interrupt_all(reason=reason)

        if name == "phone_get_status":
            try:
                include_sys = bool(args.get("include_sysinfo", False))
                return await self.phone.get_status(include_sysinfo=include_sys)
            except Exception as exc:
                return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}

        if name == "phone_quick_action":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return {"ok": False, "error": "empty_command"}
            prev_state = self._state
            await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"fastpath:{cmd}")
            try:
                res = await self.phone.execute_fastpath(cmd)
            except Exception as exc:
                await self._set_state(prev_state, reason="fastpath_error")
                return {"ok": False, "error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}

            if res.get("need_confirm") and isinstance(res.get("confirmation"), dict):
                await self._set_state(AssistantState.NEED_CONFIRM, reason="fastpath_guard_blocked")
                await self._emit_ui("confirm_required", res["confirmation"])
                return res

            await self._set_state(
                AssistantState.EXECUTING_PHONE if self._is_slow_brain_running() else AssistantState.LISTENING,
                reason="fastpath_done",
            )
            if not res.get("matched"):
                res["hint"] = "No L0 quick-action matched; call phone_run_task for multi-step UI operations."
            return res

        if name == "phone_run_task":
            goal = str(args.get("goal") or "").strip()
            complexity = str(args.get("complexity") or "normal").strip()
            if not goal:
                return {"ok": False, "error": "empty_goal"}
            return await self._start_slow_brain_task(goal=goal, complexity=complexity, call_id=call.call_id)

        if name == "phone_confirm_action":
            decision = str(args.get("decision") or "").strip().lower()
            token = str(args.get("confirm_token") or "").strip()
            return await self.handle_confirmation(decision=decision, confirm_token=token)

        if name == "camera_status":
            return {"ok": True, **self.phone.probe_optional_camera()}

        return {"ok": False, "error": f"unknown_tool:{name}"}

    async def _start_slow_brain_task(self, *, goal: str, complexity: str, call_id: str) -> dict[str, Any]:
        # Cancel any previous slow-brain background task before launching the new one
        if self._is_slow_brain_running():
            self.phone.interrupt(reason=f"preempted_by:{goal[:24]}")
            if self._slow_bg_task is not None:
                self._slow_bg_task.cancel()
                try:
                    await self._slow_bg_task
                except BaseException:
                    pass

        tok = self.phone.tasks.begin_task(f"slow:{goal[:32]}", preempt_current=True)
        self._slow_bg_call_id = call_id
        self._slow_bg_task = asyncio.create_task(
            self._run_slow_brain_bg(goal=goal, complexity=complexity, cancel_token=tok),
            name=f"tspi-slow-{tok.task_id}",
        )
        await self._set_state(AssistantState.EXECUTING_PHONE, reason=f"slow_task:{tok.task_id}")
        await self._emit_ui(
            "phone_task",
            {"task_id": tok.task_id, "status": "started", "goal": goal, "complexity": complexity},
        )
        return {
            "ok": True,
            "status": "started",
            "task_id": tok.task_id,
            "goal": goal,
            "complexity": complexity,
            "instruction": "后台慢脑已开始执行，请简短口头告知用户正在处理，不要编造尚未完成的结果。",
        }

    async def _run_slow_brain_bg(self, *, goal: str, complexity: str, cancel_token: Any) -> None:
        try:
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

        if self.is_session_active and not self._ending_session:
            if self._state == AssistantState.EXECUTING_PHONE:
                await self._set_state(AssistantState.LISTENING, reason=f"slow_brain_{res.status}")

        if res.status == "completed":
            notice = f"[系统通知·后台手机任务已完成] 目标：{res.goal}；结果：{res.summary}。请用一两句简短口语告知用户。"
            await self._notify_live_background(notice)
        elif res.status == "failed":
            notice = f"[系统通知·后台手机任务失败] 目标：{res.goal}；原因：{res.summary}。请简短告知用户。"
            await self._notify_live_background(notice)

    async def _notify_live_background(self, text: str) -> None:
        transport = self._transport
        if transport is None or not transport.is_connected or self._ending_session:
            return
        try:
            self._turn_sent_mono = time.perf_counter()
            self._turn_saw_audio = False
            await transport.send_text_turn(text, role="user", end_of_turn=True)
        except Exception:
            pass

    async def _handle_tool_cancellation(self, cancelled_ids: tuple[str, ...]) -> None:
        await self._emit_ui("tool_call_cancellation", {"ids": list(cancelled_ids)})
        if self._slow_bg_call_id and self._slow_bg_call_id in cancelled_ids:
            await self.interrupt_all(reason="tool_call_cancellation")

    async def interrupt_all(self, *, reason: str = "user_interrupt") -> dict[str, Any]:
        """Preempt any in-flight phone task (<2ms) and flush outgoing TTS playback immediately."""
        phone_res = self.phone.interrupt(reason=reason)
        dropped = await self.audio.flush_playback()
        if self._is_slow_brain_running() and self._slow_bg_task is not None:
            self._slow_bg_task.cancel()
        await self._emit_ui("interrupted", {"reason": reason, "phone": phone_res, "dropped_audio_bytes": dropped})
        if self.is_session_active and not self._ending_session:
            await self._set_state(AssistantState.LISTENING, reason=f"interrupted:{reason}")
        return {"ok": True, "phone": phone_res, "dropped_audio_bytes": dropped}

    async def handle_confirmation(self, *, decision: str, confirm_token: str = "") -> dict[str, Any]:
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
            await self._emit_ui("confirm_resolved", {"decision": "deny", "cancelled_action": pending.action_summary if pending else ""})
            if self.is_session_active and not self._ending_session:
                await self._set_state(AssistantState.LISTENING, reason="confirm_denied")
            return {"ok": True, "decision": "denied", "message": "已取消该敏感操作。"}

        # Approve: validate & atomically consume single-use token
        try:
            pending = self.phone.consume_confirmation(confirm_token)
        except ConfirmationError as exc:
            return {"ok": False, "error": exc.code, "message": str(exc)}

        await self._emit_ui("confirm_resolved", {"decision": "approve", "action_summary": pending.action_summary})

        if pending.source == "fastpath":
            await self._set_state(AssistantState.EXECUTING_PHONE, reason="confirm_replay_fastpath")
            try:
                res = await self.phone.execute_fastpath(
                    str(pending.replay_args.get("command") or ""),
                    confirm_token=pending.confirm_token,
                )
            finally:
                if self.is_session_active and not self._ending_session:
                    await self._set_state(AssistantState.LISTENING, reason="confirm_fastpath_done")
            return {"ok": True, "decision": "approved", "source": "fastpath", "result": res}

        if pending.source == "slow_brain":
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
                if self._is_slow_brain_running():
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
            transport = self._transport
            self._transport = None
            self._ending_session = False

            cur = asyncio.current_task()
            for attr in ("_capture_task", "_watchdog_task", "_recv_task", "_farewell_task"):
                task: asyncio.Task[None] | None = getattr(self, attr)
                setattr(self, attr, None)
                if task is not None and task is not cur and not task.done():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass

            if transport is not None:
                try:
                    await transport.close()
                except Exception:
                    pass

            if not self.metrics["farewell_completed"]:
                await self.audio.flush_playback()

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
            await self.open_session(start_capture=start_cap)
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
        self.phone.interrupt("orchestrator_shutdown")
        if self._slow_bg_task is not None and not self._slow_bg_task.done():
            self._slow_bg_task.cancel()
            try:
                await self._slow_bg_task
            except BaseException:
                pass
        self._slow_bg_task = None

        await self.close_session(reason="shutdown")
        await self.audio.close()
        self.wakeword.close()
        self.slow_brain.close()
        self.phone.close()
        await self.ui_bus.stop()
