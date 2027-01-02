"""Persistent direct-HTTP Helium Slow-Brain (`gemini-helium-low` / `gemini-helium-medium`).

Architectural invariants:
- ZERO subprocess CLI spawning (`agy` / `tspi-phone`).
- Persistent HTTP/1.1 Keep-Alive connection to `https://api.aiourstory.top` (or configured base URL)
  with preloaded `tspi_phone` tool schemas and `TCP_NODELAY`.
- Instant `< 2 ms` cancellation: registers a socket-shutdown hook on `CancellationToken` so in-flight
  LLM HTTP calls abort immediately on voice barge-in.
- Preserves raw Gemini 3/4 model parts (including `thoughtSignature`) across multi-step tool loops
  and prunes older inline screenshots to keep latency and context budget tight.
- Clean `GuardBlockedError` pause & single-use `confirm_token` resume without losing task progress.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import select
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit

from .config import SlowBrainConfig
from .events import PendingConfirmation
from .exceptions import ConfirmationError, SlowBrainError
from .phone_bridge import (
    SLOW_BRAIN_TOOL_DECLARATIONS,
    PhoneBridge,
    is_guard_blocked_exception,
    is_task_cancelled_exception,
)

SLOW_BRAIN_SYSTEM_INSTRUCTION = (
    "You are the unified Android Task Planner & Multi-Step Execution Specialist running on TaishanPi RK3576. "
    "Control the connected physical Android phone strictly through the provided `tspi_phone` v0.3.0 tools.\n"
    "Rules:\n"
    "1) Read the injected `[Session Working Memory]` first so you continue seamlessly from what already happened "
    "without repeating completed steps.\n"
    "2) UI-tree first: call `phone_observe(include_screenshot=false)` by default; only request "
    "`include_screenshot=true` or `phone_observe_roi` when `ui.sparse == true`, `ui.text_omitted == true`, "
    "or visual inspection (images/icons/prices) is required.\n"
    "3) Plan efficiently in minimal turns: for 2-3 deterministic steps (e.g. dismiss keyboard -> close drawer -> swipe), "
    "emit ONE `phone_plan` or use high-leverage primitives (`phone_smart_scroll`, `phone_scroll_find`, "
    "`phone_collect_list`, `phone_app(action='open_deeplink'|'open_setting'|'launch')`).\n"
    "4) Use `phone_smart_scroll` (container-aware, damped, zero-inertia) instead of raw `phone_swipe` on lists and "
    "comment sheets; attach `observe_after='diff'` and `expected_epoch` on `#ref` taps to save turns and reject stale targets.\n"
    "5) Distinguish comment text from user avatars (`avatar`/`head`/`portrait`). Pass Chinese/Unicode directly to `phone_input`; "
    "if Enter does not submit a comment, tap the visible Send/发布 button and NEVER re-type text.\n"
    "6) Verify goal completion before returning a concise Chinese spoken summary (1-2 sentences, plain speech, no markdown).\n"
    "7) Never attempt to bypass payment, password, or sensitive-screen confirmations."
)


@dataclass(frozen=True)
class SlowBrainResult:
    """Structured outcome from a `HeliumSlowBrain` task execution or resumption."""

    status: str  # completed | need_confirm | cancelled | failed
    task_id: str
    goal: str
    model: str
    summary: str
    steps: int
    elapsed_ms: float
    confirmation: PendingConfirmation | None = None
    error: str = ""
    tool_trace: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "task_id": self.task_id,
            "goal": self.goal,
            "model": self.model,
            "summary": self.summary,
            "steps": self.steps,
            "elapsed_ms": self.elapsed_ms,
        }
        if self.confirmation is not None:
            out["confirmation"] = self.confirmation.to_public_dict()
        if self.error:
            out["error"] = self.error
        if self.tool_trace:
            out["tool_trace"] = list(self.tool_trace)
        return out


@dataclass
class _PausedSlowTask:
    """Saved multi-step slow-brain state awaiting a single-use `confirm_token`."""

    task_id: str
    goal: str
    model: str
    contents: list[dict[str, Any]]
    pending_calls: list[dict[str, Any]]  # remaining function calls in the interrupted model turn
    blocked_call_index: int
    completed_response_parts: list[dict[str, Any]]
    steps_done: int
    tool_trace: list[dict[str, Any]]
    started_mono: float
    confirm_token: str
    system_instruction: str = SLOW_BRAIN_SYSTEM_INSTRUCTION
    max_steps: int = 12


class KeepAliveGeminiHttpClient:
    """Thread-safe persistent HTTP/1.1 Keep-Alive client for Gemini `generateContent`."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_sec: float = 45.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise SlowBrainError(f"Invalid SlowBrain base_url: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._api_key = api_key
        self._timeout_sec = timeout_sec
        self._ssl_context = ssl_context or (ssl.create_default_context() if parsed.scheme == "https" else None)

        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self.connection_creations: int = 0
        self.request_count: int = 0

    def _new_conn(self) -> http.client.HTTPConnection:
        self.connection_creations += 1
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=self._timeout_sec,
                context=self._ssl_context,
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=self._timeout_sec)

    def _reset_conn_locked(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _abort_active_socket(self) -> None:
        conn = self._conn
        if conn is None:
            return
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    @staticmethod
    def _wait_readable_cancellable(sock: socket.socket, cancel_token: Any, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        while True:
            cancel_token.check()
            pending_fn = getattr(sock, "pending", None)
            if callable(pending_fn) and pending_fn() > 0:
                return
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Helium API response timed out")
            try:
                rlist, _, _ = select.select([sock], [], [], min(0.05, rem))
            except (OSError, ValueError):
                cancel_token.check()
                return
            if rlist:
                cancel_token.check()
                return

    def post_generate_content(
        self,
        model: str,
        payload: dict[str, Any],
        *,
        cancel_token: Any | None = None,
    ) -> dict[str, Any]:
        """POST `/v1beta/models/{model}:generateContent` over persistent Keep-Alive socket."""
        if cancel_token is not None:
            cancel_token.check()

        path = f"{self._base_path}/v1beta/models/{model}:generateContent"
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "User-Agent": "tspi-live/0.1",
            "x-goog-api-key": self._api_key,
        }

        hook_handle: int | None = None
        if cancel_token is not None and hasattr(cancel_token, "register_cancel_hook"):
            hook_handle = cancel_token.register_cancel_hook(self._abort_active_socket)

        try:
            with self._lock:
                for attempt in range(2):
                    if cancel_token is not None:
                        cancel_token.check()
                    if self._conn is None:
                        self._conn = self._new_conn()
                    conn = self._conn
                    try:
                        self.request_count += 1
                        conn.request("POST", path, body=body, headers=headers)
                        sock = getattr(conn, "sock", None)
                        if sock is not None:
                            try:
                                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            except OSError:
                                pass
                            if cancel_token is not None:
                                self._wait_readable_cancellable(sock, cancel_token, self._timeout_sec)
                        resp = conn.getresponse()
                        raw = resp.read()
                        status = resp.status
                        if status < 200 or status >= 300:
                            snippet = raw.decode("utf-8", errors="replace")[:300]
                            if status >= 500 or resp.will_close:
                                self._reset_conn_locked()
                            raise SlowBrainError(
                                f"Helium API HTTP {status} ({model}): {snippet}",
                                details={"http_status": status, "model": model},
                            )
                        if resp.will_close:
                            self._reset_conn_locked()
                        try:
                            data = json.loads(raw.decode("utf-8"))
                        except json.JSONDecodeError as exc:
                            raise SlowBrainError(f"Malformed JSON from Helium API ({model})") from exc
                        if not isinstance(data, dict):
                            raise SlowBrainError(f"Unexpected JSON type from Helium API ({model})")
                        return data
                    except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
                        self._reset_conn_locked()
                        if cancel_token is not None:
                            cancel_token.check()
                        if attempt == 0:
                            continue
                        raise SlowBrainError(f"Helium Keep-Alive connection dropped ({model})")
                    except OSError as exc:
                        self._reset_conn_locked()
                        if cancel_token is not None:
                            cancel_token.check()
                        raise SlowBrainError(f"Helium network error ({type(exc).__name__}): {exc}") from exc
                    except BaseException:
                        if cancel_token is not None and cancel_token.is_cancelled:
                            self._reset_conn_locked()
                        raise
            raise SlowBrainError(f"Helium request failed after retry ({model})")
        finally:
            if cancel_token is not None and hook_handle is not None and hasattr(cancel_token, "unregister_cancel_hook"):
                cancel_token.unregister_cancel_hook(hook_handle)

    def close(self) -> None:
        self._abort_active_socket()
        with self._lock:
            self._reset_conn_locked()


def _prune_old_inline_images(contents: list[dict[str, Any]], *, keep_latest: int = 2) -> None:
    """Keep at most `keep_latest` screenshot inlineData blobs in multi-step history to stay low-context."""
    image_locs: list[tuple[int, int]] = []
    for ci, msg in enumerate(contents):
        parts = msg.get("parts")
        if not isinstance(parts, list):
            continue
        for pi, part in enumerate(parts):
            if isinstance(part, dict) and "inlineData" in part:
                image_locs.append((ci, pi))
    excess = len(image_locs) - max(0, keep_latest)
    for ci, pi in image_locs[: max(0, excess)]:
        contents[ci]["parts"][pi] = {"text": "[previous screenshot pruned to save context]"}


def _extract_model_parts(response: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Extract raw model content (preserving `thoughtSignature`), functionCalls, and visible text."""
    candidates = response.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        raise SlowBrainError(f"Helium API returned no candidates: {str(response)[:240]}")
    content = candidates[0].get("content")
    if not isinstance(content, dict):
        raise SlowBrainError("Helium API candidate missing content")
    parts = content.get("parts") or []
    if not isinstance(parts, list):
        parts = []

    raw_content = {
        "role": str(content.get("role") or "model"),
        "parts": list(parts),
    }

    calls: list[dict[str, Any]] = []
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        fc = part.get("functionCall")
        if isinstance(fc, dict) and fc.get("name"):
            calls.append(
                {
                    "id": str(fc.get("id") or ""),
                    "name": str(fc["name"]),
                    "args": dict(fc.get("args") or {}) if isinstance(fc.get("args"), dict) else {},
                }
            )
            continue
        if part.get("thought") is True:
            continue
        txt = part.get("text")
        if isinstance(txt, str) and txt.strip():
            texts.append(txt.strip())

    return raw_content, calls, "\n".join(texts).strip()


class HeliumSlowBrain:
    """Persistent direct-HTTP slow-brain executor coordinating `gemini-helium` + `PhoneBridge`."""

    def __init__(
        self,
        config: SlowBrainConfig,
        phone_bridge: PhoneBridge,
        *,
        http_client: KeepAliveGeminiHttpClient | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.phone = phone_bridge
        self._http = http_client
        self._http_lock = threading.Lock()
        self._step_callback = step_callback
        self._paused_lock = threading.Lock()
        self._paused_tasks: dict[str, _PausedSlowTask] = {}

    def _get_http(self) -> KeepAliveGeminiHttpClient:
        if self._http is not None:
            return self._http
        with self._http_lock:
            if self._http is None:
                self._http = KeepAliveGeminiHttpClient(
                    self.config.base_url,
                    self.config.require_api_key(),
                    timeout_sec=self.config.request_timeout_sec,
                )
            return self._http

    def _emit_step(self, task_id: str, step: int, tool: str, status: str, detail: dict[str, Any] | None = None) -> None:
        if self._step_callback is None:
            return
        try:
            self._step_callback(
                {
                    "task_id": task_id,
                    "step": step,
                    "tool": tool,
                    "status": status,
                    "detail": dict(detail or {}),
                }
            )
        except Exception:
            pass

    def _build_request_body(
        self,
        contents: list[dict[str, Any]],
        *,
        system_instruction: str | None = None,
    ) -> dict[str, Any]:
        sys_txt = (system_instruction or "").strip() or SLOW_BRAIN_SYSTEM_INSTRUCTION
        return {
            "systemInstruction": {"parts": [{"text": sys_txt}]},
            "contents": contents,
            "tools": [{"functionDeclarations": SLOW_BRAIN_TOOL_DECLARATIONS}],
            "generationConfig": {"temperature": self.config.temperature},
        }

    def _run_loop_sync(
        self,
        *,
        task_id: str,
        goal: str,
        model: str,
        contents: list[dict[str, Any]],
        cancel_token: Any,
        steps_done: int = 0,
        tool_trace: list[dict[str, Any]] | None = None,
        started_mono: float | None = None,
        resume_calls: list[dict[str, Any]] | None = None,
        resume_start_idx: int = 0,
        resume_parts: list[dict[str, Any]] | None = None,
        resume_confirm_token: str | None = None,
        system_instruction: str | None = None,
        max_steps_override: int | None = None,
    ) -> SlowBrainResult:
        t0 = started_mono if started_mono is not None else time.monotonic()
        trace = list(tool_trace or [])
        http_client = self._get_http()
        steps = steps_done
        eff_sys = (system_instruction or "").strip() or SLOW_BRAIN_SYSTEM_INSTRUCTION
        eff_max_steps = max(1, int(max_steps_override)) if max_steps_override is not None else self.config.max_steps

        def _execute_tool_batch(
            calls: list[dict[str, Any]],
            start_idx: int,
            existing_parts: list[dict[str, Any]],
            first_confirm_token: str | None,
        ) -> SlowBrainResult | None:
            resp_parts = list(existing_parts)
            for idx in range(start_idx, len(calls)):
                cancel_token.check()
                call = calls[idx]
                fn_name = call["name"]
                fn_args = call["args"]
                use_tok = first_confirm_token if idx == start_idx else None

                self._emit_step(task_id, steps, fn_name, "running", {"args_keys": sorted(fn_args.keys())})
                t_tool = time.perf_counter()
                try:
                    tool_out, img = self.phone.execute_phone_tool_sync(
                        fn_name,
                        fn_args,
                        confirm_token=use_tok,
                        cancel_token=cancel_token,
                        screenshot_max_width=self.config.screenshot_max_width,
                        max_inline_image_bytes=self.config.max_inline_image_bytes,
                    )
                except Exception as exc:
                    if is_guard_blocked_exception(exc):
                        resume_calls_copy = [dict(c) for c in calls]
                        replay_fn_args = dict(fn_args)
                        if use_tok is None:
                            replay_fn_args.pop("_resume_step_index", None)
                            replay_fn_args.pop("_resume_tap_kwargs", None)
                            replay_fn_args.pop("_resume_swipe_kwargs", None)
                            resume_calls_copy[idx] = {**call, "args": replay_fn_args}
                        if fn_name == "phone_plan":
                            conf_dict = getattr(exc, "confirmation", {}) or {}
                            if isinstance(conf_dict, dict) and conf_dict.get("failed_step_index") is not None:
                                replay_fn_args["_resume_step_index"] = int(conf_dict["failed_step_index"])
                            resume_steps = getattr(exc, "_tspi_live_resume_steps", None)
                            if isinstance(resume_steps, list) and resume_steps:
                                replay_fn_args["steps"] = list(resume_steps)
                            resume_calls_copy[idx] = {**call, "args": replay_fn_args}
                        elif fn_name == "phone_app":
                            resume_app = getattr(exc, "_tspi_live_resume_app", None)
                            if isinstance(resume_app, str) and resume_app:
                                replay_fn_args["app"] = resume_app
                                resume_calls_copy[idx] = {**call, "args": replay_fn_args}
                        elif fn_name == "phone_scroll_find":
                            resume_tap_kw = getattr(exc, "_tspi_live_resume_tap_kwargs", None)
                            if isinstance(resume_tap_kw, dict) and resume_tap_kw:
                                replay_fn_args["_resume_tap_kwargs"] = dict(resume_tap_kw)
                                resume_calls_copy[idx] = {**call, "args": replay_fn_args}
                        elif fn_name == "phone_smart_scroll":
                            resume_swipe_kw = getattr(exc, "_tspi_live_resume_swipe_kwargs", None)
                            if isinstance(resume_swipe_kw, dict) and resume_swipe_kw:
                                replay_fn_args["_resume_swipe_kwargs"] = dict(resume_swipe_kw)
                                resume_calls_copy[idx] = {**call, "args": replay_fn_args}
                        pending = self.phone.register_guard_block(
                            exc,
                            source="slow_brain",
                            replay_kind=fn_name,
                            replay_args=replay_fn_args,
                            task_id=task_id,
                            goal=goal,
                        )
                        paused = _PausedSlowTask(
                            task_id=task_id,
                            goal=goal,
                            model=model,
                            contents=contents,
                            pending_calls=resume_calls_copy,
                            blocked_call_index=idx,
                            completed_response_parts=resp_parts,
                            steps_done=steps,
                            tool_trace=trace,
                            started_mono=t0,
                            confirm_token=pending.confirm_token,
                            system_instruction=eff_sys,
                            max_steps=eff_max_steps,
                        )
                        with self._paused_lock:
                            self._paused_tasks[pending.confirm_token] = paused
                        self._emit_step(task_id, steps, fn_name, "guard_blocked", pending.to_public_dict())
                        return SlowBrainResult(
                            status="need_confirm",
                            task_id=task_id,
                            goal=goal,
                            model=model,
                            summary=f"操作涉及敏感页面（{pending.action_summary}），需要您确认后才能继续。",
                            steps=steps,
                            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                            confirmation=pending,
                            tool_trace=tuple(trace),
                        )
                    if is_task_cancelled_exception(exc):
                        raise
                    tool_out = {
                        "ok": False,
                        "error": getattr(exc, "code", type(exc).__name__),
                        "message": str(exc),
                    }
                    img = None

                elapsed_tool = round((time.perf_counter() - t_tool) * 1000.0, 2)
                trace.append({"step": steps, "tool": fn_name, "ok": tool_out.get("ok", True), "elapsed_ms": elapsed_tool})
                self._emit_step(task_id, steps, fn_name, "done", {"elapsed_ms": elapsed_tool})

                fn_resp: dict[str, Any] = {"name": fn_name, "response": tool_out}
                if call.get("id"):
                    fn_resp["id"] = call["id"]
                resp_parts.append({"functionResponse": fn_resp})
                if img is not None:
                    mime, b64 = img
                    resp_parts.append({"inlineData": {"mimeType": mime, "data": b64}})

            contents.append({"role": "user", "parts": resp_parts})
            _prune_old_inline_images(contents, keep_latest=2)
            return None

        try:
            if resume_calls is not None:
                paused_res = _execute_tool_batch(
                    resume_calls,
                    resume_start_idx,
                    resume_parts or [],
                    resume_confirm_token,
                )
                if paused_res is not None:
                    return paused_res

            while steps < eff_max_steps:
                cancel_token.check()
                steps += 1
                self._emit_step(task_id, steps, "llm_plan", "running", {"model": model})
                resp = http_client.post_generate_content(
                    model,
                    self._build_request_body(contents, system_instruction=eff_sys),
                    cancel_token=cancel_token,
                )
                raw_content, calls, visible_text = _extract_model_parts(resp)
                contents.append(raw_content)

                if not calls:
                    summary = visible_text or "手机操作已完成。"
                    return SlowBrainResult(
                        status="completed",
                        task_id=task_id,
                        goal=goal,
                        model=model,
                        summary=summary,
                        steps=steps,
                        elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                        tool_trace=tuple(trace),
                    )

                paused_res = _execute_tool_batch(calls, 0, [], None)
                if paused_res is not None:
                    return paused_res

            return SlowBrainResult(
                status="failed",
                task_id=task_id,
                goal=goal,
                model=model,
                summary=f"任务在 {eff_max_steps} 步内未完成，已自动停止。",
                steps=steps,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                error="max_steps_exceeded",
                tool_trace=tuple(trace),
            )
        except Exception as exc:
            if is_task_cancelled_exception(exc) or cancel_token.is_cancelled:
                return SlowBrainResult(
                    status="cancelled",
                    task_id=task_id,
                    goal=goal,
                    model=model,
                    summary="已按您的要求立即停止手机操作。",
                    steps=steps,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=str(exc),
                    tool_trace=tuple(trace),
                )
            return SlowBrainResult(
                status="failed",
                task_id=task_id,
                goal=goal,
                model=model,
                summary=f"执行手机任务时遇到问题：{exc}",
                steps=steps,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                error=str(exc),
                tool_trace=tuple(trace),
            )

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
        """Execute a multi-step phone task synchronously (intended for worker thread via `run_task`)."""
        clean_goal = (goal or "").strip()
        if not clean_goal:
            raise ValueError("Slow-brain task goal must not be empty")
        model = self.config.model_for_complexity(complexity)
        owned_token = cancel_token is None
        tok = cancel_token if cancel_token is not None else self.phone.tasks.begin_task(f"slow:{clean_goal[:32]}")
        clean_ctx = (context_text or "").strip()
        user_prompt = f"{clean_ctx}\n\n[Task Goal]\n{clean_goal}" if clean_ctx else clean_goal
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        try:
            res = self._run_loop_sync(
                task_id=tok.task_id,
                goal=clean_goal,
                model=model,
                contents=contents,
                cancel_token=tok,
                system_instruction=system_instruction_override,
                max_steps_override=max_steps_override,
            )
            if owned_token:
                self.phone.tasks.finish_task(tok, status=res.status, detail={"steps": res.steps})
            return res
        except Exception:
            if owned_token:
                self.phone.tasks.finish_task(tok, status="failed")
            raise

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
        return await asyncio.to_thread(
            self.run_task_sync,
            goal,
            complexity=complexity,
            cancel_token=cancel_token,
            context_text=context_text,
            max_steps_override=max_steps_override,
            system_instruction_override=system_instruction_override,
        )

    def has_paused_task(self, confirm_token: str) -> bool:
        with self._paused_lock:
            return confirm_token in self._paused_tasks

    def discard_paused_task(self, confirm_token: str) -> bool:
        with self._paused_lock:
            return self._paused_tasks.pop(confirm_token, None) is not None

    def resume_after_confirmation_sync(
        self,
        confirm_token: str,
        *,
        cancel_token: Any | None = None,
    ) -> SlowBrainResult:
        """Resume a `GuardBlockedError`-paused slow-brain task using its single-use `confirm_token`."""
        with self._paused_lock:
            paused = self._paused_tasks.pop(confirm_token, None)
        if paused is None:
            raise ConfirmationError("No paused slow-brain task matches this confirm_token")
        owned_token = cancel_token is None
        tok = (
            cancel_token
            if cancel_token is not None
            else self.phone.tasks.begin_task(f"resume:{paused.goal[:28]}")
        )
        try:
            res = self._run_loop_sync(
                task_id=paused.task_id,
                goal=paused.goal,
                model=paused.model,
                contents=paused.contents,
                cancel_token=tok,
                steps_done=paused.steps_done,
                tool_trace=paused.tool_trace,
                started_mono=paused.started_mono,
                resume_calls=paused.pending_calls,
                resume_start_idx=paused.blocked_call_index,
                resume_parts=paused.completed_response_parts,
                resume_confirm_token=confirm_token,
                system_instruction=paused.system_instruction,
                max_steps_override=paused.max_steps,
            )
            if owned_token:
                self.phone.tasks.finish_task(tok, status=res.status, detail={"steps": res.steps})
            return res
        except Exception:
            if owned_token:
                self.phone.tasks.finish_task(tok, status="failed")
            raise

    async def resume_after_confirmation(
        self,
        confirm_token: str,
        *,
        cancel_token: Any | None = None,
    ) -> SlowBrainResult:
        return await asyncio.to_thread(
            self.resume_after_confirmation_sync,
            confirm_token,
            cancel_token=cancel_token,
        )

    def close(self) -> None:
        with self._paused_lock:
            self._paused_tasks.clear()
        with self._http_lock:
            if self._http is not None:
                self._http.close()
                self._http = None
