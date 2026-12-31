# AGENTS.md — Development, Dual-Review & Live-Voice Hardware Bottom Lines

This repository (`liveFullDuplexRK3576drivePhone`, Python package `tspi_live`) implements **Stage 2**: a persistent, low-latency, full-duplex Live Voice + Slow-Brain Dual-Loop smartphone control system for the **LCSC TaishanPi 3M (RK3576, Debian 12 arm64, non-root user `lckfb`)**.

It connects a fast-brain full-duplex voice model (`models/gemini-4-live`, fallback `models/gemini-3.1-flash-live-preview`) with an in-process Stage-1 smartphone engine (`tspi_phone` public SDK) and a persistent direct-HTTP slow brain (`gemini-helium-low` / `gemini-helium-medium`), while exposing clean extension seams for Bluetooth HFP audio, RK3576 NPU wake-word (`librknnrt.so` / `/dev/dri/renderD129`), optional `tspi_cam`, and a 3.1-inch MIPI local UI screen.

---

## Mandatory Git & Dual-Thread PR Review Workflow

1. **Initial Baseline (`main`)**:
   - The Round 1 baseline implementation lives on `main`.
2. **All Subsequent Non-Trivial Changes (> ~few dozen lines)**:
   - **NEVER commit directly to `main`.**
   - Create a dedicated feature/fix/refactor branch from `main` (e.g. `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`), push it, and open a GitHub Pull Request against `main` via `gh pr create`.
3. **Mandatory Multi-Round Dual-Thread Adversarial Audit**:
   - **Stage 1 — Primary Adversarial Review (`Reviewer 1`)**:
     - Spawn a **brand-new, independent review thread using Gemini 4 Neon**.
     - Keep the brief concise, factual, and low-bias (hardware target, PR URL/number, scope summary, verification evidence — never dump persuasive rationale or long conversation history).
     - Audit `gh pr diff` and affected files for edge cases, secret hygiene, protocol correctness, concurrency/cancellation races, guardrails, decoupling, and real-hardware verification.
     - Fix every issue on the same PR branch until **`Reviewer 1` explicitly confirms zero remaining defects**. Do NOT merge yet.
   - **Stage 2 — Independent Second-Opinion Verification (`Reviewer 2`)**:
     - Spawn a **second brand-new, independent Gemini 4 Neon thread** with the same objective brief to perform an independent full re-audit from scratch.
     - Address every defect or objection until **both `Reviewer 1` and `Reviewer 2` explicitly confirm zero remaining objections**.
   - **Stage 3 — Final Squash Merge by `Reviewer 1`**:
     - **ONLY after `Reviewer 2` explicitly signs off**, instruct **`Reviewer 1`** to Squash-merge and close the PR (`gh pr merge <PR> --squash --delete-branch`).
   - **Fresh Threads Per PR**: Never reuse review threads across PRs.

---

## Stage-2 Voice, Hardware & Safety Bottom Lines

1. **Strict Secret Isolation (Zero Leakage)**:
   - Live API credentials live exclusively on the board at `/home/lckfb/.config/tspi-live/.env` (`0600`); slow-brain relay credentials live at `/home/lckfb/.gemini/antigravity-cli/.env` (`0600`).
   - **NEVER commit, hardcode, print, or log any token, API key, or auth header** (`TSPI_LIVE_TOKEN`, `GEMINI_API_KEY`, `X-TSPI-Token`, `x-goog-api-key`, `Authorization`) in code, tests, CLI output, UI Bus events, or exception traces.
2. **Persistent In-Process Runtime (Zero Per-Utterance CLI Spawn)**:
   - NEVER spawn `agy` or `tspi-phone` CLI subprocesses per voice turn (cold CLI boot + lazy MCP discovery + teardown wastes >11 s on RK3576).
   - Run as a **persistent Python `asyncio` process** with preloaded tool schemas, persistent HTTP/1.1 Keep-Alive slow-brain connections, and in-process `tspi_phone.PhoneController` / `FastPathRouter` / `TaskController`.
3. **Never Modify Stage-1 `tspi_phone` or Bypass `ActionGuard`**:
   - Interact with the smartphone strictly through `tspi_phone`'s public Python SDK (preserving anti-`emulator-5554` isolation and non-root `lckfb` execution).
   - **NEVER disable or auto-bypass `ActionGuard`.** When `GuardBlockedError` is raised on payment/banking/password/`FLAG_SECURE`/sensitive flows, pause execution, transition to `NEED_CONFIRM`, ask the human aloud (or via local UI bus), and replay ONLY with the single-use, short-TTL `confirm_token` after explicit user approval.
4. **Full-Duplex Barge-In & Graceful `end_voice_session` Protocol**:
   - On `serverContent.interrupted` or `toolCallCancellation`, immediately flush audio playback buffers and cancel matching in-flight phone work (`TaskController.interrupt()`, `< 2 ms`).
   - On `toolCall(end_voice_session)` (where `models/gemini-4-live` emits `audio_bytes=0` until `toolResponse` is sent), MUST send `toolResponse` → wait for farewell audio + `turnComplete` → drain audio playback queue → gracefully close WebSocket and return to `SLEEP_KWS`.
   - Always enforce a configurable idle/silence fallback timeout (default `60 s`) so forgotten sessions cannot burn quota indefinitely.
5. **Zero Leftover Processes, Sockets & Temp Files**:
   - On normal shutdown, `end_voice_session`, exception, or `SIGINT`/`SIGTERM`, unconditionally close WebSocket/HTTP connections, cancel active tasks, close `PhoneController(remove_auto_temps=True)`, terminate and reap any audio subprocesses (`pw-record`/`pw-play`/`arecord`/`aplay`, always spawned with `stdin=DEVNULL` or controlled pipe), and unlink local Unix socket files.
6. **Zero-Dependency Core & Clean Layer Decoupling**:
   - Core runtime (`tspi_live`) depends only on Python 3.10+ stdlib and `tspi_phone` (with `tspi_cam` strictly optional), running cleanly as non-root `lckfb` on Debian 12 RK3576 without requiring `pip`.
   - Keep `VoiceTransport`, `AudioIO`, `WakeWordDetector`, `PhoneBridge`, `HeliumSlowBrain`, and `UIEventBus` strictly decoupled behind clean interfaces so Bluetooth HFP, RK3576 NPU `.rknn` KWS, and the 3.1-inch MIPI UI plug in without rewriting orchestrator core logic.
7. **Real-Hardware Verification**:
   - Always run unit tests AND verify on the real TaishanPi RK3576 (as non-root `lckfb`) against `live.aiourstory.top`, `api.aiourstory.top`, and the physical Android phone (`RMX5090`) when modifying transport, orchestration, audio I/O, slow-brain execution, or guardrails.
