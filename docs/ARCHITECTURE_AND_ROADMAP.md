# `tspi-live` Architecture & Roadmap — Decoupled Voice Copilot + Calibrated Execution Pipeline

This document locks the v0.2 engineering architecture for `liveFullDuplexRK3576drivePhone` (`tspi-live`) on the **LCSC TaishanPi 3M (RK3576, Debian 12 arm64, non-root `lckfb`)**.

---

## 1. Architectural Shift (PR #7): Decoupled Voice Copilot vs. Calibrated Execution Pipeline

Early live headset testing revealed that stuffing 13 low-level ADB coordinate tools, 26-element raw UI JSON payloads, and continuous 0.8 FPS frame polling (107 frames / 8 min) into `models/gemini-4-live` degraded both conversational intelligence and task execution:
- Raw screenshot floods evicted dialogue history from the sliding context window.
- Mixing real-time speech streaming with low-level coordinate calculation turned Fast Brain into a mechanical ADB relay that rarely escalated complex tasks to Helium.
- Hardcoded `280 ms` center-screen swipes overshot half-screen comment drawers (`y=40%..92%`).

**v0.2 decouples conversational intelligence from physical phone execution** while keeping sub-second reflexes where they matter:

```text
  Bluetooth HFP mSBC + 30ms WebRTC AEC         3.1" MIPI Screen / Local Clients
       (16kHz in / 24kHz out)                      (Unix Socket / Local WS)
                 │                                            ▲
                 ▼                                            │ JSON state & control
      ┌────────────────────┐                      ┌───────────┴────────────┐
      │ AudioIO & WakeWord │                      │    LocalUIEventBus     │
      │ (PipeWire/ALSA/WAV │                      │ SLEEP_KWS / LISTENING  │
      │  + RK3576 NPU KWS) │                      │ SPEAKING / THINKING    │
      └─────────┬──────────┘                      │ EXECUTING / CONFIRM    │
                │                                 └───────────▲────────────┘
                ▼                                             │
      ┌───────────────────────────────────────────────────────┴────────────┐
      │            DualBrainOrchestrator + SessionWorkingMemory            │
      │  - Full-duplex barge-in (`interrupted` + sliding ASR stop <2ms)    │
      │  - Full-tool self-echo guard + delayed BT HFP echo window (5.5s)   │
      │  - Strict event-driven Vision (0 FPS default, debounced 1-shot)    │
      │  - Single-phone mutex with <2ms cross-lane preemption              │
      └──────────┬──────────────────────┬───────────────────────┬──────────┘
                 │                      │                       │
      Voice Copilot (WSS)      Calibrated Specialists    Unified Planner & Deep
   models/gemini-4-live       (Single Execution Lane)      Task Specialist (HTTP)
   thinkingLevel=MINIMAL                │                 Keep-Alive TCP_NODELAY
   9 clean intent tools                 │                  gemini-helium-low/med
                 │                      ▼                       │
                 │        ┌──────────────────────────┐          │
                 ├───────►│ ScrollAgent (0-LLM fast  │          │
                 │        │ container/damped + Helium│          │
                 │        │ target verification)     │          │
                 │        ├──────────────────────────┤          │
                 ├───────►│ TapAgent (0-LLM reflex + │◄─────────┤
                 │        │ auto-escalate Helium     │          │
                 │        │ precision/long-press/    │          │
                 │        │ verified comment submit) │          │
                 │        └─────────────┬────────────┘          │
                 │                      │ StructuredCallback    │
                 │◄─────────────────────┴───────────────────────┘
                 │    (compact summary/diff/suggestion + 1 fresh frame)
                 ▼
      ┌────────────────────────────────────────────────────────────────────┐
      │                 PhoneBridge (in-process `tspi_phone` v0.3.0)       │
      │  ActionGuard mandatory human confirmation · <2ms cancel · zero-pip │
      └──────────────────────────────────┬─────────────────────────────────┘
                                         │ USB ADB (anti-emulator isolated)
                                         ▼
                          Physical Android Phone (RMX5090)
```

### Clean Role Separation
1. **Voice Copilot (`models/gemini-4-live`, `thinkingLevel="MINIMAL"`)**:
   - Freed from raw ADB coordinate rules, 26-element JSON dumps, and continuous frame spam.
   - Converses naturally with working memory, asks concise clarifying questions when ambiguous, offers next-step suggestions from structured callbacks, and routes intent cleanly across **9 intent-level tools**:
     `phone_quick_action`, `phone_quick_tap`, `phone_scroll`, `phone_interact`, `phone_execute_task`, `phone_look_screen`, `phone_interrupt`, `phone_confirm_action`, `end_voice_session`.
2. **Calibrated Specialists (`execution_agents.py`)**:
   - **`ScrollAgent`**: Auto-detects half-screen comment drawers (`bottom_sheet`), scrollable widgets, and blocking IME keyboards (auto-dismissing crowded IME instead of refusing), applies physics-damped timing (`650–760 ms` for `tiny`/`small`/direction reversals; `250 ms` for short-video `fling`), computes anchor item deltas (`0` LLM calls, `<0.5 s`), and escalates to Helium closed-loop verification when `target_description` or explicit verification is requested.
   - **`TapAgent`**: Fast `<1 s` deterministic local tap (`phone_quick_tap`, `0` LLM calls, with avatar & outbound-publish safety guards) that **seamlessly auto-escalates** to Helium precision grounding (`phone_interact`) whenever a target is ambiguous, missing, visual-only, long-press, or requires verified comment submission.
3. **Unified Planner & Deep Specialist (`HeliumSlowBrain`)**:
   - Single persistent HTTP/1.1 Keep-Alive connection (`gemini-helium-low` / `gemini-helium-medium`) receiving `[Session Working Memory]` + calibrated `phone_smart_scroll` alongside the full `tspi_phone v0.3.0` toolkit (`phone_plan`, `phone_scroll_find`, `phone_collect_list`, `phone_observe_roi`, `open_deeplink`, `observe_after="diff"`, `ui_epoch`).
   - Medium 2–3 step tasks plan and finish in 1–2 turns (zero chained multi-LLM handoff hops); complex tasks seamlessly continue into multi-step observe-act-verify loops with full `ActionGuard` pause/resume.
4. **Shared `SessionWorkingMemory` & `StructuredCallback` (`working_memory.py`)**:
   - Privacy-safe shared state (never retains `FLAG_SECURE` or password text) linking dialogue turns, screen views, scroll calibration, and compact high-signal execution callbacks.
5. **Cross-Boundary Hardware Extension Seams**:
   - **`VideoSourceMux`**: streams `PhoneScreenSource` by default while reserving a clean zero-coupling switch/peek slot for frozen `tspi-cam` (IMX415 zero-idle-power camera).
   - **`LocalUIEventBus`**: Unix Domain Socket NDJSON + optional localhost WebSocket for the 3.1-inch MIPI touchscreen.

---

## 2. Verified Real-Hardware Probe Facts (RK3576 + `RMX5090`)

All architecture thresholds are backed by real measurements as non-root `lckfb` on TaishanPi 3M against `live.aiourstory.top`, `api.aiourstory.top`, and `realme RMX5090` (Android 16, SDK 36, `tspi_phone v0.3.0`):

### Probe A/B/C — Live Video, Grounding & PipeWire HFP mSBC Audio
- **`realtimeInput.video` (`image/jpeg`)**: Stable with 0 errors; first-audio latency `752 ms` (`gemini-4-live`) and `928 ms` (`3.1-flash-live`); `NON_BLOCKING` + `scheduling` (`SILENT`/`WHEN_IDLE`/`INTERRUPT`) + `sessionResumption` verified.
- **Hot `TspiCtrl v2` capture**: `540px` Skia JPEG `93–95 ms`, full `observe` `231–298 ms`, leaf-only SoM + click-echo overlay `24.6 ms`.
- **PipeWire `0.3.65` + WirePlumber `0.4.13` + BlueZ `5.66` (`Arctis Nova 3P Wireless`)**:
  - Clock & WebRTC AEC aligned to `LCM(7.5 ms mSBC, 10.0 ms WebRTC) = 30.0 ms` (`quantum=1440`, `node.latency=480/16000`), `SCHED_FIFO 88` pinned to Cortex-A72 `cpu4-7`, `allowed-rates=[16000, 48000]`.
  - Omitting `--media-role Communication` on explicit `--target` + `node.dont-reconnect=true` only on persistent `tspi_aec_*` nodes gives `0` PipeWire warnings across 8-minute continuous full-duplex sessions, with automatic dead-eSCO HFP recovery (`4.5 s`).

### Probe D (Pre-PR #7) — Cloud Model Latency & `gemini-4-live` Thinking Levels
- **Keep-Alive `api.aiourstory.top` warm latencies (RK3576 → AWS Tokyo)**:
  - `gemini-helium-low`: **`2.62–3.11 s`** (UI-tree text, ~218 thought tokens), **`4.71–5.64 s`** (with 540px JPEG) — confirms why simple taps & simple scrolls MUST stay 0-LLM (`<0.5–1.0 s`) and why Planner + Deep Executor MUST share one Helium loop instead of chaining separate LLM hops.
  - `gemini-helium-medium`: **`3.66 s`** (UI-tree text), **`8.18 s`** (with 540px JPEG) — reserved for `complexity="complex"` deep recovery/cross-app tasks.
- **`models/gemini-4-live` `thinkingLevel="MINIMAL"` vs `"LOW"`**:
  - `LOW` desynchronized multi-turn `NON_BLOCKING` turns (dropped tool calls, cross-turn audio leakage, and closed the WebSocket).
  - **`MINIMAL` + clean intent-level tools (no 107-frame flood / no 13-tool ADB clutter)** achieved **`100%` accurate routing** (`phone_quick_tap` `854 ms`, `phone_scroll` `1157 ms`, `phone_execute_task` `1104 ms`), accurate multi-turn context recall (`1097 ms`), and `0` English thought leaks.

---

## 3. Evolution Roadmap

- **PR #1 (`b39c5aa`)**: Live Vision Skydive pilot, `PhoneScreenStreamer`, `tspi_phone v0.3.0` alignment (Merged).
- **PR #2 (`6e5a406`)**: Seamless Bluetooth HFP mSBC full-duplex audio & persistent pop-free `pw-play` barge-in (Merged).
- **PR #3 (`4d69d20`)**: Off-loop Pillow SoM, `SPEAKING`/action vision QoS gating, `cancel_token` preemption (Merged).
- **PR #4 (`8ada928`)**: RK3576 Tier-0 PipeWire tuning (`SCHED_FIFO 88`, A72 affinity) & Tier-1 stdlib audio/BT/WS QoS (Merged).
- **PR #5 (`ee9d5c2`)**: Hand-eye closed-loop grounding, 0–1000 grid, submit verification, PipeWire WebRTC AEC (Merged).
- **PR #6 (`74910fc`)**: 30 ms WebRTC AEC alignment, WirePlumber target routing, automatic dead-eSCO HFP recovery (Merged).
- **PR #7 (Current)**: Decoupled Voice Copilot + `SessionWorkingMemory` + `StructuredCallback` + Calibrated `ScrollAgent` & `TapAgent` + Unified Helium Planner/Executor + 0-FPS event-driven vision + Full-tool delayed-BT echo guard.
- **PR #8 (Planned)**: Tier-2 native C audio engine (`libpipewire-0.3` + `libsoxr.so.0` + Lock-Free SPSC + NetEQ-Lite + pitch PLC + WSOLA + `<0.5 ms` `pw_stream_flush` + 40 ms Soft Ducking).
- **PR #9 (Planned)**: RK3576 NPU (`librknnrt.so` + `.rknn`) low-power `SLEEP_KWS` wake-word standby loop + 600 ms pre-roll.
- **PR #10 (Planned)**: Physical-world vision crossover (`VideoSourceMux` ↔ `tspi-cam` IMX415) & 3.1-inch MIPI local UI frontend.

---

## 4. Repository Boundaries & Safety Bottom Lines

- **Never modify frozen Stage-1 `RK3576-ADBfastControlSmartPhone` (`v0.3.0`) or `imx415-cam` (`v0.3.0`)** unless a verified lower-layer defect is proven on real hardware.
- **Never disable or bypass `ActionGuard`**: fast reflexes, calibrated specialists, and Helium tasks all enforce mandatory human confirmation with single-use short-TTL `confirm_token`.
- **Zero-dependency core & strict secret isolation**: pure Python 3.10+ stdlib + `tspi_phone` (Pillow optional); credentials stay strictly in `0600` board `.env` files and are never committed or logged.
