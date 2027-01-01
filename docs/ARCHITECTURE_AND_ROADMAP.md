# `tspi-live` Architecture & Roadmap — Smartphone Skydive on TaishanPi RK3576

This document locks the core engineering direction for `liveFullDuplexRK3576drivePhone` (`tspi-live`): delivering an **OpenAI Skydive-class native full-duplex audio + live vision smartphone control experience** on the **LCSC TaishanPi 3M (RK3576, Debian 12 arm64, non-root `lckfb`)**.

---

## 1. Paradigm Shift: Inverted Master/Worker Split

Instead of a blind voice front-end forwarding every UI step to a multi-second turn-based background RPA loop, `tspi-live` gives the native full-duplex voice model **live eyes and direct hands**:

```text
  Bluetooth HFP / ES8388 / WAV               3.1" MIPI Screen / Local Clients
      (16kHz in / 24kHz out)                     (Unix Socket / Local WS)
                │                                           ▲
                ▼                                           │ JSON state & control
     ┌────────────────────┐                     ┌───────────┴────────────┐
     │ AudioIO & WakeWord │                     │    LocalUIEventBus     │
     │ (PipeWire/ALSA/WAV │                     │ SLEEP_KWS / LISTENING  │
     │  + RK3576 NPU KWS) │                     │ SPEAKING / THINKING    │
     └─────────┬──────────┘                     │ EXECUTING / CONFIRM    │
               │                                └───────────▲────────────┘
               ▼                                            │
     ┌──────────────────────────────────────────────────────┴────────────┐
     │                       DualBrainOrchestrator                       │
     │  - Full-duplex barge-in (`interrupted` / sliding ASR stop <2ms)   │
     │  - Queued background notices (no mid-turn collision)              │
     │  - `goAway` transparent reconnect via `sessionResumption` handle  │
     │  - Graceful `end_voice_session` (toolResponse -> farewell -> end) │
     └───────────┬─────────────────────┬──────────────────────┬──────────┘
                 │                     │                      │
       Fast Brain (WSS)        Live Vision Stream      Unattended Deep Tasks
    (Audio + Video + Tools)   (Event-Driven 0..2 FPS)   (HTTP/1.1 Keep-Alive)
                 ▼                     ▼                      ▼
     ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────────┐
     │ GeminiLiveClient  │◄──┤PhoneScreenStreamer│   │    HeliumSlowBrain    │
     │ gemini-4-live     │   │  VideoSourceMux   │   │ gemini-helium-low/med │
     │ NON_BLOCKING +    │   │  Phone ↔ tspi-cam │   │ UI-tree first +       │
     │ SILENT/WHEN_IDLE/ │   │  Leaf SoM + Echo  │   │ observe_after='diff', │
     │ INTERRUPT +       │   │  FLAG_SECURE gate │   │ plan/scroll/collect/  │
     │ sessionResumption │   └─────────┬─────────┘   │ observe_roi/deeplink  │
     └─────────┬─────────┘             │             └──────────┬────────────┘
               │ Direct Hand-Eye       │                        │
               │ Primitives (85%)      │                        │
               ▼                       ▼                        ▼
     ┌───────────────────────────────────────────────────────────────────┐
     │                 PhoneBridge (in-process `tspi_phone` v0.3.0)      │
     │  Hybrid tap(text/ref/x,y) · swipe · type_text · key · open_app ·  │
     │  scroll_find · ActionGuard mandatory human confirmation · <2ms    │
     └─────────────────────────────────┬─────────────────────────────────┘
                                       │ USB ADB (anti-emulator isolated)
                                       ▼
                        Physical Android Phone (RMX5090)
```

### Primary Pilot vs. Background Specialist
1. **Primary Pilot — `models/gemini-4-live` (fallback `models/gemini-3.1-flash-live-preview`)**:
   - Continuously sees the phone screen through **event-driven `realtimeInput.video` (`image/jpeg`)**.
   - Directly handles **~85% of everyday interactions** (seeing the screen, tapping buttons, scrolling feeds, typing Chinese text, navigating apps, live mid-action steering) via thin `NON_BLOCKING` hand-eye primitives (`phone_tap`, `phone_swipe`, `phone_type_text`, `phone_key`, `phone_open_app`, `phone_scroll_find`, `phone_get_status`, `phone_interrupt`, `phone_confirm_action`, `end_voice_session`).
   - Every mutating action passes strictly through Stage-1 `ActionGuard`; payment, banking, password, and `FLAG_SECURE` actions pause into `NEED_CONFIRM` and require explicit human approval with a single-use `confirm_token`.
2. **Unattended Deep Batch Specialist — `HeliumSlowBrain` (`gemini-helium-low` / `gemini-helium-medium`)**:
   - Invoked asynchronously on demand via `delegate_deep_task` for multi-page collection, comparison, or complex structured workflows.
   - Fully leverages `tspi_phone v0.3.0` high-leverage primitives: **UI-tree first** (`phone_observe(include_screenshot=false)`, escalating to screenshot or `phone_observe_roi` only on `sparse` / `text_omitted`), atomic `observe_after="diff"`, `expected_epoch` (`ui_epoch`), `phone_plan`, `phone_scroll_find`, `phone_collect_list`, and allowlisted `open_deeplink`.
3. **Cross-Boundary Hardware Extension Seams**:
   - **`VideoSourceMux`**: streams `PhoneScreenSource` by default while reserving a clean zero-coupling switch/peek slot for the frozen `tspi-cam` IMX415 zero-idle-power camera (PR #4: peek real-world object → switch back to phone search → camera powers down to 0 mA).
   - **`LocalUIEventBus`**: Unix Domain Socket NDJSON + optional localhost WebSocket broadcasting live state, transcripts, vision status, and confirmation/emergency-stop controls for the 3.1-inch MIPI touchscreen (PR #4).

---

## 2. Verified Real-Hardware Probe Facts (RK3576 + `RMX5090`)

Before writing PR #1, protocol and real-device probes were executed as non-root `lckfb` on TaishanPi 3M against `live.aiourstory.top` and `realme RMX5090` (Android 16, SDK 36, `tspi_phone v0.3.0`):

### Probe A — Live Video, `NON_BLOCKING`, `scheduling`, & `sessionResumption`
- **`realtimeInput.video` (`image/jpeg`)**: Stable with 0 errors on both `models/gemini-4-live` and `models/gemini-3.1-flash-live-preview`. First-audio latency on latest streamed `540×1187` frame: **`752.2 ms`** (`gemini-4-live`) and **`927.5 ms`** (`3.1-flash-live`).
- **Per-frame token cost**: ~**`81 image tokens/frame`** on `gemini-4-live` default resolution (~`525 tok/frame` at `MEDIA_RESOLUTION_HIGH`), and ~**`30 image tokens/frame`** on `3.1-flash-live`.
- **`NON_BLOCKING` & `scheduling`**: Accepted natively on both models with zero `1007` errors (`toolCall` latency as low as `514.9 ms`). `scheduling: "SILENT"` suppresses unwanted chatter cleanly; `WHEN_IDLE` and `INTERRUPT` work cleanly when every `call_id` in a `functionCalls` batch receives a matching `functionResponse`.
- **`thinkingConfig`**: `models/gemini-4-live` rejects `thinkingBudget` (`1007`), and natively accepts **`thinkingLevel: "MINIMAL"` / `"LOW"`**. `mediaResolution` (`MEDIA_RESOLUTION_MEDIUM` / `HIGH`) is also natively supported.
- **`contextWindowCompression` + `sessionResumption`**: Both `slidingWindow: {}` and `sessionResumption: {}` succeed; server emits `sessionResumptionUpdate.newHandle` (`resumable: true`), and reconnecting with `sessionResumption: {"handle": newHandle}` preserves conversation memory end-to-end.

### Probe B / B2 — Real `RMX5090` SoM Hand-Eye Grounding & Latency
- **Hot capture on RK3576**:
  - `TspiCtrl v2` pure `540px` Skia JPEG (`ctrl.screenshot`): **`92.9–94.7 ms`** (~`46 KiB`).
  - Full `ctrl.observe(include_screenshot=True, max_width=540)`: **`231–298 ms`** (~`63–76 KiB`).
  - Fast RGB leaf-only SoM + localized `52×52` alpha click-echo ring (skipping `>60%` viewport containers, right-aligning wide-row badges so Chinese text is never covered): **`24.6 ms`** total including JPEG decode/re-encode (`< 6 ms` pure draw).
- **Grounding accuracy breakthrough**:
  - Pure visual `tap(ref)` alone suffers badge misreads at 81 tok/frame (`0/1` with 6px default font, `0/2` with container-cluttered left badges) and triggers `StaleElementError` loops after 120Hz fling inertia unless frames auto-refresh.
  - **Hybrid `tap(text / ref / normalized x,y)` + leaf-only right-aligned SoM + `thinkingLevel: MINIMAL`** achieved **`4/4 (100%)` first-shot hit rate** across real Android Settings navigation (tap Bluetooth → visual verify & back → swipe down → tap Battery, hitting both `text="电池"` and exact `ref=8` on the first shot!), with prompt-to-tap completion in **`1.49–1.56 s`** and `toolResponse` decoupled from async `+120 ms` (`+420 ms` post-swipe) Push-on-Change frame delivery.
- **Privacy / `FLAG_SECURE` video gate**: `PhoneScreenSource` suppresses video frames whenever `state.flag_secure`, `ui.has_password_field()`, or `ImeState.is_password_input` is active so sensitive/password windows are never streamed to the cloud model.

### Probe C — TaishanPi PipeWire `0.3.65` + Bluetooth HFP mSBC (`Arctis Nova 3P Wireless`)
- **BlueZ + PipeWire Profile Lock**: Switching `bluez_card.20_AF_1B_4D_42_DC` to `headset-head-unit-msbc` (16 kHz wideband full-duplex) via `wpctl set-profile` succeeded in `1.25 s`, exposing paired `bluez_output.*` (`msbc`) and `bluez_input.*` (`msbc`) nodes.
- **PipeWire `0.3.65` CLI Compatibility**: Debian 12 `pw-play`/`pw-record` reject `--raw` (`unrecognized option '--raw'`) and stream raw PCM16 natively on `-`, whereas PipeWire 1.x requires `--raw`; `detect_pw_cat_supports_raw()` auto-detects support at runtime.
- **Full-Duplex Persistent Keep-Open**: Initial HFP SCO link activation takes `~609.5 ms`, while steady-state 40 ms capture averages `41.4 ms` (`--media-role Communication --latency 40ms`) with zero profile flip back to A2DP — proving persistent `pw-play` keepalive + paced 40 ms writes + 5 ms cosine fade-out barge-in eliminates per-turn SCO pops and warm-up stalls.

---

## 3. Four-PR Evolution Roadmap

- **PR #1 — Live Eyes + Direct Hand-Eye Pilot + `tspi_phone v0.3.0` Alignment (Merged: `b39c5aa`)**
  - Upgrade `voice_transport.py` / `config.py` / `events.py`: `realtimeInput.video`, `NON_BLOCKING` + `scheduling` (`SILENT`/`WHEN_IDLE`/`INTERRUPT`) with automatic `1007` compat downgrade, `thinkingLevel`, optional `mediaResolution`, `contextWindowCompression`, and `sessionResumption` + `goAway` reconnect.
  - Add `vision_stream.py`: `VideoSource` / `VideoSourceMux` abstraction, event-driven `PhoneScreenStreamer` (`0 FPS` idle → `1–2 FPS` active → `+120 ms`/`+420 ms` async Push-on-Change), fast RGB leaf-only SoM + click-echo ring, perceptual/content-region frame dedup, and `FLAG_SECURE`/password suppression.
  - Invert `DualBrainOrchestrator` master/worker split: give Live direct `NON_BLOCKING` hand-eye primitives (`phone_tap`, `phone_swipe`, `phone_type_text`, `phone_key`, `phone_open_app`, `phone_scroll_find`) with full `ActionGuard` confirmation flow and `StaleElementError` auto frame refresh; upgrade `PhoneBridge` & `HeliumSlowBrain` to `tspi_phone v0.3.0` (`observe_after="diff"`, `ui_epoch`, `phone_plan`, `phone_scroll_find`, `phone_collect_list`, `phone_observe_roi`, `open_deeplink`, UI-tree first).
  - Fix Round 1 baseline hygiene: `pyproject.toml` `pythonpath = ["src"]`, zero `pyflakes` warnings, sliding `input_transcript` buffer for fragmented ASR emergency stop, and queued background notices to prevent mid-turn collisions.
- **PR #2 — Seamless Bluetooth HFP Full-Duplex Audio & Live Steering (Current)**
  - Add `bluetooth_audio.py` (`BluetoothAudioManager`) for PipeWire BlueZ discovery, `headset-head-unit-msbc` 16 kHz locking, default/target binding, and automatic disconnect/reconnect recovery.
  - Upgrade `PipeWireAudioIO` with `--raw` auto-detection (PipeWire 0.3.x & 1.x), `--media-role Communication --latency 40ms`, persistent SCO warm-up & silence keepalive, paced 40 ms playback with generation-tagged pop-free 5 ms cosine fade-out barge-in, and resilient live mic capture auto-restart.
  - Real-headset continuous verbal Live Steering stress testing on `RMX5090`.
- **PR #3 — RK3576 NPU Low-Power Wake-Word & Standby Loop**
  - Wire `SLEEP_KWS` standby microphone loop in `DualBrainOrchestrator` and deploy RK3576 RKNPU (`librknnrt.so` + `.rknn`) local KWS for hands-free "Wake → Skydive Control → Goodbye drain → Standby".
- **PR #4 — Physical-World Vision Crossover & 3.1" MIPI Local UI**
  - Mount `tspi-cam` (IMX415 zero-idle-power autofocus camera) onto `VideoSourceMux` for on-demand 1–2 frame real-world peek → phone search, plus lightweight frontend on the 3.1-inch MIPI touchscreen subscribing to `LocalUIEventBus`.

---

## 4. Repository Boundaries & Safety Bottom Lines

- **Never modify frozen Stage-1 `RK3576-ADBfastControlSmartPhone` (`v0.3.0`) or `imx415-cam` (`v0.3.0`)** unless a verified lower-layer defect is proven on real hardware.
- **Never disable or bypass `ActionGuard`**: direct Live tools, L0 FastPath, and Helium Slow-Brain all enforce mandatory human confirmation with single-use short-TTL `confirm_token`.
- **Zero-dependency core & strict secret isolation**: pure Python 3.10+ stdlib + `tspi_phone` (Pillow optional with graceful fallback); credentials stay strictly in `0600` board `.env` files and are never committed or logged.
