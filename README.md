# liveFullDuplexRK3576drivePhone (`tspi-live`)

Stage-2 **Skydive-Class Native Full-Duplex Audio + Live Vision Smartphone Control** runtime for the **LCSC TaishanPi 3M (RK3576, Debian 12 arm64, non-root `lckfb`)**.

> Detailed design, verified RK3576 + `RMX5090` probe benchmarks, and the 4-PR evolution roadmap live in [docs/ARCHITECTURE_AND_ROADMAP.md](docs/ARCHITECTURE_AND_ROADMAP.md).

## Architecture

```text
  Bluetooth HFP / ES8388 / WAV              3.1" MIPI Screen / Local Clients
      (16kHz in / 24kHz out)                    (Unix Socket / Local WS)
                │                                          ▲
                ▼                                          │ JSON state & control
     ┌────────────────────┐                    ┌───────────┴────────────┐
     │ AudioIO & WakeWord │                    │    LocalUIEventBus     │
     │ (PipeWire/ALSA/WAV │                    │ SLEEP_KWS / LISTENING  │
     │  + RK3576 RKNN API)│                    │ SPEAKING / THINKING    │
     └─────────┬──────────┘                    │ EXECUTING / CONFIRM    │
               │                               └───────────▲────────────┘
               ▼                                           │
     ┌─────────────────────────────────────────────────────┴────────────┐
     │                     DualBrainOrchestrator                        │
     │  - Full-duplex barge-in (`interrupted` + sliding ASR stop <2ms)  │
     │  - `goAway` transparent reconnect (`sessionResumption` handle)   │
     │  - Queued background notices (no mid-turn collision)             │
     │  - Graceful `end_voice_session` (toolResponse -> farewell -> end)│
     └────────────┬──────────────────────┬───────────────────────┬──────┘
                  │                      │                       │
        Primary Pilot (WSS)     Adaptive Live Vision     Unattended Deep Tasks
     Audio + Video + NON_BLOCK  (0 FPS idle / 1-2 FPS)    (HTTP/1.1 Keep-Alive)
                  ▼                      ▼                       ▼
     ┌────────────────────┐   ┌────────────────────┐   ┌────────────────────────┐
     │  GeminiLiveClient  │◄──┤PhoneScreenStreamer │   │    HeliumSlowBrain     │
     │ models/gemini-4-live   │  VideoSourceMux    │   │ gemini-helium-low/med  │
     │ fallback 3.1-flash │   │  Leaf SoM + Echo   │   │ UI-tree first + v0.3.0 │
     │ 16k in / 24k out   │   │  FLAG_SECURE gate  │   │ diff/plan/scroll/roi   │
     └─────────┬──────────┘   └──────────┬─────────┘   └───────────┬────────────┘
               │ Direct Hand-Eye (85%)   │                         │
               ▼                         ▼                         ▼
     ┌──────────────────────────────────────────────────────────────────────────┐
     │              PhoneBridge (in-process `tspi_phone` v0.3.0 SDK)            │
     │  Hybrid tap(text/ref/x,y) · swipe · type_text · key · open_app ·         │
     │  scroll_find · ActionGuard mandatory human confirmation · <2ms interrupt │
     └───────────────────────────────────┬──────────────────────────────────────┘
                                         │ USB ADB (anti-emulator isolated)
                                         ▼
                               Physical Android Phone
```

### Core Engineering Principles
- **Live Eyes + Direct Hand-Eye Pilot**: Streams event-driven `540px` phone frames (`0 FPS` when idle/static, `1–2 FPS` when active, `+120 ms` / `+420 ms` async Push-on-Change after actions) with leaf-only `#ref` SoM badges and faint click-echo circles directly into `models/gemini-4-live` via `realtimeInput.video`.
- **Zero-Wait `NON_BLOCKING` Execution**: Direct hand-eye primitives (`phone_tap`, `phone_swipe`, `phone_type_text`, `phone_key`, `phone_open_app`, `phone_scroll_find`) execute immediately through `PhoneBridge` with `SILENT`/`WHEN_IDLE`/`INTERRUPT` scheduling and automatic `1007` compat fallback.
- **Unattended Deep Batch Specialist**: `HeliumSlowBrain` handles complex multi-page tasks (`delegate_deep_task`) using the full `tspi_phone v0.3.0` toolkit (`observe_after="diff"`, `ui_epoch`, `phone_plan`, `phone_scroll_find`, `phone_collect_list`, `phone_observe_roi`, `open_deeplink`, UI-tree first).
- **Zero External Runtime Dependencies**: Pure Python 3.10+ stdlib + `tspi_phone` (Pillow optional for SoM/echo drawing; `tspi_cam` strictly optional via `VideoSourceMux`).
- **Strict Secret Isolation & Mandatory `ActionGuard`**: Credentials live strictly in `0600` board `.env` files; `FLAG_SECURE` and password screens are never streamed to video; sensitive/payment actions always pause into `NEED_CONFIRM` requiring an explicit single-use `confirm_token`.

## Quick Start (TaishanPi RK3576, non-root `lckfb`)

```bash
# 1. Health check (Live REST, Slow-Brain REST, tspi_phone, RK3576 NPU, audio tools)
tspi-live doctor

# 2. Live Vision + Direct Hand-Eye scripted session (saves 24kHz reply audio to WAV)
tspi-live text-session --vision \
  --prompt "看看屏幕上有什么，帮我打开蓝牙设置" \
  --output-wav /tmp/reply.wav --json

# 3. Full-duplex 16kHz WAV input -> 24kHz WAV output test (no headset required)
tspi-live wav-test --input-wav /tmp/query_16k.wav --output-wav /tmp/reply_24k.wav

# 4. Direct persistent-HTTP Helium slow-brain test (v0.3.0 primitives)
tspi-live slow-brain "打开设置并收集首页可见的主要设置项"

# 5. Optional one-time RK3576 Tier-0 audio/PipeWire tuning (16/24/48 kHz native clock, A72 affinity, BT no-suspend)
./scripts/tune_rk3576_audio.sh --apply          # User-level (no sudo)
./scripts/tune_rk3576_audio.sh --apply-system   # Also enables PipeWire RT group & TCP slow-start fix

# 6. Persistent Skydive assistant daemon (Live Vision + PipeWire BT HFP mSBC + Local UI Event Bus)
tspi-live run --vision --auto-wake
# Optional: pin specific Bluetooth headset MAC (auto-locks HFP mSBC + auto-reconnect)
tspi-live run --bt-mac 20:AF:1B:4D:42:DC --vision --auto-wake
```

## Running Tests

```bash
pytest -q
```
