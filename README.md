# liveFullDuplexRK3576drivePhone (`tspi-live`)

Stage-2 **Full-Duplex Live Voice + Persistent Slow-Brain Dual-Loop Smartphone Control** runtime for the **LCSC TaishanPi 3M (RK3576, Debian 12 arm64, non-root `lckfb`)**.

## Architecture

```text
  Bluetooth HFP / ES8388 / WAV            3.1" MIPI Screen / Local Clients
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
     │  - Full-duplex barge-in (`interrupted` -> instant flush + <2ms)  │
     │  - Graceful `end_voice_session` (toolResponse -> farewell -> end)│
     │  - Idle/silence fallback timeout (default 60s)                   │
     └────────────┬──────────────────────┬───────────────────────┬──────┘
                  │                      │                       │
        Fast Brain (WSS)          L0 FastPath (<150ms)     Slow Brain (HTTP Keep-Alive)
                  ▼                      ▼                       ▼
     ┌────────────────────┐   ┌────────────────────┐   ┌────────────────────────┐
     │  GeminiLiveClient  │   │    PhoneBridge     │◄──┤    HeliumSlowBrain     │
     │ models/gemini-4-live   │ (in-process SDK:   │   │ gemini-helium-low/med  │
     │ fallback 3.1-flash │   │  PhoneController,  │   │ Keep-Alive direct POST │
     │ 16k in / 24k out   │   │  FastPathRouter,   │   │ + Vision + Guard pause │
     └────────────────────┘   │  TaskController,   │   └────────────────────────┘
                              │  ActionGuard)      │
                              └─────────┬──────────┘
                                        │ USB ADB (anti-emulator isolated)
                                        ▼
                               Physical Android Phone
```

### Core Engineering Principles
- **Zero External Runtime Dependencies**: Pure Python 3.10+ stdlib (`asyncio` RFC 6455 WebSocket + HTTP/1.1 Keep-Alive + `tspi_phone` public SDK). Runs cleanly on RK3576 Debian 12 without `pip`.
- **Zero Per-Utterance CLI Spawn**: Keeps `PhoneController`, preloaded tool schemas, and HTTP/1.1 Keep-Alive connections warm in-process.
- **Strict Secret Isolation**: Loads credentials solely from `/home/lckfb/.config/tspi-live/.env` (`0600`) and `~/.gemini/antigravity-cli/.env` (`0600`); secrets are never committed or logged.
- **Mandatory `ActionGuard` Human Confirmation**: Payment, banking, password, and `FLAG_SECURE` screens pause into `NEED_CONFIRM` and require explicit user approval with a single-use `confirm_token`.
- **Graceful `end_voice_session`**: Sends `toolResponse` → waits for farewell audio & `turnComplete` → drains playback queue → disconnects cleanly back to `SLEEP_KWS`.

## Quick Start (TaishanPi RK3576, non-root `lckfb`)

```bash
# 1. Health check (Live REST, Slow-Brain REST, tspi_phone, RK3576 NPU, audio tools)
tspi-live doctor

# 2. Scripted Live voice + tool-calling test (saves 24kHz reply audio to WAV)
tspi-live text-session \
  --prompt "帮我查一下手机电量和当前打开的界面" \
  --output-wav /tmp/reply.wav --json

# 3. Full-duplex 16kHz WAV input -> 24kHz WAV output test (no headset required)
tspi-live wav-test --input-wav /tmp/query_16k.wav --output-wav /tmp/reply_24k.wav

# 4. Direct persistent-HTTP Helium slow-brain test
tspi-live slow-brain "查看手机当前电量并告诉我"

# 5. Persistent assistant daemon (PipeWire BT HFP / ES8388 + Local UI Event Bus)
tspi-live run --audio-backend pipewire --auto-wake
```

## Running Tests

```bash
pytest -q
```
