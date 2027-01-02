"""Command-line entry point (`tspi-live`) for diagnostics, testing, and persistent daemon mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import signal
import sys
import time
import urllib.request
from dataclasses import replace
from typing import Any

from .audio_io import (
    NullAudioIO,
    WavFileAudioIO,
    detect_pw_cat_supports_raw,
    generate_sine_pcm16,
    write_pcm16_to_wav,
)
from .bluetooth_audio import normalize_mac, probe_bluetooth_audio_sync, probe_pipewire_aec_sync
from .config import AppConfig, AudioConfig, PACKAGE_VERSION, UIBusConfig
from .events import UIEvent
from .orchestrator import DualBrainOrchestrator
from .phone_bridge import PhoneBridge
from .slow_brain import HeliumSlowBrain
from .wakeword import probe_rk3576_npu


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _probe_rest_endpoint(url: str, headers: dict[str, str], timeout_sec: float = 8.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
            code = resp.status
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        data = json.loads(raw.decode("utf-8"))
        models = data.get("models") or data.get("data") or []
        return {"ok": 200 <= code < 300, "http_status": code, "models_count": len(models), "elapsed_ms": elapsed}
    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "message": str(exc)[:180],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(live_env_file=args.live_env, slow_env_file=args.slow_env)
    uid = os.getuid() if hasattr(os, "getuid") else -1

    live_probe: dict[str, Any] = {"ok": False, "skipped": True}
    slow_probe: dict[str, Any] = {"ok": False, "skipped": True}
    if not args.offline:
        if cfg.live.token:
            live_probe = _probe_rest_endpoint(
                cfg.live.rest_url,
                {"X-TSPI-Token": cfg.live.token, "User-Agent": "tspi-live/0.1"},
            )
        else:
            live_probe = {"ok": False, "error": "missing_TSPI_LIVE_TOKEN"}

        if cfg.slow_brain.api_key:
            slow_probe = _probe_rest_endpoint(
                f"{cfg.slow_brain.base_url}/v1beta/models",
                {"x-goog-api-key": cfg.slow_brain.api_key, "User-Agent": "tspi-live/0.1"},
            )
        else:
            slow_probe = {"ok": False, "error": "missing_GEMINI_API_KEY"}

    phone_info: dict[str, Any]
    bridge = PhoneBridge(serial=cfg.phone_serial)
    try:
        if args.skip_phone:
            phone_info = {"skipped": True}
        else:
            phone_info = bridge.doctor_sync(run_screenshot_test=False)
    except Exception as exc:
        phone_info = {"ok": False, "error": type(exc).__name__, "message": str(exc)}
    finally:
        bridge.close()

    audio_bins = {
        b: shutil.which(b) is not None
        for b in ("pw-record", "pw-play", "pw-dump", "pw-mon", "stdbuf", "arecord", "aplay", "wpctl", "bluetoothctl")
    }
    report = {
        "version": PACKAGE_VERSION,
        "uid": uid,
        "non_root": uid != 0,
        "config": cfg.as_safe_dict(),
        "live_rest": live_probe,
        "slow_brain_rest": slow_probe,
        "phone": phone_info,
        "npu": probe_rk3576_npu(),
        "camera": PhoneBridge.probe_optional_camera(),
        "audio_tools": audio_bins,
        "pw_cat_supports_raw": detect_pw_cat_supports_raw("pw-play"),
        "bluetooth_audio": probe_bluetooth_audio_sync(),
        "pipewire_aec": probe_pipewire_aec_sync(
            source_name=cfg.audio.aec_source_name,
            sink_name=cfg.audio.aec_sink_name,
        ),
    }
    print(_compact_json(report))
    ok = (
        (args.offline or (live_probe.get("ok") and slow_probe.get("ok")))
        and (args.skip_phone or bool(phone_info.get("ok")))
    )
    return 0 if ok else 1


async def _run_text_session(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(live_env_file=args.live_env, slow_env_file=args.slow_env)
    live_cfg = cfg.live
    if args.model:
        live_cfg = replace(live_cfg, model=args.model)
    if args.idle_timeout is not None:
        live_cfg = replace(live_cfg, idle_timeout_sec=args.idle_timeout)
    if args.modalities:
        mods = tuple(m.strip().upper() for m in args.modalities.split(",") if m.strip())
        live_cfg = replace(live_cfg, response_modalities=mods)

    vision_cfg = replace(cfg.vision, enabled=bool(args.vision))
    cfg = replace(
        cfg,
        live=live_cfg,
        audio=AudioConfig(backend="null"),
        vision=vision_cfg,
        ui_bus=UIBusConfig(enabled=not args.no_ui_bus),
    )

    audio = NullAudioIO(cfg.audio, record_playback=bool(args.output_wav))
    turn_done = asyncio.Event()
    events_log: list[dict[str, Any]] = []

    def _on_event(ev: UIEvent) -> None:
        d = ev.as_dict()
        events_log.append(d)
        if ev.type == "turn_complete":
            turn_done.set()
        if not args.json:
            if ev.type == "transcript":
                print(f"[{d.get('role')}] {d.get('text')}", flush=True)
            elif ev.type == "assistant_text":
                print(f"[assistant-text] {d.get('text')}", flush=True)
            elif ev.type in ("tool_call", "phone_task", "confirm_required", "vision_frame", "vision_suppressed", "session_resumed", "session_closed", "session_error"):
                print(f"[{ev.type}] {json.dumps(d, ensure_ascii=False)}", flush=True)

    orch = DualBrainOrchestrator(cfg, audio_io=audio, event_listener=_on_event)
    await orch.start()
    try:
        await orch.open_session(start_capture=False, start_vision=bool(args.vision))
        if args.prompt:
            prompts = list(args.prompt)
            for idx, prompt in enumerate(prompts):
                turn_done.clear()
                await orch.send_text(prompt)
                try:
                    await asyncio.wait_for(turn_done.wait(), timeout=args.turn_timeout)
                except asyncio.TimeoutError:
                    pass
                # Give async background tasks or graceful hangup a brief window if requested
                if args.wait_close and idx == len(prompts) - 1:
                    await orch.wait_session_closed(timeout_sec=args.turn_timeout)
                elif args.settle_sec > 0:
                    await asyncio.sleep(args.settle_sec)
        else:
            print("Connected to Gemini Live. Type a message (or '/quit', '/interrupt', '/approve <token>', '/deny'):", flush=True)
            loop = asyncio.get_running_loop()
            while orch.is_session_active:
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                cmd = line.strip()
                if not cmd:
                    continue
                if cmd in ("/quit", "/exit"):
                    break
                if cmd == "/interrupt":
                    res = await orch.interrupt_all(reason="cli_interrupt")
                    print(f"[interrupt] {res}", flush=True)
                    continue
                if cmd.startswith("/approve "):
                    tok = cmd.split(" ", 1)[1].strip()
                    res = await orch.handle_confirmation(decision="approve", confirm_token=tok)
                    print(f"[confirm] {res}", flush=True)
                    continue
                if cmd == "/deny":
                    res = await orch.handle_confirmation(decision="deny")
                    print(f"[confirm] {res}", flush=True)
                    continue
                await orch.send_text(cmd)

        if args.output_wav and audio.recorded_pcm24k:
            write_pcm16_to_wav(args.output_wav, audio.recorded_pcm24k, sample_rate=24000)

        if args.json:
            print(
                _compact_json(
                    {
                        "ok": True,
                        "model": orch._transport.active_model if orch._transport else cfg.live.model,
                        "metrics": orch.metrics,
                        "vision": orch.vision.metrics,
                        "output_wav": str(args.output_wav) if args.output_wav else None,
                    }
                )
            )
        return 0
    finally:
        await orch.shutdown()


async def _run_wav_test(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(live_env_file=args.live_env, slow_env_file=args.slow_env)
    live_cfg = cfg.live
    if args.model:
        live_cfg = replace(live_cfg, model=args.model)
    cfg = replace(
        cfg,
        live=live_cfg,
        audio=AudioConfig(backend="wav"),
        vision=replace(cfg.vision, enabled=bool(args.vision)),
        ui_bus=UIBusConfig(enabled=False),
    )

    input_pcm = None
    input_wav = args.input_wav
    if not input_wav:
        # Synthesize a brief test tone if no WAV was provided (smoke-test audio path)
        input_pcm = generate_sine_pcm16(freq_hz=440.0, duration_sec=0.4, sample_rate=16000)

    audio = WavFileAudioIO(
        input_wav=input_wav,
        input_pcm16=input_pcm,
        output_wav=args.output_wav,
        config=cfg.audio,
        realtime_pacing=not args.burst,
        trailing_silence_sec=args.trailing_silence,
    )
    turn_done = asyncio.Event()

    def _on_event(ev: UIEvent) -> None:
        if ev.type == "turn_complete":
            turn_done.set()

    orch = DualBrainOrchestrator(cfg, audio_io=audio, event_listener=_on_event)
    await orch.start()
    try:
        await orch.open_session(start_capture=True)
        try:
            await asyncio.wait_for(turn_done.wait(), timeout=args.timeout)
        except asyncio.TimeoutError:
            pass
        if args.output_wav and audio.recorded_pcm24k:
            audio.save_output_wav(args.output_wav)
        print(
            _compact_json(
                {
                    "ok": orch.metrics["audio_bytes_received"] > 0 or bool(orch.metrics["output_transcripts"]),
                    "metrics": orch.metrics,
                    "output_wav": str(args.output_wav) if args.output_wav else None,
                }
            )
        )
        return 0
    finally:
        await orch.shutdown()


async def _run_slow_brain(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(live_env_file=args.live_env, slow_env_file=args.slow_env)
    bridge = PhoneBridge(serial=cfg.phone_serial)
    brain = HeliumSlowBrain(cfg.slow_brain, bridge)
    try:
        res = await brain.run_task(args.goal, complexity=args.complexity)
        print(_compact_json(res.as_dict()))
        return 0 if res.status in ("completed", "need_confirm") else 1
    finally:
        brain.close()
        bridge.close()


async def _run_daemon(args: argparse.Namespace) -> int:
    cfg = AppConfig.from_env(live_env_file=args.live_env, slow_env_file=args.slow_env)
    audio_cfg = cfg.audio
    if args.audio_backend is not None:
        audio_cfg = replace(audio_cfg, backend=args.audio_backend)
    if args.capture_device is not None:
        audio_cfg = replace(audio_cfg, capture_device=args.capture_device.strip() or None)
    if args.playback_device is not None:
        audio_cfg = replace(audio_cfg, playback_device=args.playback_device.strip() or None)
    if args.bt_mac is not None:
        norm_mac = normalize_mac(args.bt_mac)
        if norm_mac is None:
            raise ValueError(f"Invalid --bt-mac address: {args.bt_mac!r}")
        audio_cfg = replace(audio_cfg, bt_device_mac=norm_mac)
    if args.bt_name is not None:
        audio_cfg = replace(audio_cfg, bt_name_hint=args.bt_name)
    if args.bt_auto_hfp is not None:
        audio_cfg = replace(audio_cfg, bt_auto_hfp=bool(args.bt_auto_hfp))
    if args.latency_ms is not None:
        audio_cfg = replace(audio_cfg, latency_ms=max(10, min(200, int(args.latency_ms))))
    if args.frame_ms is not None:
        audio_cfg = replace(audio_cfg, frame_ms=max(10, min(60, int(args.frame_ms))))
    if args.audio_quality is not None:
        audio_cfg = replace(audio_cfg, resample_quality=max(0, min(15, int(args.audio_quality))))
    if args.jitter_buffer_ms is not None:
        audio_cfg = replace(audio_cfg, jitter_buffer_ms=max(0, min(800, int(args.jitter_buffer_ms))))
    if args.bt_mic_volume is not None:
        vol_f = float(args.bt_mic_volume)
        if not math.isfinite(vol_f):
            raise ValueError(f"Invalid --bt-mic-volume (must be finite): {args.bt_mic_volume!r}")
        audio_cfg = replace(audio_cfg, bt_mic_volume=max(0.10, min(1.00, vol_f)))
    if args.persistent_playback is not None:
        audio_cfg = replace(audio_cfg, persistent_playback=bool(args.persistent_playback))
    if args.enable_aec is not None:
        audio_cfg = replace(audio_cfg, enable_aec=bool(args.enable_aec))

    bus_cfg = UIBusConfig(
        enabled=True,
        unix_socket_path=args.ui_sock,
        ws_port=(args.ui_ws_port if args.ui_ws_port > 0 else None),
    )
    live_cfg = replace(cfg.live, idle_timeout_sec=args.idle_timeout)
    if args.model:
        live_cfg = replace(live_cfg, model=args.model)
    vision_cfg = cfg.vision if args.vision is None else replace(cfg.vision, enabled=bool(args.vision))
    cfg = replace(cfg, live=live_cfg, audio=audio_cfg, vision=vision_cfg, ui_bus=bus_cfg)

    stop_evt = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        stop_evt.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            pass

    def _on_event(ev: UIEvent) -> None:
        d = ev.as_dict()
        if ev.type in (
            "state_changed",
            "transcript",
            "tool_call",
            "phone_task",
            "confirm_required",
            "vision_frame",
            "vision_suppressed",
            "bt_audio_ready",
            "bt_audio_disconnected",
            "bt_audio_reconnected",
            "bt_audio_hfp_reset",
            "bt_audio_error",
            "audio_silent_mic_detected",
            "audio_mic_clipping",
            "audio_wan_stall",
            "audio_capture_restarting",
            "echo_suspected",
            "echo_action_suppressed",
            "slow_correction_nudge",
            "specialist_callback",
            "session_resumed",
            "session_closed",
            "session_error",
        ):
            print(json.dumps(d, ensure_ascii=False), flush=True)

    orch = DualBrainOrchestrator(cfg, event_listener=_on_event)
    await orch.start()
    try:
        if args.auto_wake:
            await orch.open_session(start_capture=(audio_cfg.backend != "null"))
        await stop_evt.wait()
        return 0
    finally:
        await orch.shutdown()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tspi-live", description="TaishanPi RK3576 Stage-2 Full-Duplex Live Voice Phone Assistant")
    p.add_argument("--version", action="version", version=f"tspi-live {PACKAGE_VERSION}")
    p.add_argument("--live-env", default=None, help="Path to tspi-live .env (default ~/.config/tspi-live/.env)")
    p.add_argument("--slow-env", default=None, help="Path to slow-brain .env (default ~/.gemini/antigravity-cli/.env)")

    sub = p.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check credentials, Live/Slow endpoints, tspi_phone, audio tools, and RK3576 NPU")
    p_doc.add_argument("--offline", action="store_true", help="Skip network checks")
    p_doc.add_argument("--skip-phone", action="store_true", help="Skip tspi_phone device doctor")

    p_txt = sub.add_parser("text-session", help="Interactive or scripted Live session (receive 24kHz audio + tool calls)")
    p_txt.add_argument("--prompt", action="append", help="Scripted prompt turn (may be passed multiple times)")
    p_txt.add_argument("--model", default=None, help="Override Live model name")
    p_txt.add_argument("--modalities", default=None, help="Comma-separated modalities (e.g. AUDIO or TEXT)")
    p_txt.add_argument("--output-wav", default=None, help="Save received 24kHz PCM16 audio to WAV file")
    p_txt.add_argument("--turn-timeout", type=float, default=25.0)
    p_txt.add_argument("--settle-sec", type=float, default=0.5)
    p_txt.add_argument("--idle-timeout", type=float, default=None)
    p_txt.add_argument("--wait-close", action="store_true", help="Wait for graceful end_voice_session disconnect after last prompt")
    p_txt.add_argument("--vision", dest="vision", action="store_true", default=False, help="Enable live phone vision stream")
    p_txt.add_argument("--no-vision", dest="vision", action="store_false", help="Disable live phone vision stream")
    p_txt.add_argument("--no-ui-bus", action="store_true")
    p_txt.add_argument("--json", action="store_true")

    p_wav = sub.add_parser("wav-test", help="Stream a 16kHz WAV file into Gemini Live and record 24kHz WAV response")
    p_wav.add_argument("--input-wav", default=None, help="Input WAV path (synthesizes test tone if omitted)")
    p_wav.add_argument("--output-wav", default=None, help="Output 24kHz WAV path")
    p_wav.add_argument("--model", default=None)
    p_wav.add_argument("--vision", dest="vision", action="store_true", default=False, help="Enable live phone vision stream")
    p_wav.add_argument("--no-vision", dest="vision", action="store_false")
    p_wav.add_argument("--burst", action="store_true", help="Send frames without realtime pacing")
    p_wav.add_argument("--trailing-silence", type=float, default=1.2)
    p_wav.add_argument("--timeout", type=float, default=25.0)

    p_slow = sub.add_parser("slow-brain", help="Run a direct persistent-HTTP Helium slow-brain smartphone task")
    p_slow.add_argument("goal", help="Natural-language smartphone task goal")
    p_slow.add_argument("--complexity", choices=["normal", "complex"], default="normal")

    p_run = sub.add_parser("run", help="Run persistent full-duplex assistant daemon with Local UI Event Bus")
    p_run.add_argument("--audio-backend", choices=["pipewire", "alsa", "null"], default=None)
    p_run.add_argument("--capture-device", default=None)
    p_run.add_argument("--playback-device", default=None)
    p_run.add_argument("--bt-mac", default=None, help="Pin specific Bluetooth headset MAC (e.g. 20:AF:1B:4D:42:DC)")
    p_run.add_argument("--bt-name", default=None, help="Substring filter for Bluetooth headset name")
    p_run.add_argument("--no-bt-auto-hfp", dest="bt_auto_hfp", action="store_false", default=None, help="Disable auto-switching BT headset to HFP mSBC")
    p_run.add_argument("--latency-ms", type=int, default=None, help="PipeWire audio stream latency in ms (default 60)")
    p_run.add_argument("--frame-ms", type=int, default=None, help="Audio capture/pacing frame duration in ms, 10-60 (default 40)")
    p_run.add_argument("--audio-quality", type=int, default=None, help="PipeWire resampler quality 0-15 (default 4)")
    p_run.add_argument("--jitter-buffer-ms", type=int, default=None, help="Speech-onset playback jitter buffer in ms, 0-800 (default 70)")
    p_run.add_argument("--bt-mic-volume", type=float, default=None, help="Optional PipeWire BT HFP mic gain 0.10-1.00 (e.g. 0.60 to prevent clipping)")
    p_run.add_argument("--no-persistent-playback", dest="persistent_playback", action="store_false", default=None, help="Disable keep-open playback stream")
    p_run.add_argument("--no-aec", dest="enable_aec", action="store_false", default=None, help="Disable automatic PipeWire WebRTC AEC virtual node routing")
    p_run.add_argument("--ui-sock", default=None, help="Unix socket path for Local UI Event Bus")
    p_run.add_argument("--ui-ws-port", type=int, default=0, help="Optional localhost WebSocket port for UI clients")
    p_run.add_argument("--idle-timeout", type=float, default=60.0)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--vision", dest="vision", action="store_true", default=None, help="Force-enable adaptive live vision stream (default: env/on)")
    p_run.add_argument("--no-vision", dest="vision", action="store_false", help="Disable live vision stream")
    p_run.add_argument("--auto-wake", action="store_true", help="Connect Live session immediately on startup")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "text-session":
        return asyncio.run(_run_text_session(args))
    if args.command == "wav-test":
        return asyncio.run(_run_wav_test(args))
    if args.command == "slow-brain":
        return asyncio.run(_run_slow_brain(args))
    if args.command == "run":
        return asyncio.run(_run_daemon(args))
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
