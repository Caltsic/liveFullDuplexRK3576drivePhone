"""Bluetooth HFP mSBC full-duplex audio discovery, profile locking, and auto-reconnect for PipeWire.

Designed for LCSC TaishanPi 3M (RK3576, Debian 12, PipeWire 0.3.x / 1.x + WirePlumber + BlueZ)
running strictly as non-root user `lckfb`, with zero third-party pip dependencies.
"""

from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

from .audio_io import _build_posix_audio_env, _terminate_process, detect_pw_cat_supports_raw

DEFAULT_HFP_PROFILE_PREFERENCE: tuple[str, ...] = (
    "headset-head-unit-msbc",
    "headset-head-unit",
    "headset-head-unit-cvsd",
)
DEFAULT_AEC_SOURCE_NAME = "tspi_aec_source"
DEFAULT_AEC_SINK_NAME = "tspi_aec_sink"

_MAC_RE = re.compile(r"^[0-9A-Fa-f]{2}(?:[:_-][0-9A-Fa-f]{2}){5}$")
_CARD_MAC_RE = re.compile(r"^bluez_card\.([0-9A-Fa-f]{2}(?:_[0-9A-Fa-f]{2}){5})$")
_NODE_MAC_RE = re.compile(r"^bluez_(?:output|input)\.([0-9A-Fa-f]{2}(?:_[0-9A-Fa-f]{2}){5})(?:\.|$)")
# Strictly match top-level PipeWire object ID lines (`\tid: <N>`), NOT nested SPA param lines (` \t  id:3 (...)`)
_PW_MON_ID_RE = re.compile(r"^\tid:\s*(\d+)\s*$")
_PW_MON_BLUEZ_MARKERS = ("bluez_card.", "bluez_output.", "bluez_input.", "api.bluez5.")


def normalize_mac(raw: str | None) -> str | None:
    """Validate and normalize a Bluetooth MAC address to uppercase colon format `AA:BB:CC:DD:EE:FF`."""
    if not raw:
        return None
    s = str(raw).strip()
    if not _MAC_RE.match(s):
        return None
    parts = re.split(r"[:_-]", s)
    return ":".join(p.upper() for p in parts)


def mac_to_bluez_token(mac: str) -> str:
    """Convert `AA:BB:CC:DD:EE:FF` to `AA_BB_CC_DD_EE_FF` for PipeWire BlueZ node matching."""
    norm = normalize_mac(mac)
    if not norm:
        raise ValueError(f"Invalid Bluetooth MAC address: {mac!r}")
    return norm.replace(":", "_")


@dataclass(frozen=True)
class BluetoothAudioDevice:
    """Snapshot of a PipeWire BlueZ audio device and its active HFP/A2DP nodes."""

    card_id: int
    card_name: str
    mac: str
    description: str
    active_profile: str
    available_profiles: tuple[tuple[int, str], ...] = ()
    sink_id: int | None = None
    sink_name: str | None = None
    sink_codec: str = ""
    source_id: int | None = None
    source_name: str | None = None
    source_codec: str = ""

    @property
    def is_hfp_duplex_ready(self) -> bool:
        """Return True when both HFP Sink and HFP Source nodes exist for full-duplex voice."""
        return bool(self.sink_name and self.source_name and self.has_hfp_active)

    @property
    def has_hfp_active(self) -> bool:
        prof = (self.active_profile or "").lower()
        return "headset-head-unit" in prof or self.sink_codec.lower() in ("msbc", "cvsd", "lc3")

    @property
    def has_msbc(self) -> bool:
        return any(name == "headset-head-unit-msbc" for _, name in self.available_profiles)

    def as_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "card_name": self.card_name,
            "mac": self.mac,
            "description": self.description,
            "active_profile": self.active_profile,
            "available_profiles": [{"index": idx, "name": name} for idx, name in self.available_profiles],
            "sink_id": self.sink_id,
            "sink_name": self.sink_name,
            "sink_codec": self.sink_codec,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "source_codec": self.source_codec,
            "is_hfp_duplex_ready": self.is_hfp_duplex_ready,
            "has_msbc": self.has_msbc,
        }


def select_hfp_profile(
    profiles: Sequence[tuple[int, str]],
    *,
    preferred_profiles: Sequence[str] = DEFAULT_HFP_PROFILE_PREFERENCE,
) -> tuple[int, str] | None:
    """Choose the best available full-duplex HFP profile (preferring 16 kHz wideband mSBC)."""
    for pref in preferred_profiles:
        for idx, name in profiles:
            if name == pref:
                return (idx, name)
    for idx, name in profiles:
        if "headset-head-unit" in name.lower():
            return (idx, name)
    return None


def parse_pw_dump_bluetooth_devices(pw_dump_objs: Sequence[dict[str, Any]]) -> list[BluetoothAudioDevice]:
    """Parse `pw-dump` JSON output into structured `BluetoothAudioDevice` records."""
    sinks_by_dev_id: dict[int, tuple[int, str, str]] = {}
    sources_by_dev_id: dict[int, tuple[int, str, str]] = {}
    sinks_by_mac: dict[str, tuple[int, str, str]] = {}
    sources_by_mac: dict[str, tuple[int, str, str]] = {}

    for obj in pw_dump_objs:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info")
        if not isinstance(info, dict):
            continue
        props = info.get("props")
        if not isinstance(props, dict):
            continue
        node_name = str(props.get("node.name") or "")
        if not (node_name.startswith("bluez_output.") or node_name.startswith("bluez_input.")):
            continue
        node_id = int(obj.get("id") or 0)
        codec = str(props.get("api.bluez5.codec") or "")
        media_class = str(props.get("media.class") or "")
        dev_id_raw = props.get("device.id")
        dev_id = int(dev_id_raw) if isinstance(dev_id_raw, int) else None
        m = _NODE_MAC_RE.match(node_name)
        mac = normalize_mac(m.group(1)) if m else None
        rec = (node_id, node_name, codec)

        if node_name.startswith("bluez_output.") or media_class == "Audio/Sink":
            if dev_id is not None:
                sinks_by_dev_id[dev_id] = rec
            if mac:
                sinks_by_mac[mac] = rec
        elif node_name.startswith("bluez_input.") or media_class == "Audio/Source":
            if dev_id is not None:
                sources_by_dev_id[dev_id] = rec
            if mac:
                sources_by_mac[mac] = rec

    devices: list[BluetoothAudioDevice] = []
    for obj in pw_dump_objs:
        if obj.get("type") != "PipeWire:Interface:Device":
            continue
        info = obj.get("info")
        if not isinstance(info, dict):
            continue
        props = info.get("props")
        if not isinstance(props, dict):
            continue
        card_name = str(props.get("device.name") or "")
        if not card_name.startswith("bluez_card."):
            continue
        card_id = int(obj.get("id") or 0)
        mac = normalize_mac(props.get("api.bluez5.address"))
        if not mac:
            cm = _CARD_MAC_RE.match(card_name)
            mac = normalize_mac(cm.group(1)) if cm else ""
        desc = str(props.get("device.description") or props.get("device.nick") or card_name)
        params = info.get("params") if isinstance(info.get("params"), dict) else {}

        active_profile = ""
        prof_list = params.get("Profile")
        if isinstance(prof_list, list) and prof_list and isinstance(prof_list[0], dict):
            active_profile = str(prof_list[0].get("name") or "")

        avail: list[tuple[int, str]] = []
        enum_list = params.get("EnumProfile")
        if isinstance(enum_list, list):
            for ep in enum_list:
                if not isinstance(ep, dict):
                    continue
                if str(ep.get("available") or "").lower() == "no":
                    continue
                idx = ep.get("index")
                name = str(ep.get("name") or "")
                if isinstance(idx, int) and name:
                    avail.append((idx, name))

        sink = sinks_by_dev_id.get(card_id) or (sinks_by_mac.get(mac) if mac else None)
        source = sources_by_dev_id.get(card_id) or (sources_by_mac.get(mac) if mac else None)

        devices.append(
            BluetoothAudioDevice(
                card_id=card_id,
                card_name=card_name,
                mac=mac or "",
                description=desc,
                active_profile=active_profile,
                available_profiles=tuple(avail),
                sink_id=sink[0] if sink else None,
                sink_name=sink[1] if sink else None,
                sink_codec=sink[2] if sink else "",
                source_id=source[0] if source else None,
                source_name=source[1] if source else None,
                source_codec=source[2] if source else "",
            )
        )

    return devices


def parse_pw_dump_aec_nodes(
    pw_dump_objs: Sequence[dict[str, Any]],
    *,
    source_name: str = DEFAULT_AEC_SOURCE_NAME,
    sink_name: str = DEFAULT_AEC_SINK_NAME,
) -> dict[str, Any]:
    """Detect healthy PipeWire WebRTC AEC virtual nodes (`source_name` / `sink_name`) in `pw-dump`.

    Also inspects PipeWire default-metadata so we NEVER route into AEC nodes if a user manually set
    `tspi_aec_sink` or `tspi_aec_source` as PipeWire's system default (which would create a feedback loop).
    """
    src_node: dict[str, Any] | None = None
    sink_node: dict[str, Any] | None = None
    default_sink: str = ""
    default_source: str = ""
    configured_sink: str = ""
    configured_source: str = ""

    for obj in pw_dump_objs:
        otype = obj.get("type")
        if otype == "PipeWire:Interface:Node":
            info = obj.get("info")
            if not isinstance(info, dict):
                continue
            props = info.get("props")
            if not isinstance(props, dict):
                continue
            nname = str(props.get("node.name") or "")
            mclass = str(props.get("media.class") or "")
            state = str(info.get("state") or "")
            if nname == source_name and mclass == "Audio/Source":
                src_node = {"id": int(obj.get("id") or 0), "name": nname, "state": state}
            elif nname == sink_name and mclass == "Audio/Sink":
                sink_node = {"id": int(obj.get("id") or 0), "name": nname, "state": state}
        elif otype == "PipeWire:Interface:Metadata":
            meta_props = obj.get("props")
            if isinstance(meta_props, dict):
                mname = str(meta_props.get("metadata.name") or "")
                if mname and mname != "default":
                    continue
            meta_list = obj.get("metadata")
            if not isinstance(meta_list, list):
                continue
            for item in meta_list:
                if not isinstance(item, dict):
                    continue
                k = str(item.get("key") or "")
                if k not in (
                    "default.audio.sink",
                    "default.audio.source",
                    "default.configured.audio.sink",
                    "default.configured.audio.source",
                ):
                    continue
                val = item.get("value")
                name_val = ""
                if isinstance(val, dict):
                    name_val = str(val.get("name") or "")
                elif isinstance(val, str):
                    try:
                        parsed = json.loads(val)
                        if isinstance(parsed, dict):
                            name_val = str(parsed.get("name") or "")
                        elif isinstance(parsed, str):
                            name_val = parsed.strip()
                    except Exception:
                        name_val = val.strip()
                if k == "default.audio.sink" and name_val:
                    default_sink = name_val
                elif k == "default.audio.source" and name_val:
                    default_source = name_val
                elif k == "default.configured.audio.sink" and name_val:
                    configured_sink = name_val
                elif k == "default.configured.audio.source" and name_val:
                    configured_source = name_val

    eff_default_sink = default_sink or configured_sink
    eff_default_source = default_source or configured_source
    loop_warning = (
        (default_sink == sink_name)
        or (configured_sink == sink_name)
        or (default_source == source_name)
        or (configured_source == source_name)
    )
    src_ok = src_node is not None and str(src_node["state"]).lower() != "error"
    sink_ok = sink_node is not None and str(sink_node["state"]).lower() != "error"
    available = bool(src_ok and sink_ok and not loop_warning)
    return {
        "available": available,
        "source_name": src_node["name"] if src_node else None,
        "source_id": src_node["id"] if src_node else None,
        "source_state": src_node["state"] if src_node else None,
        "sink_name": sink_node["name"] if sink_node else None,
        "sink_id": sink_node["id"] if sink_node else None,
        "sink_state": sink_node["state"] if sink_node else None,
        "default_sink": eff_default_sink or None,
        "default_source": eff_default_source or None,
        "loop_warning": loop_warning,
    }


async def discover_pipewire_aec_nodes(
    *,
    source_name: str = DEFAULT_AEC_SOURCE_NAME,
    sink_name: str = DEFAULT_AEC_SINK_NAME,
    cmd_runner: CmdRunner | None = None,
) -> dict[str, Any]:
    """Asynchronously query `pw-dump` for healthy PipeWire WebRTC AEC virtual nodes."""
    runner = cmd_runner or _default_run_cmd
    rc, out, _ = await runner(["pw-dump"], 5.0)
    if rc != 0 or not out.strip():
        return {"available": False, "source_name": None, "sink_name": None, "loop_warning": False}
    try:
        objs = json.loads(out)
    except json.JSONDecodeError:
        return {"available": False, "source_name": None, "sink_name": None, "loop_warning": False}
    if not isinstance(objs, list):
        return {"available": False, "source_name": None, "sink_name": None, "loop_warning": False}
    return parse_pw_dump_aec_nodes(objs, source_name=source_name, sink_name=sink_name)


CmdRunner = Callable[[Sequence[str], float], Awaitable[tuple[int, str, str]]]


async def _default_run_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
    if not argv or not shutil.which(argv[0]):
        return (127, "", f"binary not found: {argv[0] if argv else ''}")
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_build_posix_audio_env(),
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except Exception:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        return (124, "", f"timeout after {timeout_sec:.1f}s")
    except asyncio.CancelledError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        raise
    return (
        int(proc.returncode or 0),
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
    )


class BluetoothAudioManager:
    """Manages PipeWire Bluetooth HFP mSBC profile locking and transparent disconnect recovery."""

    def __init__(
        self,
        *,
        target_mac: str | None = None,
        name_hint: str | None = None,
        preferred_profiles: Sequence[str] = DEFAULT_HFP_PROFILE_PREFERENCE,
        auto_reconnect: bool = True,
        reconnect_interval_sec: float = 3.0,
        fallback_poll_interval_sec: float = 30.0,
        event_debounce_sec: float = 0.30,
        mic_volume: float | None = None,
        use_event_monitor: bool | None = None,
        cmd_runner: CmdRunner | None = None,
        pw_mon_factory: Callable[[], Awaitable[Any | None]] | None = None,
    ) -> None:
        if target_mac is not None and str(target_mac).strip():
            norm_mac = normalize_mac(target_mac)
            if norm_mac is None:
                raise ValueError(f"Invalid Bluetooth MAC address: {target_mac!r}")
            self.target_mac: str | None = norm_mac
        else:
            self.target_mac = None
        self.name_hint = (name_hint or "").strip() or None
        self.preferred_profiles = tuple(preferred_profiles)
        self.auto_reconnect = bool(auto_reconnect)
        self.reconnect_interval_sec = max(0.2, float(reconnect_interval_sec))
        self.fallback_poll_interval_sec = max(self.reconnect_interval_sec, float(fallback_poll_interval_sec))
        self.event_debounce_sec = max(0.02, float(event_debounce_sec))
        if mic_volume is not None:
            vol_f = float(mic_volume)
            if not math.isfinite(vol_f):
                raise ValueError(f"Invalid Bluetooth mic_volume (must be finite): {mic_volume!r}")
            self.mic_volume: float | None = max(0.10, min(1.00, vol_f))
        else:
            self.mic_volume = None
        # Default to event-driven `pw-mon -N` in production (`cmd_runner is None`), and keep deterministic
        # polling when unit tests inject a custom `cmd_runner` unless explicitly opted in.
        if use_event_monitor is None:
            self._use_event_monitor = (cmd_runner is None) or (pw_mon_factory is not None)
        else:
            self._use_event_monitor = bool(use_event_monitor)
        self._run = cmd_runner or _default_run_cmd
        self._pw_mon_factory = pw_mon_factory
        self._last_device: BluetoothAudioDevice | None = None
        self._last_mac: str | None = self.target_mac
        self._last_device_label: str = ""
        self._monitor_task: asyncio.Task[None] | None = None
        self._stop_requested: bool = False
        self._ensure_lock = asyncio.Lock()
        self._resetting: bool = False
        self._reset_gen: int = 0
        self.monitor_mode: str = "idle"
        self.monitor_checks_count: int = 0

    @property
    def is_resetting(self) -> bool:
        return self._resetting

    @property
    def last_device(self) -> BluetoothAudioDevice | None:
        return self._last_device

    @property
    def last_mac(self) -> str | None:
        return self._last_mac

    async def discover_devices(self) -> list[BluetoothAudioDevice]:
        rc, out, _ = await self._run(["pw-dump"], 5.0)
        if rc != 0 or not out.strip():
            return []
        try:
            objs = json.loads(out)
        except json.JSONDecodeError:
            return []
        if not isinstance(objs, list):
            return []
        return parse_pw_dump_bluetooth_devices(objs)

    async def detect_aec_nodes(
        self,
        *,
        source_name: str = DEFAULT_AEC_SOURCE_NAME,
        sink_name: str = DEFAULT_AEC_SINK_NAME,
    ) -> dict[str, Any]:
        """Return PipeWire WebRTC AEC virtual node availability using this manager's command runner."""
        return await discover_pipewire_aec_nodes(
            source_name=source_name,
            sink_name=sink_name,
            cmd_runner=self._run,
        )

    def _pick_device(
        self,
        devices: Sequence[BluetoothAudioDevice],
        *,
        target_mac: str | None = None,
        name_hint: str | None = None,
    ) -> BluetoothAudioDevice | None:
        want_mac = normalize_mac(target_mac) if target_mac else self.target_mac
        want_name = (name_hint if name_hint is not None else self.name_hint) or ""
        if want_mac:
            for d in devices:
                if d.mac == want_mac:
                    return d
            return None
        if want_name:
            needle = want_name.lower()
            for d in devices:
                if needle in d.description.lower() or needle in d.card_name.lower():
                    return d
            return None
        # Auto-pick: prefer already HFP-ready headset, else first device advertising an HFP profile
        for d in devices:
            if d.is_hfp_duplex_ready:
                return d
        for d in devices:
            if select_hfp_profile(d.available_profiles, preferred_profiles=self.preferred_profiles) is not None:
                return d
        return devices[0] if devices else None

    async def _connect_bluez_mac(self, mac: str) -> bool:
        norm = normalize_mac(mac)
        if not norm:
            return False
        rc, out, err = await self._run(["bluetoothctl", "connect", norm], 8.0)
        combined = f"{out}\n{err}".lower()
        return (
            rc == 0
            or "connection successful" in combined
            or "already connected" in combined
            or "alreadyconnected" in combined
            or "inprogress" in combined
        )

    async def _disconnect_bluez_mac(self, mac: str) -> bool:
        norm = normalize_mac(mac)
        if not norm:
            return False
        rc, out, err = await self._run(["bluetoothctl", "disconnect", norm], 6.0)
        combined = f"{out}\n{err}".lower()
        return rc == 0 or "successful disconnected" in combined or "not connected" in combined

    async def ensure_hfp_duplex(
        self,
        *,
        target_mac: str | None = None,
        name_hint: str | None = None,
        set_default: bool = True,
        reconnect_if_missing: bool = True,
        profile_wait_sec: float = 3.0,
    ) -> BluetoothAudioDevice | None:
        """Ensure the Bluetooth headset is connected, locked to HFP mSBC, and exposes both Sink & Source."""
        async with self._ensure_lock:
            return await self._ensure_hfp_duplex_unlocked(
                target_mac=target_mac,
                name_hint=name_hint,
                set_default=set_default,
                reconnect_if_missing=reconnect_if_missing,
                profile_wait_sec=profile_wait_sec,
            )

    def _remember_device_identity(self, dev: BluetoothAudioDevice | None) -> None:
        if dev is None:
            return
        if dev.mac:
            self._last_mac = dev.mac
        label = f"{dev.description} {dev.card_name}".strip().lower()
        if label:
            self._last_device_label = label

    async def reset_hfp_connection(
        self,
        *,
        target_mac: str | None = None,
        set_default: bool = True,
        disconnect_wait_sec: float = 1.2,
        profile_wait_sec: float = 5.0,
    ) -> BluetoothAudioDevice | None:
        """Cleanly bounce a connected Bluetooth headset (`disconnect` -> `connect`) to heal a stale HFP eSCO channel."""
        async with self._ensure_lock:
            mac: str | None = None
            if target_mac is not None and str(target_mac).strip():
                mac = normalize_mac(target_mac)
                if mac is None:
                    raise ValueError(f"Invalid Bluetooth MAC address: {target_mac!r}")
            else:
                mac = (
                    (self._last_device.mac if self._last_device is not None and self._last_device.mac else None)
                    or self.target_mac
                    or self._last_mac
                )
            picked_dev: BluetoothAudioDevice | None = None
            if not mac:
                devices = await self.discover_devices()
                picked_dev = self._pick_device(devices)
                mac = picked_dev.mac if picked_dev is not None and picked_dev.mac else None
            if not mac:
                return None

            # Preserve cached MAC + label BEFORE clearing `_last_device` so `--bt-name` (`name_hint`)
            # auto-reconnect still works even if this reset fails or is cancelled mid-flight!
            if self._last_device is not None and self._last_device.mac == mac:
                self._remember_device_identity(self._last_device)
            elif picked_dev is not None and picked_dev.mac == mac:
                self._remember_device_identity(picked_dev)

            old_card_id = (
                self._last_device.card_id
                if (self._last_device is not None and self._last_device.mac == mac)
                else (picked_dev.card_id if (picked_dev is not None and picked_dev.mac == mac) else None)
            )
            self._reset_gen += 1
            self._resetting = True
            try:
                await self._disconnect_bluez_mac(mac)
                self._last_device = None
                wait_limit = max(0.05, float(disconnect_wait_sec))
                drop_deadline = asyncio.get_running_loop().time() + wait_limit
                card_dropped = False
                while asyncio.get_running_loop().time() < drop_deadline:
                    devices = await self.discover_devices()
                    cur = self._pick_device(devices, target_mac=mac, name_hint=None)
                    if cur is None:
                        card_dropped = True
                        break
                    await asyncio.sleep(min(0.15, wait_limit))
                # Brief settle pause after PipeWire drops the old card so BlueZ finishes releasing eSCO
                if card_dropped and wait_limit >= 0.4:
                    await asyncio.sleep(min(0.4, wait_limit * 0.4))

                return await self._ensure_hfp_duplex_unlocked(
                    target_mac=mac,
                    name_hint=None,
                    set_default=set_default,
                    reconnect_if_missing=True,
                    profile_wait_sec=max(1.0, float(profile_wait_sec)),
                    force_connect=True,
                    avoid_stale_card_id=old_card_id if not card_dropped else None,
                )
            finally:
                self._resetting = False

    async def _ensure_hfp_duplex_unlocked(
        self,
        *,
        target_mac: str | None = None,
        name_hint: str | None = None,
        set_default: bool = True,
        reconnect_if_missing: bool = True,
        profile_wait_sec: float = 3.0,
        force_connect: bool = False,
        avoid_stale_card_id: int | None = None,
    ) -> BluetoothAudioDevice | None:
        pinned_mac: str | None = None
        if target_mac is not None and str(target_mac).strip():
            pinned_mac = normalize_mac(target_mac)
            if pinned_mac is None:
                raise ValueError(f"Invalid Bluetooth MAC address: {target_mac!r}")
        elif self.target_mac:
            pinned_mac = self.target_mac

        eff_name_hint = name_hint if name_hint is not None else self.name_hint
        dev: BluetoothAudioDevice | None = None
        if not force_connect:
            devices = await self.discover_devices()
            if pinned_mac:
                dev = self._pick_device(devices, target_mac=pinned_mac, name_hint=eff_name_hint)
            elif eff_name_hint:
                # Name hint specified on an unpinned manager: filter matching candidates first,
                # preferring `_last_mac` only if that device also satisfies `eff_name_hint`.
                needle = eff_name_hint.strip().lower()
                matched_by_name = [
                    d for d in devices if needle in f"{d.description} {d.card_name}".lower()
                ]
                if self._last_mac and matched_by_name:
                    dev = self._pick_device(matched_by_name, target_mac=self._last_mac, name_hint=None)
                if dev is None and matched_by_name:
                    dev = self._pick_device(matched_by_name, target_mac=None, name_hint=None)
            else:
                # Unpinned mode (8a): prefer last seen MAC if currently connected, else auto-pick any
                # other connected headset before attempting `bluetoothctl connect` on the previous MAC.
                if self._last_mac:
                    dev = self._pick_device(devices, target_mac=self._last_mac, name_hint=None)
                if dev is None:
                    dev = self._pick_device(devices, target_mac=None, name_hint=None)

        reconnect_mac: str | None = pinned_mac
        if reconnect_mac is None and self._last_mac:
            if not eff_name_hint:
                reconnect_mac = self._last_mac
            else:
                cached_label = self._last_device_label or (
                    f"{self._last_device.description} {self._last_device.card_name}".strip().lower()
                    if self._last_device is not None
                    else ""
                )
                if eff_name_hint.strip().lower() in cached_label:
                    reconnect_mac = self._last_mac
        if (force_connect or dev is None) and reconnect_if_missing and reconnect_mac:
            connected = await self._connect_bluez_mac(reconnect_mac)
            # Under `force_connect=True`, always poll briefly even if `bluetoothctl connect` failed
            # (e.g., headset initiated a concurrent reconnect causing BlueZ InProgress/timeout).
            if connected or force_connect:
                poll_budget = max(0.5, profile_wait_sec) if connected else min(2.0, max(0.5, profile_wait_sec))
                now = asyncio.get_running_loop().time()
                deadline = now + poll_budget
                stale_grace = now + min(1.5, max(0.3, poll_budget * 0.4))
                fallback_dev: BluetoothAudioDevice | None = None
                while asyncio.get_running_loop().time() < deadline:
                    devices = await self.discover_devices()
                    cand = self._pick_device(devices, target_mac=reconnect_mac, name_hint=eff_name_hint)
                    if cand is not None:
                        fallback_dev = cand
                        is_stale = (
                            avoid_stale_card_id is not None
                            and cand.card_id == avoid_stale_card_id
                            and asyncio.get_running_loop().time() < stale_grace
                        )
                        has_hfp = (
                            select_hfp_profile(cand.available_profiles, preferred_profiles=self.preferred_profiles)
                            is not None
                        )
                        if not is_stale and has_hfp:
                            dev = cand
                            break
                    await asyncio.sleep(0.2)
                if dev is None:
                    dev = fallback_dev

        if dev is None:
            self._last_device = None
            return None

        self._remember_device_identity(dev)

        target_prof = select_hfp_profile(dev.available_profiles, preferred_profiles=self.preferred_profiles)
        if target_prof is None:
            self._last_device = None
            return None

        prof_idx, prof_name = target_prof
        needs_switch = (dev.active_profile != prof_name) or not dev.is_hfp_duplex_ready
        if needs_switch:
            rc_sw, _, _ = await self._run(["wpctl", "set-profile", str(dev.card_id), str(prof_idx)], 5.0)
            if rc_sw != 127:
                latest_refreshed: BluetoothAudioDevice | None = None
                deadline = asyncio.get_running_loop().time() + max(0.4, profile_wait_sec)
                while True:
                    devices = await self.discover_devices()
                    refreshed = self._pick_device(
                        devices,
                        target_mac=dev.mac or pinned_mac,
                        name_hint=eff_name_hint,
                    )
                    latest_refreshed = refreshed
                    if refreshed is not None:
                        dev = refreshed
                        # Break early ONLY once exact target profile (e.g. mSBC over CVSD) is active!
                        if dev.is_hfp_duplex_ready and dev.active_profile == prof_name:
                            break
                    if asyncio.get_running_loop().time() >= deadline:
                        break
                    await asyncio.sleep(0.15)
                # Do NOT return a stale pre-switch snapshot if the headset vanished mid-switch!
                if latest_refreshed is None:
                    self._last_device = None
                    return None

        if not dev.is_hfp_duplex_ready:
            self._last_device = None
            return None

        if set_default:
            if dev.sink_id is not None:
                await self._run(["wpctl", "set-default", str(dev.sink_id)], 3.0)
            if dev.source_id is not None:
                await self._run(["wpctl", "set-default", str(dev.source_id)], 3.0)

        await self._apply_mic_volume(dev)

        self._last_device = dev
        self._remember_device_identity(dev)
        return dev

    async def _apply_mic_volume(self, dev: BluetoothAudioDevice) -> None:
        """Apply calibrated PipeWire BT HFP mic gain (`wpctl set-mute 0` + `set-volume`) when configured."""
        if self.mic_volume is not None and dev.source_id is not None:
            await self._run(["wpctl", "set-mute", str(dev.source_id), "0"], 3.0)
            await self._run(["wpctl", "set-volume", str(dev.source_id), f"{self.mic_volume:.2f}"], 3.0)

    async def probe_raw_source_is_zero(self, source_name: str, *, duration_sec: float = 0.50) -> bool | None:
        """Non-disruptively sample a raw PipeWire source (`bluez_input.*`) to distinguish dead eSCO from AEC dither.

        Returns:
          - `True` if >= 100 ms of PCM was captured and every sample is mathematically 0;
          - `False` if any non-zero sample was observed (mic is alive);
          - `None` if probing is unavailable or inconclusive.
        """
        src = (source_name or "").strip()
        if not src or shutil.which("pw-record") is None:
            return None
        # Verify the exact target source node exists in PipeWire before spawning `pw-record`,
        # preventing WirePlumber from silently falling back to an onboard ALSA mic on a missing node.
        rc_dump, out_dump, _ = await self._run(["pw-dump"], 4.0)
        if rc_dump != 0 or not out_dump.strip():
            return None
        try:
            objs = json.loads(out_dump)
            if not isinstance(objs, list) or not any(
                isinstance(o, dict)
                and o.get("type") == "PipeWire:Interface:Node"
                and (((o.get("info") or {}).get("props") or {}).get("node.name") == src)
                for o in objs
            ):
                return None
        except (json.JSONDecodeError, TypeError, AttributeError):
            return None
        dur = max(0.25, min(1.5, float(duration_sec)))
        target_bytes = int(16000 * 2 * dur)
        supports_raw = detect_pw_cat_supports_raw("pw-record")
        argv = [
            "pw-record",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
        ]
        if supports_raw:
            argv.append("--raw")
        argv.extend(
            [
                "--target",
                src,
                "--properties",
                "node.dont-reconnect=true",
                "-",
            ]
        )
        if not supports_raw and shutil.which("stdbuf") is not None:
            argv = ["stdbuf", "-i0", "-o0", *argv]
        proc: asyncio.subprocess.Process | None = None
        buf = bytearray()

        def _pcm_payload(raw_bytes: bytearray) -> bytes:
            if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
                data_idx = raw_bytes.find(b"data", 12, min(len(raw_bytes), 256))
                if data_idx >= 12 and len(raw_bytes) >= data_idx + 8:
                    return bytes(raw_bytes[data_idx + 8 :])
                return bytes(raw_bytes[44:])
            return bytes(raw_bytes)

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=_build_posix_audio_env(),
            )
            assert proc.stdout is not None
            deadline = asyncio.get_running_loop().time() + dur + 0.6
            while len(buf) < target_bytes:
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0.0:
                    break
                try:
                    chunk = await asyncio.wait_for(
                        proc.stdout.read(min(2560, target_bytes - len(buf))),
                        timeout=rem,
                    )
                except asyncio.TimeoutError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                pcm = _pcm_payload(buf)
                if len(pcm) >= 64 and pcm.strip(b"\x00"):
                    return False
            pcm = _pcm_payload(buf)
            if len(pcm) < 3200:
                return None
            return not bool(pcm.strip(b"\x00"))
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        finally:
            await _terminate_process(proc)

    def start_monitor(
        self,
        *,
        on_reconnected: Callable[[BluetoothAudioDevice], Awaitable[None]],
        on_disconnected: Callable[[str], Awaitable[None]] | None = None,
        on_error: Callable[[Exception], Awaitable[None]] | None = None,
    ) -> None:
        """Start background HFP link monitor to auto-recover from BT headset drops or A2DP regressions."""
        if not self.auto_reconnect:
            return
        if self._monitor_task is not None and not self._monitor_task.done():
            return
        self._stop_requested = False
        self._monitor_task = asyncio.create_task(
            self._monitor_loop(
                on_reconnected=on_reconnected,
                on_disconnected=on_disconnected,
                on_error=on_error,
            ),
            name="tspi-bt-audio-monitor",
        )

    async def stop_monitor(self) -> None:
        self._stop_requested = True
        task = self._monitor_task
        self._monitor_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _spawn_pw_mon(self) -> Any | None:
        if self._pw_mon_factory is not None:
            return await self._pw_mon_factory()
        if not shutil.which("pw-mon"):
            return None
        argv = ["pw-mon", "-N"]
        if shutil.which("stdbuf"):
            argv = ["stdbuf", "-o0", *argv]
        return await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_build_posix_audio_env(),
        )

    @staticmethod
    def _add_device_ids(tracked_ids: set[int], dev: BluetoothAudioDevice | None) -> None:
        if dev is None:
            return
        for obj_id in (dev.card_id, dev.sink_id, dev.source_id):
            if obj_id is not None and obj_id > 0:
                tracked_ids.add(obj_id)

    def _seed_tracked_ids(self, tracked_ids: set[int]) -> None:
        self._add_device_ids(tracked_ids, self._last_device)

    async def _monitor_check_once(
        self,
        *,
        state: dict[str, Any],
        tracked_ids: set[int],
        on_reconnected: Callable[[BluetoothAudioDevice], Awaitable[None]],
        on_disconnected: Callable[[str], Awaitable[None]] | None,
        on_error: Callable[[Exception], Awaitable[None]] | None = None,
    ) -> bool:
        """Run one PipeWire BlueZ health/recovery check. Returns True if headset is healthy & HFP-ready."""
        if self._resetting:
            return False

        def _sync_after_reset() -> None:
            state["seen_reset_gen"] = self._reset_gen
            if self._last_device is not None and self._last_device.is_hfp_duplex_ready:
                state["disconnected_notified"] = False
                tracked_ids.clear()
                self._add_device_ids(tracked_ids, self._last_device)

        if state.get("seen_reset_gen", 0) != self._reset_gen:
            _sync_after_reset()
        start_reset_gen = self._reset_gen
        self.monitor_checks_count += 1
        try:
            watch_mac = self.target_mac or self._last_mac
            if not watch_mac and not self.name_hint:
                return True

            devices = await self.discover_devices()
            # Guard against TOCTOU overlap with an intentional `reset_hfp_connection()`
            if self._resetting or self._reset_gen != start_reset_gen:
                if not self._resetting:
                    _sync_after_reset()
                return False
            # Replace tracked IDs with live BlueZ object IDs so PipeWire global ID recycling
            # to unrelated streams (e.g. pw-record/pw-play) never causes spurious pw-dump checks.
            tracked_ids.clear()
            for d in devices:
                self._add_device_ids(tracked_ids, d)
            cur = self._pick_device(devices, target_mac=watch_mac, name_hint=self.name_hint)
            if cur is not None:
                self._remember_device_identity(cur)
                target_prof = select_hfp_profile(
                    cur.available_profiles,
                    preferred_profiles=self.preferred_profiles,
                )
                target_prof_name = target_prof[1] if target_prof is not None else None
                failed_upgrade = state["failed_upgrade_target"]
                if failed_upgrade is not None and (
                    failed_upgrade[0] != cur.card_id
                    or (target_prof_name is not None and cur.active_profile == target_prof_name)
                ):
                    state["failed_upgrade_target"] = None

                already_preferred = (
                    target_prof_name is None
                    or cur.active_profile == target_prof_name
                    or state["failed_upgrade_target"] == (cur.card_id, target_prof_name)
                )
                if cur.is_hfp_duplex_ready and already_preferred:
                    prev = self._last_device
                    self._last_device = cur
                    self._add_device_ids(tracked_ids, cur)
                    node_identity_changed = prev is None or (
                        prev.card_id != cur.card_id
                        or prev.sink_id != cur.sink_id
                        or prev.source_id != cur.source_id
                        or prev.sink_name != cur.sink_name
                        or prev.source_name != cur.source_name
                    )
                    if state["disconnected_notified"] or node_identity_changed:
                        state["disconnected_notified"] = False
                        await self._apply_mic_volume(cur)
                        await on_reconnected(cur)
                    return True
            else:
                state["failed_upgrade_target"] = None

            # Device disconnected, profile flipped away from HFP duplex, or degraded (e.g. CVSD -> mSBC)
            if self._resetting or self._reset_gen != start_reset_gen:
                if not self._resetting:
                    _sync_after_reset()
                return False
            if cur is None or not cur.is_hfp_duplex_ready:
                # Clear live `_last_device` immediately (preserving `_last_mac`/`_last_device_label`)
                # so callers never mistake a disconnected headset for an active HFP capture source.
                self._last_device = None
                if not state["disconnected_notified"]:
                    state["disconnected_notified"] = True
                    if on_disconnected is not None:
                        await on_disconnected(watch_mac or (cur.mac if cur else "unknown"))

            if self._resetting or self._reset_gen != start_reset_gen:
                if not self._resetting:
                    _sync_after_reset()
                return False
            recovered = await self.ensure_hfp_duplex(
                target_mac=self.target_mac,
                name_hint=self.name_hint,
                set_default=True,
                reconnect_if_missing=True,
            )
            if self._resetting or self._reset_gen != start_reset_gen:
                if not self._resetting:
                    _sync_after_reset()
                return False
            if recovered is not None and recovered.is_hfp_duplex_ready:
                # Prune pre-recovery stale IDs and track the newly established BlueZ object IDs
                tracked_ids.clear()
                self._add_device_ids(tracked_ids, recovered)
                rec_target = select_hfp_profile(
                    recovered.available_profiles,
                    preferred_profiles=self.preferred_profiles,
                )
                if rec_target is not None and recovered.active_profile != rec_target[1]:
                    state["failed_upgrade_target"] = (recovered.card_id, rec_target[1])
                else:
                    state["failed_upgrade_target"] = None
                state["disconnected_notified"] = False
                await on_reconnected(recovered)
                return True
            return False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if on_error is not None:
                try:
                    await on_error(exc)
                except Exception:
                    pass
            return False

    async def _monitor_loop(
        self,
        *,
        on_reconnected: Callable[[BluetoothAudioDevice], Awaitable[None]],
        on_disconnected: Callable[[str], Awaitable[None]] | None,
        on_error: Callable[[Exception], Awaitable[None]] | None = None,
    ) -> None:
        state: dict[str, Any] = {
            "disconnected_notified": False,
            "failed_upgrade_target": None,
            "seen_reset_gen": self._reset_gen,
        }
        tracked_ids: set[int] = set()
        self._seed_tracked_ids(tracked_ids)

        try:
            if self._use_event_monitor:
                await self._event_monitor_loop(
                    state=state,
                    tracked_ids=tracked_ids,
                    on_reconnected=on_reconnected,
                    on_disconnected=on_disconnected,
                    on_error=on_error,
                )
                return

            self.monitor_mode = "poll"
            while not self._stop_requested:
                await asyncio.sleep(self.reconnect_interval_sec)
                if self._stop_requested:
                    break
                await self._monitor_check_once(
                    state=state,
                    tracked_ids=tracked_ids,
                    on_reconnected=on_reconnected,
                    on_disconnected=on_disconnected,
                    on_error=on_error,
                )
        except asyncio.CancelledError:
            raise
        finally:
            self.monitor_mode = "idle"

    async def _event_monitor_loop(
        self,
        *,
        state: dict[str, Any],
        tracked_ids: set[int],
        on_reconnected: Callable[[BluetoothAudioDevice], Awaitable[None]],
        on_disconnected: Callable[[str], Awaitable[None]] | None,
        on_error: Callable[[Exception], Awaitable[None]] | None = None,
    ) -> None:
        """Event-driven PipeWire monitor (`pw-mon -N`) with bounded debounce & low-freq health fallback."""
        healthy = self._last_device is not None and self._last_device.is_hfp_duplex_ready
        max_debounce_ceiling = max(1.0, self.event_debounce_sec * 4.0)
        max_line_buf_bytes = 262144
        consecutive_fast_exits = 0
        while not self._stop_requested:
            proc: Any | None = None
            try:
                proc = await self._spawn_pw_mon()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                proc = None
                if on_error is not None:
                    try:
                        await on_error(exc)
                    except Exception:
                        pass

            if self._stop_requested:
                if proc is not None:
                    await _terminate_process(proc)
                break

            if proc is None or getattr(proc, "stdout", None) is None:
                # Fallback to periodic polling if `pw-mon` is unavailable on host
                self.monitor_mode = "poll"
                await asyncio.sleep(self.reconnect_interval_sec)
                if self._stop_requested:
                    break
                healthy = await self._monitor_check_once(
                    state=state,
                    tracked_ids=tracked_ids,
                    on_reconnected=on_reconnected,
                    on_disconnected=on_disconnected,
                    on_error=on_error,
                )
                continue

            self.monitor_mode = "event"
            stdout = proc.stdout
            use_chunk_read = isinstance(stdout, asyncio.StreamReader)
            pending_lines: deque[bytes] = deque()
            line_buf = bytearray()
            eof_seen = False
            read_task: asyncio.Task[bytes] | None = None

            started_mono = time.monotonic()
            # Suppress the initial full-graph dump printed by `pw-mon -N` on startup (harvest IDs only)
            settle_until = started_mono + min(0.25, self.event_debounce_sec)
            block_kind = ""
            block_id: int | None = None
            pending_check_at: float | None = None
            pending_since_mono: float | None = None
            next_fallback_at = started_mono + (
                self.fallback_poll_interval_sec if healthy else self.reconnect_interval_sec
            )

            def _arm_pending(now_ev: float) -> None:
                nonlocal pending_check_at, pending_since_mono
                if pending_since_mono is None:
                    pending_since_mono = now_ev
                pending_check_at = min(
                    now_ev + self.event_debounce_sec,
                    pending_since_mono + max_debounce_ceiling,
                )

            try:
                while not self._stop_requested:
                    if not pending_lines:
                        now = time.monotonic()
                        if (pending_check_at is not None and now >= pending_check_at) or now >= next_fallback_at:
                            pending_check_at = None
                            pending_since_mono = None
                            healthy = await self._monitor_check_once(
                                state=state,
                                tracked_ids=tracked_ids,
                                on_reconnected=on_reconnected,
                                on_disconnected=on_disconnected,
                                on_error=on_error,
                            )
                            next_fallback_at = time.monotonic() + (
                                self.fallback_poll_interval_sec if healthy else self.reconnect_interval_sec
                            )
                            continue
                        if eof_seen:
                            break
                        deadline = pending_check_at if pending_check_at is not None else next_fallback_at
                        wait_sec = max(0.005, deadline - now)
                        if read_task is None:
                            coro = stdout.read(8192) if use_chunk_read else stdout.readline()
                            read_task = asyncio.create_task(coro)
                        # Use asyncio.wait() rather than asyncio.wait_for() so CPython 3.11.2 NEVER
                        # swallows CancelledError when a buffered pw-mon line is immediately ready!
                        done, _ = await asyncio.wait({read_task}, timeout=wait_sec)
                        if read_task not in done:
                            continue
                        finished = read_task
                        read_task = None
                        try:
                            raw_data = finished.result()
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if on_error is not None:
                                try:
                                    await on_error(exc)
                                except Exception:
                                    pass
                            break

                        if not raw_data:
                            eof_seen = True
                            if use_chunk_read and line_buf:
                                pending_lines.append(bytes(line_buf))
                                line_buf.clear()
                            else:
                                break
                        elif use_chunk_read:
                            line_buf.extend(raw_data)
                            start = 0
                            while True:
                                nl = line_buf.find(b"\n", start)
                                if nl < 0:
                                    break
                                pending_lines.append(bytes(line_buf[start : nl + 1]))
                                start = nl + 1
                            if start > 0:
                                del line_buf[:start]
                            if len(line_buf) > max_line_buf_bytes:
                                line_buf.clear()
                            if not pending_lines:
                                continue
                        else:
                            pending_lines.append(
                                raw_data if isinstance(raw_data, (bytes, bytearray)) else str(raw_data).encode("utf-8")
                            )

                    raw_line = pending_lines.popleft()
                    line = raw_line.decode("utf-8", errors="replace")
                    top_token = line.rstrip("\r\n")
                    if top_token in ("added:", "changed:", "removed:"):
                        block_kind = top_token[:-1]
                        block_id = None
                        continue

                    if block_id is None:
                        id_match = _PW_MON_ID_RE.match(line)
                        if id_match:
                            block_id = int(id_match.group(1))
                            if block_kind == "removed" and block_id in tracked_ids:
                                # `pw-mon -N` only emits `added:` during initial graph dump, so a
                                # `removed:` on a tracked BlueZ ID is ALWAYS a real disconnect.
                                tracked_ids.discard(block_id)
                                _arm_pending(time.monotonic())
                            elif block_kind == "changed" and block_id in tracked_ids:
                                now_ev = time.monotonic()
                                if now_ev >= settle_until:
                                    _arm_pending(now_ev)
                            continue

                    if any(marker in line for marker in _PW_MON_BLUEZ_MARKERS):
                        if block_kind != "removed" and block_id is not None and block_id > 0:
                            tracked_ids.add(block_id)
                        now_ev = time.monotonic()
                        if now_ev >= settle_until:
                            _arm_pending(now_ev)
            finally:
                if read_task is not None:
                    if not read_task.done():
                        read_task.cancel()
                    await asyncio.gather(read_task, return_exceptions=True)
                await _terminate_process(proc)

            if self._stop_requested:
                break

            # `pw-mon` stream ended; apply exponential backoff on fast exits so a stopped/unreachable
            # PipeWire daemon never causes a tight subprocess respawn storm.
            uptime_sec = time.monotonic() - started_mono
            if uptime_sec < 1.0:
                consecutive_fast_exits += 1
                backoff_sec = min(self.reconnect_interval_sec, 0.5 * (2 ** min(consecutive_fast_exits - 1, 4)))
            else:
                consecutive_fast_exits = 0
                backoff_sec = min(0.5, self.reconnect_interval_sec)

            healthy = await self._monitor_check_once(
                state=state,
                tracked_ids=tracked_ids,
                on_reconnected=on_reconnected,
                on_disconnected=on_disconnected,
                on_error=on_error,
            )
            if self._stop_requested:
                break
            await asyncio.sleep(backoff_sec)


def probe_bluetooth_audio_sync() -> dict[str, Any]:
    """Synchronous diagnostic helper for `tspi-live doctor`."""
    if not shutil.which("pw-dump"):
        return {"available": False, "reason": "pw-dump not found", "devices": []}
    try:
        proc = subprocess.run(
            ["pw-dump"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=4.0,
            env=_build_posix_audio_env(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "reason": proc.stderr.strip() or f"rc={proc.returncode}", "devices": []}
        objs = json.loads(proc.stdout)
        devs = parse_pw_dump_bluetooth_devices(objs if isinstance(objs, list) else [])
        return {
            "available": True,
            "count": len(devs),
            "devices": [d.as_dict() for d in devs],
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc), "devices": []}


def probe_pipewire_aec_sync(
    *,
    source_name: str = DEFAULT_AEC_SOURCE_NAME,
    sink_name: str = DEFAULT_AEC_SINK_NAME,
) -> dict[str, Any]:
    """Synchronous read-only PipeWire WebRTC AEC probe for `tspi-live doctor`."""
    if not shutil.which("pw-dump"):
        return {"available": False, "reason": "pw_dump_missing"}
    try:
        cp = subprocess.run(
            ["pw-dump"],
            capture_output=True,
            text=True,
            timeout=5.0,
            env=_build_posix_audio_env(),
            check=False,
        )
        if cp.returncode != 0 or not cp.stdout.strip():
            return {"available": False, "reason": "pw_dump_failed"}
        objs = json.loads(cp.stdout)
        if not isinstance(objs, list):
            return {"available": False, "reason": "pw_dump_invalid"}
        return parse_pw_dump_aec_nodes(objs, source_name=source_name, sink_name=sink_name)
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
