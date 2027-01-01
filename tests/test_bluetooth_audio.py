"""Unit tests for `bluetooth_audio` (PipeWire pw-dump parsing, HFP mSBC locking, and auto-reconnect)."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from tspi_live.bluetooth_audio import (
    BluetoothAudioDevice,
    BluetoothAudioManager,
    normalize_mac,
    parse_pw_dump_bluetooth_devices,
    select_hfp_profile,
)


def _sample_pw_dump(*, hfp_active: bool, connected: bool = True, card_id: int = 91) -> list[dict[str, Any]]:
    if not connected:
        return [
            {
                "id": 80,
                "type": "PipeWire:Interface:Device",
                "info": {"props": {"device.name": "alsa_card.platform-es8388-sound"}},
            }
        ]

    active_prof = {"index": 261, "name": "headset-head-unit-msbc"} if hfp_active else {"index": 5, "name": "a2dp-sink-sbc"}
    objs: list[dict[str, Any]] = [
        {
            "id": card_id,
            "type": "PipeWire:Interface:Device",
            "info": {
                "props": {
                    "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                    "device.description": "Arctis Nova 3P Wireless",
                    "api.bluez5.address": "20:AF:1B:4D:42:DC",
                },
                "params": {
                    "Profile": [active_prof],
                    "EnumProfile": [
                        {"index": 0, "name": "off", "available": "yes"},
                        {"index": 5, "name": "a2dp-sink-sbc", "available": "yes"},
                        {"index": 260, "name": "headset-head-unit-cvsd", "available": "yes"},
                        {"index": 261, "name": "headset-head-unit-msbc", "available": "yes"},
                        {"index": 262, "name": "headset-head-unit-lc3", "available": "no"},
                    ],
                },
            },
        },
        {
            "id": 96 if hfp_active else 92,
            "type": "PipeWire:Interface:Node",
            "info": {
                "props": {
                    "node.name": "bluez_output.20_AF_1B_4D_42_DC.1",
                    "media.class": "Audio/Sink",
                    "device.id": card_id,
                    "api.bluez5.codec": "msbc" if hfp_active else "sbc",
                }
            },
        },
    ]
    if hfp_active:
        objs.append(
            {
                "id": 95,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "props": {
                        "node.name": "bluez_input.20_AF_1B_4D_42_DC.0",
                        "media.class": "Audio/Source",
                        "device.id": card_id,
                        "api.bluez5.codec": "msbc",
                    }
                },
            }
        )
    return objs


def test_normalize_mac_and_profile_selection() -> None:
    assert normalize_mac("20:af:1b:4d:42:dc") == "20:AF:1B:4D:42:DC"
    assert normalize_mac("20_AF_1B_4D_42_DC") == "20:AF:1B:4D:42:DC"
    assert normalize_mac("20-af-1b-4d-42-dc") == "20:AF:1B:4D:42:DC"
    assert normalize_mac("20:AF:1B; rm -rf /") is None
    assert normalize_mac("not-a-mac") is None

    devs_a2dp = parse_pw_dump_bluetooth_devices(_sample_pw_dump(hfp_active=False))
    assert len(devs_a2dp) == 1
    d = devs_a2dp[0]
    assert d.mac == "20:AF:1B:4D:42:DC"
    assert d.description == "Arctis Nova 3P Wireless"
    assert d.is_hfp_duplex_ready is False
    assert d.has_msbc is True
    # Unavailable profile (`lc3`, available="no") MUST be excluded
    assert all(name != "headset-head-unit-lc3" for _, name in d.available_profiles)
    assert select_hfp_profile(d.available_profiles) == (261, "headset-head-unit-msbc")


def test_bluetooth_audio_manager_switches_to_msbc_and_auto_reconnects() -> None:
    async def _run() -> None:
        import json

        state = {"connected": True, "hfp": False, "card_id": 91}
        calls: list[list[str]] = []

        async def _fake_run(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            calls.append(cmd)
            if cmd == ["pw-dump"]:
                return (0, json.dumps(_sample_pw_dump(hfp_active=state["hfp"], connected=state["connected"], card_id=state["card_id"])), "")
            if cmd[:2] == ["wpctl", "set-profile"]:
                if cmd[3] == "261":
                    state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["wpctl", "set-default"]:
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                state["connected"] = True
                state["hfp"] = False
                state["card_id"] = 105
                return (0, "Connection successful\n", "")
            return (1, "", "unexpected cmd")

        mgr = BluetoothAudioManager(reconnect_interval_sec=0.2, cmd_runner=_fake_run)

        # 1) Initial A2DP headset -> switches to HFP mSBC (261) and sets default sink & source
        dev = await mgr.ensure_hfp_duplex(set_default=True)
        assert dev is not None
        assert dev.is_hfp_duplex_ready is True
        assert dev.active_profile == "headset-head-unit-msbc"
        assert dev.sink_name == "bluez_output.20_AF_1B_4D_42_DC.1"
        assert dev.source_name == "bluez_input.20_AF_1B_4D_42_DC.0"
        assert ["wpctl", "set-profile", "91", "261"] in calls
        assert ["wpctl", "set-default", "96"] in calls
        assert ["wpctl", "set-default", "95"] in calls

        # 2) Background monitor detects disconnect -> reconnects via bluetoothctl -> re-locks HFP mSBC
        disconnected_macs: list[str] = []
        reconnected_devs: list[BluetoothAudioDevice] = []
        reconnected_evt = asyncio.Event()

        async def _on_disc(mac: str) -> None:
            disconnected_macs.append(mac)

        async def _on_reconn(d: BluetoothAudioDevice) -> None:
            reconnected_devs.append(d)
            reconnected_evt.set()

        mgr.start_monitor(on_reconnected=_on_reconn, on_disconnected=_on_disc)
        state["connected"] = False
        state["hfp"] = False

        await asyncio.wait_for(reconnected_evt.wait(), timeout=2.5)
        await mgr.stop_monitor()

        assert disconnected_macs == ["20:AF:1B:4D:42:DC"]
        assert len(reconnected_devs) == 1
        assert reconnected_devs[0].card_id == 105
        assert reconnected_devs[0].is_hfp_duplex_ready is True
        assert ["bluetoothctl", "connect", "20:AF:1B:4D:42:DC"] in calls

    asyncio.run(_run())


def test_bluetooth_audio_r1_regressions_cvsd_upgrade_monitor_resilience_autopick_and_validation() -> None:
    """Regressions for Reviewer 1 #3b (monitor exception survival), #5 (CVSD->mSBC upgrade), #8a/b/c (unpinned switch, ID change, late arrival), #9 (invalid MAC)."""
    import json
    import pytest

    # #9: Invalid MAC raises ValueError immediately
    with pytest.raises(ValueError):
        BluetoothAudioManager(target_mac="20:AF:1B:4D:42:ZZ")

    async def _run() -> None:
        # #5: CVSD -> mSBC upgrade MUST NOT break early on poll #1 while old CVSD nodes remain
        poll_n = 0

        def _cvsd_then_msbc(active_name: str, codec: str, sink_id: int, src_id: int) -> str:
            return json.dumps(
                [
                    {
                        "id": 91,
                        "type": "PipeWire:Interface:Device",
                        "info": {
                            "props": {
                                "device.name": "bluez_card.20_AF_1B_4D_42_DC",
                                "device.description": "Arctis Nova 3P Wireless",
                                "api.bluez5.address": "20:AF:1B:4D:42:DC",
                            },
                            "params": {
                                "Profile": [{"index": 260 if codec == "cvsd" else 261, "name": active_name}],
                                "EnumProfile": [
                                    {"index": 260, "name": "headset-head-unit-cvsd", "available": "yes"},
                                    {"index": 261, "name": "headset-head-unit-msbc", "available": "yes"},
                                ],
                            },
                        },
                    },
                    {"id": sink_id, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": "bluez_output.20_AF_1B_4D_42_DC.1", "media.class": "Audio/Sink", "device.id": 91, "api.bluez5.codec": codec}}},
                    {"id": src_id, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": "bluez_input.20_AF_1B_4D_42_DC.0", "media.class": "Audio/Source", "device.id": 91, "api.bluez5.codec": codec}}},
                ]
            )

        async def _cmd_upgrade(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            nonlocal poll_n
            if list(argv) == ["pw-dump"]:
                poll_n += 1
                if poll_n <= 2:
                    return (0, _cvsd_then_msbc("headset-head-unit-cvsd", "cvsd", 92, 93), "")
                return (0, _cvsd_then_msbc("headset-head-unit-msbc", "msbc", 98, 99), "")
            return (0, "", "")

        mgr_up = BluetoothAudioManager(cmd_runner=_cmd_upgrade)
        dev_up = await mgr_up.ensure_hfp_duplex(set_default=False, profile_wait_sec=2.0)
        assert dev_up is not None
        assert dev_up.active_profile == "headset-head-unit-msbc"
        assert dev_up.sink_id == 98 and dev_up.source_id == 99

        # #8a: Unpinned manager connected to Headset A switches seamlessly to Headset B!
        def _single_bt_dump(mac: str, desc: str, card_id: int, sink_id: int, src_id: int) -> str:
            tok = mac.replace(":", "_")
            return json.dumps(
                [
                    {
                        "id": card_id,
                        "type": "PipeWire:Interface:Device",
                        "info": {
                            "props": {"device.name": f"bluez_card.{tok}", "device.description": desc, "api.bluez5.address": mac},
                            "params": {
                                "Profile": [{"index": 261, "name": "headset-head-unit-msbc"}],
                                "EnumProfile": [{"index": 261, "name": "headset-head-unit-msbc", "available": "yes"}],
                            },
                        },
                    },
                    {"id": sink_id, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": f"bluez_output.{tok}.1", "media.class": "Audio/Sink", "device.id": card_id, "api.bluez5.codec": "msbc"}}},
                    {"id": src_id, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": f"bluez_input.{tok}.0", "media.class": "Audio/Source", "device.id": card_id, "api.bluez5.codec": "msbc"}}},
                ]
            )

        cur_dump = {"payload": _single_bt_dump("11:11:11:11:11:11", "Headset A", 50, 51, 52)}

        async def _cmd_switch(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            if list(argv) == ["pw-dump"]:
                return (0, cur_dump["payload"], "")
            return (0, "", "")

        mgr_sw = BluetoothAudioManager(cmd_runner=_cmd_switch)
        d1 = await mgr_sw.ensure_hfp_duplex(set_default=False)
        assert d1 is not None and d1.mac == "11:11:11:11:11:11"
        # Switch to Headset B while Headset A is gone
        cur_dump["payload"] = _single_bt_dump("22:22:22:22:22:22", "Headset B", 60, 61, 62)
        d2 = await mgr_sw.ensure_hfp_duplex(set_default=False)
        assert d2 is not None and d2.mac == "22:22:22:22:22:22"

        # #3b + #8b + #8c: Monitor survives transient exception, fires on late arrival (prev is None),
        # and fires on fast reconnect with identical node names but new PipeWire IDs!
        tick = 0
        errors: list[Exception] = []
        reconnected: list[BluetoothAudioDevice] = []
        got_two = asyncio.Event()

        async def _cmd_mon(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            nonlocal tick
            if list(argv) == ["pw-dump"]:
                tick += 1
                if tick == 1:
                    raise OSError("transient pw-dump failure")
                if tick == 2:
                    return (0, _single_bt_dump("20:AF:1B:4D:42:DC", "Nova 3P", 91, 96, 97), "")
                return (0, _single_bt_dump("20:AF:1B:4D:42:DC", "Nova 3P", 105, 110, 111), "")
            return (0, "", "")

        mgr_mon = BluetoothAudioManager(target_mac="20:AF:1B:4D:42:DC", reconnect_interval_sec=0.2, cmd_runner=_cmd_mon)

        async def _on_r(dev: BluetoothAudioDevice) -> None:
            reconnected.append(dev)
            if len(reconnected) >= 2:
                got_two.set()

        async def _on_e(exc: Exception) -> None:
            errors.append(exc)

        mgr_mon.start_monitor(on_reconnected=_on_r, on_error=_on_e)
        await asyncio.wait_for(got_two.wait(), timeout=2.5)
        await mgr_mon.stop_monitor()

        assert len(errors) >= 1
        assert [d.card_id for d in reconnected[:2]] == [91, 105]

        # R2v2-#4a: Monitor seeing headset on 8kHz CVSD when mSBC is available MUST upgrade to mSBC!
        cvsd_state = {"profile": "headset-head-unit-cvsd", "codec": "cvsd", "set_profile_calls": 0}
        upgraded_events: list[BluetoothAudioDevice] = []
        got_msbc = asyncio.Event()

        def _dual_codec_dump(profile: str, codec: str) -> str:
            tok = "20_AF_1B_4D_42_DC"
            return json.dumps(
                [
                    {
                        "id": 91,
                        "type": "PipeWire:Interface:Device",
                        "info": {
                            "props": {"device.name": f"bluez_card.{tok}", "device.description": "Nova 3P", "api.bluez5.address": "20:AF:1B:4D:42:DC"},
                            "params": {
                                "Profile": [{"index": 261 if codec == "msbc" else 260, "name": profile}],
                                "EnumProfile": [
                                    {"index": 260, "name": "headset-head-unit-cvsd", "available": "yes"},
                                    {"index": 261, "name": "headset-head-unit-msbc", "available": "yes"},
                                ],
                            },
                        },
                    },
                    {"id": 96, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": f"bluez_output.{tok}.1", "media.class": "Audio/Sink", "device.id": 91, "api.bluez5.codec": codec}}},
                    {"id": 97, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": f"bluez_input.{tok}.0", "media.class": "Audio/Source", "device.id": 91, "api.bluez5.codec": codec}}},
                ]
            )

        async def _cmd_upgrade(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            args = list(argv)
            if args == ["pw-dump"]:
                return (0, _dual_codec_dump(cvsd_state["profile"], cvsd_state["codec"]), "")
            if args[:2] == ["wpctl", "set-profile"] and args[-1] == "261":
                cvsd_state["set_profile_calls"] += 1
                cvsd_state["profile"] = "headset-head-unit-msbc"
                cvsd_state["codec"] = "msbc"
                return (0, "", "")
            return (0, "", "")

        mgr_up = BluetoothAudioManager(target_mac="20:AF:1B:4D:42:DC", reconnect_interval_sec=0.15, cmd_runner=_cmd_upgrade)

        async def _on_up(dev: BluetoothAudioDevice) -> None:
            upgraded_events.append(dev)
            if dev.active_profile == "headset-head-unit-msbc":
                got_msbc.set()

        mgr_up.start_monitor(on_reconnected=_on_up)
        await asyncio.wait_for(got_msbc.wait(), timeout=2.0)
        await mgr_up.stop_monitor()
        assert cvsd_state["set_profile_calls"] == 1
        assert upgraded_events[-1].active_profile == "headset-head-unit-msbc"
        assert upgraded_events[-1].sink_codec == "msbc"

        # R2v2-#4b: Mid-switch disconnect (post-switch pw-dump returns []) MUST return None (no ghost CVSD device!)
        ghost_calls = {"dump": 0, "set_default": 0}

        async def _cmd_ghost(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            args = list(argv)
            if args == ["pw-dump"]:
                ghost_calls["dump"] += 1
                if ghost_calls["dump"] == 1:
                    return (0, _dual_codec_dump("headset-head-unit-cvsd", "cvsd"), "")
                return (0, "[]", "")
            if args[:2] == ["wpctl", "set-default"]:
                ghost_calls["set_default"] += 1
            return (0, "", "")

        mgr_ghost = BluetoothAudioManager(target_mac="20:AF:1B:4D:42:DC", cmd_runner=_cmd_ghost)
        res_ghost = await mgr_ghost.ensure_hfp_duplex(set_default=True, reconnect_if_missing=False, profile_wait_sec=0.45)
        assert res_ghost is None
        assert ghost_calls["set_default"] == 0

        # R2v2-#4c: Unpinned manager with cached _last_mac MUST still honor explicit name_hint="Sony"!
        two_headsets = json.dumps(
            json.loads(_single_bt_dump("20:AF:1B:4D:42:DC", "Nova 3P", 91, 96, 97))
            + json.loads(_single_bt_dump("33:33:33:33:33:33", "Sony WH-1000XM5", 120, 121, 122))
        )

        async def _cmd_two(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            if list(argv) == ["pw-dump"]:
                return (0, two_headsets, "")
            return (0, "", "")

        mgr_hint = BluetoothAudioManager(cmd_runner=_cmd_two)
        d_first = await mgr_hint.ensure_hfp_duplex(set_default=False)
        assert d_first is not None and "Nova" in d_first.description
        d_sony = await mgr_hint.ensure_hfp_duplex(name_hint="Sony", set_default=False)
        assert d_sony is not None and "Sony" in d_sony.description and d_sony.mac == "33:33:33:33:33:33"

    asyncio.run(_run())


def test_bluetooth_event_driven_pw_mon_zero_idle_polling_and_tracked_removal() -> None:
    """PR #4 Tier 1: event-driven `pw-mon -N` monitor avoids idle `pw-dump` polling, coalesces bursts, and detects `removed: id:`."""
    import json

    async def _run() -> None:
        state = {"connected": True, "hfp": True, "card_id": 91, "pw_dump_calls": 0}
        disconnected_macs: list[str] = []
        reconnected_devs: list[BluetoothAudioDevice] = []
        reconnected_evt = asyncio.Event()

        class _FakeMonStdout:
            def __init__(self) -> None:
                self._q: asyncio.Queue[bytes] = asyncio.Queue()

            def push_lines(self, text: str) -> None:
                for ln in text.splitlines(keepends=True):
                    self._q.put_nowait(ln.encode("utf-8"))

            def push_eof(self) -> None:
                self._q.put_nowait(b"")

            async def readline(self) -> bytes:
                return await self._q.get()

        class _FakeMonProc:
            def __init__(self) -> None:
                self.stdout = _FakeMonStdout()
                self.returncode: int | None = None
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = 0
                self.stdout.push_eof()

            def kill(self) -> None:
                self.terminated = True
                self.returncode = -9
                self.stdout.push_eof()

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        mon_procs: list[_FakeMonProc] = []

        async def _spawn_fake_mon() -> Any:
            p = _FakeMonProc()
            # Initial startup graph dump (should be harvested for IDs without triggering immediate pw-dump!)
            p.stdout.push_lines(
                "added:\n"
                "\tid: 91\n"
                "\ttype: PipeWire:Interface:Device (version 3)\n"
                '\t\tdevice.name = "bluez_card.20_AF_1B_4D_42_DC"\n'
                "added:\n"
                "\tid: 96\n"
                "\ttype: PipeWire:Interface:Node (version 3)\n"
                '\t\tnode.name = "bluez_output.20_AF_1B_4D_42_DC.1"\n'
            )
            mon_procs.append(p)
            return p

        async def _fake_run(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd == ["pw-dump"]:
                state["pw_dump_calls"] += 1
                return (0, json.dumps(_sample_pw_dump(hfp_active=state["hfp"], connected=state["connected"], card_id=state["card_id"])), "")
            if cmd[:2] == ["wpctl", "set-profile"]:
                state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["wpctl", "set-default"]:
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                state["connected"] = True
                state["hfp"] = False
                state["card_id"] = 108
                return (0, "Connection successful\n", "")
            return (0, "", "")

        mgr = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=0.4,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_fake_run,
            pw_mon_factory=_spawn_fake_mon,
        )
        # Seed initial connected headset
        dev = await mgr.ensure_hfp_duplex(set_default=False)
        assert dev is not None and dev.is_hfp_duplex_ready
        dumps_after_init = state["pw_dump_calls"]

        async def _on_disc(mac: str) -> None:
            disconnected_macs.append(mac)

        async def _on_reconn(d: BluetoothAudioDevice) -> None:
            reconnected_devs.append(d)
            reconnected_evt.set()

        mgr.start_monitor(on_reconnected=_on_reconn, on_disconnected=_on_disc)
        # Idle for 0.35s while connected -> ZERO pw-dump polling storms!
        await asyncio.sleep(0.35)
        assert mgr.monitor_mode == "event"
        assert state["pw_dump_calls"] == dumps_after_init
        assert len(mon_procs) == 1

        # Push a burst of `removed:` lines referencing ONLY tracked sink id 96 (no "bluez" substring!)
        state["connected"] = False
        state["hfp"] = False
        mon_procs[0].stdout.push_lines("removed:\n\tid: 96\nremoved:\n\tid: 95\nremoved:\n\tid: 91\n")

        await asyncio.wait_for(reconnected_evt.wait(), timeout=2.0)
        await mgr.stop_monitor()

        assert disconnected_macs == ["20:AF:1B:4D:42:DC"]
        assert len(reconnected_devs) == 1 and reconnected_devs[0].card_id == 108
        assert mon_procs[0].terminated is True

    asyncio.run(_run())


def test_bluetooth_pw_mon_r1_regressions_nested_ids_chatter_flapping_readline_err_and_id_recycling() -> None:
    """PR #4 R1 regressions: nested SPA param id lines, chatter deadline starvation, bounded flapping debounce, readline error recovery, and stale ID pruning."""
    import json

    async def _run() -> None:
        class _ScriptedStdout:
            def __init__(self) -> None:
                self._q: asyncio.Queue[bytes | Exception] = asyncio.Queue()

            def push_lines(self, text: str) -> None:
                for ln in text.splitlines(keepends=True):
                    self._q.put_nowait(ln.encode("utf-8"))

            def push_error(self, exc: Exception) -> None:
                self._q.put_nowait(exc)

            def push_eof(self) -> None:
                self._q.put_nowait(b"")

            async def readline(self) -> bytes:
                item = await self._q.get()
                if isinstance(item, Exception):
                    raise item
                return item

        class _ScriptedProc:
            def __init__(self) -> None:
                self.stdout = _ScriptedStdout()
                self.returncode: int | None = None
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = 0
                self.stdout.push_eof()

            def kill(self) -> None:
                self.terminated = True
                self.returncode = -9
                self.stdout.push_eof()

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        # 1) Nested SPA param `id:1`/`id:3` lines MUST NOT clobber `block_id` or pollute `tracked_ids`,
        #    and recycled old BlueZ IDs (96/95/91 -> reused by pw-record) MUST trigger 0 pw-dump calls!
        state = {"connected": True, "hfp": True, "card_id": 91, "pw_dump_calls": 0}
        procs: list[_ScriptedProc] = []
        reconn_evt = asyncio.Event()
        errors: list[Exception] = []

        async def _spawn_mon() -> Any:
            p = _ScriptedProc()
            # Startup dump containing REAL PipeWire 0.3.65 nested SPA param id lines BEFORE & AFTER bluez marker!
            p.stdout.push_lines(
                "added:\n"
                "\tid: 91\n"
                "\ttype: PipeWire:Interface:Device (version 3)\n"
                " \t  id:1 (Spa:Enum:ParamId:PropInfo)\n"
                " \t  id:3 (Spa:Enum:ParamId:EnumFormat)\n"
                '\t\tdevice.name = "bluez_card.20_AF_1B_4D_42_DC"\n'
                "added:\n"
                "\tid: 96\n"
                "\ttype: PipeWire:Interface:Node (version 3)\n"
                " \t  id:3 (Spa:Enum:ParamId:EnumFormat)\n"
                '\t\tnode.name = "bluez_output.20_AF_1B_4D_42_DC.1"\n'
            )
            procs.append(p)
            return p

        async def _run_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd == ["pw-dump"]:
                state["pw_dump_calls"] += 1
                return (
                    0,
                    json.dumps(_sample_pw_dump(hfp_active=state["hfp"], connected=state["connected"], card_id=state["card_id"])),
                    "",
                )
            if cmd[:2] == ["wpctl", "set-profile"]:
                state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["wpctl", "set-default"]:
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                state["connected"] = True
                state["hfp"] = False
                state["card_id"] = 200
                return (0, "Connection successful\n", "")
            return (0, "", "")

        mgr = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=0.4,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_run_cmd,
            pw_mon_factory=_spawn_mon,
        )
        assert await mgr.ensure_hfp_duplex(set_default=False) is not None

        async def _on_r(d: BluetoothAudioDevice) -> None:
            if d.card_id == 200:
                reconn_evt.set()

        async def _on_e(exc: Exception) -> None:
            errors.append(exc)

        mgr.start_monitor(on_reconnected=_on_r, on_error=_on_e)
        await asyncio.sleep(0.12)
        base_dumps = state["pw_dump_calls"]

        # Unrelated PipeWire `changed:` with top-level id 1 & 3 (previously polluted by nested SPA param ids!)
        procs[0].stdout.push_lines(
            "changed:\n\tid: 1\n \t  id:3 (Spa:Enum:ParamId:EnumFormat)\n"
            "changed:\n\tid: 3\n\t\tnode.name = \"alsa_output.dummy\"\n"
        )
        await asyncio.sleep(0.15)
        assert state["pw_dump_calls"] == base_dumps, "Nested SPA param id polluted tracked_ids!"

        # 2) Chatter starvation guard: arm a BlueZ disconnect while unrelated PipeWire chatter streams every 1ms!
        state["connected"] = False
        state["hfp"] = False
        procs[0].stdout.push_lines("removed:\n\tid: 91\n")

        async def _spam_chatter(proc_ref: _ScriptedProc) -> None:
            for i in range(180):
                proc_ref.stdout.push_lines(f"changed:\n\tid: 500\n\t\tprop.seq = \"{i}\"\n")
                await asyncio.sleep(0.002)

        chatter_task = asyncio.create_task(_spam_chatter(procs[0]))
        await asyncio.wait_for(reconn_evt.wait(), timeout=1.5)
        await chatter_task

        # 3) Recycled old ID (91 was pruned after reconnect to card 200!): `changed:`/`removed:` on id 91 -> 0 pw-dump!
        await asyncio.sleep(0.10)
        dumps_after_reconn = state["pw_dump_calls"]
        procs[0].stdout.push_lines("changed:\n\tid: 91\n\t\tnode.name = \"pw-record\"\nremoved:\n\tid: 91\n")
        await asyncio.sleep(0.15)
        assert state["pw_dump_calls"] == dumps_after_reconn, "Stale recycled BlueZ ID triggered spurious pw-dump!"

        # 4) readline() raising ValueError (e.g. >64KiB line) MUST NOT kill monitor; calls on_error & respawns pw-mon!
        procs[0].stdout.push_error(ValueError("Separator is found, but chunk is longer than limit"))
        await asyncio.sleep(0.65)
        assert len(errors) >= 1 and isinstance(errors[0], ValueError)
        assert procs[0].terminated is True
        assert len(procs) >= 2, "Event monitor did not respawn pw-mon after readline() error!"
        assert mgr.monitor_mode == "event"

        # 5) Rapid BlueZ flapping (< event_debounce_sec apart) MUST hit max debounce ceiling and still execute check!
        dumps_before_flap = state["pw_dump_calls"]
        t_flap_end = asyncio.get_running_loop().time() + 1.25
        while asyncio.get_running_loop().time() < t_flap_end:
            procs[-1].stdout.push_lines("changed:\n\tid: 200\n")
            await asyncio.sleep(0.02)
            if state["pw_dump_calls"] > dumps_before_flap:
                break
        assert state["pw_dump_calls"] > dumps_before_flap, "Rapid BlueZ flapping starved debounced check indefinitely!"

        await mgr.stop_monitor()
        assert all(p.terminated for p in procs)

        # 6) R2-CRITICAL (Python 3.11.2 wait_for cancel swallow): stop_monitor() mid-drain of 600+ ready
        #    lines MUST exit immediately (<1.0s), reap proc, and fire ZERO post-stop callbacks!
        post_stop_callbacks: list[str] = []
        burst_procs: list[_ScriptedProc] = []

        async def _spawn_burst() -> Any:
            p = _ScriptedProc()
            p.stdout.push_lines("".join(f"changed:\n\tid: 500\n\t\tprop.idx = \"{i}\"\n" for i in range(600)))
            burst_procs.append(p)
            return p

        async def _burst_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            if list(argv) == ["pw-dump"]:
                return (0, "[]", "")
            return (0, "", "")

        mgr_burst = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=0.2,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_burst_cmd,
            pw_mon_factory=_spawn_burst,
        )

        async def _post_reconn(d: BluetoothAudioDevice) -> None:
            post_stop_callbacks.append(f"reconn:{d.mac}")

        async def _post_disc(mac: str) -> None:
            post_stop_callbacks.append(f"disc:{mac}")

        mgr_burst.start_monitor(on_reconnected=_post_reconn, on_disconnected=_post_disc)
        await asyncio.sleep(0.01)
        await asyncio.wait_for(mgr_burst.stop_monitor(), timeout=1.0)
        assert mgr_burst.monitor_mode == "idle"
        assert len(burst_procs) == 1 and burst_procs[0].terminated is True
        await asyncio.sleep(0.25)
        assert post_stop_callbacks == []

        # 7) Real asyncio.StreamReader chunked read(8192) path: split lines across chunks + mid-drain stop
        sr_reader = asyncio.StreamReader()
        sr_reconn = asyncio.Event()
        sr_state = {"connected": True, "hfp": True, "card_id": 91}

        class _StreamReaderProc:
            def __init__(self) -> None:
                self.stdout = sr_reader
                self.returncode: int | None = None
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = 0
                sr_reader.feed_eof()

            def kill(self) -> None:
                self.terminated = True
                self.returncode = -9
                sr_reader.feed_eof()

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        sr_procs: list[_StreamReaderProc] = []

        async def _spawn_sr() -> Any:
            p = _StreamReaderProc()
            sr_procs.append(p)
            return p

        async def _sr_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd == ["pw-dump"]:
                return (
                    0,
                    json.dumps(_sample_pw_dump(hfp_active=sr_state["hfp"], connected=sr_state["connected"], card_id=sr_state["card_id"])),
                    "",
                )
            if cmd[:2] == ["wpctl", "set-profile"]:
                sr_state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                sr_state["connected"] = True
                sr_state["hfp"] = False
                sr_state["card_id"] = 222
                return (0, "Connection successful\n", "")
            return (0, "", "")

        mgr_sr = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=0.3,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_sr_cmd,
            pw_mon_factory=_spawn_sr,
        )
        assert await mgr_sr.ensure_hfp_duplex(set_default=False) is not None

        async def _on_sr_reconn(d: BluetoothAudioDevice) -> None:
            if d.card_id == 222:
                sr_reconn.set()

        mgr_sr.start_monitor(on_reconnected=_on_sr_reconn)
        # Feed startup + split-mid-line removal across two chunks
        sr_reader.feed_data(b"added:\n\tid: 91\n \t  id:1 (Spa:Enum:ParamId:PropInfo)\n\t\tdevice.name = \"bluez_card.20_AF_1B_4D_42_DC\"\n")
        await asyncio.sleep(0.08)
        sr_state["connected"] = False
        sr_state["hfp"] = False
        sr_reader.feed_data(b"remo")
        await asyncio.sleep(0.01)
        sr_reader.feed_data(b"ved:\n\tid: 91\n")
        await asyncio.wait_for(sr_reconn.wait(), timeout=1.5)
        # Flood 600 lines on StreamReader and stop immediately mid-drain
        sr_reader.feed_data(b"".join(f"changed:\n\tid: 777\n\t\tk = \"{i}\"\n".encode() for i in range(600)))
        await asyncio.wait_for(mgr_sr.stop_monitor(), timeout=1.0)
        assert sr_procs[0].terminated is True
        assert mgr_sr.monitor_mode == "idle"

        # 8) Stage-2 R2-3: Immediately exiting pw-mon MUST back off exponentially toward reconnect_interval_sec
        #    (no 10 subprocess/sec respawn storm when PipeWire is stopped/unreachable!)
        fast_spawns = {"n": 0}

        async def _spawn_eof_immediately() -> Any:
            fast_spawns["n"] += 1
            p = _ScriptedProc()
            p.stdout.push_eof()
            return p

        async def _empty_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            return (0, "[]", "")

        mgr_fast = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=3.0,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_empty_cmd,
            pw_mon_factory=_spawn_eof_immediately,
        )
        mgr_fast.start_monitor(on_reconnected=_post_reconn)
        await asyncio.sleep(1.3)
        await asyncio.wait_for(mgr_fast.stop_monitor(), timeout=1.0)
        # Backoff schedule: t=0s (spawn 1 -> sleep 0.5s), t=0.5s (spawn 2 -> sleep 1.0s) -> <= 3 spawns in 1.3s
        assert fast_spawns["n"] <= 3, f"Fast-exit respawn storm: {fast_spawns['n']} spawns in 1.3s"

        # 9) Stage-2 R2-4: `removed:` on a tracked BlueZ ID inside the initial settle_until window MUST
        #    still arm immediate disconnect/reconnect (NOT suppressed until 30s fallback poll!)
        early_reconn = asyncio.Event()
        early_state = {"connected": True, "hfp": True, "card_id": 91}

        async def _spawn_early_remove() -> Any:
            p = _ScriptedProc()
            # Push real `removed:` immediately at t=0ms (well inside 250ms settle_until!)
            p.stdout.push_lines("removed:\n\tid: 91\n")
            return p

        async def _early_cmd(argv: Sequence[str], timeout_sec: float) -> tuple[int, str, str]:
            cmd = list(argv)
            if cmd == ["pw-dump"]:
                return (
                    0,
                    json.dumps(
                        _sample_pw_dump(
                            hfp_active=early_state["hfp"],
                            connected=early_state["connected"],
                            card_id=early_state["card_id"],
                        )
                    ),
                    "",
                )
            if cmd[:2] == ["wpctl", "set-profile"]:
                early_state["hfp"] = True
                return (0, "", "")
            if cmd[:2] == ["bluetoothctl", "connect"]:
                early_state["connected"] = True
                early_state["hfp"] = False
                early_state["card_id"] = 333
                return (0, "Connection successful\n", "")
            return (0, "", "")

        mgr_early = BluetoothAudioManager(
            target_mac="20:AF:1B:4D:42:DC",
            reconnect_interval_sec=3.0,
            fallback_poll_interval_sec=30.0,
            event_debounce_sec=0.05,
            use_event_monitor=True,
            cmd_runner=_early_cmd,
            pw_mon_factory=_spawn_early_remove,
        )
        assert await mgr_early.ensure_hfp_duplex(set_default=False) is not None
        early_state["connected"] = False
        early_state["hfp"] = False

        async def _on_early_reconn(d: BluetoothAudioDevice) -> None:
            if d.card_id == 333:
                early_reconn.set()

        mgr_early.start_monitor(on_reconnected=_on_early_reconn)
        await asyncio.wait_for(early_reconn.wait(), timeout=1.0)
        await asyncio.wait_for(mgr_early.stop_monitor(), timeout=1.0)

    asyncio.run(_run())
