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
