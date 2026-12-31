"""Unit tests for `LocalUIEventBus` (NDJSON TCP/Unix + local WebSocket pub-sub & control)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tspi_live.config import UIBusConfig
from tspi_live.events import AssistantState, UIEvent
from tspi_live.ui_bus import LocalUIEventBus
from tspi_live.ws_client import AsyncWebSocketClient


def test_ui_bus_tcp_and_ws_broadcast_and_commands(tmp_path: Path) -> None:
    async def _run() -> None:
        received_cmds: list[dict] = []

        async def _on_cmd(cmd: dict) -> dict:
            received_cmds.append(cmd)
            return {"ok": True, "echo": cmd.get("cmd")}

        sock_path = str(tmp_path / "ui.sock")
        bus = LocalUIEventBus(
            UIBusConfig(enabled=True, unix_socket_path=sock_path, tcp_port=0, ws_port=0),
            command_handler=_on_cmd,
        )
        await bus.start()
        assert bus.tcp_port > 0
        assert bus.ws_port > 0

        try:
            # 1) Connect NDJSON client over localhost TCP
            r_tcp, w_tcp = await asyncio.open_connection("127.0.0.1", bus.tcp_port)
            hello_tcp = json.loads((await r_tcp.readline()).decode("utf-8"))
            assert hello_tcp["type"] == "hello"
            assert hello_tcp["state"] == AssistantState.SLEEP_KWS.value

            # 2) Connect local WebSocket client
            ws = AsyncWebSocketClient(f"ws://127.0.0.1:{bus.ws_port}/", ping_interval_sec=0.0)
            await ws.connect()
            hello_ws = json.loads(str(await ws.recv()))
            assert hello_ws["type"] == "hello"

            # 3) Broadcast state change -> both clients receive it
            await bus.publish(
                UIEvent(
                    type="state_changed",
                    state=AssistantState.LISTENING.value,
                    payload={"prev_state": "SLEEP_KWS", "reason": "wake"},
                )
            )
            ev_tcp = json.loads((await r_tcp.readline()).decode("utf-8"))
            ev_ws = json.loads(str(await ws.recv()))
            assert ev_tcp["state"] == "LISTENING"
            assert ev_ws["state"] == "LISTENING"

            # 4) Send control commands over both TCP and WS
            w_tcp.write(b'{"cmd":"interrupt","reason":"button"}\n')
            await w_tcp.drain()
            rep_tcp = json.loads((await r_tcp.readline()).decode("utf-8"))
            assert rep_tcp["ok"] is True and rep_tcp["echo"] == "interrupt"

            await ws.send_json({"cmd": "confirm_action", "decision": "approve", "confirm_token": "abc"})
            rep_ws = json.loads(str(await ws.recv()))
            assert rep_ws["ok"] is True and rep_ws["echo"] == "confirm_action"
            assert len(received_cmds) == 2

            # Built-in get_state query
            await ws.send_json({"cmd": "get_state"})
            st_ws = json.loads(str(await ws.recv()))
            assert st_ws["state"] == "LISTENING"

            w_tcp.close()
            await w_tcp.wait_closed()
            await ws.close()
        finally:
            await bus.stop()

        if hasattr(asyncio, "start_unix_server"):
            assert not Path(sock_path).exists()

    asyncio.run(_run())
