"""Lightweight Local UI Event Bus (Unix Domain Socket NDJSON + optional local WebSocket).

Zero-coupling seam for the upcoming 3.1-inch MIPI touchscreen UI and local diagnostic tools:
- Broadcasts JSON state transitions (`SLEEP_KWS`, `LISTENING`, `SPEAKING`, `THINKING`,
  `EXECUTING_PHONE`, `NEED_CONFIRM`), transcripts, task updates, and confirmation prompts.
- Accepts JSON control commands: `wake`, `sleep`, `interrupt`, `confirm_action`, `send_text`, `get_state`.
- Cleans up Unix socket files and client connections unconditionally on `stop()`.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import UIBusConfig, get_runtime_dir
from .events import AssistantState, UIEvent
from .ws_client import (
    OPCODE_CLOSE,
    OPCODE_PING,
    OPCODE_PONG,
    OPCODE_TEXT,
    compute_ws_accept,
    encode_ws_frame,
    read_ws_frame,
)

CommandHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class _BusClient:
    """Single connected NDJSON or WebSocket UI subscriber."""

    def __init__(self, writer: asyncio.StreamWriter, *, is_ws: bool = False) -> None:
        self.writer = writer
        self.is_ws = is_ws
        self._lock = asyncio.Lock()

    async def send_obj(self, obj: dict[str, Any]) -> bool:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        async with self._lock:
            if self.writer.is_closing():
                return False
            try:
                if self.is_ws:
                    self.writer.write(encode_ws_frame(OPCODE_TEXT, raw.encode("utf-8"), fin=True, masked=False))
                else:
                    self.writer.write((raw + "\n").encode("utf-8"))
                await asyncio.wait_for(self.writer.drain(), timeout=2.0)
                return True
            except Exception:
                return False

    async def close(self) -> None:
        try:
            self.writer.close()
            await asyncio.wait_for(self.writer.wait_closed(), timeout=0.5)
        except Exception:
            pass


class LocalUIEventBus:
    """Local pub/sub + control server decoupled from voice and phone internals."""

    def __init__(
        self,
        config: UIBusConfig | None = None,
        *,
        runtime_dir: str | None = None,
        command_handler: CommandHandler | None = None,
    ) -> None:
        self.config = config or UIBusConfig()
        self._runtime_dir = runtime_dir
        self._command_handler = command_handler

        self._unix_server: asyncio.AbstractServer | None = None
        self._tcp_server: asyncio.AbstractServer | None = None
        self._ws_server: asyncio.AbstractServer | None = None
        self._clients: set[_BusClient] = set()
        self._socket_path: Path | None = None
        self._tcp_bound_port: int = 0
        self._ws_bound_port: int = 0
        self._current_state: AssistantState = AssistantState.SLEEP_KWS
        self._last_snapshot: dict[str, Any] = {"state": AssistantState.SLEEP_KWS.value}
        self._history: list[dict[str, Any]] = []

    @property
    def unix_socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def tcp_port(self) -> int:
        return self._tcp_bound_port

    @property
    def ws_port(self) -> int:
        return self._ws_bound_port

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def set_command_handler(self, handler: CommandHandler) -> None:
        self._command_handler = handler

    async def start(self) -> None:
        if not self.config.enabled:
            return

        if hasattr(asyncio, "start_unix_server"):
            sock_str = self.config.unix_socket_path
            if sock_str is None:
                sock_path = get_runtime_dir(self._runtime_dir) / "ui.sock"
            else:
                sock_path = Path(sock_str).expanduser()
            if sock_path.exists():
                try:
                    sock_path.unlink()
                except OSError:
                    pass
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            self._unix_server = await asyncio.start_unix_server(self._handle_ndjson_client, path=str(sock_path))
            if os.name == "posix":
                try:
                    os.chmod(sock_path, 0o600)
                except OSError:
                    pass
            self._socket_path = sock_path

        if self.config.tcp_port is not None:
            self._tcp_server = await asyncio.start_server(
                self._handle_ndjson_client,
                host=self.config.tcp_host,
                port=self.config.tcp_port,
            )
            if self._tcp_server.sockets:
                self._tcp_bound_port = int(self._tcp_server.sockets[0].getsockname()[1])

        if self.config.ws_port is not None:
            self._ws_server = await asyncio.start_server(
                self._handle_ws_client,
                host=self.config.ws_host,
                port=self.config.ws_port,
            )
            if self._ws_server.sockets:
                self._ws_bound_port = int(self._ws_server.sockets[0].getsockname()[1])

    async def publish(self, event: UIEvent) -> None:
        data = event.as_dict()
        if event.type == "state_changed":
            try:
                self._current_state = AssistantState(event.state)
            except ValueError:
                pass
            self._last_snapshot = dict(data)
        self._history.append(data)
        if len(self._history) > 32:
            self._history = self._history[-32:]
        await self._broadcast(data)

    async def _broadcast(self, obj: dict[str, Any]) -> None:
        if not self._clients:
            return
        clients = list(self._clients)
        results = await asyncio.gather(*(c.send_obj(obj) for c in clients), return_exceptions=True)
        for client, ok in zip(clients, results):
            if ok is not True:
                self._clients.discard(client)
                await client.close()

    async def _dispatch_command(self, cmd_obj: dict[str, Any]) -> dict[str, Any]:
        cmd = str(cmd_obj.get("cmd") or "").strip().lower()
        if cmd == "get_state":
            return {"type": "cmd_reply", "cmd": "get_state", "ok": True, "state": self._current_state.value, "snapshot": self._last_snapshot}
        if self._command_handler is None:
            return {"type": "cmd_reply", "cmd": cmd, "ok": False, "error": "no_command_handler"}
        try:
            res = await self._command_handler(cmd_obj)
            out = {"type": "cmd_reply", "cmd": cmd, "ok": bool(res.get("ok", True))}
            out.update(res)
            return out
        except Exception as exc:
            return {"type": "cmd_reply", "cmd": cmd, "ok": False, "error": str(exc)}

    async def _handle_ndjson_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if len(self._clients) >= self.config.max_clients:
            writer.close()
            return
        client = _BusClient(writer, is_ws=False)
        self._clients.add(client)
        try:
            await client.send_obj({"type": "hello", "state": self._current_state.value, "snapshot": self._last_snapshot})
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    await client.send_obj({"type": "cmd_reply", "ok": False, "error": "invalid_json"})
                    continue
                if isinstance(msg, dict):
                    reply = await self._dispatch_command(msg)
                    await client.send_obj(reply)
        except (asyncio.CancelledError, ConnectionError, OSError):
            pass
        finally:
            self._clients.discard(client)
            await client.close()

    async def _handle_ws_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if len(self._clients) >= self.config.max_clients:
            writer.close()
            return
        try:
            raw_req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return
        lines = raw_req.decode("iso-8859-1").split("\r\n")
        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        ws_key = headers.get("sec-websocket-key", "")
        if not ws_key:
            writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        accept = compute_ws_accept(ws_key)
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(resp.encode("ascii"))
        await writer.drain()

        client = _BusClient(writer, is_ws=True)
        self._clients.add(client)
        try:
            await client.send_obj({"type": "hello", "state": self._current_state.value, "snapshot": self._last_snapshot})
            while True:
                try:
                    fin, opcode, payload = await read_ws_frame(reader, max_frame_bytes=65536, require_masked=True)
                except EOFError:
                    break
                if opcode == OPCODE_CLOSE:
                    try:
                        writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), fin=True, masked=False))
                        await writer.drain()
                    except Exception:
                        pass
                    break
                if opcode == OPCODE_PING:
                    writer.write(encode_ws_frame(OPCODE_PONG, payload[:125], fin=True, masked=False))
                    await writer.drain()
                    continue
                if opcode == OPCODE_TEXT and fin:
                    try:
                        msg = json.loads(payload.decode("utf-8"))
                    except json.JSONDecodeError:
                        await client.send_obj({"type": "cmd_reply", "ok": False, "error": "invalid_json"})
                        continue
                    if isinstance(msg, dict):
                        reply = await self._dispatch_command(msg)
                        await client.send_obj(reply)
        except Exception:
            pass
        finally:
            self._clients.discard(client)
            await client.close()

    async def stop(self) -> None:
        servers = [self._unix_server, self._tcp_server, self._ws_server]
        self._unix_server = None
        self._tcp_server = None
        self._ws_server = None

        for srv in servers:
            if srv is not None:
                srv.close()
                try:
                    await asyncio.wait_for(srv.wait_closed(), timeout=1.5)
                except Exception:
                    pass

        for client in list(self._clients):
            await client.close()
        self._clients.clear()

        if self._socket_path is not None:
            try:
                self._socket_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._socket_path = None
        self._tcp_bound_port = 0
        self._ws_bound_port = 0
