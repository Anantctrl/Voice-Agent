"""Lightweight HTTP bridge exposing the Antigravity adapter as its own container.

Zero third-party dependencies (pure asyncio + stdlib), designed to run inside
``Dockerfile.antigravity`` while Voice-Agent runs in ``Dockerfile.voice-agent``.

Endpoints:
  - ``GET  /health`` — service + ``agy`` CLI status (used by Docker healthcheck)
  - ``POST /ask``    — runs ``agy -p`` with JSON output and optional conversation ID
  - ``POST /reset``  — clears the server's default conversation ID
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import signal
from typing import Any

from voice_agent.providers.agents.antigravity import AntigravityAdapter, OutputFormat
from voice_agent.providers.agents.base import AgentUnavailableError

TOKEN_HEADER = "x-bridge-token"
MAX_BODY_BYTES = 2 * 1024 * 1024


def _normalize_output_format(value: Any, default: OutputFormat) -> OutputFormat:
    s = str(value or "").strip().lower()
    if s == "stream-json":
        return "stream-json"
    if s == "json":
        return "json"
    return default


class AntigravityServiceServer:
    """Async HTTP/1.1 wrapper around :class:`AntigravityAdapter`."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8780,
        workdir: str = "",
        timeout_s: float = 120.0,
        default_model: str = "",
        output_format: OutputFormat = "json",
        token: str = "",
    ):
        self.host = host
        self.port = int(port)
        self.workdir = workdir
        self.timeout_s = float(timeout_s)
        self.default_model = default_model
        self.output_format: OutputFormat = output_format
        self.token = token
        self.default_conversation_id = ""
        self._server: asyncio.AbstractServer | None = None
        self._status_adapter = AntigravityAdapter(
            cwd=workdir,
            timeout_s=timeout_s,
            model=default_model,
            output_format=output_format,
        )

    def _authorized(self, headers: dict[str, str]) -> bool:
        if not self.token:
            return True
        supplied = headers.get(TOKEN_HEADER, "")
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    async def start(self) -> tuple[str, int]:
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.port
        )
        sock = self._server.sockets[0]
        bound_host, bound_port = sock.getsockname()[:2]
        self.port = int(bound_port)
        return str(bound_host), self.port

    async def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        payload: dict[str, Any],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        head = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        with contextlib.suppress(Exception):
            await writer.drain()

    async def _read_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        try:
            header_bytes = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=10.0
            )
        except (asyncio.IncompleteReadError, TimeoutError, asyncio.LimitOverrunError):
            return None
        lines = header_bytes.decode("iso-8859-1", errors="replace").split("\r\n")
        if not lines or not lines[0].strip():
            return None
        parts = lines[0].split()
        if len(parts) < 2:
            return None
        method, path = parts[0].upper(), parts[1].split("?", 1)[0]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = 0
        if "content-length" in headers:
            try:
                length = int(headers["content-length"])
            except ValueError:
                return None
            if length < 0 or length > MAX_BODY_BYTES:
                return None
        body = b""
        if length:
            try:
                body = await asyncio.wait_for(reader.readexactly(length), timeout=15.0)
            except (asyncio.IncompleteReadError, TimeoutError):
                return None
        return method, path, headers, body

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await self._read_request(reader)
            if req is None:
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "bad request"})
                return
            method, path, headers, body = req

            if method == "GET" and path == "/health":
                st = self._status_adapter.connection_status()
                st["conversation_id"] = self.default_conversation_id
                await self._send_json(
                    writer, 200, "OK", {"ok": True, "service": "antigravity", **st}
                )
                return

            if not self._authorized(headers):
                await self._send_json(writer, 403, "Forbidden", {"ok": False, "error": "forbidden"})
                return

            if method == "POST" and path == "/reset":
                self.default_conversation_id = ""
                await self._send_json(writer, 200, "OK", {"ok": True})
                return

            if method != "POST" or path != "/ask":
                await self._send_json(writer, 404, "Not Found", {"ok": False, "error": "not found"})
                return

            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "invalid json"})
                return
            if not isinstance(data, dict):
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "json object required"})
                return
            prompt = str(data.get("prompt") or "").strip()
            if not prompt:
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "prompt is required"})
                return

            model = str(data.get("model") or self.default_model).strip()
            fmt = _normalize_output_format(data.get("output_format"), self.output_format)
            has_conv_key = "conversation_id" in data
            conv_id = (
                str(data.get("conversation_id") or "").strip()
                if has_conv_key
                else self.default_conversation_id
            )
            adapter = AntigravityAdapter(
                cwd=self.workdir,
                timeout_s=self.timeout_s,
                model=model,
                output_format=fmt,
            )
            adapter.conversation_id = conv_id
            try:
                reply = await adapter.ask(prompt)
            except AgentUnavailableError as e:
                await self._send_json(
                    writer,
                    503,
                    "Service Unavailable",
                    {"ok": False, "code": "unavailable", "error": str(e)},
                )
                return
            except Exception as e:
                await self._send_json(
                    writer,
                    502,
                    "Bad Gateway",
                    {"ok": False, "code": "agent_error", "error": str(e)[:400]},
                )
                return

            if adapter.conversation_id:
                self.default_conversation_id = adapter.conversation_id
            last = adapter.last_result
            await self._send_json(
                writer,
                200,
                "OK",
                {
                    "ok": True,
                    "text": reply,
                    "conversation_id": adapter.conversation_id,
                    "status": last.status if last is not None else "done",
                },
            )
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


async def serve_from_env() -> int:
    host = os.environ.get("ANTIGRAVITY_SERVICE_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.environ.get("ANTIGRAVITY_SERVICE_PORT", "8780"))
    workdir = os.environ.get("ANTIGRAVITY_WORKDIR", "/workspace").strip()
    if workdir and not os.path.isdir(workdir):
        workdir = ""
    timeout_s = float(os.environ.get("ANTIGRAVITY_TIMEOUT_S", "120"))
    default_model = os.environ.get("ANTIGRAVITY_MODEL", "").strip()
    output_format = _normalize_output_format(
        os.environ.get("ANTIGRAVITY_OUTPUT_FORMAT", "json"), "json"
    )
    token = os.environ.get("ANTIGRAVITY_SERVICE_TOKEN", "").strip()

    srv = AntigravityServiceServer(
        host=host,
        port=port,
        workdir=workdir,
        timeout_s=timeout_s,
        default_model=default_model,
        output_format=output_format,
        token=token,
    )
    bound_host, bound_port = await srv.start()
    st = srv._status_adapter.connection_status()
    print(
        f"[antigravity-service] listening at http://{bound_host}:{bound_port} "
        f"(cli={st['active_path']}, workdir={workdir or 'default'})",
        flush=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop_event.set)
    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        pass
    finally:
        await srv.stop()
    return 0


def main() -> int:
    try:
        return asyncio.run(serve_from_env())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
