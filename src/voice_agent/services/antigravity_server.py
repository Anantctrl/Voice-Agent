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
import time
from typing import Any

from voice_agent.observability.prometheus import (
    PROM_CONTENT_TYPE,
    PrometheusHistogram,
    format_labels,
)
from voice_agent.providers.agents.antigravity import AntigravityAdapter, OutputFormat
from voice_agent.providers.agents.base import AgentUnavailableError

TOKEN_HEADER = "x-bridge-token"
MAX_BODY_BYTES = 2 * 1024 * 1024
_KNOWN_ENDPOINTS = frozenset({"health", "metrics", "ask", "reset"})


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
        max_concurrent_requests: int = 8,
    ):
        self.host = host
        self.port = int(port)
        self.workdir = workdir
        self.timeout_s = float(timeout_s)
        self.default_model = default_model
        self.output_format: OutputFormat = output_format
        self.token = token
        self.max_concurrent_requests = max(1, int(max_concurrent_requests))
        self.default_conversation_id = ""
        self._server: asyncio.AbstractServer | None = None
        self._started_at = time.monotonic()
        self._req_counts: dict[tuple[str, str], int] = {}
        self._in_flight = 0
        self._active_asks = 0
        self._rejected_total = 0
        self._ask_sem = asyncio.Semaphore(self.max_concurrent_requests)
        self._latency = PrometheusHistogram()
        self._status_adapter = AntigravityAdapter(
            cwd=workdir,
            timeout_s=timeout_s,
            model=default_model,
            output_format=output_format,
        )

    def _record_metric(self, endpoint: str, status_code: int, duration_s: float) -> None:
        key = (endpoint, str(status_code))
        self._req_counts[key] = self._req_counts.get(key, 0) + 1
        self._latency.observe(duration_s, {"endpoint": endpoint})

    def render_metrics(self) -> str:
        st = self._status_adapter.connection_status()
        cli_ok = 1 if st.get("cli_available") else 0
        uptime = max(0.0, time.monotonic() - self._started_at)
        lines = [
            "# HELP antigravity_uptime_seconds Service uptime in seconds.",
            "# TYPE antigravity_uptime_seconds gauge",
            f"antigravity_uptime_seconds {uptime:.3f}",
            "# HELP antigravity_cli_available Whether local agy CLI is installed (1=yes, 0=no).",
            "# TYPE antigravity_cli_available gauge",
            f"antigravity_cli_available {cli_ok}",
            "# HELP antigravity_in_flight_requests Active in-flight HTTP requests.",
            "# TYPE antigravity_in_flight_requests gauge",
            f"antigravity_in_flight_requests {self._in_flight}",
            "# HELP antigravity_active_asks Active /ask executions holding concurrency slots.",
            "# TYPE antigravity_active_asks gauge",
            f"antigravity_active_asks {self._active_asks}",
            "# HELP antigravity_max_concurrent_requests Configured max concurrent /ask executions.",
            "# TYPE antigravity_max_concurrent_requests gauge",
            f"antigravity_max_concurrent_requests {self.max_concurrent_requests}",
            "# HELP antigravity_rejected_total Total /ask requests rejected with HTTP 429.",
            "# TYPE antigravity_rejected_total counter",
            f"antigravity_rejected_total {self._rejected_total}",
        ]
        if self._req_counts:
            lines.extend([
                "# HELP antigravity_requests_total Total HTTP requests handled.",
                "# TYPE antigravity_requests_total counter",
            ])
            for (ep, code), count in sorted(self._req_counts.items()):
                lbl = format_labels({"endpoint": ep, "status": code})
                lines.append(f"antigravity_requests_total{lbl} {count}")
        lines.extend(
            self._latency.render(
                "antigravity_request_duration_seconds",
                "HTTP request duration in seconds.",
            )
        )
        return "\n".join(lines) + "\n"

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

    async def _send_raw(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        content_type: str,
        body: bytes,
    ) -> None:
        head = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        with contextlib.suppress(Exception):
            await writer.drain()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        payload: dict[str, Any],
    ) -> None:
        await self._send_raw(
            writer,
            status_code,
            reason,
            "application/json",
            json.dumps(payload).encode("utf-8"),
        )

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

    def _log_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_s: float,
        *,
        prompt_len: int | None = None,
        error: str = "",
    ) -> None:
        extra = f" prompt_len={prompt_len}" if prompt_len is not None else ""
        err_part = f" err={error[:160]!r}" if error else ""
        print(
            f"[antigravity-service] {method} {path} status={status_code} "
            f"dur_ms={duration_s * 1000:.0f} active={self._active_asks}/{self.max_concurrent_requests}"
            f"{extra}{err_part}",
            flush=True,
        )

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        t0 = time.perf_counter()
        endpoint = "unknown"
        method = "?"
        path = "/"
        status_code = 500
        prompt_len: int | None = None
        err_note = ""
        self._in_flight += 1
        try:
            req = await self._read_request(reader)
            if req is None:
                status_code = 400
                err_note = "bad request"
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "bad request"})
                return
            method, path, headers, body = req
            raw_ep = path.lstrip("/")
            endpoint = raw_ep if raw_ep in _KNOWN_ENDPOINTS else "other"

            if method == "GET" and path == "/metrics":
                status_code = 200
                await self._send_raw(
                    writer,
                    200,
                    "OK",
                    PROM_CONTENT_TYPE,
                    self.render_metrics().encode("utf-8"),
                )
                return

            if method == "GET" and path == "/health":
                st = self._status_adapter.connection_status()
                st["conversation_id"] = self.default_conversation_id
                st["active_asks"] = self._active_asks
                st["max_concurrent_requests"] = self.max_concurrent_requests
                st["saturated"] = self._active_asks >= self.max_concurrent_requests
                st["rejected_total"] = self._rejected_total
                status_code = 200
                await self._send_json(
                    writer, 200, "OK", {"ok": True, "service": "antigravity", **st}
                )
                return

            if not self._authorized(headers):
                status_code = 403
                err_note = "forbidden"
                await self._send_json(writer, 403, "Forbidden", {"ok": False, "error": "forbidden"})
                return

            if method == "POST" and path == "/reset":
                self.default_conversation_id = ""
                status_code = 200
                await self._send_json(writer, 200, "OK", {"ok": True})
                return

            if method != "POST" or path != "/ask":
                status_code = 404
                err_note = "not found"
                await self._send_json(writer, 404, "Not Found", {"ok": False, "error": "not found"})
                return

            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                status_code = 400
                err_note = "invalid json"
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "invalid json"})
                return
            if not isinstance(data, dict):
                status_code = 400
                err_note = "json object required"
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "json object required"})
                return
            prompt = str(data.get("prompt") or "").strip()
            prompt_len = len(prompt)
            if not prompt:
                status_code = 400
                err_note = "prompt is required"
                await self._send_json(writer, 400, "Bad Request", {"ok": False, "error": "prompt is required"})
                return

            # Bounded concurrency: fast-fail HTTP 429 instead of queuing into a 120s timeout cliff.
            if self._active_asks >= self.max_concurrent_requests:
                self._rejected_total += 1
                status_code = 429
                err_note = f"busy ({self._active_asks}/{self.max_concurrent_requests})"
                await self._send_json(
                    writer,
                    429,
                    "Too Many Requests",
                    {
                        "ok": False,
                        "code": "busy",
                        "error": (
                            f"antigravity-service saturated "
                            f"({self._active_asks}/{self.max_concurrent_requests} active)"
                        ),
                    },
                )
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
            self._active_asks += 1
            try:
                async with self._ask_sem:
                    reply = await asyncio.wait_for(
                        adapter.ask(prompt),
                        timeout=self.timeout_s + 2.0,
                    )
            except TimeoutError:
                status_code = 504
                err_note = f"timeout after {self.timeout_s:.0f}s"
                await self._send_json(
                    writer,
                    504,
                    "Gateway Timeout",
                    {
                        "ok": False,
                        "code": "timeout",
                        "error": f"Agent command timed out after {self.timeout_s:.0f}s",
                    },
                )
                return
            except AgentUnavailableError as e:
                status_code = 503
                err_note = str(e)
                await self._send_json(
                    writer,
                    503,
                    "Service Unavailable",
                    {"ok": False, "code": "unavailable", "error": str(e)},
                )
                return
            except Exception as e:
                status_code = 502
                err_note = str(e)[:400]
                await self._send_json(
                    writer,
                    502,
                    "Bad Gateway",
                    {"ok": False, "code": "agent_error", "error": err_note},
                )
                return
            finally:
                self._active_asks -= 1

            # Only update default_conversation_id when caller omitted conversation_id,
            # so explicit {"conversation_id": ""} never leaks into other callers' sessions.
            if not has_conv_key and adapter.conversation_id:
                self.default_conversation_id = adapter.conversation_id
            last = adapter.last_result
            status_code = 200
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
            dur = time.perf_counter() - t0
            self._in_flight -= 1
            self._record_metric(endpoint, status_code, dur)
            if path in ("/ask", "/reset") or status_code >= 400:
                self._log_request(
                    method, path, status_code, dur, prompt_len=prompt_len, error=err_note
                )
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
    max_concurrent = int(os.environ.get("ANTIGRAVITY_MAX_CONCURRENT", "8"))

    srv = AntigravityServiceServer(
        host=host,
        port=port,
        workdir=workdir,
        timeout_s=timeout_s,
        default_model=default_model,
        output_format=output_format,
        token=token,
        max_concurrent_requests=max_concurrent,
    )
    bound_host, bound_port = await srv.start()
    st = srv._status_adapter.connection_status()
    print(
        f"[antigravity-service] listening at http://{bound_host}:{bound_port} "
        f"(cli={st['active_path']}, workdir={workdir or 'default'}, "
        f"max_concurrent={srv.max_concurrent_requests})",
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
