"""Lightweight HTTP bridge exposing the Antigravity adapter as its own container.

Zero third-party dependencies (pure asyncio + stdlib), designed to run inside
``Dockerfile.antigravity`` while Voice-Agent runs in ``Dockerfile.voice-agent``.

Endpoints:
  - ``GET  /health``  — liveness + ``agy`` CLI / degradation diagnostics (Docker healthcheck)
  - ``GET  /ready``   — readiness probe (``503`` when CLI missing or degraded)
  - ``GET  /metrics`` — Prometheus metrics (intentionally unauthenticated on loopback / ``voice-net``)
  - ``POST /ask``     — runs ``agy -p`` with JSON output and optional conversation ID
  - ``POST /reset``   — increments session epoch and clears default conversation ID
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import signal
import time
from collections.abc import Mapping
from typing import Any

from voice_agent.observability.prometheus import (
    PROM_CONTENT_TYPE,
    PrometheusHistogram,
    format_labels,
)
from voice_agent.providers.agents.antigravity import (
    AntigravityAdapter,
    OutputFormat,
    PromptValidationError,
    validate_prompt,
)
from voice_agent.providers.agents.base import AgentUnavailableError, terminate_pgid

TOKEN_HEADER = "x-bridge-token"
MAX_BODY_BYTES = 2 * 1024 * 1024
_KNOWN_ENDPOINTS = frozenset({"health", "ready", "metrics", "ask", "reset"})


class _UnsupportedEncodingError(Exception):
    """Raised when a client sends unsupported Transfer-Encoding (e.g. chunked)."""


def _parse_int_env(
    name: str,
    default: int,
    *,
    min_value: int,
    max_value: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as e:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from e
    if value < min_value or (max_value is not None and value > max_value):
        hi = f"..{max_value}" if max_value is not None else "+"
        raise ValueError(f"{name} out of range ({min_value}{hi}), got {value}")
    return value


def _parse_float_env(
    name: str,
    default: float,
    *,
    min_value: float,
    environ: Mapping[str, str] | None = None,
) -> float:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError as e:
            raise ValueError(f"{name} must be a number, got {raw!r}") from e
    if not math.isfinite(value) or value <= min_value:
        raise ValueError(f"{name} must be a finite number > {min_value}, got {value}")
    return value


def parse_service_config_from_env(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Parse and validate environment configuration for AntigravityServiceServer."""
    env = os.environ if environ is None else environ
    host = (env.get("ANTIGRAVITY_SERVICE_HOST", "0.0.0.0") or "").strip() or "0.0.0.0"
    port = _parse_int_env(
        "ANTIGRAVITY_SERVICE_PORT", 8780, min_value=1, max_value=65535, environ=env
    )
    workdir = (env.get("ANTIGRAVITY_WORKDIR", "/workspace") or "").strip()
    if workdir and not os.path.isdir(workdir):
        workdir = ""
    timeout_s = _parse_float_env(
        "ANTIGRAVITY_TIMEOUT_S", 120.0, min_value=0.0, environ=env
    )
    default_model = (env.get("ANTIGRAVITY_MODEL", "") or "").strip()
    output_format = _normalize_output_format(
        env.get("ANTIGRAVITY_OUTPUT_FORMAT", "json"), "json"
    )
    token = (env.get("ANTIGRAVITY_SERVICE_TOKEN", "") or "").strip()
    max_concurrent = _parse_int_env(
        "ANTIGRAVITY_MAX_CONCURRENT", 8, min_value=1, environ=env
    )
    degraded_threshold = _parse_int_env(
        "ANTIGRAVITY_DEGRADED_THRESHOLD", 3, min_value=1, environ=env
    )
    return {
        "host": host,
        "port": port,
        "workdir": workdir,
        "timeout_s": timeout_s,
        "default_model": default_model,
        "output_format": output_format,
        "token": token,
        "max_concurrent_requests": max_concurrent,
        "degraded_threshold": degraded_threshold,
    }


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
        degraded_threshold: int = 3,
    ):
        self.host = host
        self.port = int(port)
        self.workdir = workdir
        self.timeout_s = float(timeout_s)
        self.default_model = default_model
        self.output_format: OutputFormat = output_format
        self.token = token
        self.max_concurrent_requests = max(1, int(max_concurrent_requests))
        self.degraded_threshold = max(1, int(degraded_threshold))
        self.default_conversation_id = ""
        self._session_epoch = 0
        self._default_session_active = False
        self._active_pgids: set[int] = set()
        self._last_success_at: float | None = None
        self._last_error_code = ""
        self._consecutive_failures = 0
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

    @property
    def is_degraded(self) -> bool:
        return self._consecutive_failures >= self.degraded_threshold

    def _record_upstream_failure(self, code: str) -> None:
        self._consecutive_failures += 1
        self._last_error_code = code

    def _record_upstream_success(self) -> None:
        self._consecutive_failures = 0
        self._last_error_code = ""
        self._last_success_at = time.time()

    def _status_payload(self) -> dict[str, Any]:
        st = self._status_adapter.connection_status()
        st["conversation_id"] = self.default_conversation_id
        st["active_asks"] = self._active_asks
        st["max_concurrent_requests"] = self.max_concurrent_requests
        st["saturated"] = self._active_asks >= self.max_concurrent_requests
        st["rejected_total"] = self._rejected_total
        st["default_session_active"] = self._default_session_active
        st["active_pgids"] = len(self._active_pgids)
        st["last_success_at"] = self._last_success_at
        st["last_error_code"] = self._last_error_code
        st["consecutive_failures"] = self._consecutive_failures
        st["degraded"] = self.is_degraded
        st["degraded_threshold"] = self.degraded_threshold
        return st

    def _record_metric(self, endpoint: str, status_code: int, duration_s: float) -> None:
        key = (endpoint, str(status_code))
        self._req_counts[key] = self._req_counts.get(key, 0) + 1
        self._latency.observe(duration_s, {"endpoint": endpoint})

    def render_metrics(self) -> str:
        # /metrics is intentionally unauthenticated on 127.0.0.1 / internal voice-net
        # so Prometheus can scrape without sharing ANTIGRAVITY_SERVICE_TOKEN.
        st = self._status_adapter.connection_status()
        cli_ok = 1 if st.get("cli_available") else 0
        degraded = 1 if self.is_degraded else 0
        default_busy = 1 if self._default_session_active else 0
        uptime = max(0.0, time.monotonic() - self._started_at)
        lines = [
            "# HELP antigravity_uptime_seconds Service uptime in seconds.",
            "# TYPE antigravity_uptime_seconds gauge",
            f"antigravity_uptime_seconds {uptime:.3f}",
            "# HELP antigravity_cli_available Whether local agy CLI is installed (1=yes, 0=no).",
            "# TYPE antigravity_cli_available gauge",
            f"antigravity_cli_available {cli_ok}",
            "# HELP antigravity_degraded Whether upstream failures reached degraded threshold (1=yes, 0=no).",
            "# TYPE antigravity_degraded gauge",
            f"antigravity_degraded {degraded}",
            "# HELP antigravity_consecutive_failures Consecutive upstream /ask failures (502/503/504).",
            "# TYPE antigravity_consecutive_failures gauge",
            f"antigravity_consecutive_failures {self._consecutive_failures}",
            "# HELP antigravity_active_pgids Tracked active child process groups.",
            "# TYPE antigravity_active_pgids gauge",
            f"antigravity_active_pgids {len(self._active_pgids)}",
            "# HELP antigravity_default_session_active Whether default conversation has an active /ask (1=yes, 0=no).",
            "# TYPE antigravity_default_session_active gauge",
            f"antigravity_default_session_active {default_busy}",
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
        pgids = list(self._active_pgids)
        self._active_pgids.clear()
        for pgid in pgids:
            terminate_pgid(pgid)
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
        if "transfer-encoding" in headers:
            raise _UnsupportedEncodingError("Transfer-Encoding is not supported")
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
            try:
                req = await self._read_request(reader)
            except _UnsupportedEncodingError as e:
                status_code = 501
                err_note = str(e)
                await self._send_json(
                    writer,
                    501,
                    "Not Implemented",
                    {"ok": False, "code": "unsupported_encoding", "error": err_note},
                )
                return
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
                # Liveness stays 200 even when upstream quota/failures mark degraded=True,
                # avoiding Docker restart loops. Orchestrators/monitors should poll /ready.
                st = self._status_payload()
                status_code = 200
                await self._send_json(
                    writer, 200, "OK", {"ok": True, "service": "antigravity", **st}
                )
                return

            if method == "GET" and path == "/ready":
                st = self._status_payload()
                cli_ok = bool(st.get("cli_available"))
                ready = cli_ok and not self.is_degraded
                reason = "ok" if ready else ("cli_unavailable" if not cli_ok else "degraded")
                status_code = 200 if ready else 503
                http_reason = "OK" if ready else "Service Unavailable"
                await self._send_json(
                    writer,
                    status_code,
                    http_reason,
                    {"ok": ready, "ready": ready, "reason": reason, "service": "antigravity", **st},
                )
                return

            if not self._authorized(headers):
                status_code = 403
                err_note = "forbidden"
                await self._send_json(writer, 403, "Forbidden", {"ok": False, "error": "forbidden"})
                return

            if method == "POST" and path == "/reset":
                self._session_epoch += 1
                self.default_conversation_id = ""
                status_code = 200
                await self._send_json(
                    writer, 200, "OK", {"ok": True, "session_epoch": self._session_epoch}
                )
                return

            if method != "POST" or path != "/ask":
                status_code = 404
                err_note = "not found"
                await self._send_json(writer, 404, "Not Found", {"ok": False, "error": "not found"})
                return

            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                status_code = 400
                err_note = "invalid json"
                await self._send_json(
                    writer,
                    400,
                    "Bad Request",
                    {"ok": False, "code": "invalid_json", "error": "invalid json"},
                )
                return
            if not isinstance(data, dict):
                status_code = 400
                err_note = "json object required"
                await self._send_json(
                    writer, 400, "Bad Request", {"ok": False, "error": "json object required"}
                )
                return

            raw_prompt = data.get("prompt")
            prompt_text = "" if raw_prompt is None else str(raw_prompt)
            prompt_len = len(prompt_text)
            try:
                prompt = validate_prompt(prompt_text)
            except PromptValidationError as e:
                status_code = e.status_code
                http_reason = "Payload Too Large" if status_code == 413 else "Bad Request"
                err_note = str(e)
                await self._send_json(
                    writer,
                    status_code,
                    http_reason,
                    {"ok": False, "code": e.code, "error": err_note},
                )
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
            is_default_session = not has_conv_key

            # Fast-fail concurrent omitted-key requests instead of racing on default_conversation_id.
            if is_default_session and self._default_session_active:
                status_code = 409
                err_note = "default session busy"
                await self._send_json(
                    writer,
                    409,
                    "Conflict",
                    {
                        "ok": False,
                        "code": "session_busy",
                        "error": (
                            "default conversation already has an active request; "
                            "retry or pass an explicit conversation_id"
                        ),
                    },
                )
                return

            req_epoch = self._session_epoch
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
                on_spawn=self._active_pgids.add,
                on_exit=self._active_pgids.discard,
            )
            adapter.conversation_id = conv_id
            self._active_asks += 1
            if is_default_session:
                self._default_session_active = True
            try:
                async with self._ask_sem:
                    reply = await asyncio.wait_for(
                        adapter.ask(prompt),
                        timeout=self.timeout_s + 2.0,
                    )
            except PromptValidationError as e:
                status_code = e.status_code
                http_reason = "Payload Too Large" if status_code == 413 else "Bad Request"
                err_note = str(e)
                await self._send_json(
                    writer,
                    status_code,
                    http_reason,
                    {"ok": False, "code": e.code, "error": err_note},
                )
                return
            except TimeoutError:
                self._record_upstream_failure("timeout")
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
                self._record_upstream_failure("unavailable")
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
                self._record_upstream_failure("agent_error")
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
                if is_default_session:
                    self._default_session_active = False

            self._record_upstream_success()
            # Only update default_conversation_id when caller omitted conversation_id
            # AND no /reset happened while this request was in flight.
            if is_default_session and req_epoch == self._session_epoch and adapter.conversation_id:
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
    cfg = parse_service_config_from_env()
    workdir = cfg["workdir"]
    srv = AntigravityServiceServer(**cfg)
    bound_host, bound_port = await srv.start()
    st = srv._status_adapter.connection_status()
    print(
        f"[antigravity-service] listening at http://{bound_host}:{bound_port} "
        f"(cli={st['active_path']}, workdir={workdir or 'default'}, "
        f"max_concurrent={srv.max_concurrent_requests}, "
        f"degraded_threshold={srv.degraded_threshold})",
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
    except ValueError as e:
        print(f"[antigravity-service] invalid configuration: {e}", flush=True)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
