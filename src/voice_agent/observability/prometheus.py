"""Zero-dependency Prometheus text-format exporter (exposition v0.0.4).

Reads snapshots from :class:`voice_agent.observability.metrics.Metrics`,
optional ``ResponseRingBuffer`` and ``AckMessageQueue`` instances, and serves
``GET /metrics`` + ``GET /health`` over a lightweight ``asyncio`` HTTP server.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from typing import Any

from voice_agent.observability.metrics import Metrics

PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_INVALID_METRIC_CHARS = re.compile(r"[^a-zA-Z0-9_:]")

DEFAULT_DURATION_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    15.0,
    30.0,
    60.0,
    120.0,
)


def sanitize_metric_name(name: str) -> str:
    cleaned = _INVALID_METRIC_CHARS.sub("_", name.strip())
    if not cleaned:
        return "unnamed"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def format_labels(labels: dict[str, str] | None) -> str:
    if not labels:
        return ""
    parts = [f'{sanitize_metric_name(k)}="{escape_label_value(str(v))}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


class PrometheusHistogram:
    """Cumulative histogram compatible with ``histogram_quantile()``."""

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_DURATION_BUCKETS):
        self.buckets: tuple[float, ...] = tuple(sorted(buckets))
        self._counts: dict[tuple[tuple[str, str], ...], list[int]] = {}
        self._sums: dict[tuple[tuple[str, str], ...], float] = {}
        self._totals: dict[tuple[tuple[str, str], ...], int] = {}

    def observe(self, value: float, labels: dict[str, str] | None = None) -> None:
        key = tuple(sorted((labels or {}).items()))
        bucket_counts = self._counts.get(key)
        if bucket_counts is None:
            bucket_counts = [0] * (len(self.buckets) + 1)  # +1 for +Inf
            self._counts[key] = bucket_counts
        for idx, bound in enumerate(self.buckets):
            if value <= bound:
                bucket_counts[idx] += 1
        bucket_counts[-1] += 1
        self._sums[key] = self._sums.get(key, 0.0) + float(value)
        self._totals[key] = self._totals.get(key, 0) + 1

    def render(self, name: str, help_text: str) -> list[str]:
        mname = sanitize_metric_name(name)
        lines = [f"# HELP {mname} {help_text}", f"# TYPE {mname} histogram"]
        for key, counts in sorted(self._counts.items()):
            base = dict(key)
            for idx, bound in enumerate(self.buckets):
                lbl = format_labels({**base, "le": f"{bound:g}"})
                lines.append(f"{mname}_bucket{lbl} {counts[idx]}")
            lines.append(f"{mname}_bucket{format_labels({**base, 'le': '+Inf'})} {counts[-1]}")
            lbl_base = format_labels(base)
            lines.append(f"{mname}_sum{lbl_base} {self._sums[key]:.6f}")
            lines.append(f"{mname}_count{lbl_base} {self._totals[key]}")
        return lines


def render_voice_agent_metrics(
    *,
    metrics: Metrics | None = None,
    buffer_stats_fn: Callable[[], dict[str, int]] | None = None,
    queue_stats_fn: Callable[[], dict[str, int]] | None = None,
    backend_fn: Callable[[], str] | None = None,
    start_time: float | None = None,
) -> str:
    """Render Voice-Agent runtime metrics in Prometheus exposition format."""
    lines: list[str] = []
    if start_time is not None:
        uptime = max(0.0, time.monotonic() - start_time)
        lines.extend([
            "# HELP voice_agent_uptime_seconds Process uptime in seconds.",
            "# TYPE voice_agent_uptime_seconds gauge",
            f"voice_agent_uptime_seconds {uptime:.3f}",
        ])
    if backend_fn is not None:
        backend = backend_fn() or "unknown"
        lines.extend([
            "# HELP voice_agent_bridge_backend_info Active agent backend (1 = active).",
            "# TYPE voice_agent_bridge_backend_info gauge",
            f"voice_agent_bridge_backend_info{format_labels({'backend': backend})} 1",
        ])

    if metrics is not None:
        snap = metrics.snapshot()
        counts: dict[str, int] = snap.get("counts", {})
        if counts:
            lines.extend([
                "# HELP voice_agent_events_total Turn, drop, and barge-in counters.",
                "# TYPE voice_agent_events_total counter",
            ])
            for raw_name, val in sorted(counts.items()):
                lines.append(f"voice_agent_events_total{format_labels({'event': raw_name})} {val}")

        dists: dict[str, dict[str, Any]] = snap.get("distributions", {})
        for raw_name, dist in sorted(dists.items()):
            mname = f"voice_agent_{sanitize_metric_name(raw_name)}"
            lines.extend([
                f"# HELP {mname} Sampled distribution for {raw_name}.",
                f"# TYPE {mname} summary",
            ])
            if dist.get("p50") is not None:
                lines.append(f'{mname}{{quantile="0.5"}} {float(dist["p50"]):.4f}')
            if dist.get("p95") is not None:
                lines.append(f'{mname}{{quantile="0.95"}} {float(dist["p95"]):.4f}')
            if dist.get("sum") is not None:
                lines.append(f"{mname}_sum {float(dist['sum']):.4f}")
            lines.append(f"{mname}_count {int(dist.get('n', 0))}")
            if dist.get("last") is not None:
                lines.extend([
                    f"# HELP {mname}_last Most recent sample for {raw_name}.",
                    f"# TYPE {mname}_last gauge",
                    f"{mname}_last {float(dist['last']):.4f}",
                ])

    if buffer_stats_fn is not None:
        bs = buffer_stats_fn()
        for key, mtype in (
            ("size", "gauge"),
            ("capacity", "gauge"),
            ("pending", "gauge"),
            ("trigger_count", "gauge"),
            ("total_pushed", "counter"),
            ("total_evicted", "counter"),
            ("total_triggered", "counter"),
        ):
            if key in bs:
                mname = f"voice_agent_buffer_{key}"
                lines.extend([
                    f"# HELP {mname} ResponseRingBuffer {key}.",
                    f"# TYPE {mname} {mtype}",
                    f"{mname} {int(bs[key])}",
                ])

    if queue_stats_fn is not None:
        qs = queue_stats_fn()
        for key, mtype in (
            ("queued", "gauge"),
            ("in_flight", "gauge"),
            ("acked", "gauge"),
            ("dead_letter", "gauge"),
            ("total_enqueued", "counter"),
            ("total_deduped", "counter"),
            ("total_acked", "counter"),
            ("total_nacked", "counter"),
            ("total_retried", "counter"),
            ("total_dead_lettered", "counter"),
            ("total_evicted", "counter"),
        ):
            if key in qs:
                mname = f"voice_agent_queue_{key}"
                lines.extend([
                    f"# HELP {mname} AckMessageQueue {key}.",
                    f"# TYPE {mname} {mtype}",
                    f"{mname} {int(qs[key])}",
                ])

    return "\n".join(lines) + ("\n" if lines else "")


class MetricsExporterServer:
    """Async HTTP server serving Prometheus ``/metrics`` and ``/health``."""

    def __init__(
        self,
        render_fn: Callable[[], str],
        *,
        host: str = "127.0.0.1",
        port: int = 9108,
    ):
        self.render_fn = render_fn
        self.host = host
        self.port = int(port)
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sock = self._server.sockets[0]
        bound_host, bound_port = sock.getsockname()[:2]
        self.port = int(bound_port)
        return f"http://{bound_host}:{self.port}/metrics"

    async def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()

    async def _send(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        content_type: str,
        body: str,
    ) -> None:
        payload = body.encode("utf-8")
        head = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(head + payload)
        with contextlib.suppress(Exception):
            await writer.drain()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            try:
                header_bytes = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"), timeout=5.0
                )
            except (asyncio.IncompleteReadError, TimeoutError, asyncio.LimitOverrunError):
                await self._send(writer, 400, "Bad Request", "text/plain", "bad request\n")
                return
            first = header_bytes.decode("iso-8859-1", errors="replace").split("\r\n", 1)[0]
            parts = first.split()
            if len(parts) < 2:
                await self._send(writer, 400, "Bad Request", "text/plain", "bad request\n")
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]
            if method == "GET" and path == "/metrics":
                await self._send(writer, 200, "OK", PROM_CONTENT_TYPE, self.render_fn())
                return
            if method == "GET" and path == "/health":
                await self._send(writer, 200, "OK", "application/json", '{"ok":true}\n')
                return
            await self._send(writer, 404, "Not Found", "text/plain", "not found\n")
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
