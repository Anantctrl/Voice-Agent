"""Tests for Prometheus exporter, Antigravity /metrics, Grafana dashboard, and load tests."""
from __future__ import annotations

import ast
import asyncio
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from voice_agent.observability.metrics import Metrics
from voice_agent.observability.prometheus import (
    PROM_CONTENT_TYPE,
    MetricsExporterServer,
    PrometheusHistogram,
    escape_label_value,
    render_voice_agent_metrics,
    sanitize_metric_name,
)
from voice_agent.providers.message_queue import AckMessageQueue
from voice_agent.providers.response_buffer import ResponseRingBuffer
from voice_agent.services.antigravity_server import AntigravityServiceServer

ROOT = Path(__file__).resolve().parents[1]


def _get(url: str) -> tuple[int, str, str]:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            return (
                resp.status,
                resp.headers.get("Content-Type", ""),
                resp.read().decode("utf-8"),
            )
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode("utf-8")


def test_prometheus_helpers_and_histogram() -> None:
    assert sanitize_metric_name("turn-dropped:foo bar") == "turn_dropped:foo_bar"
    assert sanitize_metric_name("9lives") == "_9lives"
    assert escape_label_value('a\\"b\nc') == 'a\\\\\\"b\\nc'

    h = PrometheusHistogram(buckets=(0.1, 0.5, 1.0))
    h.observe(0.05, {"endpoint": "health"})
    h.observe(0.75, {"endpoint": "health"})
    h.observe(2.0, {"endpoint": "health"})
    text = "\n".join(h.render("req_dur", "Request duration."))
    assert "# TYPE req_dur histogram" in text
    assert 'req_dur_bucket{endpoint="health",le="0.1"} 1' in text
    assert 'req_dur_bucket{endpoint="health",le="0.5"} 1' in text
    assert 'req_dur_bucket{endpoint="health",le="1"} 2' in text
    assert 'req_dur_bucket{endpoint="health",le="+Inf"} 3' in text
    assert 'req_dur_count{endpoint="health"} 3' in text
    assert 'req_dur_sum{endpoint="health"} 2.800000' in text


def test_render_voice_agent_metrics_includes_buffer_queue_and_latency() -> None:
    m = Metrics()
    m.count("turn_committed", 3)
    m.count("barge:text", 1)
    m.sample("ttfa_ms", 420.0)
    m.sample("ttfa_ms", 200.0)

    buf = ResponseRingBuffer(capacity=8, trigger_count=1)
    buf.push("antigravity", "run tests", "ok")

    q = AckMessageQueue(capacity=8)
    q.enqueue("antigravity", "summary")

    body = render_voice_agent_metrics(
        metrics=m,
        buffer_stats_fn=buf.stats,
        queue_stats_fn=q.stats,
        backend_fn=lambda: "antigravity",
        start_time=0.0,
    )
    assert "voice_agent_uptime_seconds " in body
    assert 'voice_agent_bridge_backend_info{backend="antigravity"} 1' in body
    assert 'voice_agent_events_total{event="turn_committed"} 3' in body
    assert 'voice_agent_events_total{event="barge:text"} 1' in body
    assert 'voice_agent_ttfa_ms{quantile="0.5"} ' in body
    assert "voice_agent_ttfa_ms_sum 620.0000" in body
    assert "voice_agent_ttfa_ms_count 2" in body
    assert "voice_agent_ttfa_ms_last 200.0000" in body
    assert "voice_agent_buffer_pending 1" in body
    assert "voice_agent_queue_queued 1" in body


@pytest.mark.asyncio
async def test_metrics_exporter_server_and_antigravity_metrics() -> None:
    exp = MetricsExporterServer(lambda: "# HELP ok OK\n# TYPE ok gauge\nok 1\n", host="127.0.0.1", port=0)
    url = await exp.start()
    try:
        code, ctype, body = await asyncio.to_thread(_get, url)
        assert code == 200
        assert PROM_CONTENT_TYPE.split(";")[0] in ctype
        assert "ok 1" in body

        h_code, _, h_body = await asyncio.to_thread(_get, url.replace("/metrics", "/health"))
        assert h_code == 200 and '"ok":true' in h_body

        m_code, _, _ = await asyncio.to_thread(_get, url.replace("/metrics", "/nope"))
        assert m_code == 404
    finally:
        await exp.stop()

    srv = AntigravityServiceServer(host="127.0.0.1", port=0)
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    try:
        h_code, _, _ = await asyncio.to_thread(_get, f"{base}/health")
        assert h_code == 200
        # Arbitrary 404 path must collapse to endpoint="other" (bounded cardinality).
        miss_code, _, _ = await asyncio.to_thread(_get, f"{base}/random-probe-123")
        assert miss_code == 404
        code, ctype, body = await asyncio.to_thread(_get, f"{base}/metrics")
        assert code == 200
        assert PROM_CONTENT_TYPE.split(";")[0] in ctype
        assert "antigravity_cli_available " in body
        assert 'antigravity_requests_total{endpoint="health",status="200"} 1' in body
        assert 'antigravity_requests_total{endpoint="other",status="404"} 1' in body
        assert "random-probe-123" not in body
        assert 'antigravity_request_duration_seconds_bucket{endpoint="health",le="+Inf"} 1' in body
    finally:
        await srv.stop()


def test_monitoring_and_loadtest_assets_valid() -> None:
    prom_cfg = (ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    assert "antigravity-service:8780" in prom_cfg
    assert "voice-agent:9108" in prom_cfg

    ds_cfg = (ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text(encoding="utf-8")
    assert "uid: prometheus" in ds_cfg
    assert "http://prometheus:9090" in ds_cfg

    dashboard = json.loads((ROOT / "monitoring" / "grafana" / "dashboards" / "voice-agent.json").read_text(encoding="utf-8"))
    assert len(dashboard["panels"]) >= 10
    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == "prometheus"
        assert panel["targets"]

    locust_src = (ROOT / "loadtest" / "locustfile.py").read_text(encoding="utf-8")
    ast.parse(locust_src)
    assert "AntigravityServiceUser" in locust_src

    k6_src = (ROOT / "loadtest" / "k6" / "script.js").read_text(encoding="utf-8")
    assert "k6/http" in k6_src
    assert "thresholds" in k6_src
