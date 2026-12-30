"""Locust load tests for antigravity-service (and optional voice-agent /metrics).

Usage:
  # Local web UI:
  locust -f loadtest/locustfile.py --host http://127.0.0.1:8780

  # Headless smoke test (accept 503 when INSTALL_AGY=0):
  EXPECT_UNAVAILABLE=1 locust -f loadtest/locustfile.py --host http://127.0.0.1:8780 \
      --headless -u 5 -r 1 -t 20s

  # Docker Compose:
  docker compose --profile loadtest up locust
"""
from __future__ import annotations

import os

from locust import HttpUser, between, task

BRIDGE_TOKEN = os.environ.get("ANTIGRAVITY_SERVICE_TOKEN", "").strip()
EXPECT_UNAVAILABLE = os.environ.get("EXPECT_UNAVAILABLE", "0").strip().lower() in {
    "1", "true", "yes", "on",
}
EXPECT_BUSY = os.environ.get("EXPECT_BUSY", "1").strip().lower() in {
    "1", "true", "yes", "on",
}
VOICE_METRICS_URL = os.environ.get("VOICE_AGENT_METRICS_URL", "").strip().rstrip("/")


class AntigravityServiceUser(HttpUser):
    """Exercises /health, /metrics, /ask, and /reset on antigravity-service."""

    wait_time = between(0.2, 1.0)

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if BRIDGE_TOKEN:
            headers["X-Bridge-Token"] = BRIDGE_TOKEN
        return headers

    @task(5)
    def health(self) -> None:
        with self.client.get("/health", name="GET /health", catch_response=True) as resp:
            if resp.status_code == 200 and resp.json().get("ok") is True:
                resp.success()
            else:
                resp.failure(f"unexpected health status={resp.status_code}")

    @task(2)
    def metrics(self) -> None:
        with self.client.get("/metrics", name="GET /metrics", catch_response=True) as resp:
            if resp.status_code == 200 and "antigravity_cli_available" in resp.text:
                resp.success()
            else:
                resp.failure(f"unexpected metrics status={resp.status_code}")

    @task(2)
    def ask(self) -> None:
        payload = {"prompt": "Reply with only: OK", "conversation_id": ""}
        with self.client.post(
            "/ask",
            json=payload,
            headers=self._auth_headers(),
            name="POST /ask",
            catch_response=True,
        ) as resp:
            allowed = [200]
            if EXPECT_UNAVAILABLE:
                allowed.append(503)
            if EXPECT_BUSY:
                allowed.append(429)
            if resp.status_code in allowed:
                resp.success()
            else:
                resp.failure(f"ask status={resp.status_code} body={resp.text[:120]}")

    @task(1)
    def reset(self) -> None:
        with self.client.post(
            "/reset",
            json={},
            headers=self._auth_headers(),
            name="POST /reset",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"reset status={resp.status_code}")


if VOICE_METRICS_URL:

    class VoiceAgentMetricsUser(HttpUser):
        """Optional scrape simulation against Voice-Agent's Prometheus exporter."""

        host = VOICE_METRICS_URL
        wait_time = between(1.0, 2.0)

        @task
        def scrape_metrics(self) -> None:
            self.client.get("/metrics", name="GET voice-agent /metrics")
